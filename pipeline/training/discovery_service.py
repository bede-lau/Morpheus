"""One background discovery worker and persisted, read-only run snapshots."""

import asyncio
from base64 import b64encode
from dataclasses import asdict
import json
import math
import re
import secrets
from tempfile import NamedTemporaryFile
import threading
import time
from zipfile import BadZipFile, ZipFile

from . import discovery, scan_room, kitchen_manipulation as manipulation
from . import local_props, robots, room_manipulation, semantic_lift, semantic_scene, task_demo_room, task_plan, task_service, vision_manipulation
from .semantic_assets import asset as semantic_asset
from .semantic_model import ModelUnavailable
from .discovery_requests import EXAMPLES, parse_request
from .discovery_rooms import get_room
from .room_service import RoomStore, StaleRoom, is_room
from .grasp_model import ModelMissing
from .grasp_policy import ATTEMPTS
from .kitchen_manipulation_physics import STATIONS
from .vision_camera import calibration, merge_backdrops
from .vision_perception import MAX_COAST
from .vision_verifier import MAX_BYTES, MAX_FRAMES


CONTROLLERS = ("search","vision")
# Four whole camera episodes, each with several recognition passes, plus loading the models once.
VISION_SECONDS = 240.
# A manipulation job includes a nominal rollout and three independent checks.
# Each search keeps its own step, trial and time limits, including on replans.
MANIPULATION_SECONDS = 4 * manipulation.MAX_SECONDS
PUSH_SECONDS = 240.             # learning and three unseen starts, each with its own safety stop
# Only failures that left the object in its place. Losing it after that, whatever it was, is final.
RETRY_WITHOUT_SKILL = {"missed","loose","grasp_miss","no_grasp"}


def _uses_steps(room, text, controller):
    return controller == "steps" or (room == "kitchen" and controller == "search" and task_service.composed(text))


def _read_lift_evidence(record):
    evidence = record.get("evidence") or {}
    if record.get("failure_code")!="unverified_target" and not evidence.get("association_unverified"):
        return record
    evidence = semantic_lift.reported_evidence(dict(evidence,association_unverified=True))
    hold = dict.fromkeys(key for key in ("lift_hold","lift_hold_s") if key in record)
    return dict(record,evidence=evidence,**hold)


def _read_snapshot(run, *, archived=True):
    snapshot = _read_lift_evidence(run)
    if (archived and run.get("room")=="kitchen" and not run.get("camera_backdrop")
            and not (run.get("observation") or {}).get("backdrop")):
        snapshot = dict(snapshot,camera_backdrop=dict(
            status="legacy_unrecorded",registered_kitchen=False,fallback=False,sample_free=False,
            reason="Legacy run saved before camera backdrop provenance was recorded."))
    held = snapshot.get("revalidation")
    if held and isinstance(held.get("cases"),list):
        cases = [_read_lift_evidence(case) for case in held["cases"]]
        if any(case is not original for case,original in zip(cases,held["cases"])):
            snapshot = dict(snapshot,revalidation=dict(held,cases=cases))
    return snapshot


class DiscoveryJobs:
    def __init__(self, storage, rooms=None):
        self.storage = storage
        self.rooms = RoomStore(storage / "rooms") if rooms is None else rooms
        self.task = None
        self.cancel = threading.Event()
        self.current = None
        self.current_images = {}
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.paused_at = None
        self.paused_for = 0.

    @property
    def active(self):
        return self.task is not None and not self.task.done()

    def _archive(self, run, images):
        self.storage.mkdir(parents=True,exist_ok=True)
        if images:
            with NamedTemporaryFile(dir=self.storage,delete=False) as out:
                temp = self.storage / out.name
                try:
                    with ZipFile(out,"w") as archive:
                        for k,pair in images.items():
                            for channel,body in pair.items():
                                archive.writestr(f"{k}/{channel}",body)
                    out.flush()
                    if temp.stat().st_size>MAX_BYTES:
                        raise OSError("Camera archive too large")
                    temp.replace(self.storage / (run["id"]+".camera.zip"))
                finally:
                    temp.unlink(missing_ok=True)
        with NamedTemporaryFile("w",dir=self.storage,delete=False) as out:
            temp = self.storage / out.name
            try:
                json.dump(run,out,allow_nan=False)
                out.flush()
                temp.replace(self.storage / (run["id"]+".json"))
            finally:
                temp.unlink(missing_ok=True)

    def read(self, ident):
        if not re.fullmatch(r"[0-9a-f]{24}",ident):
            return None
        with self.lock:
            if self.current and ident==self.current["id"]:
                return _read_snapshot(self.current.copy(),archived=False)
        path = self.storage / (ident+".json")
        if path.is_file() and path.stat().st_size <= 4_000_000:
            old = json.loads(path.read_text())
            old.setdefault("kind","push")
            return _read_snapshot(old)
        return None

    def read_camera(self, ident, k, channel):
        if (not re.fullmatch(r"[0-9a-f]{24}",ident) or not 0<=k<MAX_FRAMES
                or channel not in ("rgb","depth")):
            return None
        with self.lock:
            if self.current and ident==self.current["id"]:
                return self.current_images.get(k,{}).get(channel)
        path = self.storage / (ident+".camera.zip")
        try:
            if path.stat().st_size>MAX_BYTES:
                return None
            with ZipFile(path) as archive:
                entry = archive.getinfo(f"{k}/{channel}")
                return archive.read(entry) if entry.file_size<=160*120*3+1024 else None
        except (OSError,KeyError,BadZipFile):
            return None

    def stop(self, ident):
        with self.condition:
            if (self.current and ident==self.current["id"] and self.current["status"]=="refine"
                    and self.current["progress"]["stage"]!="finalizing"):
                self.cancel.set()
                self.condition.notify_all()
                return True
        return False

    def pause(self, ident, paused):
        with self.condition:
            if (not self.current or ident!=self.current["id"] or self.current["status"]!="refine"
                    or self.current["progress"]["stage"]=="finalizing" or self.cancel.is_set()):
                return False
            if paused and self.paused_at is None:
                self.paused_at = time.monotonic()
            elif not paused and self.paused_at is not None:
                self.paused_for += time.monotonic()-self.paused_at
                self.paused_at = None
                self.condition.notify_all()
            self.current["paused"] = paused
            return True

    def launch(self, room, text, *, seed=0, variation=None, layout=None, props=None, prop_revision=None,
               controller="search", station=None, room_digest=None, point=None, answers=None, robot=None):
        """``point`` is where a person pointed in the picture of ``answers``, a finished run that asked which object was meant."""
        if room == task_demo_room.NAME:
            if any(value is not None for value in (variation, layout, props, prop_revision, station, room_digest, point)):
                raise ValueError("The sequence demo uses its own calibrated work cell.")
            place = task_demo_room.place()
            return self._launch_steps(room,text,seed=seed,variation=None,layout=None,props=None,prop_revision=None,
                                      station=None,scene=place.area,place=place,robot=robot)
        record = None
        if not is_room(room):
            if room_digest is not None:
                raise ValueError("Only your own rooms have versions.")
            if _uses_steps(room,text,controller):
                return self._launch_steps(room,text,seed=seed,variation=variation,layout=layout,props=props,
                                          prop_revision=prop_revision,station=station,robot=robot)
        if is_room(room):
            if props is not None or variation is not None or layout is not None or station is not None:
                raise ValueError("Those options belong to the demo kitchen.")
            try:
                record,scene = self.rooms.ready_cell(room,room_digest)
            except KeyError as exc:
                raise ValueError(exc.args[0]) from None
        else:
            scene = get_room(room)
        if record and robot not in (None,"g1"):
            raise ValueError("In your own room only the Unitree G1 can do this.")
        workplace = None
        if record:
            # In your own room the words decide how it is learned: push, pick up and move, or open a door.
            workplace,controller = self._room_task(record,scene,text,steps=controller=="steps")
            if controller=="steps":
                return self._launch_steps(room,text,seed=seed,variation=None,layout=None,props=None,prop_revision=None,station=None,
                                          record=record,scene=scene,place=workplace[0],robot=robot)
        seed = manipulation._seed(seed)
        if controller not in CONTROLLERS and not (record and controller=="door"):
            raise ValueError("Controller must be search or vision.")
        if controller=="vision":
            parsed = vision_manipulation.parse(text)
            if parsed is None:
                raise ValueError("The vision policy needs a request to pick up or move one described object.")
            query,place = parsed
        else:
            query,place = (None if record else semantic_lift.parse(text)),None
        if station is not None and (controller!="vision" or station not in STATIONS):
            raise ValueError("Stations are supported only by the vision policy.")
        if robot is not None and (controller!="vision" or robot not in robots.NAMES):
            raise ValueError("The vision policy runs on "+" or ".join(robots.NAMES)+". Other controllers use the G1.")
        if props is not None:
            if scene.name!="kitchen" or not query:
                raise ValueError("Custom props require a language-selected kitchen lift.")
            props = semantic_scene.validate_categories(props)
        semantic_scene.validate_revision(props,prop_revision)
        if layout is not None and (not query or layout not in semantic_lift.LAYOUTS):
            raise ValueError("Layout must be a supported language-lift layout.")
        spec = manipulation.parse_task(workplace[1]) if controller=="door" else None if query or record else manipulation.parse_task(text)
        if query:
            if not record and scene.name!="kitchen" or variation is not None:
                raise ValueError("Language-selected lifts require a seeded kitchen scene without variation overrides.")
            goals = vision_manipulation.goals(query,place)
        elif spec is not None:
            if not record and scene.name!="kitchen":
                raise ValueError("Cupboard and lift tasks are supported only in the kitchen.")
            goals, object_seed = spec
            if not record:
                variation = manipulation.scene_variation(goals,seed,object_seed,variation)
        else:
            if variation is not None:
                raise ValueError("Variation is supported only for kitchen manipulation.")
            try:
                goals = parse_request(scene if record else room,text)
            except ValueError as exc:
                if record and str(exc).startswith("Could not parse"):
                    known = scan_room.examples(scene)
                    raise ValueError("The robot does not understand that yet."+(" Try “"+known[0]+"”." if known else "")) from None
                raise
        if self.active:
            raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
        run = dict(id=secrets.token_hex(12),room=room,task=text,goals=goals,status="refine",
                   kind="semantic-lift" if query else "manipulation" if spec else "push",
                   progress=dict(stage="search",trial=0,budget=ATTEMPTS if controller=="vision" else semantic_lift.BUDGET if query else discovery.CAMERA_BUDGET if spec is None else discovery.DEFAULT_BUDGET,
                                 best=None,segments=None),
                   frames=[],revalidation=dict(passed=0,total=3,as_is=0,replanned=0),paused=False)
        if record:
            run["room_revision"] = self._pinned(record,scene)
        run.update(observation=dict(mode="camera",camera=calibration()),
                   camera=dict(frames=[],stride=8,stored=0),
                   perception=dict(blind=False,blind_reason=None,max_coast_frames=MAX_COAST,first_seen_s={}))
        if spec or query:
            run.update(seed=seed,variation=variation,evidence=None,
                       revalidation=dict(run["revalidation"],cases=[]))
        if query:
            run["layout"] = "room" if record else layout or "tabletop"
            run["controller"] = controller
        if controller=="vision":
            run["station"] = "room" if record else station or "kitchen"
            run["robot"] = robot or "g1"
        if controller=="door":
            run["door_task"] = workplace[1]
        if props is not None:
            run["props"] = list(props)
        if prop_revision is not None:
            run["prop_revision"] = prop_revision
        if point is not None:
            run.update(point=list(point),answers=answers["id"])
            if answers.get("prop_revisions"):
                run["prop_revisions"] = answers["prop_revisions"]       # exactly the props in that picture
        return self._begin(run,seed,scene if record else None,workplace and workplace[0])

    def _launch_steps(self, room, text, *, seed, variation, layout, props, prop_revision, station,
                      record=None, scene=None, place=None, robot=None):
        if robot not in (None,"g1"):
            raise ValueError("Several-step requests currently require the simulated Unitree G1.")
        if place is None and room!="kitchen" or variation is not None:
            raise ValueError("Several steps in a row work only at the kitchen counter and the workshop bench. Choose Kitchen.")
        if props is not None:
            props = semantic_scene.validate_categories(props)
        semantic_scene.validate_revision(props,prop_revision)
        if layout is not None and layout not in semantic_lift.LAYOUTS:
            raise ValueError("Layout must be a supported language-lift layout.")
        seed = manipulation._seed(seed)
        steps = task_service.new_run(text,seed=seed,layout=layout,props=props,prop_revision=prop_revision,station=station)
        if self.active:
            raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
        run = dict(id=secrets.token_hex(12),room=room,task=text,status="refine",frames=[],paused=False,robot="g1",
                   observation=dict(mode="camera",camera=calibration()),camera=dict(frames=[],stride=8,stored=0),
                   perception=dict(blind=False,blind_reason=None,max_coast_frames=MAX_COAST,first_seen_s={}),**steps)
        if record is not None:
            run.update(layout="room",station="room",room_revision=self._pinned(record,scene))
        elif place is not None:
            run.update(layout="room",station="room")
        return self._begin(run,seed,scene,place)

    @staticmethod
    def _pinned(record, scene):
        return dict({k:record[k] for k in ("id","name","revision","digest")},cell=list(scene.cell),surface=list(scene.surface),height=scene.height)

    def _begin(self, run, seed, scene, place=None):
        self.cancel.clear()
        with self.lock:
            self.paused_at = None
            self.paused_for = 0.
            self.current = run
            self.current_images = {}
        self.task = asyncio.create_task(asyncio.to_thread(self._execute,run,seed,scene,place))
        return {"id":run["id"],"status":"refine"}

    def _room_task(self, record, scene, text, *, steps=False):
        """What the hand would work on, and how: ((door, task), "door"), ((place, None), "vision" or "steps"), or (None, "search") for a push."""
        text = text if isinstance(text,str) else ""
        if steps:
            task_plan.parse(text)
        if steps or task_service.composed(text):
            place = room_manipulation.workplace(record,area=scene)
            room_manipulation.require(place,text,sequence=True)
            return (place,None),"steps"
        found = room_manipulation.named_door(record,text)
        if found is not None:
            door,task = found
            return (room_manipulation.door_place(record,door,self.rooms.scan(record["source"]["sha256"])),task),"door"
        try:
            parse_request(scene,text)       # an exact distance is a push
            return None,"search"
        except ValueError:
            single = vision_manipulation.parse(text) is not None
            if not single and not task_service.preview(text)["steps"]:
                return None,"search"
        place = room_manipulation.workplace(record,area=scene)
        room_manipulation.require(place,text)
        return (place,None),"vision" if single else "steps"

    def _room_library(self, run, name):
        """Skills learned in one version of a room are kept apart: they are not valid in another."""
        if run["room"] == task_demo_room.NAME:
            return self.storage / f"{task_demo_room.NAME}-{name}"
        folder = self.storage/"room-skills"
        folder.mkdir(parents=True,exist_ok=True)
        return folder/(run["room_revision"]["digest"][:32]+"-"+name)

    def _manipulation(self, run, result, *, check, active_clock, set_progress, place=None):
        task, seed, variation = run["task"],run["seed"],run["variation"]
        library = self.storage / ("camera-"+manipulation.LIBRARY_NAME)
        at = {}
        if place is not None:
            place,task = place
            at = dict(place=place)
            library = self._room_library(run,place.door["id"]+"-"+manipulation.LIBRARY_NAME)
        skill = manipulation.load_skill(library,task,observation="camera",**at)
        nominal = None
        if skill is not None:
            _, object_seed = manipulation.parse_task(task)
            nominal = manipulation.evaluate(skill,seed=None if at else seed,variation=variation,object_seed=object_seed,
                                            record=True,check=check,**at)
            if not nominal["success"]:
                if nominal.get("perception",{}).get("blind"):
                    self._camera_result(result,nominal,legacy_manipulation=True)
                    return
                skill = None
            else:
                set_progress(dict(run["progress"],source="reuse"))
        if skill is None:
            skill = manipulation.discover(task,seed=seed,variation=variation,check=check,
                                          clock=active_clock,progress=set_progress,observation="camera",**at)
            nominal = skill
        result.update(frames=nominal["frames"],evidence=nominal.get("evidence"),
                      failure_code=nominal.get("failure_code"))
        if self._camera_result(result,nominal,legacy_manipulation=True):
            return
        if skill["status"]!="passed":
            result["error"] = skill["reason"].replace("_"," ").capitalize()+"."
            return
        set_progress(dict(run["progress"],stage="revalidate",segments=len(skill["segments"])))
        held = manipulation.revalidate(skill,starts=3,seed=907,check=check,clock=active_clock,**at)
        result["revalidation"] = held
        if held["passed"]==held["total"] and check():
            if self._room_changed(run):
                return
            if nominal is skill:
                manipulation.save_skill(library,skill,check=check,**at)
            result.update(status="passed",error=None)
        else:
            result["error"] = "A manipulation program did not pass all unseen starts."

    def _room_changed(self, run):
        """Was the calibrated room edited or removed after this run started?"""
        pinned = run.get("room_revision")
        try:
            return pinned is not None and self.rooms.current_digest(pinned["id"])!=pinned["digest"]
        except (KeyError,OSError):
            return True

    def _execute(self, run, seed=0, scene=None, place=None):
        def active_clock():
            with self.lock:
                return (time.monotonic() if self.paused_at is None else self.paused_at)-self.paused_for

        if run["kind"] == "steps":
            limit = task_service.SECONDS
        elif run["kind"] == "push":
            limit = PUSH_SECONDS
        elif run["kind"] == "manipulation":
            limit = MANIPULATION_SECONDS
        elif run["kind"] == "semantic-lift":
            limit = VISION_SECONDS if run["controller"] == "vision" else 65.
        else:
            raise ValueError("Unknown discovery job kind")
        deadline = active_clock()+limit
        library = self.storage / "camera-skills.json"

        def check(*, begin_save=False):
            with self.condition:
                # A verified step program that started saving within its budget
                # must keep the write's verdict, even if disk I/O runs past it.
                if run["kind"] == "steps" and run["progress"]["stage"] == "finalizing":
                    return True
                self.condition.wait_for(lambda: self.paused_at is None or self.cancel.is_set())
                allowed = not self.cancel.is_set() and time.monotonic()-self.paused_for<deadline
                if begin_save and allowed:
                    # stop() and pause() use this same lock. Release it before disk I/O.
                    run["progress"] = dict(run["progress"], stage="finalizing")
                return allowed

        def set_progress(progress):
            with self.lock:
                run["progress"] = progress

        def publish(**changes):
            with self.lock:
                run.update(changes)

        result = dict(status="failed",frames=[],error="No validated program was found.")
        if run["room"]=="kitchen":
            result["camera_backdrop"] = dict(merge_backdrops([]),status="unrecorded",
                                             reason="No camera backdrop provenance was reported for this run.")
        control_counter = semantic_lift.ControlCounter() if run["kind"]=="semantic-lift" else None
        try:
            if run["kind"]=="semantic-lift":
                if run["controller"]=="vision":
                    self._vision(run,result,check=check,set_progress=set_progress,control_counter=control_counter,place=place)
                else:
                    self._semantic(run,result,check=check,active_clock=active_clock,set_progress=set_progress,
                                   control_counter=control_counter)
            elif run["kind"]=="steps":
                task_service.execute(run,result,storage=self.storage,check=check,publish=publish,place=place,
                                     library=None if place is None else self._room_library(run,task_service.LIBRARY_NAME),
                                     stale=lambda:self._room_changed(run),begin_save=lambda:check(begin_save=True))
            elif run["kind"]=="manipulation":
                self._manipulation(run,result,check=check,active_clock=active_clock,set_progress=set_progress,
                                   place=None if place is None else (place,run["door_task"]))
            else:
                self._push(run,result,seed,library,check,active_clock,set_progress,scene=scene,
                           stale=lambda:self._room_changed(run))
        except (ModelUnavailable,ModelMissing) as exc:
            result["error"] = str(exc)
        except FileNotFoundError as exc:
            if run["kind"]=="steps":
                result.update(failure_code="missing_simulation_asset",
                              error=f"Discovery could not start or finish the simulation: {exc}. See the Developer Handoff for setup.")
            else:
                result["error"] = "Discovery could not verify or save a simulated program."
        except semantic_scene.PropRevisionError as exc:
            result.update(failure_code="prop_revision_mismatch",error=str(exc))
        except Exception:
            result.update(status="failed",error="Discovery could not verify or save a simulated program.")
        if place is not None:
            result["frames"] = room_manipulation.replay(result["frames"],place,scene)
        if self._room_changed(run):
            result.update(status="failed",failure_code="stale_revision",
                          error="The room was changed during this run, so its result no longer counts. Start again with the newest version.")
        if control_counter is not None:
            result["commanded_control_steps"] = control_counter.steps
        while True:
            allowed = check()
            with self.lock:
                if self.paused_at is not None and not self.cancel.is_set():
                    continue
                if self.cancel.is_set():
                    result.update(status="failed",error="Discovery cancelled.")
                elif not allowed:
                    result.update(status="failed",error="Discovery stopped at the CPU time limit.")
                if run["kind"] == "steps" and not result.get("failure_code") and (self.cancel.is_set() or not allowed):
                    result["failure_code"] = "cancelled" if self.cancel.is_set() else "timeout"
                run["progress"] = dict(run["progress"],stage="finalizing")
                final = dict(run,**result,paused=False)
                break
        final["progress"] = dict(run["progress"],stage="blind" if final["perception"]["blind"] else "done")
        images = final.pop("camera_images",{})
        try:
            self._archive(final,images)
        except OSError:
            final.update(status="failed",error="Could not save the discovery run.")
        with self.lock:
            run.update(final)
            self.current_images = images

    @staticmethod
    def _camera_result(result, nominal, *, legacy_manipulation=False):
        result.update({k:nominal[k] for k in ("camera","camera_images","perception","observation","camera_backdrop")
                       if k in nominal})
        if nominal.get("perception",{}).get("scan_failed"):
            result.update(status="failed",failure_code=nominal["failure_code"],error=nominal["reason"])
            return True
        if nominal.get("perception",{}).get("blind"):
            result["error"] = "camera blind: "+nominal["perception"]["blind_reason"]
            if legacy_manipulation and nominal.get("failure_code")=="blind":
                result.update(failure_code="blind",evidence=nominal["evidence"],frames=nominal["frames"],
                              steps=nominal["steps"])
            return True
        return False

    def _semantic(self, run, result, *, check, active_clock, set_progress, control_counter=None):
        task,seed,layout = run["task"],run["seed"],run["layout"]
        props = run.get("props")
        library = self.storage / semantic_lift.LIBRARY_NAME
        scene = dict(seed=seed,layout=layout,categories=props,skill_library=library)
        skill = semantic_lift.load_skill(library,task)
        if "prop_revision" in run:
            scene["prop_revision"] = run["prop_revision"]
        skill,nominal,source = semantic_lift.nominal_lift(
            task,scene,skill,new_discovery=True,record_attempts=props is not None,check=check,clock=active_clock,
            progress=set_progress,control_counter=control_counter,require_registered_kitchen=True)
        success = semantic_lift.verified_result(nominal)
        evidence = semantic_lift.reported_evidence(nominal.get("evidence"))
        if source=="frozen_replay" and success:
            set_progress(dict(run["progress"],source="reuse"))
        elif source=="visual_transfer":
            set_progress(dict(run["progress"],source=source))
        failure_code = "unverified_target" if (evidence or {}).get("association_unverified") else nominal.get("failure_code")
        result.update(frames=nominal["frames"],evidence=evidence,
                      recognition=nominal.get("recognition"),failure_code=failure_code,
                      source=source,mode=nominal.get("mode"),grasp_transfer=nominal.get("grasp_transfer"))
        if props is not None:
            result["wrist_attempts"] = nominal.get("wrist_attempts",[])
        if "prop_revisions" in nominal:
            result["prop_revisions"] = nominal["prop_revisions"]
        if "prop_revision_diagnostics" in nominal:
            result["prop_revision_diagnostics"] = nominal["prop_revision_diagnostics"]
        if "reuse_skip_reason" in nominal:
            result["reuse_skip_reason"] = nominal["reuse_skip_reason"]
        if self._camera_result(result,nominal):
            return
        if not success:
            result["error"] = nominal.get("reason") or "Could not verify a language-selected lift."
            return
        if not semantic_lift.registered_kitchen_success(nominal):
            code,reason = semantic_lift.backdrop_failure(nominal.get("camera_backdrop"))
            result.update(status="failed",failure_code=code,error=reason)
            return
        set_progress(dict(run["progress"],stage="revalidate",segments=len(skill["segments"])))
        held_scene = dict(scene,prop_revision=nominal["prop_revisions"]) if nominal.get("prop_revisions") else scene
        held = semantic_lift.revalidate(skill,scene=held_scene,check=check,clock=active_clock,
                                       control_counter=control_counter,require_registered_kitchen=True)
        result["revalidation"] = held
        for case in held.get("cases",[]):
            if (case.get("failure_code") or "").startswith("camera_backdrop_"):
                result.update(status="failed",failure_code=case["failure_code"],error="Unseen start: "+case["reason"],
                              camera_backdrop=case["camera_backdrop"])
                return
        if held["passed"]!=3 or held["total"]!=3 or not check():
            result["failure_code"] = "held_starts_failed"
            result["error"] = "Language-selected lift did not pass all unseen starts."
            return
        if held.get("registered_kitchen_passed")!=3:
            unregistered = next((c.get("camera_backdrop") for c in held.get("cases",[])
                                 if not c["registered_kitchen_success"]),None)
            code,reason = semantic_lift.backdrop_failure(unregistered)
            result.update(status="failed",failure_code=code,error="Unseen start: "+reason)
            return
        if source in ("search","rediscovery"):
            try:
                semantic_lift.save_skill(library,skill,check=check,control_counter=control_counter,
                                         require_registered_kitchen=True)
            except semantic_lift.UnregisteredBackdrop as exc:
                result.update(status="failed",failure_code=exc.failure_code,error="Save replay: "+str(exc),
                              save_replay_camera_backdrop=exc.backdrop)
                return
        result.update(status="passed",error=None)

    def _vision(self, run, result, *, check, set_progress, control_counter, place=None):
        """One closed-loop episode, three unseen starts, then a saved skill. Physics grades each of them."""
        task,library = run["task"],self.storage/vision_manipulation.LIBRARY_NAME
        robot = run.get("robot","g1")
        scene = dict(seed=run["seed"],layout=run["layout"],categories=run.get("props"),station=run["station"],robot=robot,
                     prop_revision=run.get("prop_revisions") or run.get("prop_revision"),check=check,control_counter=control_counter)
        if place is not None:
            scene = dict(seed=run["seed"],room=place,check=check,control_counter=control_counter)
            library = self._room_library(run,vision_manipulation.LIBRARY_NAME)
        # An answer is about this picture, so it starts from the person's point and not from a saved skill.
        point = run.get("point")
        skill = None if point is not None else vision_manipulation.load_skill(library,task,robot)
        source = "vision_policy" if skill is None else "saved_policy"

        def attempt(saved):
            origin = dict(source="reuse" if saved is not None else "policy")
            return vision_manipulation.run(task,skill=saved,progress=lambda p:set_progress(dict(p,**origin)),
                                           **({} if point is None else dict(point=point)),**scene)

        nominal = attempt(skill)
        # A camera or perception stop is final, and so is an unsafe run or a lost carry. Only a failed grasp may be retried without the saved skill.
        unsafe = vision_manipulation.hazard(nominal["evidence"],nominal["commanded_control_steps"])
        if skill is not None and unsafe is None and nominal["failure_code"] in RETRY_WITHOUT_SKILL:
            result["reuse_skip_reason"] = nominal["failure_code"]
            skill,source,nominal = None,"vision_policy",attempt(None)
        result.update({k:nominal[k] for k in ("frames","failure_code","mode","attempts","recoveries")},carry=nominal.get("carry"),source=source,
                      policy_stop=nominal.get("policy_stop"),
                      evidence=semantic_lift.reported_evidence(nominal["evidence"]),recognition=nominal.get("recognition"))
        if "prop_revisions" in nominal:
            result["prop_revisions"] = nominal["prop_revisions"]
        if self._camera_result(result,nominal):
            return
        if not nominal["success"]:
            result["error"] = nominal["reason"] or "Could not verify the requested manipulation."
            return
        set_progress(dict(run["progress"],stage="revalidate"))
        if nominal.get("prop_revisions"):
            scene["prop_revision"] = nominal["prop_revisions"]
        frozen = skill or nominal
        held = vision_manipulation.revalidate(frozen,**scene)
        result["revalidation"] = held
        if held["passed"]!=3 or held["total"]!=3 or not check():
            result.update(failure_code="held_starts_failed",error="The policy did not pass all unseen starts." if held.get("unsafe") is None
                          else "No further start was run. "+vision_manipulation.UNSAFE[held["unsafe"]])
            return
        if self._room_changed(run):
            return
        if skill is None:
            try:
                vision_manipulation.save_skill(library,nominal,held,check=check,control_counter=control_counter,room=place)
            except vision_manipulation.ReplayFailed as exc:
                result.update(failure_code=exc.case["failure_code"],error=str(exc),save_replay=exc.case)
                return
        result.update(status="passed",error=None)

    @staticmethod
    def _push(run,result,seed,library,check,active_clock,set_progress,*,scene=None,stale=lambda:False):
        room,goals = scene or run["room"],run["goals"]
        skill = discovery.load_skill(library,room,goals,observation="camera")
        nominal = discovery.replay(room,skill,record=True,check=check) if skill is not None else None
        if nominal is not None and not nominal["success"]:
            if DiscoveryJobs._camera_result(result,nominal):
                return
            skill = None
        if skill is None:
            kwargs = {"seed":seed} if seed else {}
            skill = discovery.discover(room,goals,check=check,clock=active_clock,**kwargs,
                                       observation="camera",progress=lambda p:set_progress(dict(p,source="search")))
            nominal = skill
        else:
            set_progress(dict(run["progress"],source="reuse"))
        if DiscoveryJobs._camera_result(result,nominal):
            return
        if skill["status"]=="passed" and check():
            set_progress(dict(run["progress"],stage="revalidate",segments=len(skill["segments"])))
            held = discovery.revalidate(room,skill,goals,starts=3,seed=907,check=check)
            result["frames"] = nominal["frames"]
            result["revalidation"] = {k:held[k] for k in ("passed","total","as_is","replanned")}
            if stale():
                return      # the caller reports it; nothing learned in an old room may be saved
            if held["success"] and nominal["success"] and check():
                discovery.save_skill(library,skill,room=scene)
                result.update(status="passed",error=None)
            else:
                late = [c for c in held.get("cases",()) if not c["success"] and (c["metrics"].get("search") or {}).get("stopped")=="time"]
                result["error"] = "An unseen start ran out of time. Try again when the computer is less busy." if late else "A candidate did not pass all unseen starts."
                if late:
                    result["failure_code"] = "ran_out_of_time"
        elif skill["status"]!="passed":
            result["frames"] = skill["frames"]
            late = skill.get("metrics",{}).get("search",{}).get("stopped")=="time"
            result["error"] = ("Learning ran out of time. This says nothing about the push itself. Try again when the computer is less busy."
                               if late else skill["reason"].replace("_"," ").capitalize()+".")
            if late:
                result["failure_code"] = "ran_out_of_time"

    async def shutdown(self):
        if self.active:
            self.stop(self.current["id"])
            await self.task


def public_room(room, rooms=None, digest=None):
    if room == task_demo_room.NAME:
        place = task_demo_room.place()
        return {"examples": [], "step_examples": [task_demo_room.PROMPT], "scene": asdict(place.area)}
    if rooms is not None and is_room(room):
        try:
            record = rooms.load(room,digest,pinned=False)
        except KeyError as exc:
            raise ValueError(exc.args[0]) from None
        report = rooms.check(record)
        area = report["workArea"]
        scene = rooms.cell(record) if area else None
        steps = []
        if scene and report["ready"]:
            place = room_manipulation.workplace(record,area=scene)
            if place.primitive_sequence and {"sink","table"} <= place.landmarks.keys():
                from .task_primitives import color_matches
                def compatible(labels, shape, color):
                    # A reviewed mug may get its colour from its appearance.
                    # Only suggest it when the name and visual cue pick the same unique item.
                    named = [o for o in place.items if o["category"] in labels]
                    visible = [o for o in place.items if o["shape"] == shape and
                               color_matches([[v * 255 for v in o["rgba"][:3]]], color)]
                    return len(named) == len(visible) == 1 and named[0] is visible[0]
                if compatible(("sponge",),"box","yellow") and compatible(("mug","blue mug"),"cylinder","blue"):
                    try:
                        room_manipulation.require(place, task_demo_room.PROMPT, sequence=True)
                    except ValueError:
                        pass  # A visible prop can still be too wide or heavy to lift.
                    else:
                        steps.append(task_demo_room.PROMPT)
        return {"examples":area["examples"] if area else [],"actions":area["actions"] if area else [],"scene":dict(asdict(scene),scan=scan_room.scan_view(record,scene),solids=scan_room.solids(scene)) if area else None,"check":report,
                "step_examples":steps,
                "current":rooms.current_digest(room)==record["digest"],
                "room":{k:record[k] for k in ("id","name","revision","digest")}}
    scene = get_room(room)
    result = {"examples":list(EXAMPLES[room]),"scene":asdict(scene)}
    if room=="kitchen":
        result["examples"] = [*manipulation.EXAMPLES,*result["examples"]]
        result["experimental_examples"] = [manipulation.TASKS[2]]
        result["language_examples"] = ["Pick up the cup","Pick up the water bottle"]
        result["language_layouts"] = list(semantic_lift.LAYOUTS)
        result["controllers"] = list(CONTROLLERS)
        result["step_examples"] = list(task_service.EXAMPLES)
        result["stations"] = list(STATIONS)
        result["robots"] = list(robots.NAMES)
        result["policy_examples"] = ["Move the cup to the left"]
        result["prop_catalogue"] = semantic_scene.catalogue()
        result["prop_labels"] = local_props.listing()
        result["max_props"] = semantic_scene.MAX_PROPS
    return result


def run_busy(training_jobs, discovery_jobs):
    return discovery_jobs.active or any(job.active for job in training_jobs.values())


def question_of(run):
    """The question a finished run ended with, or an error. Only such a run can be answered."""
    question = (run.get("recognition") or {}).get("question")
    if run.get("controller")!="vision" or run.get("status")!="failed" or run.get("failure_code")!="unsure" or not question:
        raise ValueError("This run did not ask which object is meant.")
    return question


def answer_point(data, question):
    """A click in the question's picture, in its pixels from the top left."""
    point = data.get("point") if isinstance(data,dict) and set(data)=={"point"} else None
    if (not isinstance(point,list) or len(point)!=2 or not all(type(v) in (int,float) and math.isfinite(v) for v in point)
            or not 0<=point[0]<question["width"] or not 0<=point[1]<question["height"]):
        raise ValueError("Expected a point inside the picture, as [x, y] in its pixels.")
    return point


def register_discovery(service, prefix, discovery, creation, busy):
    from aiohttp import web

    def revision_options(data, props):
        if "prop_revision" not in data:
            return {}
        revision = data["prop_revision"]
        if revision is None:
            raise ValueError("Expected a local prop revision.")
        semantic_scene.validate_revision(props,revision)
        return {"prop_revision":revision}

    async def create(req):
        data = await req.json()
        if not isinstance(data,dict) or not {"room","task"}<=set(data)<={"room","task","seed","variation","observation","layout","props","prop_revision","controller","station","room_digest","robot"}:
            raise ValueError("Expected a discovery room and task.")
        props = semantic_scene.validate_categories(data["props"]) if "props" in data else None
        options = revision_options(data,props)
        if data.get("observation","camera")!="camera":
            raise web.HTTPBadRequest(text="New discovery jobs require camera observation.")
        if "variation" in data and not isinstance(data["variation"],dict):
            raise ValueError("Variation must be an object.")
        async with creation:
            if busy():
                raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
            if props and (len(props)>3 or any(name.startswith("local-") for name in props)):
                if data["room"]!="kitchen" or not _uses_steps(data["room"],data["task"],data.get("controller","search")) and not (
                        vision_manipulation.parse if data.get("controller")=="vision" else semantic_lift.parse)(data["task"]):
                    raise ValueError("Custom props require a language-selected kitchen lift.")
                await asyncio.to_thread(semantic_scene.scene,manipulation._seed(data.get("seed",0)),
                                        categories=props,layout=data.get("layout") or "tabletop",**options)
            pinned = {}
            if is_room(data["room"]) or "room_digest" in data:
                if not is_room(data["room"]) or not isinstance(data.get("room_digest"),str):
                    raise ValueError("Say which version of your room to use.")
                pinned["room_digest"] = data["room_digest"]
                try:        # the first check of a version takes a second or two; keep the worker answering
                    await asyncio.to_thread(discovery.rooms.ready_cell,data["room"],data["room_digest"])
                except StaleRoom as exc:
                    return web.json_response({"error":str(exc),"code":"stale_revision"},status=409)
                except KeyError as exc:
                    raise ValueError(exc.args[0]) from None
            run = discovery.launch(data["room"],data["task"],seed=data.get("seed",0),variation=data.get("variation"),
                                   layout=data.get("layout"),props=props,
                                   controller=data.get("controller","search"),station=data.get("station"),robot=data.get("robot"),**options,**pinned)
        return web.json_response(run,status=202)

    async def steps(req):
        data = await req.json()
        if not isinstance(data,dict) or set(data)!={"task"} or not isinstance(data["task"],str) or len(data["task"])>500:
            raise ValueError("Expected a task.")
        return web.json_response(task_service.preview(data["task"]))

    async def answer(req):
        """Repeat the asking run's request on the same scene, with the object a person points at."""
        asked = discovery.read(req.match_info["id"])
        if asked is None:
            raise web.HTTPNotFound()
        point = answer_point(await req.json(),question_of(asked))
        async with creation:
            if busy():
                raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
            pinned = (dict(room_digest=asked["room_revision"]["digest"]) if is_room(asked["room"]) else
                      dict(layout=asked["layout"],props=asked.get("props"),prop_revision=asked.get("prop_revision"),station=asked["station"],robot=asked.get("robot")))
            run = discovery.launch(asked["room"],asked["task"],seed=asked["seed"],controller="vision",point=point,answers=asked,**pinned)
        return web.json_response(run,status=202)

    async def preview(req):
        data = await req.json()
        if not isinstance(data,dict) or not {"room","props"}<=set(data)<={"room","props","seed","layout","prop_revision"} or data["room"]!="kitchen":
            raise ValueError("Expected a custom kitchen preview.")
        props = semantic_scene.validate_categories(data["props"])
        options = revision_options(data,props)
        revision_report = {}
        if options:
            options["revision_report"] = revision_report
        layout = data.get("layout","tabletop")
        if layout not in semantic_lift.LAYOUTS:
            raise ValueError("Layout must be a supported language-lift layout.")
        seed = manipulation._seed(data.get("seed",0))
        async with creation:
            if busy():
                raise ValueError("Another run is active on this Mac. Finish or cancel it first.")
            try:
                images,depth_range,depth_colors,backdrop = await asyncio.to_thread(
                    semantic_lift.preview_with_provenance,seed,layout=layout,categories=props,**options)
            except OSError as exc:
                raise ValueError("Could not render the custom kitchen preview.") from exc
        result = {k:"data:image/png;base64,"+b64encode(v).decode("ascii") for k,v in images.items()}
        result.update(depth_range_mm=depth_range,depth_colors=depth_colors,camera_backdrop=backdrop)
        result.update(revision_report)
        return web.json_response(result,headers={"Cache-Control":"no-store"})

    async def read(req):
        result = discovery.read(req.match_info["id"])
        if result is None:
            raise web.HTTPNotFound()
        if (req.query.get("have_replay") == "1" and result["status"] == "refine"
                and result.get("kind") == "steps" and result["progress"]["stage"] == "revalidate"):
            result["frames"] = []
        return web.json_response(result,headers={"Cache-Control":"no-store"})

    async def prop(req):
        name = req.match_info["name"]
        if name.startswith("local-"):
            revision = req.query.get("revision")

            def baked():
                if revision is not None and not local_props.is_revision(revision):
                    raise ValueError("Archived prop revision is unavailable.")
                return local_props.replay_glb(local_props.load(name,revision))

            try:
                body = await asyncio.to_thread(baked)
            except ValueError:
                raise web.HTTPNotFound()
            return web.Response(body=body,content_type="model/gltf-binary",headers={"Cache-Control":"no-store"})
        try:
            path = semantic_asset(name)
        except (ValueError, FileNotFoundError):
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def camera(req):
        channel = req.query.get("channel","rgb")
        body = discovery.read_camera(req.match_info["id"],int(req.match_info["k"]),channel)
        if body is None:
            raise web.HTTPNotFound()
        return web.Response(body=body,content_type="image/png",headers={"Cache-Control":"no-store"})

    async def cancel(req):
        if not discovery.stop(req.match_info["id"]):
            raise web.HTTPNotFound()
        return web.json_response({"status":"refine"},status=202)

    async def pause(req):
        paused = req.match_info["action"]=="pause"
        if not discovery.pause(req.match_info["id"],paused):
            raise web.HTTPNotFound()
        return web.json_response({"status":"refine","paused":paused},status=202)

    async def examples(req):
        return web.json_response(await asyncio.to_thread(public_room,req.query.get("room","kitchen"),discovery.rooms,req.query.get("digest")))

    path = prefix+"/discovery"
    service.router.add_post(path,create)
    service.router.add_post(path+"/preview",preview)
    service.router.add_post(path+"/steps",steps)
    service.router.add_get(path+"/examples",examples)
    service.router.add_get(path+"/props/{name}",prop)
    service.router.add_get(path+"/{id}",read)
    service.router.add_get(path+r"/{id}/camera/{k:[0-9]{1,2}}",camera)
    service.router.add_post(path+"/{id}/cancel",cancel)
    service.router.add_post(path+"/{id}/answer",answer)
    service.router.add_post(path+"/{id}/{action:pause|resume}",pause)
