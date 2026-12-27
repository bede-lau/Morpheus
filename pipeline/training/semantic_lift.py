"""Camera-only language selection, physical refinement and replay."""
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

import numpy as np

from . import discovery_backdrop, semantic_grasp_transfer, semantic_model, semantic_owl, semantic_ranking, semantic_scene
from .discovery_physics import Cancelled, poll
from .kitchen_manipulation import (
    MAX_SEGMENTS, MAX_STEPS, lift_replay_span, parse_task, _library, _seed,
)
from .kitchen_manipulation_physics import HEIGHT, HOLD, PAD_FORCE, TARGET_MEASUREMENTS, ManipulationBench
from .policy_perception import make_target
from .policy_rig import G1
from .semantic_grasp import antipodal_sites, beside_palm, rests_on_palm
from .semantic_perception import LABEL, MIN_SUPPORT_SCORE, SelectionError, SemanticTracker, _supports_shallow_lock
from .semantic_pinch import depth_pinch
from .semantic_request import UNSUPPORTED, UnsupportedRequest, claims_functional_state, head
from .vision_camera import HeadCamera, merge_backdrops
from .vision_policy import Blind, Feedback, learn, valid_action
from .vision_verifier import CameraRun, manipulation_verdict, preview_images, verify_lift_identity

SCHEMA = 8
BUDGET = 48
# CPU-time safety net; BUDGET and MAX_STEPS bound the search on any machine.
SEARCH_SECONDS = 30
LIBRARY_NAME = "semantic-camera-skills.json"
PROMPT = re.compile(r"(?:pick up|lift) (?:the |an? )?(.+)")
PROVENANCE = dict(schema=SCHEMA,mode="semantic-camera",model=semantic_model.MODEL,revision=semantic_model.REVISION,
                  confirmer=semantic_owl.MODEL,confirmer_revision=semantic_owl.REVISION,
                  selector=semantic_ranking.digest())
LAYOUTS = semantic_scene.LAYOUTS


def reported_evidence(evidence):
    if evidence is not None and evidence.get("association_unverified"):
        return dict(evidence,**dict.fromkeys(TARGET_MEASUREMENTS))
    return evidence


def verified_result(result):
    evidence = result.get("evidence") or {}
    return bool(result["success"] and not evidence.get("association_unverified")
                and not any(key in evidence and evidence[key] is None for key in TARGET_MEASUREMENTS))


def registered_kitchen_success(result):
    return (verified_result(result)
            and (result.get("camera_backdrop") or {}).get("registered_kitchen") is True)


def backdrop_failure(backdrop):
    backdrop = backdrop or {}
    return (f"camera_backdrop_{backdrop.get('status','unverified')}",
            backdrop.get("reason") or "Registered kitchen camera backdrop was not verified.")


class UnregisteredBackdrop(ValueError):
    def __init__(self, backdrop):
        self.backdrop = backdrop
        self.failure_code,reason = backdrop_failure(backdrop)
        super().__init__(reason)


class ControlCounter:
    def __init__(self):
        self.steps = 0

    def issued(self):
        self.steps += 1


def parse(text):
    if not isinstance(text,str) or not 1<=len(text.strip())<=500:
        return None
    simple = " ".join(text.lower().strip().removesuffix(".").split())
    match = PROMPT.fullmatch(simple)
    if not match:
        if re.search(r"\b(?:pick up|lift)\b",simple):
            try:
                legacy = parse_task(simple)
            except ValueError:
                legacy = None
            if legacy is None:
                raise UnsupportedRequest(UNSUPPORTED)
        return None
    if re.fullmatch(r"unfamiliar object(?: \d{1,10})?(?: inside)?",match[1]):
        return None
    query = match[1]
    head(query)
    return query


def goals(query):
    return [dict(type="lift",description=query,min_height=HEIGHT,hold_s=HOLD,
                 bilateral=True,unsupported=True)]


def _reference_digest(query, reference, evidence):
    return sha256(json.dumps([query,reference,evidence],sort_keys=True,
                             separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _valid_reference_evidence(query, reference, evidence):
    if not isinstance(evidence,dict) or set(evidence)!={"physical","selection","crop_sha256","sha256"}:
        return False
    physical,selection = evidence["physical"],evidence["selection"]
    floors = dict(lift_height_max=HEIGHT,lift_terminal_hold_s=max(HOLD,.56),
                  bilateral_contact_s=HOLD,unsupported_s=HOLD,left_force=PAD_FORCE,right_force=PAD_FORCE)
    def finite(value):
        return type(value) in (int,float) and -float("inf")<value<float("inf")
    if (not isinstance(physical,dict) or set(physical)!=set(floors)
            or not all(finite(physical[k]) and physical[k]+1e-9>=v for k,v in floors.items())):
        return False
    if not isinstance(selection,dict):
        return False
    calibrated = set(selection)=={"status","confidence","runner_up","method"}
    if not calibrated and set(selection)!={"status","confidence","runner_up","confirmer"}:
        return False
    owl = selection.get("confirmer")
    if calibrated:
        if (selection["method"]!="calibrated" or not finite(selection["confidence"]) or not finite(selection["runner_up"])
                or not _supports_shallow_lock(selection)):
            return False
    elif (not isinstance(owl,dict) or set(owl)!={"status","confidence","margin"}
            or not all(finite(v) for v in (selection["confidence"],selection["runner_up"],
                                          owl["confidence"],owl["margin"]))
            or not _supports_shallow_lock(selection)):
        return False
    crop = evidence["crop_sha256"]
    if not isinstance(crop,str) or re.fullmatch(r"[0-9a-f]{64}",crop) is None:
        return False
    payload = {k:v for k,v in evidence.items() if k!="sha256"}
    return evidence["sha256"]==_reference_digest(query,reference,payload)


def _capture_reference_evidence(query, reference, crop, result):
    evidence = reported_evidence(result.get("evidence")) or {}
    recognition = result.get("recognition") or {}
    if recognition.get("query")!=query or recognition.get("status")!="selected":
        return None
    physical = {k:evidence.get(k) for k in ("lift_height_max","lift_terminal_hold_s",
                                            "bilateral_contact_s","unsupported_s")}
    forces = evidence.get("finger_force") or {}
    for side in ("left","right"):
        physical[side+"_force"] = (forces.get(side) or {}).get("min")
    selection = {k:recognition.get(k) for k in ("status","confidence","runner_up")}
    if recognition.get("method")=="calibrated":
        selection["method"] = "calibrated"
    else:
        selection["confirmer"] = {k:(recognition.get("confirmer") or {}).get(k)
                                  for k in ("status","confidence","margin")}
    payload = dict(physical=physical,selection=selection,crop_sha256=sha256(crop.tobytes()).hexdigest())
    try:
        bound = dict(payload,sha256=_reference_digest(query,reference,payload))
    except (TypeError,ValueError):
        return None
    return bound if _valid_reference_evidence(query,reference,bound) else None


def _failure_code(result, rejection):
    if result["success"]:
        return None
    if rejection:
        return rejection["status"]
    if result["perception"]["blind"]:
        return "blind"
    evidence = result["evidence"]
    if evidence is None:
        return "unverified_target"
    if evidence.get("association_unverified"):
        return "unverified_target"
    if evidence["distractor_contact"]:
        return "distractor_contact"
    if evidence["distractor_max_motion_m"]>=.015:
        return "distractor_motion"
    if evidence["bilateral_contact_s"]==0:
        return "grasp_miss"
    if evidence["lift_height_max"]<HEIGHT:
        return "lift_short"
    if evidence["unsupported_s"]==0:
        return "still_supported"
    if evidence["lift_terminal_hold_s"]<evidence["lift_sustained_s"]:
        return "slip"
    if evidence["lift_terminal_hold_s"]<max(HOLD,.56):
        return "hold_short"
    return "replay_unverified"


def _trial(bench, plan, *, tracker, phase, check, frame_hook, record, recognition_sensor,initial_recognition,
           capture_cloud=None, record_geometry=False, recognition_only=False, on_control_step=None,
           fresh_approach=False, watch_approach=False, policy_audit=None, require_registered_kitchen=False):
    camera = CameraRun(bench.model,(LABEL,),phase,frame_hook,scene="manipulation",
                       publish=record,tracker=tracker,visuals=bench.visuals,recognition_sensor=recognition_sensor,
                       initial_recognition=initial_recognition)
    camera.fresh_approach = fresh_approach
    camera.watch_approach = watch_approach
    camera.stop_on_depth_loss = True
    camera.require_registered_kitchen = require_registered_kitchen
    if policy_audit is not None:
        camera.policy_audit = policy_audit
        issued = on_control_step

        def on_control_step():
            policy_audit["actuator_writes"] += 1
            if issued is not None:
                issued()
    failure = dict(success=False,score=-99.,frames=[],evidence=None)
    reason = None
    rejection = None
    try:
        if recognition_only:
            data,_ = bench.reset()
            camera.capture(data,(),0)
            if require_registered_kitchen:
                camera.check_scan()
            if camera.tracker.error is not None:
                raise camera.tracker.error
            if camera.tracker.selection is None:
                raise Blind("No usable RGB-D recognition frame.")
            result = failure
        else:
            control = {} if on_control_step is None else dict(on_control_step=on_control_step)
            if require_registered_kitchen:
                control["before_control_step"] = camera.check_scan
            result = bench.execute(plan,camera=camera,record=record or record_geometry,check=check,**control)
            scored = dict(result,frames=[]) if record_geometry and not record else result
            if result["evidence"].get("association_unverified"):
                result.update(success=False,score=-99.,lift_hold=None,
                              evidence=reported_evidence(result["evidence"]))
                reason = "The completed motion could not be verified against one physical object."
            else:
                result["success"],result["score"] = manipulation_verdict(scored,True,lift_replay_span)
    except Blind as exc:
        result, camera.blind = failure,str(exc)
        reason = "camera blind: "+str(exc)
    except SelectionError as exc:
        result,reason = failure,str(exc)
        rejection = exc.evidence
    payload = camera.payload()
    if camera.integrity_failed:
        payload["perception"]["integrity_failed"] = True
    if camera.depth_lost:
        payload["perception"]["depth_lost"] = True
    recognition = rejection or camera.tracker.selection
    if recognition is not None:
        payload["recognition"] = dict(model=semantic_model.MODEL,**recognition)
    result = dict(result,**payload,reason=reason)
    if watch_approach and camera.approach_lock_lost:
        result["_approach_lock_lost"] = True
    if camera.scan_failure is None:
        result["failure_code"] = _failure_code(result,rejection)
    else:
        result["failure_code"],result["reason"] = backdrop_failure(payload["camera_backdrop"])
        result["perception"]["scan_failed"] = True
    if capture_cloud is not None and not plan:
        capture_cloud(camera.tracker.grasp_cloud)
    return result,camera.current,camera.tracker.selected_views


def _supports_description(views, query, bare, *, model, confirmer):
    prompts = (query,bare,"ordinary "+bare)
    if len(views)<2 or not all(v.fits_phrase(p) for v in (model,confirmer) for p in prompts):
        return False

    def compare(vision, minimum, ratio):
        scores = np.asarray([vision.score(views,p) for p in prompts])
        if (scores.shape!=(len(prompts),len(views)) or not np.isfinite(scores).all()
                or np.any((scores<0)|(scores>1))):
            return np.zeros(len(views),dtype=bool)
        full = scores[0]
        contrast = scores[1:].max(axis=0)
        return (full>=minimum) & (full*(1-contrast)>ratio*contrast*(1-full))

    compatible = compare(model,MIN_SUPPORT_SCORE,.25)
    independent = compare(confirmer,semantic_owl.MIN_SUPPORT_SCORE,1.25)
    return np.count_nonzero(compatible & independent)>=2


def _failed_lift_attempt(plan, feedback):
    if feedback.accepted or feedback.blind or not feedback.observation.depth.any():
        return False
    commands = feedback.observation.commands
    if not any(a.jaw>.033 and b.jaw>.033 and b.tool[2]>a.tool[2]
               for a,b in zip(commands,commands[1:])):
        return False
    closed = False
    for kind,_,_,_,rise,jaw,*_ in plan:
        if closed and kind=="retreat" and rise>0. and jaw>.033:
            return True
        closed = jaw>.033 and (closed or kind=="grip")
    return False


def _vertical_recovery(initial):
    estimate = next((e for e in initial.observation.estimates
                     if e.label==LABEL and e.state=="tracked"),None)
    if estimate is None or estimate.extent[1]>=.104:
        return None
    length,_,height = estimate.extent
    clearance = float(max(.045,height+.016))
    retreat = ("retreat","",float(-.35*length),0.,float(max(.13,4*height)),.053,116)
    return [("move",LABEL,0.,0.,clearance,0.,88),("move",LABEL,0.,0.,0.,0.,82),
            ("grip","",0.,0.,0.,.053,79),retreat,retreat]


def _valid_plan_action(row):
    if isinstance(row,(list,tuple)) and len(row)==8:
        yaw = row[6]
        return type(yaw) in (int,float) and -math.pi<=yaw<=math.pi and valid_action((*row[:6],row[-1]),(LABEL,),.053)
    return valid_action(row,(LABEL,),.053)


def _uses_yaw(plan):
    return any(len(row)==8 and row[6]!=0. for row in plan)


def _transfer_anchor(feedback):
    if feedback.blind or feedback.observation is None or not np.any(feedback.observation.depth):
        return None
    return next((e.pos_base for e in feedback.observation.estimates
                 if e.label==LABEL and e.state=="tracked"),None)


def _turned_sites(observation, estimate, cloud):
    """Up to three turned grips. One that would put the palm on the object gives way to one that goes down beside it."""
    sites = antipodal_sites(*cloud)
    if not observation.commands:
        # Before the first command there is no palm pose to refine the depth-only sites.
        return sites
    command = observation.commands[-1]
    target = make_target(cloud,estimate.pos_base,observation.depth,observation.calibration,G1,command.tool,command.wrist_yaw)
    blocked = rests_on_palm(sites,target,G1)
    if len(sites) and not blocked.any():
        return sites
    better = beside_palm(target,G1)
    if not better:
        return sites
    return (*better,*(s for s,b in zip(sites,blocked) if not b),*(s for s,b in zip(sites,blocked) if b))[:3]


def _yaw_recoveries(initial, cloud):
    estimate = next((e for e in initial.observation.estimates if e.label==LABEL and e.state=="tracked"),None)
    if cloud is None or estimate is None:
        return ()
    plans = []
    for x,y,z,yaw in _turned_sites(initial.observation,estimate,cloud):
        dx,dy,dz = (float(a-b) for a,b in zip((x,y,z),estimate.pos_base))
        clearance = float(max(.065,estimate.extent[2]+.025-dz))
        plans.append([("move",LABEL,dx,dy,dz+clearance,0.,yaw,112),
                      ("retreat","",0.,0.,-clearance,0.,yaw,100),
                      ("grip","",0.,0.,0.,.020,yaw,54),
                      ("grip","",0.,0.,0.,.053,yaw,112),
                      ("retreat","",0.,0.,.055,.053,yaw,120),
                      ("retreat","",0.,0.,.060,.053,yaw,120),
                      ("hold","",0.,0.,0.,.053,yaw,120),
                      ("hold","",0.,0.,0.,.053,yaw,48)])
    return tuple(plans)


def _pinch_recovery(initial, cloud, *, staged):
    if cloud is None:
        return None
    estimate = next((e for e in initial.observation.estimates
                     if e.label==LABEL and e.state=="tracked" and e.extent is not None),None)
    if estimate is None:
        return None
    site = depth_pinch(*cloud)
    if site is None:
        return None
    x,y,z,yaw = site
    dx,dy,dz = (float(a-b) for a,b in zip((x,y,z),estimate.pos_base))
    if staged:
        if not initial.observation.commands:
            return None
        approach_z = max(initial.observation.commands[-1].tool[2],z+.065,
                         estimate.pos_base[2]+estimate.extent[2]+.025)
        approach = [("move",LABEL,dx,dy,approach_z-estimate.pos_base[2],0.,yaw,92),
                    ("move",LABEL,dx,dy,dz,0.,yaw,120)]
    else:
        clearance = float(max(.065,estimate.extent[2]+.025-dz))
        approach = [("move",LABEL,dx,dy,dz+clearance,0.,yaw,112),
                    ("retreat","",0.,0.,-clearance,0.,yaw,100)]
    return [*approach,("grip","",0.,0.,0.,.053,yaw,110),
            ("retreat","",0.,0.,.027,.053,yaw,76),
            ("retreat","",0.,0.,.135,.053,yaw,120),
            ("hold","",0.,0.,0.,.053,yaw,120)]


def _depth_pinch_recovery(initial, cloud):
    return _pinch_recovery(initial,cloud,staged=True)


def _run(query, seed, *, pose_seed=None, frame_hook=None, check=None, record=True, record_attempts=False,
         clock=time.thread_time, progress=None, program=None, allow_replan=True, categories=None,layout="tabletop",
         reference=None, recognition_only=False, on_control_step=None, grasp_frame=None, nominal_budget=None,
         skill_library=None, prop_revision=None, verified_reference=False, defer_identity=False, camera_audit=None,
         require_registered_kitchen=False):
    poll(check)
    if claims_functional_state(query):
        code = "unsupported_description"
        return [],dict(success=False,score=-99.,frames=[],evidence=None,failure_code=code,
                       reason="Static camera views cannot verify the requested functional state.",
                       recognition=dict(status=code,query=query)),0
    if require_registered_kitchen:
        backdrop = discovery_backdrop.registered_status()
        if not backdrop["registered_kitchen"]:
            code,reason = backdrop_failure(backdrop)
            backdrop = dict(backdrop,total_frames=0,composited_frames=0)
            return [],dict(success=False,score=-99.,frames=[],evidence=None,failure_code=code,reason=reason,
                           camera_backdrop=backdrop,perception=dict(blind=True,blind_reason=reason,scan_failed=True)),0
    model = semantic_model.load()
    score = model.score
    confirmer = semantic_owl.load()
    confirm = confirmer.score
    try:
        revision_options = {}
        revision_diagnostics = {}
        if prop_revision is not None:
            revision_options.update(prop_revision=prop_revision,revision_diagnostics=revision_diagnostics)
        objects = semantic_scene.scene(_seed(seed),categories=categories,layout=layout,**revision_options)
        revisions = semantic_scene.revisions(objects)
        if pose_seed is not None:
            objects = semantic_scene.scene(_seed(pose_seed),categories=tuple(
                o["asset"] if "local_mesh" in o else o["category"] for o in objects),layout=layout,
                **({"prop_revision":revisions} if revisions else {}))
    except OSError as exc:
        raise semantic_model.ModelUnavailable(str(exc)) from exc
    variation = dict(semantic_objects=objects,object={},hinge={})
    bench = ManipulationBench(goals(query),variation)
    wrist_bench = None
    replay_failed_lift = False
    recognition_sensor = HeadCamera(bench.model,kitchen=True,manipulating=True,visuals=bench.visuals,scale=4)
    tracker = partial(SemanticTracker,query=query,score=score,cache={},confirm=confirm,embed=model.embed,
                      primary_evidence=getattr(model,"evidence",None),
                      reference=reference,verified_reference=verified_reference,supports_clause=partial(
                          _supports_description,model=model,confirmer=confirmer))
    if skill_library is not None:
        tracker = partial(tracker,skill_references=_skill_references(skill_library))
    first_frame = None
    def initial_recognition(data,step,phase):
        # Every trial resets this bench to the identical initial exposure.
        nonlocal first_frame
        if step!=0:
            return recognition_sensor.capture(data,step=step,phase=phase)
        if first_frame is None:
            first_frame = recognition_sensor.capture(data,step=0,phase=phase)
        return first_frame
    grasp_cloud = None
    trial_backdrops = []
    def capture_cloud(value):
        nonlocal grasp_cloud
        grasp_cloud = value

    def verified(result, views):
        if trial_backdrops and not result.get("perception",{}).get("scan_failed"):
            result = dict(result,camera_backdrop=merge_backdrops(trial_backdrops))

        def score(final):
            try:
                scored = verify_lift_identity(dict(final),query,objects,supports_request=partial(
                    _supports_description,views,model=model,confirmer=confirmer))
            except Exception:
                scored = dict(final,success=False,failure_code="identity_scoring_error",
                              reason="Could not score the lift identity.")
            if not scored["success"]:
                scored.pop("grasp_frame",None)
                if "visual_reference_evidence" not in scored:
                    scored.pop("visual_reference",None)
            return scored
        return dict(result,_identity_verdict=score) if defer_identity else score(result)

    sensor_failure = None

    def trial(plan, *, attempt=None, **kwargs):
        nonlocal wrist_bench,sensor_failure
        active = bench
        sensor = recognition_sensor
        if _uses_yaw(plan):
            if wrist_bench is None:
                wrist = ManipulationBench(goals(query),variation,wrist_yaw=True)
                wrist_bench = wrist,HeadCamera(wrist.model,kitchen=True,manipulating=True,visuals=wrist.visuals,scale=4)
            active,sensor = wrist_bench
        if camera_audit is not None:
            entry = dict(source=attempt or ("cold" if program is None else "replan"),
                         phase=kwargs["phase"],pose_seed=pose_seed,tracking_frames=0,
                         initial_image_sha256=None,actuator_writes=0)
            camera_audit.append(entry)
            kwargs["policy_audit"] = entry
        result,view,views = _trial(active,plan,tracker=tracker,check=check,frame_hook=frame_hook,
                                  recognition_sensor=sensor,
                                  initial_recognition=initial_recognition if frame_hook is None and active is bench else None,
                                  capture_cloud=capture_cloud,on_control_step=on_control_step,
                                  require_registered_kitchen=require_registered_kitchen,**kwargs)
        if result.get("camera_backdrop"):
            trial_backdrops.append(result["camera_backdrop"])
        if revisions:
            result["prop_revisions"] = revisions
        if revision_diagnostics:
            result["prop_revision_diagnostics"] = revision_diagnostics
        if camera_audit is not None:
            entry.update(commanded_control_steps=entry["actuator_writes"],failure_code=result.get("failure_code"))
        if _sensor_failure(result):
            sensor_failure = result,views
        return result,view,views
    if recognition_only:
        result,_,_ = trial([],phase="search",record=False,recognition_only=True)
        return [],result,1
    transfer = dict(method=semantic_grasp_transfer.METHOD,yaw_delta_rad=None,axis_ratio=None,
                    executed=False,skip_reason="no_saved_frame" if grasp_frame is None else "not_failed_lift")
    transfer_only = program is not None and not allow_replan and nominal_budget is not None and grasp_frame is not None
    if program is not None:
        result,view,views = trial(program,phase="reuse",record=record,attempt="frozen_replay")
        frozen = result,views
        recoverable_loss = result["perception"]["blind"] and view.depth.any()
        if result["success"] or not (allow_replan or transfer_only) or result["reason"] and not recoverable_loss:
            if grasp_frame is not None:
                transfer["skip_reason"] = ("frozen_passed" if result["success"] else
                                           "replan_disabled" if not allow_replan else "frozen_unobservable")
            return program,dict(verified(result,views),mode="frozen",grasp_transfer=transfer),0
        replay_failed_lift = _failed_lift_attempt(program,Feedback(
            view,result["score"],result["success"],result["perception"]["blind"] or result["reason"] is not None))
        if transfer_only:
            if not replay_failed_lift:
                return program,dict(verified(result,views),mode="frozen",grasp_transfer=transfer),0
            nominal_budget.update(start=clock(),steps=0,trials=0)
    phase = "search" if program is None else "reuse"
    outcomes = {}
    steps = visits = 0
    grasp_failure = False
    wrist_attempts = []
    shared = nominal_budget if nominal_budget and "start" in nominal_budget else None

    def reserve(plan, *, trial_slot):
        if shared is None:
            return True
        cost = sum(bench.control_steps(action[-1]) for action in plan)
        if (clock()-shared["start"]>=SEARCH_SECONDS or shared["steps"]+cost>MAX_STEPS
                or trial_slot and shared["trials"]>=BUDGET):
            return False
        shared["steps"] += cost
        shared["trials"] += int(trial_slot)
        return True

    def run(plan, *, recovering=False, record_trial=False, fresh_approach=False, watch_approach=False, attempt=None):
        nonlocal steps,visits,grasp_failure
        if sensor_failure is not None:
            return None
        if plan:
            cost = sum(bench.control_steps(action[-1]) for action in plan)
            elapsed = clock()-start
            if visits>BUDGET or elapsed>=SEARCH_SECONDS or steps+cost>MAX_STEPS:
                return None
            if grasp_failure and recovery_plan and not recovering and (
                    visits>=BUDGET or elapsed>=SEARCH_SECONDS-4):
                return None
            if yaw_plans and not recovering and visits>=8:
                # A turned approach has eight segments. Reserve time for each
                # alternative, including a straight retry after a failed lift.
                reserve_seconds = 5*len(yaw_plans) + (4 if grasp_failure and recovery_plan else 0)
                if visits>BUDGET-len(yaw_plans)-1 or elapsed>=SEARCH_SECONDS-reserve_seconds:
                    return None
            if not reserve(plan,trial_slot=True):
                return None
            steps += cost
        capture_attempt = record and record_attempts and _uses_yaw(plan)
        if fresh_approach:
            result,view,views = trial(plan,phase=phase,record=record_trial,fresh_approach=True,attempt=attempt)
        elif watch_approach:
            result,view,views = trial(plan,phase=phase,record=record_trial,watch_approach=True,attempt=attempt)
        elif record_trial:
            result,view,views = trial(plan,phase=phase,record=True,attempt=attempt)
        elif capture_attempt:
            result,view,views = trial(plan,phase=phase,record=False,record_geometry=True,attempt=attempt)
        else:
            result,view,views = trial(plan,phase=phase,record=False,attempt=attempt)
        if capture_attempt and len(result["frames"])>1:
            wrist_attempts.append({"frames":result["frames"]})
        feedback = Feedback(view,result["score"],result["success"],
                            result["perception"]["blind"] or result["reason"] is not None)
        outcomes[tuple(plan)] = result,views,feedback
        grasp_failure |= _failed_lift_attempt(plan,feedback)
        visits += 1
        if progress:
            progress(dict(stage="search",trial=visits-1,budget=BUDGET,best=result["score"],
                          source="search",segments=len(plan)))
        return feedback
    initial = run([],record_trial=record)
    recovery_plan = _vertical_recovery(initial) if not (initial.blind or transfer_only) else None
    yaw_plans = _yaw_recoveries(initial,grasp_cloud) if not (initial.blind or transfer_only) else ()
    start = clock()
    adapted = retry = None
    anchor = _transfer_anchor(initial) if grasp_frame is not None or program is None else None
    if grasp_frame is not None and replay_failed_lift:
        if initial.blind or not np.any(initial.observation.depth):
            transfer["skip_reason"] = "fresh_depth_unavailable"
        else:
            adapted,transfer = semantic_grasp_transfer.adapt(program,grasp_frame,grasp_cloud,anchor)
        if adapted is not None:
            if not all(_valid_plan_action(row) for row in adapted):
                transfer["skip_reason"] = "out_of_action_bounds"
            else:
                poll(check)
                retry = run(adapted,recovering=True,record_trial=record,attempt="visual_transfer")
                transfer["executed"] = retry is not None
                if retry is None:
                    transfer["skip_reason"] = "search_budget"
    if transfer_only:
        if retry is not None:
            result,views,_ = outcomes[tuple(adapted)]
            if retry.blind or not np.any(retry.observation.depth):
                result = dict(result,reason=result["reason"] or "Visual transfer lost the RGB-D target.")
            result = verified(result,views)
            transfer["success"] = result["success"]
            return adapted,dict(result,mode="replanned",grasp_transfer=transfer),1
        if initial.blind or not np.any(initial.observation.depth):
            result,views,_ = outcomes[()]
            result = dict(result,reason=result["reason"] or "Fresh RGB-D target lock unavailable.")
            return program,dict(verified(result,views),mode="frozen",grasp_transfer=transfer),0
        result,views = frozen
        return program,dict(verified(result,views),mode="frozen",grasp_transfer=transfer),0
    transfer_selected = retry is not None and (retry.accepted or retry.blind or not retry.observation.depth.any())
    if transfer_selected:
        pinch,method = adapted,"grasp_transfer"
    else:
        pinch = _pinch_recovery(initial,grasp_cloud,staged=False) if replay_failed_lift and not initial.blind else None
        retry = run(pinch,recovering=True,record_trial=record,watch_approach=True,
                    attempt="depth_pinch") if pinch and pinch!=adapted else None
        if retry is not None and outcomes[tuple(pinch)][0].pop("_approach_lock_lost",False):
            staged = _depth_pinch_recovery(initial,grasp_cloud)
            staged_retry = run(staged,recovering=True,record_trial=record,fresh_approach=True,
                               attempt="staged_depth_pinch") if staged else None
            if staged_retry is not None:
                pinch,retry = staged,staged_retry
        method = "depth_pinch"
    recovered = None
    if retry is not None and (retry.accepted or retry.blind or not retry.observation.depth.any()):
        plan,trace = pinch,[initial.score,max(initial.score,retry.score)]
        if retry.accepted:
            recovered = method
    else:
        plan,trace = learn(initial,run,goals=(),jaw_enabled=True,budget=BUDGET,max_segments=MAX_SEGMENTS,
                           visual_pinch=True)
    result,views,feedback = outcomes[tuple(plan)]
    if not feedback.accepted and not feedback.blind and feedback.observation.depth.any():
        alternatives = [("vertical",recovery_plan)] if grasp_failure and recovery_plan else []
        alternatives.extend(("wrist_yaw",p) for p in yaw_plans)
        for method,candidate in alternatives:
            if candidate==adapted and transfer["executed"]:
                continue
            recovery = run(candidate,recovering=True,attempt=method)
            if recovery is None or recovery.blind or not recovery.observation.depth.any():
                break
            trace = [*trace,max(trace[-1],recovery.score)]
            if not recovery.accepted:
                continue
            plan = candidate
            result,views,_ = outcomes[tuple(plan)]
            recovered = method
            break
    if sensor_failure is not None:
        result,views = sensor_failure
    elif record and not transfer_selected and plan!=pinch:
        if not plan or reserve(plan,trial_slot=False):
            result,_,views = trial(plan,phase=phase,record=True,attempt=recovered)
        else:
            result,views,_ = outcomes[()]
            plan = []
            result = dict(result,success=False,reason="Nominal recovery exhausted the search budget.")
    if recovered:
        result["grasp_recovery"] = recovered
    if wrist_attempts:
        result["wrist_attempts"] = wrist_attempts
    crop = views[0] if isinstance(views,(list,tuple)) and views else None
    if (result["success"] and reference is None and isinstance(crop,np.ndarray)
            and crop.ndim==3 and crop.shape[2]==3 and crop.size and crop.dtype==np.uint8):
        result["visual_reference"] = model.embed([crop])[0].tolist()
        proof = _capture_reference_evidence(query,result["visual_reference"],crop,result)
        if proof is not None:
            result["visual_reference_evidence"] = proof
    if program is None and result["success"]:
        encoded = semantic_grasp_transfer.encode(plan,grasp_cloud,anchor)
        if encoded is not None:
            result["grasp_frame"] = encoded
    elif program is not None:
        result["grasp_transfer"] = transfer
    result = verified(result,views)
    return plan,dict(result,reward_trace=trace,
                     mode="replanned" if program is not None else "search"),visits-1


def preview(seed, *, layout, categories, prop_revision=None, revision_report=None):
    return preview_with_provenance(seed,layout=layout,categories=categories,prop_revision=prop_revision,
                                   revision_report=revision_report)[:3]


def preview_with_provenance(seed, *, layout, categories, prop_revision=None, revision_report=None):
    diagnostics = {}
    objects = semantic_scene.scene(_seed(seed),layout=layout,categories=categories,
                                   **({"prop_revision":prop_revision,"revision_diagnostics":diagnostics}
                                      if prop_revision is not None else {}))
    if revision_report is not None:
        revision_report["prop_revisions"] = semantic_scene.revisions(objects)
        if diagnostics:
            revision_report["prop_revision_diagnostics"] = diagnostics
    bench = ManipulationBench(goals(""),dict(semantic_objects=objects,object={},hinge={}))
    data,_ = bench.reset()
    camera = HeadCamera(bench.model,kitchen=True,manipulating=True,visuals=bench.visuals,scale=4)
    images,depth_range,depth_colors = preview_images(camera.capture(data,step=0,phase="preview"))
    return images,depth_range,depth_colors,camera.backdrop_provenance()


def discover(task, *, seed=0, check=None, layout="tabletop", categories=None, control_counter=None, **kwargs):
    query = parse(task)
    if query is None:
        raise UnsupportedRequest(UNSUPPORTED)
    counter = control_counter if control_counter is not None else ControlCounter()
    start = counter.steps
    try:
        program,result,trials = _run(query,seed,check=check,layout=layout,categories=categories,
                                     on_control_step=counter.issued,**kwargs)
    except Cancelled:
        return dict(status="failed",success=False,reason="Discovery cancelled.",failure_code="cancelled",frames=[],
                    commanded_control_steps=counter.steps-start)
    return dict(result, task=task, seed=seed, layout=layout,categories=categories,
                commanded_control_steps=counter.steps-start,
                goals=goals(query), trials=trials, segments=program,
                status="passed" if result["success"] else "failed", provenance=PROVENANCE,
                reason=result["reason"] or (None if result["success"] else "No verified lift was learned."))


def evaluate(skill, *, seed=None, **kwargs):
    if not isinstance(skill,dict) or skill.get("provenance")!=PROVENANCE:
        raise ValueError("Unsupported language-selection skill provenance.")
    return evaluate_current(skill,seed=skill["seed"] if seed is None else seed,
                            layout=skill["layout"],categories=skill.get("categories"),**kwargs)


def evaluate_current(skill, *, seed, layout, categories, control_counter=None, prop_revision=None, **kwargs):
    if not isinstance(skill,dict) or skill.get("provenance")!=PROVENANCE:
        raise ValueError("Unsupported language-selection skill provenance.")
    task,program = parse(skill.get("task")),skill.get("segments")
    reference = skill.get("visual_reference")
    if (task is None or not isinstance(program,list) or not 1<=len(program)<=MAX_SEGMENTS
            or not all(_valid_plan_action(s) for s in program)
            or not isinstance(reference,list) or len(reference)!=semantic_model.EMBEDDING_SIZE
            or not all(type(v) in (int,float) and math.isfinite(v) for v in reference)
            or not math.isclose(math.hypot(*reference),1.,abs_tol=1e-5)):
        raise ValueError("Invalid language-selection skill.")
    counter = control_counter if control_counter is not None else ControlCounter()
    start = counter.steps
    frame = {"grasp_frame":skill["grasp_frame"]} if "grasp_frame" in skill else {}
    recorded = None
    if "prop_revisions" in skill:
        recorded = skill["prop_revisions"]
        if (not isinstance(recorded,dict) or not recorded or
                any(not isinstance(name,str) or not name.startswith("local-") or
                    not semantic_scene.local_props.is_revision(digest) for name,digest in recorded.items()) or
                set(recorded)!={name for name in skill.get("categories") or ()
                                if isinstance(name,str) and name.startswith("local-")}):
            raise semantic_scene.PropRevisionError("Invalid recorded local prop revisions.")
        local = {name for name in categories or () if name.startswith("local-")}
        if local!=set(recorded):
            raise semantic_scene.PropRevisionError("Listed local props differ from the saved replay.")
    if prop_revision is not None:
        if not isinstance(prop_revision,dict):
            semantic_scene.validate_revision(categories,prop_revision)
        if recorded is not None:
            resolved = {name:semantic_scene.load_revision(name,prop_revision).revision for name in recorded}
            if resolved!=recorded:
                raise semantic_scene.PropRevisionError("Requested local prop revisions do not match the saved replay.")
        elif prop_revision!="original":
            raise semantic_scene.PropRevisionError("The saved replay has no matching pinned local prop revision.")
    if recorded is not None:
        frame["prop_revision"] = recorded
    verified_reference = _valid_reference_evidence(task,reference,skill.get("visual_reference_evidence"))
    _,result,_ = _run(task,seed,program=program,layout=layout,categories=categories,**frame,
                      reference=reference,verified_reference=verified_reference,
                      on_control_step=counter.issued,**kwargs)
    return dict(result,commanded_control_steps=counter.steps-start)


def _sensor_failure(result):
    perception = result.get("perception") or {}
    return bool(perception.get("integrity_failed") or perception.get("depth_lost") or perception.get("scan_failed"))


def nominal_lift(task, scene, skill, *, control_counter, new_discovery=False, **search):
    budget = {}
    nominal = None
    skill = None if isinstance(skill,dict) and not skill else skill
    visual_mismatch = False
    diagnostics = {}
    selection = scene.get("prop_revision")
    use_current_scene = new_discovery and not semantic_scene.local_props.is_revision(selection)
    if use_current_scene:
        categories = scene.get("categories")
        semantic_scene.validate_revision(categories,selection)
        revisions = {name:semantic_scene.load_revision(name,selection,diagnostics).revision
                     for name in categories or () if name.startswith("local-")}
        if skill is not None:
            skill = dict(skill,categories=categories,layout=scene["layout"],seed=scene["seed"])
            skill.pop("prop_revisions",None)
            if revisions:
                skill["prop_revisions"] = revisions
        if revisions:
            scene = dict(scene,prop_revision=revisions)

    def report(result):
        if diagnostics:
            result["prop_revision_diagnostics"] = diagnostics
        if visual_mismatch:
            result["reuse_skip_reason"] = "visual_mismatch"
        return result

    if skill is not None:
        options = {key:search[key] for key in ("check","clock","frame_hook","camera_audit","require_registered_kitchen")
                   if key in search}
        nominal = evaluate_current(skill,**scene,allow_replan=False,nominal_budget=budget,
                                   control_counter=control_counter,defer_identity=True,**options)
        visual_mismatch = (use_current_scene and not nominal["success"]
                           and not _sensor_failure(nominal)
                           and nominal["commanded_control_steps"]==0
                           and (nominal.get("recognition") or {}).get("reference_mismatch") is True)
    transfer = nominal.get("grasp_transfer") if nominal is not None else None
    finalize = nominal.pop("_identity_verdict",None) if nominal is not None else None
    if nominal is not None and not visual_mismatch and (nominal["success"] or nominal.get("reason") is not None
                                or nominal.get("perception",{}).get("blind")):
        source = "visual_transfer" if transfer and transfer["executed"] else "frozen_replay"
        if finalize is not None:
            nominal = finalize(nominal)
            if transfer and transfer["executed"]:
                transfer["success"] = nominal["success"]
        return skill,report(nominal),source
    search_scene = scene
    if skill is not None and "prop_revisions" in skill:
        search_scene = dict(scene,prop_revision=skill["prop_revisions"])
    result = discover(task,**search_scene,control_counter=control_counter,nominal_budget=budget,**search)
    backdrops = [r["camera_backdrop"] for r in (nominal,result) if r and r.get("camera_backdrop")]
    if len(backdrops)>1 and not result.get("perception",{}).get("scan_failed"):
        result["camera_backdrop"] = merge_backdrops(backdrops)
    if transfer is not None:
        result["grasp_transfer"] = transfer
    return result,report(result),"rediscovery" if skill is not None and not visual_mismatch else "search"


def qualification_evidence(result, *, seed):
    keys = (*TARGET_MEASUREMENTS,"identity_verified","request_verified","selected_fixture_category",
            "selected_object","association_unverified")
    evidence = reported_evidence(result.get("evidence")) or {}
    failure_code = "unverified_target" if evidence.get("association_unverified") else result.get("failure_code")
    return dict(seed=seed,success=verified_result(result),mode=result.get("mode"),failure_code=failure_code,
                camera_backdrop=result.get("camera_backdrop"),registered_kitchen_success=registered_kitchen_success(result),
                **({"grasp_recovery":result["grasp_recovery"]} if "grasp_recovery" in result else {}),
                **({"grasp_transfer":result["grasp_transfer"]} if "grasp_transfer" in result else {}),
                **({"prop_revisions":result["prop_revisions"]} if "prop_revisions" in result else {}),
                **({"prop_revision_diagnostics":result["prop_revision_diagnostics"]}
                   if "prop_revision_diagnostics" in result else {}),
                **({"reuse_skip_reason":result["reuse_skip_reason"]} if "reuse_skip_reason" in result else {}),
                reason=result.get("reason"), recognition=result.get("recognition"),
                evidence={key:evidence[key] for key in keys if key in evidence})


def revalidate(skill, *, seed=None, scene=None, starts=3, control_counter=None, **kwargs):
    if type(starts) is not int or not 0<=starts<=100:
        raise ValueError("Expected between 0 and 100 unseen starts.")
    cases = []
    counter = control_counter if control_counter is not None else ControlCounter()
    start = counter.steps
    nominal_seed = scene["seed"] if scene is not None else skill["seed"] if seed is None else seed
    for pose_seed in range(907,1008):
        if len(cases)==starts:
            break
        if pose_seed==nominal_seed:
            continue
        before = counter.steps
        try:
            if scene is None:
                r = evaluate(skill,seed=seed,pose_seed=pose_seed,record=True,control_counter=counter,**kwargs)
            else:
                r = evaluate_current(skill,**scene,pose_seed=pose_seed,record=True,control_counter=counter,**kwargs)
        except Cancelled:
            r = dict(success=False,failure_code="cancelled",reason="Discovery cancelled.")
        count = counter.steps-before
        cases.append(dict(qualification_evidence(r,seed=nominal_seed),pose_seed=pose_seed,
                          commanded_control_steps=count,no_motion=count==0))
        if _sensor_failure(r):
            break
    frozen = sum(c["success"] and c["mode"]=="frozen" for c in cases)
    replanned = sum(c["success"] and c["mode"]=="replanned" for c in cases)
    return dict(passed=frozen+replanned,total=len(cases),as_is=frozen,replanned=replanned,cases=cases,
                registered_kitchen_passed=sum(c["registered_kitchen_success"] and c["mode"] in ("frozen","replanned")
                                              for c in cases),
                commanded_control_steps=counter.steps-start,no_motion=counter.steps==start)


def _skill_key(task):
    query = parse(task)
    return None if query is None or claims_functional_state(query) else json.dumps([query,head(query)],separators=(",",":"))


def load_skill(path, task):
    key = _skill_key(task)
    if key is not None:
        for skill in reversed(_library(Path(path)).values()):
            if not isinstance(skill,dict) or skill.get("provenance")!=PROVENANCE:
                continue
            try:
                if _skill_key(skill.get("task"))==key:
                    return skill
            except UnsupportedRequest:
                continue
    return None


def _skill_references(path):
    references = {}
    seen = set()
    for skill in reversed(_library(Path(path)).values()):
        if not isinstance(skill,dict) or skill.get("provenance")!=PROVENANCE:
            continue
        try:
            key = _skill_key(skill.get("task"))
        except UnsupportedRequest:
            continue
        if key is None or key in seen:
            continue
        seen.add(key)
        plan,reference = skill.get("segments"),skill.get("visual_reference")
        if (isinstance(plan,list) and 1<=len(plan)<=MAX_SEGMENTS and all(_valid_plan_action(s) for s in plan)
                and isinstance(reference,list) and len(reference)==semantic_model.EMBEDDING_SIZE
                and all(type(v) in (int,float) and -1.00001<=v<=1.00001 for v in reference)
                and math.isclose(math.hypot(*reference),1.,abs_tol=1e-5)):
            references[parse(skill["task"])] = reference
    return references


def save_skill(path, skill, *, check=None, control_counter=None, require_registered_kitchen=False):
    replay = evaluate(skill,check=check,record=True,allow_replan=False,control_counter=control_counter,
                      skill_library=path,require_registered_kitchen=require_registered_kitchen)
    if require_registered_kitchen and replay.get("perception",{}).get("scan_failed"):
        raise UnregisteredBackdrop(replay.get("camera_backdrop"))
    if not replay["success"]:
        raise ValueError("Language-selection skill failed re-simulation.")
    if require_registered_kitchen and not registered_kitchen_success(replay):
        raise UnregisteredBackdrop(replay.get("camera_backdrop"))
    path = Path(path)
    entries = _library(path)
    key = _skill_key(skill["task"])
    entries.pop(key,None)
    entries[key] = {k:skill[k] for k in ("task","segments","seed","provenance","layout","categories","visual_reference")}
    proof = skill.get("visual_reference_evidence")
    if _valid_reference_evidence(parse(skill["task"]),skill["visual_reference"],proof):
        entries[key]["visual_reference_evidence"] = proof
    if "grasp_frame" in skill:
        entries[key]["grasp_frame"] = skill["grasp_frame"]
    if "prop_revisions" in skill:
        entries[key]["prop_revisions"] = skill["prop_revisions"]
    while len(entries)>64:
        entries.pop(next(iter(entries)))
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(entries,handle,allow_nan=False)
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        if require_registered_kitchen:
            backdrop = discovery_backdrop.registered_status()
            if not backdrop["registered_kitchen"]:
                raise UnregisteredBackdrop(backdrop)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
