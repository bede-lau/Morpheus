"""Language-selected manipulation with the closed-loop vision policy, plus verified skill reuse.

Perception picks the object. The policy acts in one episode without resets. The qualification
telemetry and ``vision_verifier`` grade the finished episode. Search trials stay at zero.
"""
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from . import carry_monitor, grasp_model, robots, semantic_lift, semantic_model, semantic_owl, semantic_ranking, semantic_scene
from .discovery_physics import Cancelled, poll
from .grasp_policy import ATTEMPTS, DIRECTIONS, VERSION, GraspPolicy
from .kitchen_manipulation import _library, _seed, lift_replay_span
from .kitchen_manipulation_physics import HEIGHT, HOLD, PAD_FORCE, STATIONS
from .policy_rig import rig
from .policy_runner import run_episode
from .semantic_perception import LABEL, SelectionError, SemanticTracker
from .semantic_request import UNSUPPORTED, UnsupportedRequest, claims_functional_state
from .vision_policy import Blind
from .vision_verifier import CameraRun, manipulation_verdict, verify_lift_identity

SCHEMA = 1
LIBRARY_NAME = "vision-manipulation-skills.json"
PLACE_DISTANCE = .08
LANDING_SPEED = .6      # m/s, a free fall of about 2 cm. Anything faster was dropped or thrown.
NEIGHBOUR_MOTION = .015
CAMERA_FAULTS = {"blind","stale_observation","invalid_observation"}
UNSAFE = {"distractor_contact":"The robot touched another object.","distractor_motion":"Another object was moved.",
          "unverified_target":"Physics could not confirm what the robot touched."}
FIXED = {"fixture_contact":"The robot's hand hit something fixed in the room."}
_SIDE = r"(?:(?:over |down )?(?:to|on|toward|towards) (?:the |your )?)?(left|right|forward|back)(?: side)?"
_PLACE = (re.compile(rf"(?:move|put|shift|carry) (?:the |an? )?(.+?) {_SIDE}"),
          re.compile(rf"(?:pick up|lift) (?:the |an? )?(.+?) and (?:put|place|set|move) it {_SIDE}"))


def parse(task):
    """Return (object description, placement direction or None), or None for another kind of task."""
    if not isinstance(task,str):
        return None
    text = " ".join(task.lower().strip().removesuffix(".").split())
    for pattern in _PLACE:
        match = pattern.fullmatch(text)
        if match:
            query = semantic_lift.parse("pick up the "+match[1])
            if query is None:
                raise UnsupportedRequest(UNSUPPORTED)
            return query,match[2]
    query = semantic_lift.parse(task)
    return None if query is None else (query,None)


def goals(query, place):
    result = semantic_lift.goals(query)
    if place is not None:
        result.append(dict(type="place",description=query,direction=place,min_distance=PLACE_DISTANCE))
    return result


def provenance(model, rig=None):
    return dict(schema=SCHEMA,mode="vision-policy",policy=VERSION,grasp_model=model.digest,rig=(rig or robots.get().rig).name,
                recognition=semantic_model.MODEL,revision=semantic_model.REVISION,
                confirmer=semantic_owl.MODEL,confirmer_revision=semantic_owl.REVISION,
                selector=semantic_ranking.digest())


def _carry(path, start, rows, along, dt):
    """Measure the unbroken grasp that last held the object up, by LiftTelemetry's own rules for a grasp."""
    rise = path[:,2]-start[2]
    grasped = np.array([min(row[:2])>=PAD_FORCE and not row[2] for row in rows])
    high = np.flatnonzero(rise>HEIGHT)
    if not len(high) or not grasped[high[-1]]:
        return dict(carry_hold_s=0.,carry_distance_m=0.,landing_speed_mps=None)
    breaks = np.flatnonzero(~grasped)
    at = np.searchsorted(breaks,high[-1])
    first = breaks[at-1]+1 if at else 0
    last = breaks[at]-1 if at<len(breaks) else len(path)-1
    # Speed, because an object that turns in the hand moves its body origin without falling.
    down = last+1+next((i for i,row in enumerate(rows[last+1:]) if row[2]),len(path))
    landing = float(-np.diff(path[last:down+1,2]).min()/dt) if down<len(path) else None
    return dict(carry_hold_s=int((rise[first:last+1]>HEIGHT).sum())*dt,
                carry_distance_m=float((path[last]-path[first])[:2]@along),landing_speed_mps=landing)


def placement_verdict(result, place, dt):
    """Grade a finished carry from physics: carried in the grasp, set down on that side, released and at rest."""
    telemetry,index = result["telemetry"],result.get("selected")
    if telemetry is None or index is None:
        return False,dict(placed=False)
    path = np.array([row[1][index] for row in telemetry.samples])
    start = telemetry.starts[index]
    tail = max(1,round(.25/dt))
    rows = [row[3].get(index,(0.,0.,False,False)) for row in telemetry.samples]
    contacts = rows[-tail:]
    dx,dy = DIRECTIONS[place]
    # The robot faces -x in the world, so its forward and left are the world's -x and -y.
    along = np.array((-dx,-dy))
    travelled = float((path[-1]-start)[:2]@along)
    carry = _carry(path,start,rows,along,dt)
    evidence = dict(place_distance_m=travelled,place_height_error_m=float(abs(path[-1,2]-start[2])),
                    place_settle_m=float(np.linalg.norm(np.ptp(path[-tail:],axis=0))),
                    released=not any(c[3] for c in contacts),supported=all(c[2] for c in contacts),**carry)
    # The required distance must be covered inside one unsupported grasp by both pads that ends in a set-down.
    evidence["carried"] = bool(result["evidence"]["lift_height_max"]>=HEIGHT and carry["carry_hold_s"]+1e-9>=HOLD
                               and carry["carry_distance_m"]>=PLACE_DISTANCE
                               and carry["landing_speed_mps"] is not None and carry["landing_speed_mps"]<LANDING_SPEED)
    evidence["placed"] = bool(evidence["carried"] and evidence["released"] and travelled>=PLACE_DISTANCE
                              and evidence["supported"]
                              # A rolled object keeps its size but not its body origin.
                              and evidence["place_height_error_m"]<.06 and evidence["place_settle_m"]<.003)
    clean = hazard(result["evidence"],True) is None
    return bool(evidence["placed"] and clean and result["stop"] is None),evidence


def hazard(evidence, moved):
    """Why nothing may be tried again after this run, or None. A robot that moved without a full record is unsafe."""
    if evidence is None:
        return "unverified_target" if moved else None
    contact,motion = evidence.get("distractor_contact"),evidence.get("distractor_max_motion_m")
    if contact:
        return "distractor_contact"
    if evidence.get("fixture_contact"):
        return "fixture_contact"
    if evidence.get("association_unverified") or contact is None or motion is None:
        return "unverified_target"
    return None if motion<NEIGHBOUR_MOTION else "distractor_motion"


def _failure(result, place):
    if result["success"]:
        return None
    stop = result.get("stop")
    evidence = result.get("evidence")
    unsafe = hazard(evidence,stop is None or result.get("commanded"))
    if unsafe is not None:
        return unsafe
    if stop is not None:
        return stop.code
    if place is not None:
        return "place_short" if evidence["carried"] else "carry_unverified"
    if evidence["bilateral_contact_s"]==0:
        return "grasp_miss"
    return "lift_short" if evidence["lift_height_max"]<.08 else "slip"


class FixtureWatch:
    """Notes when the hand presses on something fixed in a measured room, such as a wall or a cupboard. The grasp telemetry sees only the objects."""
    def __init__(self, inner=None):
        self.inner,self.hit = inner,None

    def __call__(self, bench, data, phase):
        hand = {*bench.jaws,bench.palm}
        for a,b in data.contact.geom:
            if self.hit is None and (a in hand and b in bench.fixtures or b in hand and a in bench.fixtures):
                self.hit = bench.model.geom(int(b if a in hand else a)).name.removeprefix("env_").removeprefix("object_")
        if self.inner is not None:
            self.inner(bench,data,phase)


def _kitchen_scene(seed, pose_seed, categories, layout, options, station):
    objects = semantic_scene.scene(_seed(seed),categories=categories,layout=layout,**options)
    revisions = semantic_scene.revisions(objects)
    if pose_seed is not None:
        names = tuple(o["asset"] if "local_mesh" in o else o["category"] for o in objects)
        objects = semantic_scene.scene(_seed(pose_seed),categories=names,layout=layout,
                                       **({"prop_revision":revisions} if revisions else {}))
    return dict(semantic_objects=objects,object={},hinge={},station=station),objects,revisions


def run(task, *, seed=0, pose_seed=None, layout="tabletop", categories=None, prop_revision=None, skill=None,
        frame_hook=None, check=None, record=True, control_counter=None, disturb=None, station="kitchen",
        tracker_factory=SemanticTracker, progress=None, room=None, point=None, examples=None, robot="g1", weights=None):
    """One request, one episode. ``point`` is a person's answer to an ``unsure`` refusal, in pixels of its picture.
    ``examples`` are pictures of the object that a person has shown (``recognition.example``). ``disturb``, ``tracker_factory`` and ``weights`` exist for evaluation.

    ``room`` is a measured room (``room_manipulation.Place``). Its objects start as measured, or shifted a little by ``pose_seed``."""
    parsed = parse(task)
    if parsed is None:
        raise UnsupportedRequest(UNSUPPORTED)
    query,place = parsed
    if room is None and station not in STATIONS:
        raise ValueError("Unknown work station.")
    body = robots.get(robot)
    if room is not None and robot!="g1":
        raise ValueError("In your own room only the Unitree G1 can do this.")
    counter = control_counter if control_counter is not None else semantic_lift.ControlCounter()
    before = counter.steps
    if room is not None:
        station = layout = "room"
    base = dict(task=task,seed=seed,layout=layout,categories=categories,station=station,robot=robot,goals=goals(query,place),trials=0,frames=[],
                success=False,score=-99.,evidence=None,mode="frozen" if skill is not None else "policy",
                attempts=[],recoveries=[])
    if room is not None:
        base["place"] = room.room
    if claims_functional_state(query):
        code = "unsupported_description"
        return dict(base,status="failed",failure_code=code,commanded_control_steps=0,
                    recognition=dict(status=code,query=query),perception=dict(blind=False,blind_reason=None),
                    reason="Static camera views cannot verify the requested functional state.")
    poll(check)
    grasps = grasp_model.load(weights,rig=body.rig)
    provenance_now = provenance(grasps,body.rig)
    reference,prior,verified_reference = None,None,False
    if skill is not None:
        examples = examples or skill.get("shown")
        reference,prior,verified_reference = _check_skill(skill,task,query,provenance_now)
        if not verified_reference:
            # A weakly evidenced view must not steer recognition. The request goes through the normal gate instead.
            reference = None
    model,confirmer = semantic_model.load(),semantic_owl.load()
    options = {} if prop_revision is None else dict(prop_revision=prop_revision)
    try:
        if room is not None:
            variation = room.variation(None if pose_seed is None else _seed(pose_seed))
            objects,revisions = variation["semantic_objects"],{}
        else:
            variation,objects,revisions = _kitchen_scene(seed,pose_seed,categories,layout,options,station)
    except OSError as exc:
        raise semantic_model.ModelUnavailable(str(exc)) from exc
    bench = body.bench(variation)
    supports = partial(semantic_lift._supports_description,model=model,confirmer=confirmer)
    tracker = partial(tracker_factory,query=query,score=model.score,cache={},confirm=confirmer.score,embed=model.embed,
                      primary_evidence=getattr(model,"evidence",None),reference=reference,
                      verified_reference=verified_reference,supports_clause=supports,
                      **{k:v for k,v in (("point",point),("examples",examples),("album",None if room is None else room.album(query))) if v is not None})
    phase = "reuse" if skill is not None else "policy"
    if room is not None:
        camera = CameraRun(bench.model,(LABEL,),phase,frame_hook,scene="manipulation",publish=record,tracker=tracker,visuals=bench.visuals,
                           recognition_sensor=room.sensor(bench),pose=room.camera_pose,backdrop=False,room=room)
    else:
        camera = robots.cameras(body,bench,STATIONS[station],tracker=tracker,hook=frame_hook,publish=record,phase=phase)
    policy = GraspPolicy(grasps,place=place,prior=prior)
    on_phase = None if progress is None else lambda phase,attempt:progress(
        dict(stage="policy",phase=phase,trial=attempt,budget=ATTEMPTS,best=None,segments=None))
    reason = rejection = None
    watch = FixtureWatch(disturb) if room is not None else None
    try:
        result = run_episode(bench,policy,camera,body.rig if room is None else rig(bench),record=record,check=check,on_control_step=counter.issued,
                             disturb=watch or disturb,on_phase=on_phase)
    except SelectionError as exc:
        reason,rejection = str(exc),exc.evidence
        result = dict(success=False,score=-99.,frames=[],evidence=None,stop=None,telemetry=None)
    except Blind as exc:
        reason,camera.blind = "camera blind: "+str(exc),str(exc)
        result = dict(success=False,score=-99.,frames=[],evidence=None,stop=None,telemetry=None)
    measured = result["evidence"] is not None and not result["evidence"].get("association_unverified")
    if place is None:
        if measured:
            result["success"],result["score"] = manipulation_verdict(result,True,lift_replay_span)
    elif measured:
        result["success"],placement = placement_verdict(result,place,bench.dt)
        result["evidence"].update(placement)
    code = _failure(result,place)
    stop = result["stop"]
    if watch is not None and watch.hit is not None:
        result["success"],result["score"] = False,min(result["score"],-10.)
        result["evidence"] = dict(result["evidence"] or {},fixture_contact=watch.hit)
        if code not in UNSAFE:
            code = "fixture_contact"
    if reason is None:
        # An unsafe run is reported as unsafe, with the policy's own reason kept beside it.
        reason = " ".join(filter(None,((UNSAFE|FIXED).get(code),stop and stop.reason))) or None
    if rejection is not None:
        code = rejection["status"]
    elif camera.blind and stop is None:
        code = "blind"
    payload = camera.payload()
    recognition = rejection or camera.tracker.selection
    if recognition is not None:
        payload["recognition"] = dict(model=semantic_model.MODEL,**recognition)
    final = dict(base,**{k:result[k] for k in ("success","score","frames","evidence")},**payload,failure_code=code,
                 reason=reason,policy_stop=stop and dict(code=stop.code,reason=stop.reason),
                 attempts=policy.episode.attempts,recoveries=policy.episode.recoveries,carry=result.get("carry"))
    views = camera.tracker.selected_views
    final = verify_lift_identity(final,query,objects,supports_request=partial(
        semantic_lift._supports_description,views,model=model,confirmer=confirmer)) if final["success"] else final
    if final["success"]:
        crop = views[0]
        final["grasp_memory"] = policy.memory()
        final["visual_reference"] = reference if reference is not None else model.embed([crop])[0].tolist()
        shown = [recognition["example"]] if recognition and "example" in recognition else examples
        if shown:
            final["shown"] = shown          # a person pointed the object out, so later starts look for the same thing
        if skill is None and place is None:
            proof = semantic_lift._capture_reference_evidence(query,final["visual_reference"],crop,final)
            if proof is not None:
                final["visual_reference_evidence"] = proof
    if revisions:
        final["prop_revisions"] = revisions
    final.update(provenance=provenance_now,status="passed" if final["success"] else "failed",
                 commanded_control_steps=counter.steps-before)
    if not final["success"] and not final["reason"]:
        final["reason"] = "The finished motion did not pass independent verification."
    return final


def _finite(value, low, high):
    return type(value) in (int,float) and math.isfinite(value) and low<=value<=high


def _check_skill(skill, task, query, current):
    if not isinstance(skill,dict) or skill.get("provenance")!=current:
        raise ValueError("Unsupported vision-policy skill provenance.")
    if parse(skill.get("task"))!=parse(task):
        raise ValueError("The saved skill is for a different request.")
    memory,reference = skill.get("grasp_memory"),skill.get("visual_reference")
    if (not isinstance(memory,dict) or set(memory)!={"rise","yaw","elongation"}
            or not _finite(memory["rise"],-1.,2.) or not _finite(memory["yaw"],-math.pi,math.pi)
            or not _finite(memory["elongation"],0.,1e6)
            or not isinstance(reference,list) or len(reference)!=semantic_model.EMBEDDING_SIZE
            or not all(_finite(v,-1.00001,1.00001) for v in reference)
            or not math.isclose(math.hypot(*reference),1.,abs_tol=1e-5)):
        raise ValueError("Invalid vision-policy skill.")
    if "shown" in skill:
        semantic_ranking.check_examples(skill["shown"])
    return reference,memory,semantic_lift._valid_reference_evidence(query,reference,skill.get("visual_reference_evidence"))


CASE_KEYS = ("success","failure_code","reason","policy_stop","mode","recognition","commanded_control_steps","attempts","recoveries","carry")


def _case(result, pose_seed):
    return dict({k:result.get(k) for k in CASE_KEYS},pose_seed=pose_seed,no_motion=result.get("commanded_control_steps")==0,
                evidence={k:v for k,v in (result.get("evidence") or {}).items() if k not in ("object","hinge")})


class ReplayFailed(ValueError):
    """The saved form of a skill failed its last replay. ``case`` keeps the evidence."""
    def __init__(self, case):
        super().__init__("The saved skill failed its replay: "+str(case["failure_code"]))
        self.case = case


def revalidate(skill, *, starts=3, check=None, control_counter=None, first=907, **scene):
    """Frozen policy and saved skill from starts it has not seen, with no search and no replanning trials.

    An unsafe start, a camera fault or a lost carry ends the check, so fewer than ``starts`` cases come back."""""
    cases,unsafe = [],None
    for pose_seed in range(first,first+101):
        if len(cases)==starts:
            break
        if pose_seed==scene.get("seed",0):
            continue
        try:
            result = run(skill["task"],pose_seed=pose_seed,skill=skill,check=check,control_counter=control_counter,**scene)
        except Cancelled:
            result = dict(success=False,failure_code="cancelled",reason="Discovery cancelled.",commanded_control_steps=0)
        cases.append(_case(result,pose_seed))
        unsafe = hazard(result.get("evidence"),result["commanded_control_steps"])
        if unsafe is not None or result["failure_code"] in CAMERA_FAULTS|carry_monitor.LOST|{"release_uncertain"}:
            break
    passed = sum(c["success"] for c in cases)
    return dict(passed=passed,total=len(cases),as_is=passed,replanned=0,unsafe=unsafe,cases=cases)


def _key(task, robot="g1"):
    parsed = parse(task)
    if parsed is None:
        return None
    # A skill belongs to one robot. The G1's keep the key they had before there were others.
    return json.dumps(parsed if robot=="g1" else (*parsed,robot),separators=(",",":"))


SAVED = ("task","seed","layout","categories","station","provenance","grasp_memory","visual_reference")


def load_skill(path, task, robot="g1"):
    """A saved skill for this request that the installed policy can still run, else None."""
    entry = _library(Path(path)).get(_key(task,robot))
    if entry is None:
        return None
    try:
        rig = robots.get(robot).rig
        _check_skill(entry,task,parse(task)[0],provenance(grasp_model.load(rig=rig),rig))
    except (ValueError,TypeError):
        return None
    return entry


def save_skill(path, skill, held, *, check=None, control_counter=None, room=None):
    """Save only a verified lift or carry that passed every held start and passes once more from its saved form."""
    if not skill.get("success") or held["total"]<3 or held["passed"]!=held["total"]:
        raise ValueError("Only skills that pass every held start can be saved.")
    robot = skill.get("robot","g1")     # results from before there was a choice are the G1's
    entry = dict({k:skill[k] for k in SAVED},robot=robot)
    for key in ("visual_reference_evidence","prop_revisions","shown"):
        if key in skill:
            entry[key] = skill[key]
    entry = json.loads(json.dumps(entry,allow_nan=False))
    replay = run(entry["task"],seed=entry["seed"],layout=entry["layout"],categories=entry["categories"],station=entry["station"],
                 robot=robot,prop_revision=entry.get("prop_revisions"),skill=entry,record=True,check=check,control_counter=control_counter,
                 **(dict(room=room) if room is not None else {}))
    if not replay["success"]:
        raise ReplayFailed(_case(replay,None))
    path = Path(path)
    entries = _library(path)
    key = _key(skill["task"],robot)
    entries.pop(key,None)
    entries[key] = entry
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
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return entry
