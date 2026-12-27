"""Search, replay, validate and persist supported G1 push programs."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from typing import TypedDict

import numpy as np

from .discovery_goals import compile_goals
from .discovery_physics import Bench, Cancelled, DT, SETTLE, _ASSET, mj, poll
from .discovery_rooms import get_room
from .discovery_search import LIMITS, MAX_SEGMENTS, MAX_TICKS, MIN_TICKS, contact_proposals, optimize
from .vision_policy import POLICY, Blind, Feedback, goal_labels, learn, valid_action
from .vision_verifier import CameraRun

DEFAULT_BUDGET = 192            # tries of the offline search, which reads the state
CAMERA_BUDGET = 96              # tries to learn any push from the camera. More found nothing new in 54 development pushes
MAX_BUDGET = 384
REPLAN_BUDGET = 48
FRESH_REPLAN_BUDGET = 72
_SCHEMA = 2
_WALL_LIMIT = 90.               # s: only a safety stop, so that a busy computer gives the same result as a quiet one
_MAX_STEPS = 200_000


class Skill(TypedDict):
    status: str
    room: str
    goals: list
    segments: list
    seed: int
    provenance: dict
    metrics: dict
    trials: int


class Failure(TypedDict, total=False):
    status: str
    reason: str
    room: str
    goals: list
    metrics: dict
    trials: int
    frames: list


class _Limit(Exception):
    pass


def _seed(value):
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return value


def _provenance(room, mode="state"):
    value = dict(schema=_SCHEMA, simulator=mj.__version__, timestep=DT,
                g1_sha256=hashlib.sha256(_ASSET.read_bytes()).hexdigest(),
                scene_sha256=hashlib.sha256(json.dumps(asdict(room),sort_keys=True).encode()).hexdigest())
    from . import scan_room
    solids = scan_room.solids(room) if hasattr(room,"statics") else {}
    if solids:              # a push learned on another solid shape has to be learned again
        value["solids_sha256"] = hashlib.sha256(json.dumps(solids,sort_keys=True).encode()).hexdigest()
    return dict(value,schema=8,observation="camera",policy=POLICY) if mode=="camera" else value


def _plan(value):
    if not isinstance(value, (tuple,list)) or not 1 <= len(value) <= MAX_SEGMENTS:
        raise ValueError("invalid number of control segments")
    result = []
    for s in value:
        if not isinstance(s,(tuple,list)) or len(s)!=6 or any(type(x) not in (float,int) for x in s[:5]):
            raise ValueError("invalid control segment")
        if (any(not -limit <= x <= limit for x,limit in zip(s[:5], LIMITS))
                or type(s[-1]) is not int or not MIN_TICKS <= s[-1] <= MAX_TICKS or s[-1]%10):
            raise ValueError("control segment exceeds bounds")
        result.append(list(s))
    return result


def _skill(room, normalized, segments, seed, run, trials, steps):
    return Skill(status="passed", room=room.name, goals=normalized, segments=_plan(segments), seed=seed,
                 provenance=_provenance(room), metrics=dict(run["metrics"], search_steps=steps), trials=trials)


def _verify(room, skill):
    if not isinstance(skill,dict) or skill.get("status")!="passed" or skill.get("room")!=room.name:
        raise ValueError("not a successful skill for this room")
    provenance = skill.get("provenance")
    camera = isinstance(provenance,dict) and provenance.get("observation")=="camera"
    expected = _provenance(room,"camera" if camera else "state")
    if (not isinstance(provenance,dict) or any(provenance.get(k)!=v for k,v in expected.items() if k!="simulator")
            or not isinstance(provenance.get("simulator"),str)):
        raise ValueError("skill scene or G1 provenance does not match")
    _seed(skill.get("seed"))
    normalized, active, excluded = compile_goals(room,skill.get("goals"))
    if camera:
        plan = skill.get("segments")
        if not isinstance(plan,(tuple,list)) or not 1<=len(plan)<=MAX_SEGMENTS:
            raise ValueError("invalid camera program length")
        if not all(valid_action(row,goal_labels(normalized),0.) and row[0] in ("move","hold","retreat") for row in plan):
            raise ValueError("invalid camera push primitive")
        return normalized,active,excluded,plan
    return normalized, active, excluded, _plan(skill.get("segments"))


def _push_camera_trial(bench, plan, *, start_seed, phase, record, check, frame_hook):
    sensor = CameraRun(bench.model,goal_labels(bench.goals),phase,frame_hook,scene=bench.room.name,publish=record,room=bench.room)
    try:
        result = bench.execute(plan,start_seed=start_seed,record=record,check=check,camera=sensor)
    except Blind as exc:
        sensor.blind = str(exc)
        result = dict(success=False,score=-99.,frames=[],metrics=dict(
            reason=f"camera blind: {sensor.blind}",steps=0,simulator=mj.__version__))
    return dict(result,**sensor.payload()),sensor.current


def _push_camera_search(bench, *, start_seed, budget, check, clock, progress, record, frame_hook, phase="search"):
    start = clock()
    outcomes = {}
    trials = steps = 0
    best = float("-inf")
    stopped = "tries"

    def run(plan):
        nonlocal trials,steps,best,stopped
        cost = sum(row[-1] for row in plan)+SETTLE
        if plan and (clock()-start>=_WALL_LIMIT or steps+cost>_MAX_STEPS):
            stopped = "time" if clock()-start>=_WALL_LIMIT else "steps"
            return None
        result,view = _push_camera_trial(bench,plan,start_seed=start_seed,phase=phase,
                                        record=False,check=check,frame_hook=frame_hook)
        outcomes[tuple(plan)] = result
        trials += 1
        steps += cost
        best = max(best,result["score"])
        if progress:
            progress(dict(stage="search",trial=trials,budget=budget,best=best,steps=steps,segments=len(plan)))
        return Feedback(view,result["score"],result["success"],result["perception"]["blind"])

    goals = tuple(g for g in bench.goals if g["kind"]!="avoid")
    plan,trace = learn(run([]),run,goals=goals,jaw_enabled=False,budget=budget,max_segments=MAX_SEGMENTS)
    # Why the search ended. One that ran out of time might have found a push on a faster or quieter computer.
    ended = dict(tries=trials-1,seconds=round(clock()-start,2),stopped=stopped)
    if record:
        result,_ = _push_camera_trial(bench,plan,start_seed=start_seed,phase=phase,
                                      record=True,check=check,frame_hook=frame_hook)
    else:
        result = outcomes[tuple(plan)]
    if result["success"]:
        ended["stopped"] = "passed"
    result = dict(result,metrics=dict(result["metrics"],search=ended))
    return plan,dict(result,reward_trace=trace),trials-1,steps


def _exploration(bench, start_seed, seed):
    rng = np.random.default_rng(seed)
    multiple = len({g["obj"] for g in bench.goals if "obj" in g})>1
    def extend(state):
        return contact_proposals(bench,start_seed,rng,state,focus=True)
    return dict(proposals=contact_proposals(bench,start_seed,np.random.default_rng(seed),focus=multiple),
                extend=extend if multiple else None)


def discover(room, goals, *, seed=0, budget=None, check=None, progress=None,
             clock=time.monotonic, observation="camera", frame_hook=None) -> Skill | Failure:
    if observation not in ("state","camera") or frame_hook is not None and observation!="camera":
        raise ValueError("Expected camera observation or explicit offline state")
    room = get_room(room)
    normalized, active, excluded = compile_goals(room, goals)
    _seed(seed)
    if budget is None:
        budget = CAMERA_BUDGET if observation=="camera" else DEFAULT_BUDGET
    if type(budget) is not int or not 1 <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be between 1 and {MAX_BUDGET}")
    bench = Bench(room, normalized, active, excluded)
    if observation=="camera" or frame_hook is not None:
        try:
            plan,result,trials,steps = _push_camera_search(bench,start_seed=None,budget=budget,check=check,
                clock=clock,progress=progress,record=True,frame_hook=frame_hook)
            return dict(status="passed" if result["success"] else "failed",room=room.name,goals=normalized,
                        segments=plan,seed=seed,provenance=_provenance(room,"camera"),trials=trials,
                        reason=result["metrics"]["reason"],**result)
        except Cancelled:
            return dict(status="failed",reason="cancelled",frames=[])
    best = result = None
    trials = steps = 0
    reason = "budget_exhausted"
    deadline = clock()+_WALL_LIMIT

    def check_limit():
        poll(check)
        if clock() >= deadline:
            raise _Limit

    def run(plan):
        nonlocal best, result, trials, steps
        if steps+sum(s[-1] for s in plan)+SETTLE > _MAX_STEPS:
            raise _Limit
        value = bench.execute(plan,check=check_limit)
        trials += 1
        steps += value["metrics"]["steps"]
        if result is None or value["score"] > result["score"]:
            best, result = plan, value
        return value

    def report(trial, candidate, total):
        if progress is not None:
            progress(dict(stage="search", trial=trial,budget=budget,best=candidate["score"], steps=total))

    try:
        plan, outcome, _, _ = optimize(run,rng=np.random.default_rng(seed),budget=budget,update=report,
                                       **_exploration(bench,None,seed))
        poll(check)
        if outcome["success"]:
            return _skill(room, normalized, plan, seed, outcome, trials, steps)
    except Cancelled:
        reason = "cancelled"
    except _Limit:
        reason = "cpu_limit"
    frames = []
    if best is not None and reason != "cancelled":
        try:
            frames = bench.execute(best, record=True, check=check)["frames"]
        except Cancelled:
            reason = "cancelled"
    return Failure(status="failed", reason=reason, room=room.name, goals=normalized, trials=trials,
                   metrics=dict(result["metrics"] if result else {},search_steps=steps), frames=frames)


def replay(room, skill, *, start_seed=None, record=False, check=None, frame_hook=None, phase="reuse"):
    room = get_room(room)
    normalized, active, excluded, plan = _verify(room, skill)
    if start_seed is not None:
        _seed(start_seed)
    bench = Bench(room, normalized, active, excluded)
    try:
        if skill["provenance"].get("observation")=="camera":
            result,_ = _push_camera_trial(bench,plan,start_seed=start_seed,phase=phase,
                                          record=record,check=check,frame_hook=frame_hook)
            if result["success"] or result["perception"]["blind"] or (start_seed is None and frame_hook is None):
                return result
            _,result,_,_ = _push_camera_search(bench,start_seed=start_seed,budget=REPLAN_BUDGET,
                check=check,clock=time.monotonic,progress=None,record=record,frame_hook=frame_hook,phase=phase)
            result["metrics"]["replanned"] = True
            return result
        if frame_hook is not None:
            raise ValueError("A camera hook requires a camera skill")
        result = bench.execute(plan,start_seed=start_seed,record=record,check=check)
        if result["success"] or start_seed is None:
            return result
        # Retarget the whole open-loop program by observed reset displacement, not by
        # predicting how any object should be approached. Every variant must pass physics.
        data, _, _ = bench._reset(start_seed)
        offsets = [data.qpos[q:q+2]-bench.model.qpos0[q:q+2]
                   for obj,_,_,q,_ in bench.objects if obj.name in active]
        offsets.insert(0,np.mean(offsets,axis=0))
        nominal = plan
        for offset in offsets:
            candidate = [s.copy() for s in nominal]
            previous = nominal_target = bench.home[:2].copy()
            for segment, original in zip(candidate, nominal):
                nominal_target = np.clip(nominal_target+original[:2],*bench.ws)
                waypoint = np.clip(nominal_target+offset,*bench.ws)
                delta = np.clip(waypoint-previous,-np.array(LIMITS[:2]),LIMITS[:2])
                segment[:2] = delta.tolist()
                previous = np.clip(previous+delta,*bench.ws)
            shifted = bench.execute(candidate,start_seed=start_seed,check=check)
            if shifted["success"]:
                if record:
                    shifted = bench.execute(candidate,start_seed=start_seed,record=True,check=check)
                shifted["metrics"]["replanned"] = True
                return shifted
            if shifted["score"] > result["score"]:
                plan, result = candidate, shifted
        plan, result, trials, steps = optimize(
            lambda candidate: bench.execute(candidate,start_seed=start_seed,check=check),
            rng=np.random.default_rng(start_seed),budget=REPLAN_BUDGET,warm=plan)
        if not result["success"]:
            fresh_plan, fresh, extra_trials, extra_steps = optimize(
                lambda candidate: bench.execute(candidate,start_seed=start_seed,check=check),
                rng=np.random.default_rng([start_seed,1]),budget=FRESH_REPLAN_BUDGET,
                **_exploration(bench,start_seed,start_seed))
            trials += extra_trials
            steps += extra_steps
            if fresh["success"] or fresh["score"] > result["score"]:
                plan, result = fresh_plan, fresh
        if record:
            result = bench.execute(plan,start_seed=start_seed,record=True,check=check)
        result["metrics"].update(replanned=True,replan_trials=trials,replan_steps=steps)
        return result
    except Cancelled:
        return dict(success=False,score=-1.,metrics={"reason":"cancelled","simulator":mj.__version__},frames=[])


def revalidate(room, skill, goals, *, starts=8, seed, check=None):
    _seed(seed)
    scene = get_room(room)
    normalized, _, _ = compile_goals(scene,goals)
    if normalized != _verify(scene,skill)[0]:
        raise ValueError("validation goals must match the original conjunction")
    if type(starts) is not int or not 1 <= starts <= 8:
        raise ValueError("starts must be from 1 to 8")
    rng = np.random.default_rng(seed)
    cases = []
    used = set()
    while len(cases) < starts:
        start_seed = int(rng.integers(0,2**32))
        if start_seed in used:
            continue
        used.add(start_seed)
        result = replay(room,skill,start_seed=start_seed,check=check,phase="validate")
        if result["metrics"]["reason"] == "cancelled":
            break
        cases.append(dict(start_seed=start_seed,success=result["success"],metrics=result["metrics"]))
    count = sum(case["success"] for case in cases)
    replanned = sum(case["success"] and case["metrics"].get("replanned",False) for case in cases)
    return dict(success=count==starts,passed=count,total=starts,as_is=count-replanned,
                replanned=replanned,cancelled=len(cases)!=starts,cases=cases)


def skill_key(room, goals):
    scene = get_room(room)
    normalized, _, _ = compile_goals(scene,goals)
    return hashlib.sha256(json.dumps([scene.name,normalized],sort_keys=True).encode()).hexdigest()


def load_skill(path, room, goals, *, observation="camera"):
    path = Path(path)
    if not path.exists():
        return None
    if path.stat().st_size > 2_000_000:
        raise ValueError("skill library exceeds size limit")
    data = json.loads(path.read_text())
    if isinstance(data,dict) and data.get("schema")==1 and isinstance(data.get("skills"),dict):
        return None
    if not isinstance(data,dict) or data.get("schema")!=_SCHEMA or not isinstance(data.get("skills"),dict):
        raise ValueError("invalid skill library")
    candidate = data["skills"].get(skill_key(room,goals))
    if candidate is not None:
        try:
            _verify(get_room(room),candidate)
            if candidate["provenance"].get("observation","state")!=observation:
                return None
            if skill_key(room,candidate["goals"]) != skill_key(room,goals):
                return None
        except ValueError:
            return None
    return candidate


def save_skill(path, skill, *, room=None):
    scene = get_room(room if room is not None else skill.get("room") if isinstance(skill,dict) else None)
    goals, _, _, _ = _verify(scene,skill)
    if not replay(scene,skill)["success"]:
        raise ValueError("skill did not pass safe re-simulation")
    path = Path(path)
    if path.exists() and path.stat().st_size > 2_000_000:
        raise ValueError("skill library exceeds size limit")
    library = json.loads(path.read_text()) if path.exists() else {"schema":_SCHEMA,"skills":{}}
    if isinstance(library,dict) and library.get("schema")==1 and isinstance(library.get("skills"),dict):
        library = {"schema":_SCHEMA,"skills":{}}
    if not isinstance(library,dict) or library.get("schema")!=_SCHEMA or not isinstance(library.get("skills"),dict):
        raise ValueError("invalid skill library")
    entries = library["skills"]
    key = skill_key(scene,goals)
    entries.pop(key,None)
    entries[key] = {k:v for k,v in skill.items()
                    if k not in ("frames","camera","camera_images","perception","observation")}
    while len(entries) > 64:
        entries.pop(next(iter(entries)))
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(library,handle,allow_nan=False)
            handle.flush()
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
