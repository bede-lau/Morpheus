"""Parse, discover, replay and store observation-relative G1 manipulation programs."""

import hashlib
import json
import math
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .discovery_physics import DT, Cancelled, _ASSET, mj, poll
from .kitchen_manipulation_physics import (
    GRIP, HEIGHT, HOLD, HOME, TOOL_MAX, TOOL_MIN, Y_HIGH, Y_LOW, ManipulationBench,
)
from .vision_policy import POLICY, Blind, Feedback, learn, valid_action
from .vision_verifier import CameraRun, manipulation_verdict


DEFAULT_BUDGET = 192
MAX_SEGMENTS = 18
MAX_STEPS = 160_000
# CPU-time safety net. Trials and steps bound the search, so slower machines learn the same skills.
MAX_SECONDS = 30.
RECOVERY_STEPS = 2_850
REPLAY_HOLD = .56
LIBRARY_NAME = "manipulation-skills.json"
TASKS = ("Open the cupboard", "Pick up the unfamiliar object",
         "Open the cupboard and pick up the unfamiliar object inside")
EXAMPLES = (TASKS[0], TASKS[1], "Open the cupboard to 55 degrees", "Pick up unfamiliar object 314")
_SHAPES = ("box","cylinder","capsule","ellipsoid")
_DOOR = re.compile(r"open the cupboard(?: to (\d+(?:\.\d+)?) degrees)?")
_LIFT = re.compile(r"pick up (?:the )?unfamiliar object(?: (\d{1,10}))?( inside)?")
_CENTER = (Y_LOW+Y_HIGH)/2


def parse_task(text):
    if not isinstance(text,str) or not 1<=len(text.strip())<=500 or not text.isascii():
        raise ValueError("Enter a discovery task of 1–500 characters")
    text = " ".join(text.lower().strip().removesuffix(".").split())
    if not text.startswith(("open ","pick up ")):
        return None
    goals, object_seed, inside = {}, None, False
    for clause in text.split(" and "):
        if (m := _DOOR.fullmatch(clause)) and "open" not in goals:
            angle = float(m[1]) if m[1] else 45
            if not 20<=angle<=80:
                raise ValueError("Cupboard angle must be between 20 and 80 degrees")
            goals["open"] = dict(type="open",joint="cupboard_hinge",min_angle_deg=angle)
        elif (m := _LIFT.fullmatch(clause)) and "lift" not in goals:
            object_seed = _seed(int(m[1])) if m[1] else None
            inside = bool(m[2])
            goals["lift"] = dict(type="lift",object="unfamiliar",min_height=HEIGHT,hold_s=HOLD,
                                 bilateral=True,unsupported=True)
        else:
            raise ValueError("Could not parse manipulation clause: "+clause)
    if inside and "open" not in goals:
        raise ValueError("An inside pick-up also needs a cupboard-opening goal")
    return [goals[key] for key in ("open","lift") if key in goals],object_seed


def _seed(value):
    if type(value) is not int or not 0<=value<2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    return value


def _rng(namespace, seed):
    salt = int.from_bytes(hashlib.sha256(namespace.encode()).digest()[:4],"little")
    return np.random.default_rng(np.random.SeedSequence([salt,_seed(seed)]))


def _record(value, names):
    if not isinstance(value,dict) or not set(value)<=set(names):
        raise ValueError("Unknown manipulation variation field")
    return value


def _number(value, low, high, label):
    if type(value) not in (float,int) or not low<=value<=high:
        raise ValueError(f"{label} must be between {low} and {high}")
    return float(value)


def _series(value, limits, label):
    if not isinstance(value,(tuple,list)) or len(value)!=len(limits):
        raise ValueError(f"{label} requires {len(limits)} values")
    return [_number(v,*bounds,label) for v,bounds in zip(value,limits)]


def scene_variation(goals, seed, object_seed=None, variation=None):
    rng = _rng("manipulation-scene",seed)
    geom = _rng("user-object",object_seed) if object_seed is not None else _rng("manipulation-object",seed)
    request = _record({} if variation is None else variation,("object","hinge"))
    obj = _record(request.get("object",{}),("shape","size","mass","pos"))
    hinge = _record(request.get("hinge",{}),("side","damping","friction","handle_height"))
    inside = len(goals)==2
    shape = obj.get("shape",str(geom.choice(_SHAPES)))
    if shape not in _SHAPES:
        raise ValueError("Unknown unfamiliar object shape")
    length = 2 if shape in ("cylinder","capsule") else 3
    size = geom.uniform(.022,.033,length).tolist()
    if shape=="capsule":
        size[-1] = float(geom.uniform(.010,.020))
    limits = [(.014,.043)]*length
    if shape=="capsule":
        limits[-1] = (.008,.024)
    pos_bounds = ((.96,1.075),(.794,.926)) if inside else ((1.02,1.29),(.69,1.02))
    position = [float(geom.uniform(lo+.015,hi-.015)) for lo,hi in pos_bounds]
    side = hinge.get("side",str(rng.choice(("left","right"))))
    if side not in ("left","right"):
        raise ValueError("Hinge side must be left or right")
    return dict(object=dict(shape=shape,size=_series(obj.get("size",size),limits,"Object size"),
                            mass=_number(obj.get("mass",float(geom.uniform(.055,.19))),.03,.35,"Object mass"),
                            pos=_series(obj.get("pos",position),pos_bounds,"Object position")),
                hinge=dict(side=side,damping=_number(hinge.get("damping",float(rng.uniform(.045,.15))),.01,.3,"Hinge damping"),
                           friction=_number(hinge.get("friction",float(rng.uniform(.018,.045))),.005,.09,"Hinge friction"),
                           handle_height=_number(hinge.get("handle_height",float(rng.uniform(.985,1.075))),
                                                 .955,1.12,"Handle height")))


def _scene(goals, place, seed, object_seed=None, variation=None):
    """The scene of one start. ``place`` is a door of a measured room, whose own sizes count; None is the kitchen cupboard."""
    if place is None:
        return scene_variation(goals,seed,object_seed,variation)
    if goals!=[g for g in goals if g["type"]=="open"]:
        raise ValueError("At a door of your own room the robot can only open it.")
    return place.variation(seed)


def _saved_scene(scene):
    return {k:v for k,v in scene.items() if k!="station"}


def _mirror(bench):
    return -1 if bench.open_goal is not None and bench.variation["hinge"]["side"]=="right" else 1


def _resolve(bench, segment, obs):
    ref,x,y,z,grip,ticks = segment
    sign = _mirror(bench)
    base = obs.get(ref)
    xyz = (x,_CENTER+sign*(y-_CENTER),z) if base is None else np.add(base,(x,sign*y,z))
    return (*np.clip(xyz,TOOL_MIN,TOOL_MAX),grip,ticks)


def _segment(bench, ref, delta, grip, ticks):
    x,y,z = map(float,delta)
    if ref=="world":
        y = _CENTER+_mirror(bench)*(y-_CENTER)
    else:
        y *= _mirror(bench)
    return ref,x,y,z,float(grip),ticks


def _simulate(bench, program, **kwargs):
    return bench.execute(program,resolve=lambda seg,obs:_resolve(bench,seg,obs),**kwargs)


def lift_replay_span(frames):
    if not frames or not frames[0]["objects"]:
        return 0.
    selected = frames[0].get("selected_object")
    index = next((i for i,obj in enumerate(frames[0]["objects"]) if obj["name"]==selected),0)
    rest = frames[0]["objects"][index]["pos"][2]
    start, span = None, 0.
    for frame in frames:
        if frame["phase"]=="lift" and frame["objects"][index]["pos"][2]-rest>HEIGHT:
            if start is None:
                start = frame["time"]
            span = max(span,frame["time"]-start)
        else:
            start = None
    return span


def _accepted(bench,result):
    return result["success"] and (not bench.lift or (
        result["lift_hold"]+1e-9>=REPLAY_HOLD
        and (not result["frames"] or lift_replay_span(result["frames"])+1e-9>=HOLD)))


def _hold_extension(bench,state):
    ticks = min(120,max(40,math.ceil((REPLAY_HOLD-state["lift_hold"])/DT)+5))
    return _segment(bench,"world",state["target"][:3],state["target"][3],ticks)


def _candidates(bench, state, rng):
    obs, previous = state["observation"],state["target"]
    hand = np.array(obs["hand"])
    grip = previous[3]
    options = []
    def add(ref, delta, jaw, ticks, priority):
        options.append((priority+float(rng.uniform(0,.025)),_segment(bench,ref,delta,jaw,ticks)))

    for ref in ("handle","object"):
        if obs[ref] is None:
            continue
        center = np.array(obs[ref])
        dist = np.linalg.norm(hand-center)
        done = .65 if ref=="handle" and state["opened"] and bench.lift else 0.
        doorway = ref=="object" and obs["pivot"] is not None
        aligned = abs(hand[1]-center[1])<.046
        detour = doorway and not aligned
        # The same acquisition actions apply to every observed graspable surface.
        add(ref,(0.,0.,0.),0.,90,.35+dist+done+(.45 if detour else 0.))
        add(ref,(.078,0.,.027),0.,75,.71+dist+done)
        add(ref,(.07,0.,0.),0.,68,.64+dist+done)
        add(ref,(.26,0.,.08),0.,85,.51+dist+done)
        clear = TOOL_MAX[0]-.015-center[0]
        add(ref,(clear,0.,.045),0.,85,(.025 if detour else .78)+dist+done)
        add(ref,(0.,0.,0.),GRIP,70,.23+dist*3+done)
        add(ref,(.014,0.,.003),GRIP,70,.48+dist*3+done)
        if ref=="handle":
            radial = center[:2]-np.array(obs["pivot"][:2])
            if state["handle_grip"] or dist<.053 and grip>.04:
                for angle in (.45,.57,.66,-.35):
                    angle *= -_mirror(bench)
                    c,s = math.cos(angle),math.sin(angle)
                    dx,dy = np.array(((c,-s),(s,c)))@radial-radial
                    add(ref,(dx,dy,0.),GRIP,95,(.025 if angle*_mirror(bench)<0 else .67)+done*.45)
                add("hand",(0.,0.,0.),GRIP,105,.22+done)
        else:
            if state["pinch"] or dist<.045 and grip>.04:
                for dz in (.15,.11,-.03):
                    add(ref,(0.,0.,dz),GRIP,110,.04 if dz>.08 else .72)
                add("hand",(0.,0.,0.),GRIP,120,.035 if state["evidence"]["lift_height_max"]>.075 else .42)
        for _ in range(2):
            direction = rng.normal(0,.064,3)
            add(ref,direction,float(rng.choice([0.,GRIP])),int(rng.integers(55,105)),.91+done)
    if grip>.04:
        add("hand",(0.,0.,0.),0.,50,.13 if state["opened"] else .67)
        add("hand",(.23,0.,0.),0.,100,.09 if state["opened"] else .73)
    elif obs["pivot"] is not None and obs["object"] is not None:
        add("hand",(.23,0.,0.),0.,100,.42)
    actions = [item for _,item in sorted(options)]
    if state["lift_hold"] and state["opened"]:
        actions.insert(0,_hold_extension(bench,state))
    elif bench.inside and state["opened"] and state["pinch"]:
        # Retreat toward the open work area before raising the grasp vertically.
        actions.insert(2,_segment(bench,"hand",(.12,0.,.035),grip,100))
    return actions


def _rank(bench,result):
    obs = result["observation"]
    hand = obs["hand"]
    active = "handle" if not result["opened"] else "object"
    position = obs.get(active)
    rank = result["score"]-(2.2*math.dist(position,hand) if position is not None else 0.)
    if active=="handle":
        rank += .47*result["handle_grip"]+.45*min(.25,result["open_hold"])
    elif active=="object" and position is not None:
        rank += .50*result["pinch"]+.25*result["lift_hold"]
        if result["opened"] and bench.open_goal is not None:
            angle = result["evidence"]["door_angle_final_deg"]
            rank += .7*min(0.,(angle-100.)/35.)-max(0.,angle-100.)/90.
            rank += .48*math.exp(-abs(hand[1]-position[1])/.11)
        if result["opened"] and result["handle_grip"]:
            rank -= .32
    return rank


def _state_key(result):
    obs = result["observation"]
    return (result["opened"],result["handle_grip"],result["pinch"],
            round(obs["angle"]/.08),round(result["evidence"]["lift_sustained_s"]/.10),
            round(result["lift_hold"]/.10),
            *(round(x/.020) for x in obs["hand"]),round(result["target"][3]/.015))


def _raw_cem(elites, rng):
    length = int(rng.integers(1,5)) if not elites else int(np.clip(len(elites[0][1])+rng.integers(-1,2),1,MAX_SEGMENTS))
    prior = np.array([*HOME,GRIP*.35,85.])
    spread = np.array([.20,.16,.13,.030,25.])
    samples = np.broadcast_to(prior,(length,5)).copy()
    sigma = np.broadcast_to(spread,(length,5)).copy()
    for index in range(length):
        rows = [commands[index] for _,commands in elites if index<len(commands)]
        if rows:
            samples[index] = .12*prior+.88*np.mean(rows,axis=0)
            sigma[index] = np.maximum(spread*.24,np.std(rows,axis=0))
    sample = samples+rng.normal(size=samples.shape)*sigma
    sample[:,:3] = np.clip(sample[:,:3],TOOL_MIN,TOOL_MAX)
    return [("world",*row[:3].tolist(),float(np.clip(row[3],0,GRIP)),
             int(np.clip(round(row[4]),40,120))) for row in sample]


def _absolute(bench, program):
    # Convert local offsets to a common sampling frame, using the reset landmarks
    # only for the global search prior. Actual evaluations resolve live landmarks.
    d,_ = bench.reset()
    obs = bench.obs(d)
    return [_segment(bench,"world",resolved[:3],*resolved[3:])[1:]
            for segment in program for resolved in [_resolve(bench,segment,obs)]]


def _proposals(bench, seed, root, warm, prefix_cost):
    rng = _rng("manipulation-search",seed)
    beam = [(0.,0,[],root,iter(_candidates(bench,root,rng)),0)]
    elite,trial,seen = [],0,{_state_key(root)}
    while True:
        trial += 1
        if trial==1 and warm:
            program, source = warm,"reuse"
        elif trial%10==5:
            program, source = _raw_cem(elite,rng),"cem"
        else:
            program, source = None,"waypoint"
            beam.sort(key=lambda row:-(row[0]-.115*row[-1]))
            for i,(quality,ident,prefix,state,actions,used) in enumerate(beam):
                if len(prefix)>=MAX_SEGMENTS:
                    continue
                segment = next(actions,None)
                if segment is not None:
                    beam[i] = quality,ident,prefix,state,actions,used+1
                    program = [*prefix,segment]
                    break
            if program is None:
                program, source = _raw_cem(elite,rng),"cem"
        result = yield program,source
        key = _state_key(result)
        if key not in seen and not result["tainted"] and result["score"]>-50 and len(program)<MAX_SEGMENTS:
            seen.add(key)
            rank = _rank(bench,result)-prefix_cost*len(program)
            beam.append((rank,trial,program,result,iter(_candidates(bench,result,rng)),0))
            if len(beam)>27:
                beam = [beam[0],*sorted(beam[1:],key=lambda row:-row[0])[:26]]
        if len(elite)<5 or result["score"]>elite[-1][0]:
            elite = sorted([*elite,(result["score"],_absolute(bench,program))],key=lambda row:-row[0])[:5]


def _search(bench, seed, budget, check, clock, progress, warm):
    start = clock()
    root = _simulate(bench,[])
    best,best_program,best_source = root,[],"waypoint"
    beams = (_proposals(bench,seed,root,warm,.03),_proposals(bench,seed,root,None,.018))
    observed = [None,None]
    steps = trials = 0
    recovery = None
    recovery_rank = (0.,-math.inf)
    for slot in range(budget):
        poll(check)
        if clock()-start>=MAX_SECONDS:
            break
        # Give longer prefixes another chance within the same search budget.
        index = int(40<=slot<100 or slot>=100 and slot%2==0)
        program,source = beams[index].send(observed[index])
        if steps+sum(bench.control_steps(segment[-1]) for segment in program)>MAX_STEPS:
            break
        result = _simulate(bench,program,check=check)
        observed[index] = result
        trials += 1
        steps += result["steps"]
        accepted = _accepted(bench,result)
        if result["score"]>best["score"] or accepted:
            best,best_program,best_source = result,program,source
        if progress:
            progress(dict(stage="search",trial=trials,budget=budget,best=best["score"],
                          source="search",segments=len(best_program) or None))
        if accepted:
            return best_program,best,best_source,trials,steps
        if (len(program)==MAX_SEGMENTS and result["opened"] and not result["tainted"]
                and 0.<result["lift_hold"]<REPLAY_HOLD):
            rank = (result["lift_hold"],result["score"])
            if rank>recovery_rank:
                recovery_rank = rank
                recovery = [*program,_hold_extension(bench,result)]
    if (recovery is not None and trials<budget and clock()-start<MAX_SECONDS
            and sum(bench.control_steps(seg[-1]) for seg in recovery)<=RECOVERY_STEPS):
        timed_out = False

        def recovery_check():
            nonlocal timed_out
            poll(check)
            timed_out = clock()-start>=MAX_SECONDS
            return not timed_out

        try:
            result = _simulate(bench,recovery,check=recovery_check)
        except Cancelled:
            if not timed_out:
                raise
        else:
            trials += 1
            steps += result["steps"]
            if clock()-start<MAX_SECONDS and _accepted(bench,result):
                return recovery,result,"recovery",trials,steps
    return best_program,best,best_source,trials,steps


def _provenance(mode="state"):
    common = {"schema":6,"simulator":mj.__version__,"g1_sha256":hashlib.sha256(_ASSET.read_bytes()).hexdigest()}
    return dict(common,schema=8,observation="camera",policy=POLICY) if mode=="camera" else common


def _camera_labels(goals):
    types = {goal["type"] for goal in goals}
    return (("handle","door") if "open" in types else ())+(("unfamiliar",) if "lift" in types else ())


def _camera_trial(bench, plan, *, phase, record, check, frame_hook):
    labels = (("handle","door") if bench.open_goal is not None else ()) + (("unfamiliar",) if bench.lift else ())
    sensor = CameraRun(bench.model,labels,phase,frame_hook,scene="manipulation",publish=record,room=bench.place,
                       backdrop=bench.place is None)
    partial = dict(steps=0,frames=[],evidence=None)
    try:
        result = bench.execute(plan,camera=sensor,record=record,check=check,on_blind=partial.update)
        result["success"],result["score"] = manipulation_verdict(result,bench.lift,lift_replay_span)
    except Blind as exc:
        sensor.blind = str(exc)
        result = dict(success=False,failure_code="blind",score=-99.,lift_hold=0.,**partial)
    return dict(result,**sensor.payload()),sensor.current


def _camera_search(bench, *, budget, check, clock, progress, record, frame_hook, phase="search"):
    start = clock()
    outcomes = {}
    steps = trials = 0
    best = -math.inf

    def run(plan):
        nonlocal trials,steps,best
        cost = sum(bench.control_steps(row[-1]) for row in plan)
        if plan and (clock()-start>=MAX_SECONDS or steps+cost>MAX_STEPS):
            return None
        result,view = _camera_trial(bench,plan,phase=phase,record=False,check=check,frame_hook=frame_hook)
        outcomes[tuple(plan)] = result
        trials += 1
        steps += cost
        best = max(best,result["score"])
        if progress:
            progress(dict(stage="search",trial=trials,budget=budget,best=best,source="search",segments=len(plan)))
        return Feedback(view,result["score"],result["success"],result["perception"]["blind"])

    plan,trace = learn(run([]),run,goals=(),jaw_enabled=True,budget=budget,max_segments=MAX_SEGMENTS)
    if record:
        result,_ = _camera_trial(bench,plan,phase=phase,record=True,check=check,frame_hook=frame_hook)
    else:
        result = outcomes[tuple(plan)]
    return plan,dict(result,reward_trace=trace),trials-1,steps


def _discover_plan(bench,seed,budget,check,clock,progress,warm,record):
    plan,result,source,trials,steps = _search(bench,seed,budget,check,clock,progress,warm)
    if record and plan:
        result = _simulate(bench,plan,record=True,check=check)
    return plan,result,source,trials,steps


def discover(task, *, seed=0, variation=None, object_seed=None, budget=DEFAULT_BUDGET,
             check=None, clock=time.thread_time, progress=None, warm=None, physics=None, record=True,
             observation="camera", frame_hook=None, place=None):
    goals,text_seed = parse_task(task) or (None,None)
    if (goals is None or type(budget) is not int or not 1<=budget<=DEFAULT_BUDGET
            or observation not in ("camera","state") or frame_hook is not None and observation!="camera"):
        raise ValueError("Expected a manipulation task and a bounded trial budget")
    object_seed = text_seed if object_seed is None else object_seed
    scene = _scene(goals,place,None if place is not None else seed,object_seed,variation)
    bench = ManipulationBench(goals,scene,**(physics or {}))
    scene = _saved_scene(scene)
    try:
        if observation=="camera" or frame_hook is not None:
            plan,result,trials,steps = _camera_search(bench,budget=budget,check=check,clock=clock,
                                                      progress=progress,record=record,frame_hook=frame_hook)
            accepted = result["success"]
            blind = result["perception"]["blind_reason"]
            return dict(status="passed" if accepted else "failed",task=task,seed=seed,object_seed=object_seed,
                        variation=scene,segments=plan,goals=goals,provenance=_provenance("camera"),
                        trials=trials,steps=result["steps"] if blind else steps,search_source="camera",
                        failure_code=result.get("failure_code"),
                        reason=f"camera blind: {blind}" if blind else None if accepted else "no_validated_manipulation_program",
                        **{k:result[k] for k in ("evidence","frames","score","camera","camera_images","perception",
                                                 "observation","reward_trace")})
        plan,result,source,trials,steps = _discover_plan(bench,seed,budget,check,clock,progress,warm,record)
        accepted = _accepted(bench,result)
        frames = result["frames"]
        return dict(status="passed" if accepted else "failed",task=task,seed=seed,object_seed=object_seed,
                    variation=scene,segments=plan,goals=goals,provenance=_provenance(),evidence=result["evidence"],
                    frames=frames,trials=trials,steps=steps,search_source=source,score=result["score"],
                    reason=None if accepted else "no_validated_manipulation_program")
    except Cancelled:
        return dict(status="failed",reason="cancelled",frames=[])


def _verify(skill):
    provenance = skill.get("provenance") if isinstance(skill,dict) else None
    camera = isinstance(provenance,dict) and provenance.get("observation")=="camera"
    if not isinstance(skill,dict) or skill.get("status")!="passed" or skill.get("provenance")!=_provenance("camera" if camera else "state"):
        raise ValueError("No compatible verified manipulation skill")
    parsed = parse_task(skill.get("task"))
    if parsed is None or parsed[0]!=skill.get("goals"):
        raise ValueError("Skill goals do not match the task")
    plan = skill.get("segments")
    if not isinstance(plan,(tuple,list)) or not 1<=len(plan)<=MAX_SEGMENTS+1:
        raise ValueError("Invalid manipulation program length")
    if camera:
        if len(plan)>MAX_SEGMENTS or not all(valid_action(row,_camera_labels(parsed[0]),GRIP) for row in plan):
            raise ValueError("Invalid camera manipulation primitive")
        return parsed
    refs = ("world","handle","object","hand")
    for row in plan:
        if (not isinstance(row,(tuple,list)) or len(row)!=6 or row[0] not in refs
                or type(row[-1]) is not int or not 40<=row[-1]<=120):
            raise ValueError("Invalid manipulation segment")
        for value in row[1:4]:
            _number(value,-2.,2.,"Segment coordinate")
        _number(row[4],0.,GRIP,"Grip")
    if len(plan)>MAX_SEGMENTS and (not any(goal["type"]=="lift" for goal in parsed[0])
                                   or plan[-1][0]!="world" or plan[-1][4]!=plan[-2][4]):
        raise ValueError("Invalid manipulation recovery segment")
    return parsed


def evaluate(skill, *, seed=None, object_seed=None, variation=None, allow_replan=False,
             record=False, check=None, clock=time.thread_time, physics=None, frame_hook=None, phase="reuse", place=None):
    """Evaluate frozen observation-relative controls by default; optionally search again."""
    goals,_ = _verify(skill)
    if place is not None:
        scene = _scene(goals,place,seed)
    elif seed is None and variation is None and object_seed is None:
        scene = scene_variation(goals,skill["seed"],skill["object_seed"],skill["variation"])
    else:
        scene = scene_variation(goals,skill["seed"] if seed is None else seed,object_seed,variation)
    bench = ManipulationBench(goals,scene,**(physics or {}))
    scene = _saved_scene(scene)
    if skill["provenance"].get("observation")=="camera":
        frozen,_ = _camera_trial(bench,skill["segments"],phase=phase,record=record,check=check,frame_hook=frame_hook)
        if frozen["success"] or frozen["perception"]["blind"] or not allow_replan:
            return dict(frozen,mode="frozen",variation=scene)
        _,fresh,_,_ = _camera_search(bench,budget=DEFAULT_BUDGET,check=check,clock=clock,progress=None,
                                    record=record,frame_hook=frame_hook,phase=phase)
        return dict(fresh,mode="replanned",variation=scene)
    if frame_hook is not None:
        raise ValueError("A camera hook requires a camera skill")
    frozen = _simulate(bench,skill["segments"],record=record,check=check)
    if _accepted(bench,frozen) or not allow_replan:
        return dict(frozen,success=_accepted(bench,frozen),mode="frozen",variation=scene)
    try:
        _,fresh,_,_,_ = _discover_plan(bench,skill["seed"] if seed is None else seed,
                                       DEFAULT_BUDGET,check,clock,None,None,record)
        return dict(fresh,success=_accepted(bench,fresh),mode="replanned",variation=scene)
    except Cancelled:
        return dict(frozen,success=False,mode="replanned",variation=scene,frames=[])


def revalidate(skill, *, seed=907, starts=3, check=None, clock=time.thread_time, physics=None, record=False, place=None):
    if type(starts) is not int or not 1<=starts<=8:
        raise ValueError("Revalidation supports one to eight starts")
    seeds = _rng("held-out-manipulation",seed).integers(0,2**32,size=starts)
    cases = []
    for value in seeds:
        poll(check)
        case = evaluate(skill,seed=int(value),check=check,clock=clock,physics=physics,allow_replan=True,
                        record=record,phase="validate",place=place)
        summary = {k:case[k] for k in ("variation","success","mode")}
        if record and any(goal["type"]=="lift" for goal in skill["goals"]):
            summary.update(lift_hold_s=case["lift_hold"],lift_replay_span_s=lift_replay_span(case["frames"]))
        cases.append(summary)
    frozen = sum(c["success"] and c["mode"]=="frozen" for c in cases)
    replanned = sum(c["success"] and c["mode"]=="replanned" for c in cases)
    return dict(passed=frozen+replanned,total=starts,as_is=frozen,replanned=replanned,cases=cases)


def _key(task):
    parsed = parse_task(task)
    if parsed is None:
        raise ValueError("Not a manipulation task")
    return json.dumps(parsed,separators=(",",":"),sort_keys=True)


def _library(path):
    if not path.exists():
        return {}
    if path.stat().st_size>2_000_000:
        raise ValueError("Manipulation skill library exceeds the size limit")
    entries = json.loads(path.read_text())
    if not isinstance(entries,dict):
        raise ValueError("Malformed manipulation skill library")
    return entries


def load_skill(path, task, *, observation="camera", place=None):
    skill = _library(Path(path)).get(_key(task))
    if skill is not None:
        try:
            _verify(skill)
            if skill["provenance"].get("observation","state")!=observation:
                return None
            if place is None:
                scene_variation(skill["goals"],skill.get("seed"),skill.get("object_seed"),skill.get("variation"))
            if _key(skill["task"])!=_key(task):
                return None
        except ValueError:
            return None
    return skill


def save_skill(path, skill, *, check=None, place=None):
    if not evaluate(skill,check=check,place=place)["success"]:
        raise ValueError("Manipulation skill failed re-simulation")
    path = Path(path)
    entries = _library(path)
    key = _key(skill["task"])
    entries.pop(key,None)
    entries[key] = {k:v for k,v in skill.items() if k not in ("frames","camera","camera_images","perception","observation")}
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
