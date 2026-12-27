"""Incremental primitive search over pixel affordances and scalar feedback."""

from dataclasses import dataclass
import math

import numpy as np

from .vision_perception import visible_points


@dataclass(frozen=True)
class Command:
    tool: tuple
    jaw: float
    origin: tuple = ()
    wrist_yaw: float = 0.


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    calibration: dict
    commands: tuple
    estimates: tuple


@dataclass(frozen=True)
class Feedback:
    observation: Observation
    score: float
    accepted: bool
    blind: bool = False


class Blind(RuntimeError):
    pass


PRIMITIVES = frozenset(("move","align","follow","grip","hold","retreat"))
POLICY = "incremental-v1"


def valid_action(row, labels, jaw_limit):
    if not isinstance(row,(list,tuple)) or len(row)!=7:
        return False
    kind,label,*values,ticks = row
    return (isinstance(kind,str) and kind in PRIMITIVES
            and (label in labels if kind in ("move","align","follow") else label=="")
            and len(values)==4 and all(type(v) in (int,float) and -.85<=v<=.85 for v in values[:3])
            and type(values[3]) in (int,float) and 0<=values[3]<=jaw_limit
            and type(ticks) is int and 40<=ticks<=120)


def landmark(observation, label):
    found = next(e for e in observation.estimates if e.label==label)
    if found.state not in ("tracked","coasting"):
        raise Blind(f"{label} lost for 7 frames")
    return np.asarray(found.pos_base)


def goal_labels(goals):
    labels = []
    for goal in goals:
        labels.extend([goal["obj"]] if "obj" in goal else goal.get("objs", []))
        if "a" in goal:
            labels.extend((goal["a"],goal["b"]))
    return tuple(dict.fromkeys(labels))


def door_axis(observation, handle):
    points = visible_points(observation.rgb,observation.depth,observation.calibration,"door")[:,:2]
    if len(points)<12:
        return None
    centered = points-points.mean(axis=0)
    _,vectors = np.linalg.eigh(centered.T@centered)
    axis = vectors[:,-1]
    if (handle[:2]-points.mean(axis=0))@axis<0:
        axis = -axis
    radius = max(.05,float(handle[:2]@axis-np.min(points@axis)))
    return axis,radius


def resolve(observation, action):
    kind,label,x,y,z,jaw,ticks = action
    command = observation.commands[-1]
    point = np.array((x,y,z),dtype=float)
    if kind=="move":
        point += landmark(observation,label)
    elif kind=="align":
        target = landmark(observation,label)
        point += (command.tool[0],target[1],command.tool[2])
    elif kind=="follow":
        handle = landmark(observation,label)
        geometry = door_axis(observation,handle)
        if geometry is None:
            raise Blind("door lost for 7 frames")
        axis,radius = geometry
        angle = x if axis[1]>0 else -x
        c,s = math.cos(angle),math.sin(angle)
        point = handle.copy()
        point[:2] += (np.array(((c,-s),(s,c)))@axis-axis)*radius
        point[2] += z
    else:
        point += command.tool
    return (*map(float,point),jaw,ticks)


def _action(kind,label,offset,jaw,ticks):
    return (kind,label,*map(float,offset),float(jaw),int(np.clip(ticks,40,120)))


def _goals(observation, goals, positions, affordances):
    origin = np.asarray(observation.commands[-1].origin)
    targets = {}
    for goal in goals:
        kind = goal.get("kind")
        if kind not in ("at","in_region") or goal["obj"] not in positions:
            continue
        label = goal["obj"]
        position = positions[label][:2]
        if kind=="at":
            dest = origin-np.asarray(goal["xy"])
            if np.linalg.norm(dest-position)>.65*goal["tol"]:
                targets[label] = [(0.,dest)]
        else:
            hi,lo = origin-np.asarray(goal["rect"]).reshape(2,2)
            center = (lo+hi)/2
            margin = min(max(affordances[label].extent[:2])*.63+.014, min(hi-lo)*.42)
            lo,hi = lo+margin,hi-margin
            dest = np.clip(position,lo,hi)
            if np.linalg.norm(dest-position)>.007:
                targets[label] = [(0.,dest),(.20,center)]
    for goal in goals:
        kind = goal.get("kind")
        if kind in ("left_of","separate") and all(g in positions for g in (goal["a"],goal["b"])):
            a,b = (positions[g][:2] for g in (goal["a"],goal["b"]))
            distance = (a-b)[0] if kind=="left_of" else np.linalg.norm(a-b)
            if distance>=goal["gap"]+.007:
                continue
            d = np.array((1.,0.)) if kind=="left_of" else (a-b)/max(distance,.01)
            correction = d*(goal["gap"]-distance+.025)
            priority = .24 if targets else 0.
            for label,point,delta in ((goal["a"],a,correction),(goal["b"],b,-correction)):
                extra = 0.
                if kind=="left_of":
                    outward = point/max(np.linalg.norm(point),.01)
                    approach = delta/max(np.linalg.norm(delta),.01)
                    extra = .18*(1.-float(outward@approach))
                targets.setdefault(label,[(priority+extra,point+delta)])
        elif kind=="row" and all(g in positions for g in goal["objs"]):
            direction = np.eye(2)[int(goal["axis"]=="y")]
            for index,label in enumerate(goal["objs"][1:],1):
                dest = positions[goal["objs"][0]][:2]-direction*goal["spacing"]*index
                if np.linalg.norm(dest-positions[label][:2])>.017:
                    targets.setdefault(label,[(0.,dest)])
    return targets


def proposals(observation, goals, jaw_enabled, rng, *, visual_pinch=False):
    command = observation.commands[-1]
    hand = np.asarray(command.tool)
    jaw = command.jaw
    held = jaw>.033
    affordances = {e.label:e for e in observation.estimates
                   if e.label!="door" and e.state in ("tracked","coasting")}
    points = {name:np.asarray(e.pos_base) for name,e in affordances.items()}
    targets = {} if jaw_enabled else _goals(observation,goals,points,affordances)
    options = []
    doorway = door_axis(observation,points["handle"]) if "handle" in points else None
    occupied_doorway = doorway is not None and len(points)>1
    doorway_clear = occupied_doorway and abs(doorway[0][0])>.94

    def add(priority,kind,label,offset,grip,ticks):
        options.append((priority+float(rng.uniform(0,.018)),_action(kind,label,offset,grip,ticks)))

    add(.24 if held else .57,"hold","",(0,0,0),jaw,120)
    if held and len(observation.commands)>1:
        prior = observation.commands[-2]
        if prior.jaw<=.033 and not any(
            label=="handle" and np.linalg.norm(point-hand)<.10 for label,point in points.items()
        ):
            add(.006,"retreat","",(0,0,.14),jaw,120)
    for label,point in points.items():
        size = np.maximum(affordances[label].extent,.012)
        gap = point-hand
        horiz = np.linalg.norm(gap[:2])
        near = np.linalg.norm(gap)<.065
        if jaw_enabled:
            is_handle = label=="handle"
            door_geometry = doorway if is_handle else None
            if held and near and door_geometry is not None:
                axis,radius = door_geometry
                add(.19 if doorway_clear else .01 if radius>.15 else .45,
                    "follow",label,(rng.uniform(.55,.68),0,0),jaw,96)
            if held and not is_handle and np.linalg.norm(gap)<max(.10,2*max(size)):
                add(.005,"retreat","",(-.35*size[0],0,max(.13,4*size[2])),jaw,116)
            if held:
                add(.012 if doorway_clear else .11 if not near else .48,"retreat","",
                    (-max(.18,5*size[0]),0,.65*size[2]),0.,88)
            else:
                tall = visual_pinch and not is_handle and size[2]>=1.8*max(size[:2])
                if tall:
                    clearance = point[2]+.85*size[2]+.05
                    if abs(gap[1])>max(.012,.35*size[1]):
                        if hand[2]<clearance-.015:
                            add(-.28,"retreat","",(0,0,clearance-hand[2]),0.,76)
                        else:
                            add(-.28,"align",label,(0,0,0),0.,80)
                    elif abs(gap[0])>.018 or abs(gap[2])>.017:
                        add(-.28,"move",label,(0,0,0),0.,82)
                    else:
                        add(-.28,"grip","",(0,0,0),.053,79)
                if near:
                    add(.015,"grip","",(0,0,0),.053,79)
                if not is_handle and occupied_doorway and abs(gap[1])>max(.04,1.3*size[1]) and gap[0]>.10:
                    add(.008,"align",label,(0,0,0),0.,80)
                behind = (-max(size[0]*1.7,.04),0,max(.02,1.15*size[2]))
                bias = .20 if is_handle and doorway_clear else 0.
                add(bias+(.04 if horiz>.14 else .23),"move",label,behind,0.,76)
                add(bias+(.045 if horiz<=.14 else .12),"move",label,(0,0,0),0.,82)
            add(.45,"move",label,rng.normal(0,np.minimum(size,.04)*.38),jaw,76)
        else:
            high = hand[2]-point[2]>max(.035,size[2]*.85)
            if not high and horiz<max(.075,1.8*max(size[:2])):
                add(.28 if label in targets else .01,"retreat","",(0,0,max(.08,2.4*size[2])),0,70)
            for priority,target in targets.get(label,()):
                direction = target-point[:2]
                length = np.linalg.norm(direction)
                direction /= max(length,.008)
                standoff = max(.069,2.2*max(size[:2]))
                behind = -direction*standoff
                lateral = np.array((-direction[1],direction[0]))*min(size[1]*.3,.018)
                contact_z = -.23*size[2]
                aligned = np.linalg.norm(gap[:2]+behind)<max(.035,.85*size[1])
                if not aligned:
                    add(priority+.035,"move",label,(*behind,max(.075,2.5*size[2])),0,100)
                if not aligned or high:
                    add(priority+(.035 if aligned else .18),"move",label,(*behind,contact_z),0,80)
                push = (*(direction*np.clip(length-size[0]*.63,.012,.38)),contact_z)
                add(priority+(.035 if aligned and not high else .28),"move",label,push,0,100)
                add(priority+.38,"move",label,(*(behind+lateral),contact_z),0,85)
    return sorted(options)


def _mutate(action, rng):
    kind,label,x,y,z,jaw,ticks = action
    if kind in ("grip","hold"):
        offset = x,y,z
    elif kind=="follow":
        offset = float(np.clip(x+rng.normal(0,.11),.20,.82)),y,z
    else:
        offset = np.clip(np.array((x,y,z))+rng.normal(0,.018,3),-.45,.45)
    return _action(kind,label,offset,jaw,round(ticks+rng.normal(0,12)))


def learn(initial, run, *, goals, jaw_enabled, budget, max_segments, visual_pinch=False):
    rng = np.random.default_rng(813)
    if initial.blind:
        return [],[initial.score]
    # An optimistic prefix queue allocates trials to both improving actions and
    # promising visual moves whose payoff requires a later primitive.
    def node(plan,feedback):
        return [plan,feedback,proposals(feedback.observation,goals,jaw_enabled,rng,visual_pinch=visual_pinch),0]
    beam = [node([],initial)]
    best_plan,best = [],initial
    trace = [initial.score]
    for trial in range(budget):
        usable = [n for n in beam if len(n[0])<max_segments and n[3]<len(n[2])]
        if not usable:
            break
        prefix = max(usable,key=lambda n:n[1].score+.075*len(n[0])-n[2][n[3]][0]-.20*n[3])
        actions,i = prefix[2:]
        _,action = actions[i]
        prefix[3] += 1
        if trial%5==4 and best_plan and len(trace)>1 and trace[-1]==trace[-2]:
            plan = [*best_plan[:-1],_mutate(best_plan[-1],rng)]
        else:
            plan = [*prefix[0],action]
        feedback = run(plan)
        if feedback is None:
            break
        if feedback.accepted:
            return plan,[*trace,max(trace[-1],feedback.score)]
        if feedback.blind:
            if not np.any(feedback.observation.depth):
                return plan,trace
            continue
        if feedback.score>best.score or not best_plan:
            best_plan,best = plan,feedback
        trace.append(max(trace[-1],feedback.score))
        if len(plan)<max_segments:
            beam.append(node(plan,feedback))
            if len(beam)>20:
                beam = sorted(beam,key=lambda n:n[1].score+.075*len(n[0])-.20*n[3],reverse=True)[:20]
    return best_plan,trace
