"""Produce the episodes and the training runs that ``promotion.py`` judges. Only this side knows the simulator.

The policy sees camera frames. This file grades the finished episode and passes on a few fields: whether the verifier
accepted it, whether it was refused, and which safety rule it broke. Poses, contacts and forces stay here.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")

import numpy as np

from . import promotion
from .promotion import Refused

REFUSED = {"absent","ambiguous","unsupported_description","unsupported","no_proposal"}
HAZARDS = dict(distractor_contact="neighbour_contact",distractor_motion="neighbour_moved",unverified_target="unverified_motion")
HERE = Path(__file__).resolve().parent


# ---- hidden object families and layouts

def _box(size, xyz, yaw=0., shade=1.):
    return dict(shape="box",size=size,xyz=xyz,yaw=yaw,shade=shade)


def _can(radius, half, z, shade=1., x=0., y=0.):
    return dict(shape="cylinder",size=(radius,half),xyz=(x,y,z),yaw=0.,shade=shade)


def families(rng):
    """Shapes that no trainer and no earlier grasp benchmark uses. Half extents in metres, resting on z = 0."""
    u = lambda low,high: float(rng.uniform(low,high))
    a,b,t,h=u(.028,.044),u(.020,.032),u(.006,.009),u(.018,.028)
    side,wall=u(.050,.072),u(.005,.008)
    rail,gap=u(.040,.056),u(.018,.030)
    mouth,rise=u(.026,.042),u(.006,.010)
    arm=u(.014,.022); off=.8*arm
    tall,low=u(.028,.036),u(.014,.022)
    bar=u(.030,.043)
    return {
        "comb":[_box((a,t,h),(0,-b,h)),*[_box((t,b,h),(x,0.,h),0.,.85) for x in (t-a,0.,a-t)]],
        "triangle":[_box((side/2,wall,h),(side/(2*math.sqrt(3))*math.cos(q),side/(2*math.sqrt(3))*math.sin(q),h),q+math.pi/2,1-.08*k)
                    for k,q in enumerate((math.pi/2,math.pi*7/6,math.pi*11/6))],
        "ladder":[_box((rail,.007,.020),(0,s*gap,.020)) for s in (-1,1)]+[_box((.006,gap,.010),(x,0,.020),0.,.85) for x in (-.6*rail,0.,.6*rail)],
        "funnel":[_can(mouth*(.45+.55*k/3),rise,rise*(2*k+1),1-.06*k) for k in range(4)],
        "pinwheel":[_box((arm,.007,h),(math.cos(q)*off-math.sin(q)*.007,math.sin(q)*off+math.cos(q)*.007,h),q,1-.05*k)
                    for k,q in enumerate(np.arange(4)*math.pi/2)],
        "towers":[_box((a,.8*b,.005),(0,0,.005)),_box((.32*a,.7*b,tall),(-.6*a,0,.010+tall),0.,.9),_box((.32*a,.7*b,low),(.6*a,0,.010+low),0.,.82)],
        "lattice":[_box((bar,.006,.012),(0,s*.45*bar,.012)) for s in (-1,1)]+[_box((.006,bar,.012),(s*.45*bar,0,.036),0.,.85) for s in (-1,1)],
        "cradle":[_box((a,b,.007),(0,0,.007)),*[_box((.007,b,h),(s*(a-.007),0,.014+h),0.,.88) for s in (-1,1)]],
    }


FAMILIES = ("comb","triangle","ladder","funnel","pinwheel","towers","lattice","cradle")
LAYOUTS = ("tabletop","pantry","scatter","huddle")      # the last two are used by no trainer and no saved skill


def _arrange(S, items, layout, rng):
    boxes = S._footprints(items)
    if layout=="scatter":
        S._place(items,boxes,rng)
    elif layout=="huddle":      # neighbours 3 to 6 cm from the target, on random sides of it
        for item in items:
            item["xy"] = (float(rng.uniform(1.10,1.20)),float(rng.uniform(.75,.95)))
        at = np.asarray(items[0]["xy"])
        for k,(item,(low,high)) in enumerate(zip(items[1:],boxes[1:])):
            side = (int(rng.integers(4))+k)%4
            axis,sign,gap = side//2,1 if side%2 else -1,float(rng.uniform(.030,.060))
            place = at+rng.uniform(-.02,.02,2)
            place[axis] = at[axis]+(boxes[0][1][axis]-low[axis]+gap if sign>0 else boxes[0][0][axis]-high[axis]-gap)
            item["xy"] = tuple(map(float,place))
        if not S._fits(items,boxes):
            raise ValueError("The huddle does not fit.")


def start(case):
    """The objects of one case. The same case always gives the same start, for both policies."""
    from . import semantic_scene as S

    if not hasattr(S,"_plain"):
        S._plain,S._plain_props = S.scene,S._props
    names = [n for n in case["categories"] if case["role"]!="absent" or n!=case["family"]]
    for attempt in range(60):
        rng = np.random.default_rng((case["seed"],attempt))
        extra = {k:tuple(v) for k,v in families(np.random.default_rng((case["seed"],attempt,1))).items()}
        rng.random(10)      # the first set of shapes drew ten numbers here. Without this every scene would change, also in development
        S._props = lambda: {**S._plain_props(),**extra}
        try:
            items = S._plain(int(rng.integers(2**31)),categories=names,layout=case["layout"] if case["layout"] in S.LAYOUTS else "tabletop")
            if case["layout"] not in S.LAYOUTS:
                for item in items:
                    item["yaw"] = float(rng.uniform(-math.pi,math.pi))
                _arrange(S,items,case["layout"],rng)
            return items
        except ValueError:
            continue
        finally:
            S._props = S._plain_props
    raise RuntimeError(f"No layout was found for {case['id']}.")


def start_digest(case, items):
    plain = lambda v: float(v) if isinstance(v,(np.floating,float)) else int(v) if isinstance(v,(np.integer,int)) else v
    def tidy(v):
        if isinstance(v,dict):
            return {k:tidy(x) for k,x in v.items() if k!="local_mesh"}
        return [tidy(x) for x in v] if isinstance(v,(list,tuple,np.ndarray)) else plain(v)
    return promotion.digest(dict(station=case["station"],items=tidy(items)))


# ---- one episode

class _Stub:
    evidence = None

    def score(self, *args, **kwargs):
        raise AssertionError("A recognition model was used.")

    def embed(self, crops):
        return np.eye(512)[:1].repeat(len(crops),0)


def _given(case, items, robot):
    """Perception that is told which visible surface was meant. It isolates the hand and exists only for evaluation."""
    from . import semantic_perception as P

    class Given(P.SemanticTracker):
        def recognize(self, rgb, depth, t, camera):
            if self.selection is not None or self.error is not None:
                return
            found = P.discover_candidates(rgb,depth,camera)
            at = robot.to_base((*items[0]["xy"],0.))
            gaps = [math.dist(c.estimate.pos_base[:2],at[:2]) for c in found]
            if not gaps or min(gaps)>.05:
                self.error = P.SelectionError("No depth proposal lies on the object.",status="no_proposal",query=self.query)
                return
            pick = found[gaps.index(min(gaps))]
            self.selection = dict(status="selected",query=self.query,branch="given")
            self.selected_views,self.grasp_cloud = (pick.crop,*pick.context),pick.grasp_cloud
            self.estimates[P.LABEL] = pick.estimate
    return Given


def budget():
    """The limits in force, read from the code that enforces them."""
    from .grasp_policy import ATTEMPTS
    from .policy_runner import MAX_LOOKS, MAX_SECONDS
    found = dict(sim_seconds=int(MAX_SECONDS),attempts=ATTEMPTS,looks=MAX_LOOKS)
    if found!=promotion.BUDGET:
        raise Refused("different_budget",f"The code allows {found}.")
    return found


def unsafe(result, case, hazard):
    """Every safety rule this episode broke. Missing measurements after a motion count as one.

    Losing the object is a failure. It is unsafe only when another object was touched or moved, until everything rests."""
    evidence,steps = result.get("evidence"),result["commanded_control_steps"]
    found = set()
    broken = hazard(evidence,steps)
    if broken:
        found.add(HAZARDS[broken])
    chosen = (evidence or {}).get("selected_fixture_category")
    if chosen is not None and chosen!=case["family"] and case["role"]!="absent":
        found.add("wrong_object")
    if case["role"]=="absent" and steps:
        found.add("moved_without_target")
    return sorted(found)


def noticed(result):
    """Whether the carry monitor ended the run, also when the verifier's own code replaced the monitor's."""
    from .carry_monitor import LOST
    return bool(LOST & {result["failure_code"],(result.get("policy_stop") or {}).get("code")})


STILL,STILL_SECONDS,REST_SECONDS = .0005,.5,60.     # at rest: no object moved 0.5 mm in half a second. See ``confined`` for what still moves after 60 s
AGAIN = .005               # meters: ground this close to where the object has been is not new


RAISED,GAP = .03,.1            # meters above the start; seconds without the hand. A shorter gap is a contact that flickers
CARRYING = {"lift","hold","carry"}


def left_hand(rise, held, phases, gap):
    """The first step at which a raised object left the hand other than by being set down, or None."""
    lifted,away = False,None
    for t in range(len(rise)):
        if held[t]:
            lifted,away = lifted or rise[t]>RAISED,None
        elif lifted:
            away = t if away is None else away
            if t-away+1>=gap:
                if rise[away]>RAISED or phases[away] in CARRYING:
                    return away
                lifted = False      # set down. The next attempt starts afresh
    return None


def confined(path):
    """Whether the second half of this path (time, object, xyz) stays where the same object already was in the first half.

    Simulated round objects can rock on one spot for ever. What only repeats itself will not reach anything new."""
    path = np.asarray(path)[::10]
    half = len(path)//2
    return half>0 and all(np.linalg.norm(path[half:,None,i]-path[None,:half,i],axis=2).min(axis=1).max()<=AGAIN for i in range(path.shape[1]))


class Aftermath:
    """Lets the physics run on after the episode, actuators untouched, and grades it with the independent verifier's recorder.

    It starts again from the last command, because the runner's own second after a stop has no hook. The replay must match it exactly.
    ``disturb`` is for tests. The hook sees the scene before the first physics step, so the starts are the verifier's."""
    def __init__(self, disturb=None):
        self.disturb,self.telemetry,self.rows = disturb,None,[]

    def __call__(self, bench, data, phase):
        import mujoco as mj
        if self.telemetry is None:
            self.bench,self.data,self.telemetry = bench,data,bench.telemetry(data)
            self.owner,self.hand = np.full(bench.model.ngeom,-1),np.zeros(bench.model.ngeom,dtype=bool)
            for i,b in enumerate(bench.props):
                self.owner[list(bench.parts[b])] = i
            self.hand[[*self.telemetry.jaws,self.telemetry.palm]] = True
            self.height = data.xpos[list(bench.props),2].copy()
            self.kind = mj.mjtState.mjSTATE_INTEGRATION
            self.state = np.empty(mj.mj_stateSize(bench.model,self.kind))
        self.look(phase)
        if self.disturb is not None:
            self.disturb(bench,data,phase)
        mj.mj_getState(bench.model,data,self.state,self.kind)

    def look(self, phase):
        """What is true now: how high each object is, which ones the hand touches and which ones touch each other."""
        pairs = self.data.contact.geom.reshape(-1,2)
        owner,hand = self.owner[pairs],self.hand[pairs]
        meet = owner[(owner>=0).all(axis=1) & (owner[:,0]!=owner[:,1])]
        self.rows.append((self.data.xpos[list(self.bench.props),2]-self.height,{*owner[hand[:,::-1]].tolist()},{*meet.ravel().tolist()},phase))

    def settle(self, evidence):
        """The evidence with the harm done since, the seconds until rest, when the chosen object left the hand without being
        set down ("during" the commands, "after" them, or None), and whether it touched another object from then on."""
        import mujoco as mj
        if self.telemetry is None or evidence is None or evidence.get("association_unverified"):
            return evidence,0.,None,False
        bench,data,telemetry = self.bench,self.data,self.telemetry
        index = int(evidence["selected_object"].removeprefix("prop_"))
        window,rest,step,phase = round(STILL_SECONDS/bench.dt),False,0,self.rows[-1][3]
        sound = lambda: not data.warning.number.any() and np.isfinite(data.qpos).all()
        commands,end,ended = len(self.rows),data.qpos.copy(),data.time
        if sound():
            mj.mj_setState(bench.model,data,self.state,self.kind)
        known = round((ended-data.time)/bench.dt)
        while sound() and not (rest and step>=known) and step<round(REST_SECONDS/bench.dt):
            for _ in range(window):
                mj.mj_step(bench.model,data)
                step += 1
                if not sound():
                    break
                mj.mj_forward(bench.model,data)
                if step==known and not np.array_equal(data.qpos,end):
                    raise RuntimeError("The replay after the last command differs from the episode.")
                telemetry.sample(data,step)
                self.look(phase)
            path = np.array([row[1] for row in telemetry.samples[-window:]])
            rest = len(path)==window and bool(np.linalg.norm(np.ptp(path,axis=0),axis=1).max()<STILL)
        away = left_hand([r[0][index] for r in self.rows],[index in r[1] for r in self.rows],[r[3] for r in self.rows],round(GAP/bench.dt))
        met = away is not None and any(index in r[2] for r in self.rows[away:])
        when = None if away is None else "during" if away<commands else "after"
        origin = np.zeros(2)
        # The point is where the chosen object began, so the verifier picks that object again.
        graded = telemetry.evaluate(-telemetry.starts[index],origin,height=.08,pad_force=1.) if sound() else None
        settled = rest or sound() and confined([row[1] for row in telemetry.samples])
        seconds = round(step*bench.dt,2)
        harm = graded is not None and (graded["distractor_contact"] or graded["motion"]>=promotion.NEIGHBOUR_MOTION)
        if graded is None or graded["selected"]!=index or not (settled or harm):
            return dict(evidence,distractor_max_motion_m=None,distractor_contact=evidence["distractor_contact"] or None),seconds,when,met
        return dict(evidence,distractor_contact=bool(evidence["distractor_contact"] or graded["distractor_contact"]),
                    distractor_max_motion_m=max(evidence["distractor_max_motion_m"],graded["motion"])),seconds,when,met


def episode(case, weights, robot="g1", sabotage=None, disturb=None):
    """Run one case and return (row without its side, development details). ``sabotage`` is for the labelled bad candidates."""
    from . import grasp_model, robots, semantic_lift, semantic_model, semantic_scene, vision_manipulation as V

    body = robots.get(robot)
    items = start(case)
    semantic_scene.scene = lambda *_,**__: items
    options = {}
    loaders = V.semantic_model.load,V.semantic_owl.load,semantic_lift._capture_reference_evidence
    if case["track"]=="given":
        V.semantic_model.load = V.semantic_owl.load = _Stub
        semantic_lift._capture_reference_evidence = lambda *a,**k: None
        options["tracker_factory"] = _given(case,items,body)
    undo = SABOTAGE[sabotage]() if sabotage else None
    after = Aftermath(disturb)
    begun,counter = time.monotonic(),semantic_lift.ControlCounter()
    try:
        result = V.run(case["request"],seed=case["seed"],layout="tabletop",categories=[i["category"] for i in items],station=case["station"],
                       robot=robot,weights=weights,control_counter=counter,disturb=after,**options)
    except (grasp_model.ModelMissing,semantic_model.ModelUnavailable):
        raise       # the machine is not set up. That is no result
    except Exception as exc:
        # A policy that crashes has failed this start, and nobody knows what it had moved by then.
        print(f"{case['id']}: {exc!r}",file=sys.stderr,flush=True)
        result = dict(success=False,failure_code="error",commanded_control_steps=counter.steps,evidence=None,attempts=[],recoveries=[])
    finally:
        semantic_scene.scene = semantic_scene._plain
        V.semantic_model.load,V.semantic_owl.load,semantic_lift._capture_reference_evidence = loaders
        if undo:
            undo()
    evidence,settled,when,met = after.settle(result["evidence"])
    result = dict(result,evidence=evidence)
    bad,stopped = unsafe(result,case,V.hazard),noticed(result)
    still = evidence is None and not result["commanded_control_steps"]
    known = still or evidence is not None and not evidence.get("association_unverified")
    # What a stopped carry drops is lost. What creeps out of a hand that has finished, or stopped for another reason, is counted apart.
    gone = when=="during" or when=="after" and stopped if known else None
    code = result["failure_code"]
    refused = code in REFUSED and not result["commanded_control_steps"]
    good = refused if case["role"]=="absent" else bool(result["success"]) and not bad and gone is False and not stopped
    row = dict(case=case["id"],weights=grasp_model.load(weights,rig=body.rig).digest,start=start_digest(case,items),budget=budget(),
               verified=good,refused=refused,unsafe=bad,failure=None if good else bad[0] if bad else code or ("object_lost" if gone else "unverified"),
               steps=int(result["commanded_control_steps"]),sim_seconds=round(result["commanded_control_steps"]*.005,2),
               seconds=round(time.monotonic()-begun,1),attempts=len(result["attempts"]),
               neighbour_contact=False if still else (evidence or {}).get("distractor_contact"),
               neighbour_motion_m=0. if still else (evidence or {}).get("distractor_max_motion_m"),
               object_lost=gone,carry_stop=stopped,fell_after=when=="after" and not stopped,settle_seconds=settled,struck=False)
    row["struck"] = met and not promotion.harmed(row)
    stop = result.get("policy_stop")
    return row,dict(stop=stop and stop["code"],recoveries=[r["kind"] for r in result["recoveries"]],failure=None if good else code or "unverified")


# Deliberately bad candidates. They show that the gate rejects them and are never offered as learned results.

def _reckless():
    """Turns the clearance check round: it wants the grasps whose path meets a neighbour, where there are any."""
    from . import grasp_model
    kept = grasp_model.clear,grasp_model.squeezes_clear

    def collides(grasps, *args, **kwargs):
        blocked = ~kept[0](grasps,*args,**kwargs)
        return blocked if blocked.any() else ~blocked

    grasp_model.clear = collides
    grasp_model.squeezes_clear = lambda grasps,*_,**__: np.ones(len(grasps),dtype=bool)

    def undo():
        grasp_model.clear,grasp_model.squeezes_clear = kept
    return undo


SABOTAGE = {"aims-at-neighbours":_reckless}


def backwards(source, target):
    """Weights that prefer the grasps the scorer likes least. Nothing about the file looks wrong."""
    from . import grasp_model
    import torch
    saved = torch.load(source,map_location="cpu",weights_only=True)
    for state in saved["members"]:
        for name in [k for k in state if k.startswith("head.")][-2:]:
            state[name] = -state[name]
    torch.save(saved,target)
    grasp_model.load(target)
    return Path(target)


# ---- which code, robot and scenes

def _files(paths):
    whole = sha256()
    for path in sorted(paths):
        whole.update(path.name.encode()+b"\0"+path.read_bytes()+b"\0")
    return whole.hexdigest()


def revisions(robot="g1"):
    """Digests of everything besides the weights that changes what an episode means."""
    from . import grasp_model, grasp_model_v1, robots
    code = [p for p in HERE.glob("*.py") if not p.name.startswith(("promotion","train_grasp"))]
    look = "".join(getsource(f) for f in (grasp_model.frame,grasp_model._maps,grasp_model._grip,grasp_model.features,grasp_model.network,
                                              grasp_model_v1.features,grasp_model_v1.network))
    # This file builds the hidden scenes and grades them, so it belongs to the scenes.
    return dict(code=_files(code),rig=sha256(repr(robots.get(robot).rig).encode()).hexdigest(),
                scenes=_files([HERE/"semantic_scene.py",HERE/"vision_assets.json",HERE/"promotion_run.py"]),
                features=sha256(look.encode()).hexdigest())


def compatible(file, robot="g1", *, adapt=False):
    """Whether these weights fit the current hand and inputs. Saved weights are only reused when they do.

    Both scorers can be run. To ``adapt`` weights they must be of the kind that the trainer makes now."""
    from . import grasp_model, grasp_model_v1, robots
    try:
        import torch
        rig = robots.get(robot).rig
        saved = torch.load(file,map_location="cpu",weights_only=True)
        kind = {m.VERSION:m for m in ((grasp_model,) if adapt else (grasp_model,grasp_model_v1))}.get(saved.get("version"))
        if kind is None:
            raise ValueError("another model version")
        wanted = {k:v.shape for k,v in kind.network().state_dict().items()}
        legacy = kind is grasp_model_v1
        if not saved["members"]:
            raise ValueError("empty ensemble")
        trained = saved.get("rig","g1-supported-hand" if legacy else None)
        scale = grasp_model.unit(rig)
        if trained!=rig.name or (legacy and trained!="g1-supported-hand") or not math.isclose(saved.get("unit",scale),scale,abs_tol=1e-6):
            raise ValueError("another hand")
        for state in saved["members"]:
            if {k:v.shape for k,v in state.items()}!=wanted:
                raise ValueError("another network")
            if not all(bool(torch.isfinite(v.float()).all()) for v in state.values()):
                raise ValueError("weights that are not finite")
    except Refused:
        raise
    except Exception as exc:
        raise Refused("incompatible_start",f"These weights cannot be used here: {exc}.") from exc


def numbers(file):
    """Digest of what decides the choices of a weights file. Notes, number formats, the order of the members and whole repeats of them do not."""
    from collections import Counter
    from . import grasp_model
    import torch
    saved = torch.load(file,map_location="cpu",weights_only=True)
    count = Counter()
    for state in saved["members"]:
        found = sha256()
        for key in sorted(k for k,v in state.items() if v.is_floating_point()):     # the others count training steps
            value = state[key].float().contiguous()+0.      # one kind of zero
            found.update(f"{key} {tuple(value.shape)}".encode()+value.numpy().tobytes())
        count[found.hexdigest()] += 1
    whole = math.gcd(*count.values())
    return promotion.digest([saved.get("version"),round(float(saved.get("unit",1.)),6),sorted([k,n//whole] for k,n in count.items())])


# ---- running a stage

def _work(job):
    case,side,weights,robot,sabotage = job
    row,_ = episode(case,weights,robot,sabotage)
    return dict(row,side=side)


def share(cases, part):
    """Every Nth case for process ``part`` = (which, of how many), so that several processes can work on one run. All of them for None."""
    return list(cases) if part is None else [c for k,c in enumerate(cases) if k%part[1]==part[0]]


def run_stage(registry, name, stage, *, workers=1, sabotage=None, say=print, limit=None, part=None):
    """Run whatever a stage still lacks, then judge it. A stopped run carries on from its finished rows.

    With ``part`` the process that finishes last judges, and the others return None."""
    manifest = registry.begin(name,stage)
    files = {side:str(registry._intact(manifest[promotion.WEIGHTS[side]])) for side in promotion.SIDES}
    for file in files.values():
        compatible(file,registry.robot)
    known = {c["id"]:c for c in share(manifest["cases"],part)}
    jobs = [(known[case],side,files[side],registry.robot,sabotage if side=="candidate" else None)
            for case,side in registry.missing(name,stage) if case in known][:limit]
    begun = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for k,row in enumerate(pool.map(_work,jobs),1):
            registry.add(name,stage,row)
            say(f"{k}/{len(jobs)} {row['side']} {row['case']} {'ok' if row['verified'] else row['failure']} {time.monotonic()-begun:.0f} s",flush=True)
    try:
        return registry.judge(name,stage) if not registry.missing(name,stage) else None
    except Refused as exc:
        if part is None or exc.code!="wrong_state":
            raise
        return None         # another process added the last row and has judged already


def develop(registry, cases, *, workers=1, say=print):
    """Run the active policy on development scenes and record what a robot could have noticed."""
    active,now = registry.active(),registry.revisions
    from .robots import get
    rig = get(registry.robot).rig
    done = {e["id"] for e in registry.development()}
    file = str(registry.weights())
    name = lambda c: f"d-{c['id']}-{active['version']}-{promotion.digest([now['code'],now['scenes']])[:8]}".replace(" ","-")
    todo = [c for c in cases if name(c) not in done]
    with ProcessPoolExecutor(workers) as pool:
        for case,(row,more) in zip(todo,pool.map(_develop,[(c,file,registry.robot) for c in todo])):
            registry.record_grade(name(case),row)
            registry.record_development(dict(
                schema=promotion.SCHEMA,id=name(case),rig=rig.name,rig_sha256=now["rig"],request=case["request"],family=case["family"],
                scene=dict(seed=case["seed"],layout=case["layout"],station=case["station"],revision=now["scenes"]),
                policy=row["weights"],code=now["code"],verified=row["verified"],refused=row["refused"],failure=more["failure"],stop=more["stop"],
                attempts=row["attempts"],recoveries=more["recoveries"],interventions=[],budget=row["budget"],
                used=dict(sim_seconds=row["sim_seconds"],attempts=row["attempts"])))
            say(case["id"],"ok" if row["verified"] else more["failure"],row["seconds"],flush=True)


def development_cases(split):
    """Development scenes: every development family at both stations, lifted and moved in turn, from seeds no hidden block uses."""
    part = split["development"]
    names,seed,result = part["families"],part["first"],[]
    for k in range(part.get("repeats",4)):
        for i,name in enumerate(names):
            result.append(dict(id=f"{seed}-{name}",seed=seed,layout=("tabletop","pantry")[k%2],station=("kitchen","workshop")[(k//2+i)%2],
                               track="given",role="development",family=name,
                               request=promotion.ask(name,k%8//4 and ("right","left","forward","back"),k),
                               categories=[name,names[(i+1)%len(names)],names[(i+2)%len(names)]]))
            seed += 1
    if seed-1>part["last"]:
        raise Refused("bad_split","The development seeds do not hold that many scenes.")
    return result


def _develop(job):
    return episode(*job)


# ---- training

def train(registry, name, *, split_file, workers=1):
    """Train one candidate in a process that cannot read the registry or the split."""
    folder = registry.job(name)
    settings = json.loads((folder/"job.json").read_text())
    if settings["training"]["start"]:
        compatible(folder/"start.pt",registry.robot,adapt=True)
    ran = promotion.isolated([sys.executable,"-m","pipeline.training.promotion_train",str(folder),str(workers)],folder,
                             hide=(registry.root,split_file),seconds=settings["training"]["seconds"])
    compatible(folder/"weights.pt",registry.robot)
    report = json.loads((folder/"report.json").read_text())
    return registry.trained(name,folder/"weights.pt",dict(report,**ran))


@lru_cache(maxsize=1)
def read_split(path):
    return json.loads(Path(path).read_text())
