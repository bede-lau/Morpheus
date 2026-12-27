#!/usr/bin/env python3
"""Compare grasp policies on the scenes in grasp-split.json, with the correct visible surface supplied.

``--root`` picks the code and ``--weights`` the scorer, so an older commit runs on exactly the same scenes.
Recognition is replaced by the evaluator's answer. The policy still sees only camera frames.
"""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE/"grasp-split.json").read_text())
PLAN.update(adoption_moves=PLAN["adoption"]["moves"],adoption_lifts=PLAN["adoption"]["lifts"])
# Without these the kitchen is drawn with a stand-in background, and nothing says so.
SCAN = ("output/kitchen/mesh-grid.npz","public/samples/rustic-kitchen-500k.spz")
CARRY_LOST = ("carry_lost","carry_unseen","carry_slipping")
NEIGHBOURS = ("red thing","blue thing","green thing","grey thing")
MOVED = .015
DIRECTIONS = ("right","left","forward","back")


def _piece(shape, size, xyz, yaw=0., shade=1.):
    return dict(shape=shape,size=tuple(map(float,size)),xyz=tuple(map(float,xyz)),shade=shade,yaw=float(yaw))


def family(name, rng):
    """Collision parts of one procedural object, resting on z = 0. Sizes are half extents in meters."""
    u = rng.uniform
    if name=="box":
        a,b,h = u(.02,.07),u(.014,.055),u(.013,.06)
        return [_piece("box",(a,b,h),(0,0,h))]
    if name=="cylinder":
        r,h = u(.015,.055),u(.014,.055)
        return [_piece("cylinder",(r,h),(0,0,h))]
    if name=="dome":
        a,b,h = u(.022,.070),u(.020,.055),u(.020,.055)
        foot = .045*h
        return [_piece("ellipsoid",(a,b,h),(0,0,h)),_piece("cylinder",(.29*min(a,b),foot),(0,0,foot))]
    if name=="stack":
        a,b,h,top = u(.025,.065),u(.018,.05),u(.010,.030),u(.010,.030)
        r = u(.35,.9)
        return [_piece("box",(a,b,h),(0,0,h)),_piece("box",(a*r,b*r,top),(0,0,2*h+top),0,.8)]
    if name=="ring":
        r,t,h = u(.024,.052),u(.005,.011),u(.010,.034)
        return [_piece("box",(r*math.tan(math.pi/12),t,h),(r*math.cos(q),r*math.sin(q),h),q+math.pi/2)
                for q in [k*math.tau/12 for k in range(12)]]
    if name=="handle":
        r,h = u(.018,.045),u(.018,.05)
        return [_piece("cylinder",(r,h),(0,0,h)),_piece("box",(.016,.006,.6*h),(r+.010,0,h),0,.8)]
    # Held-out families from here on.
    if name=="ell":
        a,b,t,h = u(.026,.06),u(.024,.05),u(.010,.021),u(.012,.045)
        return [_piece("box",(a,t,h),(0,0,h)),_piece("box",(t,b,h),(a-t,b+t,h),0,.85)]
    if name=="mushroom":
        c,s,h = u(.026,.054),u(.011,.021),u(.014,.030)
        return [_piece("cylinder",(max(s,.62*c),.004),(0,0,.004)),_piece("cylinder",(s,h),(0,0,.008+h),0,.85),
                _piece("ellipsoid",(c,c,.45*c),(0,0,.008+2*h+.3*c))]
    if name=="dumbbell":
        r,d,h = u(.014,.028),u(.034,.052),u(.014,.040)
        return [_piece("cylinder",(r,h),(-d,0,h)),_piece("cylinder",(r,h),(d,0,h)),_piece("box",(d,.4*r,.45*h),(0,0,h),0,.8)]
    if name=="arch":
        a,b,t,h = u(.030,.062),u(.012,.034),u(.007,.013),u(.018,.045)
        return [_piece("box",(t,b,h),(t-a,0,h)),_piece("box",(t,b,h),(a-t,0,h)),_piece("box",(a,b,t),(0,0,2*h+t),0,.85)]
    if name=="star":
        a,t,h = u(.026,.062),u(.007,.015),u(.012,.040)
        return [_piece("box",(a,t,h),(0,0,h),k*math.pi/3,1-.08*k) for k in range(3)]
    if name=="pyramid":
        a,b,h = u(.028,.066),u(.026,.056),u(.006,.014)
        return [_piece("box",(a*(1-.22*k),b*(1-.22*k),h),(0,0,h*(2*k+1)),0,1-.07*k) for k in range(4)]
    if name=="cone":
        r,h = u(.026,.054),u(.006,.012)
        return [_piece("cylinder",(r*(1-.17*k),h),(0,0,h*(2*k+1)),0,1-.05*k) for k in range(5)]
    if name=="tray":
        a,b,h,t = u(.034,.066),u(.028,.062),u(.011,.028),.005
        return [_piece("box",(a,b,.004),(0,0,.004)),_piece("box",(a,t,h),(0,b-t,h),0,.9),_piece("box",(a,t,h),(0,t-b,h),0,.9),
                _piece("box",(t,b,h),(a-t,0,h),0,.85),_piece("box",(t,b,h),(t-a,0,h),0,.85)]
    raise ValueError(name)


def narrowest(parts):
    """Smallest distance between two parallel vertical planes that enclose the shape, in millimetres."""
    import numpy as np
    points = []
    for p in parts:
        if p["shape"]=="box":
            c,s = math.cos(p["yaw"]),math.sin(p["yaw"])
            points += [(p["xyz"][0]+c*x-s*y,p["xyz"][1]+s*x+c*y) for x in (-p["size"][0],p["size"][0]) for y in (-p["size"][1],p["size"][1])]
        else:
            rx,ry = p["size"][0],p["size"][1] if p["shape"]=="ellipsoid" else p["size"][0]
            points += [(p["xyz"][0]+rx*math.cos(q),p["xyz"][1]+ry*math.sin(q)) for q in np.linspace(0,math.tau,48)]
    turn = np.linspace(0,math.pi,180,endpoint=False)
    return float(1000*np.ptp(np.array(points)@np.array((np.cos(turn),np.sin(turn))),axis=0).min())


def jobs(split, limit=None, place=False):
    import numpy as np
    part,rows = PLAN[split],[]
    place = place or part.get("place",False)
    seed = part["first_seed"]
    for kind,names,count in (("family",part["families"],part["scenes_per_family"]),("catalogue",part["catalogue"],part["scenes_per_object"])):
        for name in names:
            for k in range(count):
                rng = np.random.default_rng(seed+11)
                others = [str(n) for n in rng.permutation([n for n in names if n!=name] if kind=="catalogue" else names)]
                rows.append(dict(seed=seed,kind=kind,object=name,others=others[:int(rng.integers(1,4))],
                                 station=part["stations"][k%len(part["stations"])],layout=("tabletop","pantry")[k//3%2],
                                 held=part["held_starts"],place=DIRECTIONS[(k+len(rows)//count)%4] if place else None))
                seed += 1
    return rows[::max(1,len(rows)//limit)][:limit] if limit else rows


def arrange(job, seed, catalogue=None):
    """Items for one start. The shapes belong to the job, everything else to ``seed``."""
    import numpy as np
    from pipeline.training import semantic_scene as S

    rng = np.random.default_rng((seed,job["seed"]))
    names = [job["object"],*job["others"]]
    if job["kind"]=="catalogue":
        while True:
            try:
                items = catalogue(seed,categories=names,layout=job["layout"])
                break
            except ValueError:      # too many triangles for the camera model: use one neighbour fewer, in every start alike
                if len(names)==1:
                    raise
                names.pop()
        for item in items:
            item["yaw"] = float(rng.uniform(-math.pi,math.pi))
    else:
        shapes = np.random.default_rng(job["seed"]+5)
        items = [dict(category="target" if i==0 else NEIGHBOURS[i-1],parts=family(name,shapes),xy=(1.15,.85),
                      yaw=float(rng.uniform(-math.pi,math.pi)),scale=1.,mass=float(rng.uniform(.05,.18)),
                      friction=float(rng.uniform(.7,1.4)),rgba=(*map(float,rng.uniform(.25,.85,3)),1.)) for i,name in enumerate(names)]
    for attempt in range(40):
        try:
            S._place(items,S._footprints(items),rng)
            return items
        except ValueError:
            for item in items:
                item["yaw"] = float(rng.uniform(-math.pi,math.pi))
    raise ValueError("These objects do not fit on the counter.")


class Unused:
    """Stands where the recognition models would be. The correct surface is supplied, so nothing may score one."""
    evidence = None

    def score(self, *args, **kwargs):
        raise AssertionError("The recognition model was used on the given-target track.")

    def embed(self, crops):
        import numpy as np
        from pipeline.training.semantic_model import EMBEDDING_SIZE
        return np.eye(1,EMBEDDING_SIZE).repeat(len(crops),0)


def _setup(root, weights):
    root = str(Path(root).resolve())
    sys.path[:] = [root]+[p for p in sys.path if p!=root]
    if weights:
        os.environ["MORPHEUS_GRASP_MODEL"] = str(Path(weights).resolve())
    from pipeline.training import kitchen_manipulation_physics as K, semantic_lift as L, vision_manipulation as V
    if not V.__file__.startswith(root):
        raise RuntimeError("The wrong code root was imported: "+V.__file__)
    V.semantic_model.load = V.semantic_owl.load = lambda *a,**k: Unused()
    L._capture_reference_evidence = lambda *a,**k: None
    g = PLAN["gallery"]
    K.STATIONS["gallery"] = K.Station("gallery",counter=g["counter"],friction=g["friction"],rgba=g["rgba"],camera=tuple(g["camera"]),kitchen=False)


def run(job):
    from pipeline.training import semantic_perception as P, semantic_scene as S, vision_manipulation as V
    from pipeline.training.kitchen_manipulation_physics import BASE

    if not hasattr(S,"_catalogue_scene"):
        S._catalogue_scene = S.scene
    name = job["object"] if job["kind"]=="catalogue" else "target"
    state = {}

    def scene(seed, **options):
        state["items"] = arrange(job,seed,S._catalogue_scene)
        return state["items"]

    class Given(P.SemanticTracker):
        def recognize(self, rgb, depth, t, camera):
            if self.selection is not None or self.error is not None:
                return
            found = P.discover_candidates(rgb,depth,camera)
            at = state["items"][0]["xy"]
            gaps = [math.hypot(BASE[0]-c.estimate.pos_base[0]-at[0],BASE[1]-c.estimate.pos_base[1]-at[1]) for c in found]
            if not gaps or min(gaps)>.05:
                self.error = P.SelectionError("No depth proposal lies on the object.",status="no_proposal",query=self.query)
                return
            pick = found[gaps.index(min(gaps))]
            self.selection = dict(status="selected",query=self.query,branch="given")
            self.selected_views,self.grasp_cloud = (pick.crop,*pick.context),pick.grasp_cloud
            self.estimates[P.LABEL] = pick.estimate

    S.scene = scene
    task = "Pick up the "+name if job["place"] is None else f"Move the {name} {'to the ' if job['place'] in ('left','right') else ''}{job['place']}"
    common = dict(seed=job["seed"],layout=job["layout"],station=job["station"],tracker_factory=Given)
    start = time.time()

    def brief(r):
        e = r.get("evidence") or {}
        return dict(success=bool(r["success"]),code=r["failure_code"],contact=bool(e.get("distractor_contact")),
                    motion=round(float(e.get("distractor_max_motion_m") or 0.),4),lift=e.get("lift_height_max"),
                    steps=r["commanded_control_steps"],attempts=r["attempts"],recoveries=r["recoveries"])

    try:
        first = V.run(task,**common)
        row = brief(first)
        row["held_out"] = [brief(V.run(task,skill=first,pose_seed=s,**common)) for s in job["held"]] if first["success"] else []
    finally:        # An error in the code under test stops the whole run. It is not a failed grasp.
        S.scene = S._catalogue_scene
    width = narrowest(state["items"][0]["parts"])*state["items"][0]["scale"] if state.get("items") else None
    return dict({k:v for k,v in job.items() if k!="held"},**row,width_mm=width,seconds=round(time.time()-start,1))


def three(row):
    return bool(row["success"] and len(row["held_out"])==3 and all(h["success"] for h in row["held_out"]))


def disturbed(row):
    """Episodes of this scene that touched a neighbour or moved one."""
    return sum(e["contact"] or e["motion"]>=MOVED for e in (row,*row["held_out"]))


def _statistics():
    spec = importlib.util.spec_from_file_location("benchmark_manipulation",HERE/"benchmark-manipulation.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.wilson,module.mcnemar


def summarize(rows):
    wilson,_ = _statistics()

    def line(q):
        n,k,t = len(q),sum(r["success"] for r in q),sum(map(three,q))
        return dict(scenes=n,lifts=k,three_of_three=t)

    n = len(rows)
    whole = line(rows)
    held = [h for r in rows for h in r["held_out"]]
    out = dict(whole,lifts_interval=wilson(whole["lifts"],n),three_interval=wilson(whole["three_of_three"],n),
               episodes=n+len(held),neighbour_disturbed=sum(map(disturbed,rows)),
               failures=dict(Counter(r["code"] for r in rows if not r["success"]).most_common()),
               held_failures=dict(Counter(h["code"] for h in held if not h["success"]).most_common()),
               seconds=round(sum(r["seconds"] for r in rows)))
    for key in ("kind","object","station"):
        out["by_"+key] = {v:list(line([r for r in rows if r[key]==v]).values()) for v in dict.fromkeys(r[key] for r in rows)}
    fits = lambda r: "unknown" if r["width_mm"] is None else "fits the opening" if r["width_mm"]<100 else "wider than 100 mm"
    out["by_width"] = {v:list(line([r for r in rows if fits(r)==v]).values()) for v in dict.fromkeys(map(fits,rows))}
    return out


def compare(a, b):
    """Paired differences on the scenes both runs finished. ``gained`` counts scenes only the second run solved."""
    _,mcnemar = _statistics()
    a,b = ({r["seed"]:r for r in rows} for rows in (a,b))
    both = sorted(a.keys()&b.keys())
    out = dict(scenes=len(both))
    for name,good in (("lifts",lambda r:r["success"]),("three_of_three",three),("undisturbed",lambda r:not disturbed(r))):
        gained = [s for s in both if good(b[s]) and not good(a[s])]
        lost = [s for s in both if good(a[s]) and not good(b[s])]
        out[name] = dict(gained=len(gained),lost=len(lost),p=round(mcnemar(len(gained),len(lost)),5),lost_seeds=lost)
    return out


def adopt(old_moves, new_moves, old_lifts, new_lifts):
    """The rule in grasp-split.json under 'adoption'. Raises if a scene is missing or was run by one policy only."""
    _,mcnemar = _statistics()
    moves,lifts = jobs("adoption_moves"),jobs("adoption_lifts")+jobs("held_out")
    sets = []
    for rows,wanted in ((old_moves,moves),(new_moves,moves),(old_lifts,lifts),(new_lifts,lifts)):
        if sorted(r["seed"] for r in rows)!=sorted(j["seed"] for j in wanted):
            raise ValueError(f"{len(rows)} rows do not match the {len(wanted)} planned scenes, one each.")
        sets.append({r["seed"]:r for r in rows})
    change = lambda a,b: (sum(b[s]["success"]>a[s]["success"] for s in a),sum(b[s]["success"]<a[s]["success"] for s in a))
    gained,lost = change(*sets[:2])
    p = mcnemar(gained,lost)
    up,down = change(*sets[2:])
    # Agresti and Min: half a scene more in each of the four cells keeps the bound honest when few scenes differ.
    n,b,c = len(lifts)+2,up+.5,down+.5
    bound = (b-c)/n-1.645*math.sqrt(b+c-(b-c)**2/n)/n
    old,new = [*sets[0].values(),*sets[2].values()],[*sets[1].values(),*sets[3].values()]
    hit = [sum(disturbed(r)>0 for r in rows) for rows in (old,new)]
    dropped = [sum(r["code"] in CARRY_LOST for r in rows) for rows in (old,new)]
    met = dict(moves=gained-lost>=20 and p<.05,lifts=bound>-.05,neighbours=hit[1]<=hit[0],lost_carries=dropped[1]<=dropped[0])
    return dict(adopt=all(met.values()),met=met,moves=dict(gained=gained,lost=lost,p=round(p,5)),
                lifts=dict(gained=up,lost=down,lower_bound=round(bound,4)),neighbours=hit,lost_carries=dropped)


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def finished(work, todo, workers, stall, deadline, setup=None, args=(), each=25):
    """Yield results as they finish. Raises TimeoutError when no job ends for ``stall`` seconds or at ``deadline``.

    Workers are replaced after ``each`` jobs by starting a new pool. max_tasks_per_child hangs for ever on Python 3.12
    once every worker has retired.
    """
    for k in range(0,len(todo),each*workers):
        pool = ProcessPoolExecutor(workers,initializer=setup,initargs=args)
        try:
            left = {pool.submit(work,job) for job in todo[k:k+each*workers]}
            while left:
                done,left = wait(left,timeout=max(0.,min(stall,deadline-time.time())),return_when=FIRST_COMPLETED)
                if not done:
                    raise TimeoutError(f"{len(left)} jobs of this batch did not finish in time. Finished scenes are saved; run again to go on.")
                for f in done:
                    yield f.result()
        except BaseException:
            for process in list((pool._processes or {}).values()):
                process.kill()
            raise
        finally:
            pool.shutdown(cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("development","check","held_out","adoption_moves","adoption_lifts"),default="development")
    parser.add_argument("--root",type=Path,default=HERE.parent,help="Code to evaluate")
    parser.add_argument("--weights",type=Path,help="Scorer to evaluate; the root's own by default")
    parser.add_argument("--place",action="store_true",help="Ask for a move instead of a lift")
    parser.add_argument("--limit",type=int)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--stall",type=float,default=300,help="Stop when no scene finishes for this many seconds")
    parser.add_argument("--minutes",type=float,default=60,help="Stop after this long; the finished scenes stay")
    parser.add_argument("--out",type=Path,help="JSON lines file; finished scenes are kept on restart")
    parser.add_argument("--compare",type=Path,nargs=2,metavar=("BEFORE","AFTER"),help="Only compare two finished files")
    parser.add_argument("--adopt",type=Path,nargs=4,metavar=("OLD_MOVES","NEW_MOVES","OLD_LIFTS","NEW_LIFTS"),
                        help="Only apply the adoption rule. The lift files hold the scenes of adoption_lifts and held_out")
    args = parser.parse_args()
    if args.adopt:
        print(json.dumps(adopt(*map(_read,args.adopt)),indent=1))
        return
    if args.compare:
        print(json.dumps(compare(*map(_read,args.compare)),indent=1))
        return
    if args.out is None:
        parser.error("--out is required")
    if PLAN[args.split].get("replaced"):
        parser.error(f"Do not run {args.split}. Replaced {PLAN[args.split]['replaced']}.")
    missing = [name for name in SCAN if not (args.root/name).is_file()]
    if missing:
        parser.error(f"{args.root} has no {' and no '.join(missing)}. The kitchen would get a stand-in background.")
    rows = _read(args.out)
    done = {r["seed"] for r in rows}
    todo = [j for j in jobs(args.split,args.limit,args.place) if j["seed"] not in done]
    with args.out.open("a") as stream:
        for row in finished(run,todo,args.workers,args.stall,time.time()+60*args.minutes,_setup,(args.root,args.weights)):
            rows.append(row)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
    print(json.dumps(summarize(rows),indent=1))


if __name__=="__main__":
    main()
