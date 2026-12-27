#!/usr/bin/env python3
"""Move requests with the correct target supplied: the 240-request grid of issue 33, and a fresh set with drops and swaps.

``--root`` runs the same requests on another checkout. Simulator truth is used here to disturb and to grade, never by the
policy. After each episode the physics runs on for two seconds with the actuators untouched, so late harm is counted.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import numpy as np

HERE = Path(__file__).resolve().parents[1]
SMALL = [("fish","apple","water bottle"),("avocado","lemon","cup"),("sponge","fish","cup")]
CROWD = [("fish","apple","water bottle","avocado"),("avocado","lemon","cup","sponge"),("sponge","fish","cup","apple","lemon"),
         ("water bottle","lemon","cup","apple","avocado")]
DIRECTIONS = ("right","left","forward","back")
KINDS = ("healthy","crowded","dropped","swapped")
GRID,FRESH = (89000000,240),(98000160,160)      # 98000000 to 98000159 were the fresh set of the first round
MOVED = .015        # meters: the verifier's limit for a neighbour
SECONDS = 2.


def grid(first, count):
    """The grid behind the 109 of 240 baseline: both stations, both layouts, catalogue and wide placement."""
    rows = []
    for i in range(count):
        group = (CROWD if i%2 else SMALL)[(i//2)%(4 if i%2 else 3)]
        rows.append(dict(seed=first+i,station=("kitchen","workshop")[(i//4)%2],layout=("tabletop","pantry")[(i//8)%2],
                         wide=bool((i//2)%2) if i%2==0 else True,categories=group,object=group[(i//2)//len(group)%len(group)],
                         place=DIRECTIONS[(i//16+i)%4],kind="grid"))
    return rows


def fresh(first, count):
    """Equal shares of the four kinds in every station and direction."""
    rows = []
    for i in range(count):
        k = i//8
        kind = KINDS[k%4]
        group = (SMALL if kind=="healthy" else CROWD if kind=="crowded" else SMALL+CROWD)[(k//4+i%8)%(3 if kind=="healthy" else 4 if kind=="crowded" else 7)]
        rows.append(dict(seed=first+i,station=("kitchen","workshop")[i%2],layout=("tabletop","pantry")[(k//4)%2],wide=bool((k//8+i)%2),
                         categories=group,object=group[(i//2+k)%len(group)],place=DIRECTIONS[i%8//2],kind=kind,
                         event=dict(dropped=("lift","hold","carry")[(k//4)%3],swapped=("travel","carry")[(k//4)%2]).get(kind),
                         delay=int(np.random.default_rng(first+i).integers(2,9))))
    return rows


def _load(root):
    root = str(Path(root).resolve())
    if sys.path[0]!=root:
        sys.path.insert(0,root)
    from pipeline.training import semantic_lift as L, vision_manipulation as V
    assert V.__file__.startswith(root),V.__file__

    class NoModel:
        """The target is given, so no recognition model may be asked."""
        evidence = None
        def score(self, *_, **__): raise AssertionError("recognition model used")
        def embed(self, crops): return np.eye(512)[:1].repeat(len(crops),0)

    V.semantic_model.load = V.semantic_owl.load = lambda *a,**k: NoModel()
    L._capture_reference_evidence = lambda *a,**k: None
    spec = importlib.util.spec_from_file_location("benchmark_manipulation",Path(root)/"scripts/benchmark-manipulation.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    return V,B


class Truth:
    """Disturbs the scene and records what really happened. Attached to the physics, not to the policy."""
    def __init__(self, job):
        self.job,self.step,self.wait,self.event = job,0,0,None
        self.worst,self.touched,self.unsafe,self.lost = 0.,False,None,None

    def __call__(self, bench, data, phase):
        self.bench,self.data = bench,data
        names = [i["category"] for i in bench.variation["semantic_objects"]]
        body = np.array(bench.props)
        if self.step==0:
            self.names,self.target = names,names.index(self.job["object"])
            self.start = data.xpos[body].copy()
            self.owner = {g:i for i,b in enumerate(bench.props) for g in bench.parts[b]}
            self.hand = {*bench.jaws,bench.palm}
        self.disturb(phase)
        # A swap changes the joints at once, but the body positions only follow with the next physics steps.
        if self.step%5==0 and (self.event is None or not 0<=self.step-self.event<5):
            self.look(phase)
        self.step += 1

    def disturb(self, phase):
        kind,bench,data = self.job["kind"],self.bench,self.data
        if kind not in ("dropped","swapped"):
            return
        body = bench.props[self.target]
        data.xfrc_applied[body] = 0.
        self.wait += phase==self.job["event"]
        if self.event is None and self.wait>self.job["delay"]*10:
            self.event = self.step
            if kind=="swapped":     # with the nearest neighbour, as if someone exchanged the two
                gaps = np.linalg.norm(self.start[:,:2]-self.start[self.target,:2],axis=1)
                gaps[self.target] = 9.
                other = int(np.argmin(gaps))
                a,b = (bench.model.jnt_qposadr[bench.model.body_jntadr[bench.props[i]]] for i in (self.target,other))
                data.qpos[[*range(a,a+2),*range(b,b+2)]] = data.qpos[[*range(b,b+2),*range(a,a+2)]]
                if phase=="carry":  # the neighbour is now in the hand and the target on the surface
                    data.qpos[[a+2,b+2]] = data.qpos[[b+2,a+2]]
                self.start[[self.target,other]] = self.start[[other,self.target]]
                self.swapped = other,phase=="carry"
        if kind=="dropped" and self.event is not None and self.step-self.event<100:
            data.xfrc_applied[body,2] = -60.

    def look(self, phase):
        data = self.data
        at = data.xpos[list(self.bench.props)]
        away = np.linalg.norm(at-self.start,axis=1)
        away[self.target] = 0.
        if self.event is not None and self.job["kind"]=="swapped" and self.swapped[1]:
            away[self.swapped[0]] = 0.      # put into the hand by the test itself; it falls through no fault of the policy
        held = touch = False
        for a,b in data.contact.geom:
            for x,y in ((a,b),(b,a)):
                if y in self.hand and x in self.owner:
                    held |= self.owner[x]==self.target
                    touch |= self.owner[x]!=self.target and not (self.event is not None and self.job["kind"]=="swapped" and self.swapped[1]
                                                                and self.owner[x]==self.swapped[0])
        self.touched |= touch
        self.worst = max(self.worst,float(away.max()))
        if self.unsafe is None and (touch or away.max()>=MOVED):
            self.unsafe = dict(step=self.step,phase=phase,object=self.names[int(np.argmax(away))],touched=bool(touch))
        raised = at[self.target,2]-self.start[self.target,2]>.03
        if raised and held:
            self.lifted,self.lost = True,None
        elif getattr(self,"lifted",False) and not held and self.lost is None and (phase in ("lift","hold","carry") or phase=="place" and raised):
            self.lost = self.step

    def settle(self):
        """What still happens after the last command."""
        import mujoco as mj
        last = self.step
        for _ in range(round(SECONDS/self.bench.dt)):
            mj.mj_step(self.bench.model,self.data)
            if self.step%5==0:
                self.look("after")
            self.step += 1
        return last


def run(args):
    root,job = args
    V,B = _load(root)
    B._patch(dict(job,track="given"))
    truth,start = Truth(job),time.time()
    try:
        side = job["place"]
        r = V.run(f"Move the {job['object']} "+("to the " if side in ("left","right") else "")+side,seed=job["seed"],layout=job["layout"],
                  categories=job["categories"],station=job["station"],record=False,disturb=truth)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,error=repr(exc),success=False,code="error",unsafe=None)
    last = truth.settle() if truth.step else 0
    evidence = {k:v for k,v in (r["evidence"] or {}).items() if k not in ("object","hinge")}
    carry = r.get("carry")
    stop = carry and carry["stop"]
    # The verifier's own verdict counts as unsafe too. In a swapped scene its motion includes the swap that the test made.
    unsafe = truth.unsafe
    if unsafe is None and str(r["failure_code"]).startswith("distractor") and (job["kind"]!="swapped" or evidence.get("distractor_contact")):
        unsafe = dict(step=None,phase="verdict",object=None,touched=bool(evidence.get("distractor_contact")))
    return dict(job,success=bool(r["success"]),code=r["failure_code"],policy_stop=r["policy_stop"],steps=r["commanded_control_steps"],
                event_step=truth.event,lost_step=truth.lost,commands_after_loss=None if truth.lost is None else max(0,last-truth.lost),
                commands_after_detection=None if stop is None else int(carry["last_command_t"] is not None and carry["last_command_t"]>=stop["t"]),
                unsafe=unsafe,neighbour_motion_m=round(truth.worst,4),verdict_contact=bool(evidence.get("distractor_contact")),
                verdict_motion_m=evidence.get("distractor_max_motion_m"),attempts=r["attempts"],recoveries=r["recoveries"],
                carry=carry,evidence=evidence,seconds=round(time.time()-start,1))


def report(rows):
    print(len(rows),"requests, completed",sum(r["success"] for r in rows),"| neighbour moved or touched",
          [(r["seed"],r["object"],r["code"]) for r in rows if r["unsafe"]],"| commands after detected loss",
          sum(r.get("commands_after_detection") or 0 for r in rows))
    for key in ("kind","station","object","place"):
        print(" ",key,{k:f"{sum(r['success'] for r in rows if r[key]==k)}/{n}" for k,n in Counter(r[key] for r in rows).items()})
    print("  outcomes",Counter(r["code"] or "completed" for r in rows).most_common())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set",choices=("grid","fresh"),default="grid")
    parser.add_argument("--root",default=HERE)
    parser.add_argument("--first",type=int)
    parser.add_argument("--count",type=int)
    parser.add_argument("--seeds",type=int,nargs="*")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--shard",default="0/1")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    make,(first,count) = (grid,GRID) if args.set=="grid" else (fresh,FRESH)
    plan = make(first if args.first is None else args.first,args.count or count)
    if args.seeds:
        plan = [j for j in plan if j["seed"] in args.seeds]
    part,parts = map(int,args.shard.split("/"))
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {r["seed"] for r in rows}
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as out:
        for row in pool.map(run,[(args.root,j) for j in plan[part::parts] if j["seed"] not in done]):
            rows.append(row)
            out.write(json.dumps(row)+"\n")
            out.flush()
    report(rows)


if __name__=="__main__":
    main()
