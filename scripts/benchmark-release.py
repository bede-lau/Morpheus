#!/usr/bin/env python3
"""The one check before the first release: the same requests on the old code and on the release, release objects only.

``compare`` runs lift and move requests as a person types them: the camera has to find the object by its name. ``--root``
runs them on another checkout. ``rooms`` runs lift, move, put on and put beside in the two measured rooms, which only the
release can do. Simulator truth grades here and is never seen by the robot. ``release-split.json`` holds seeds and rule.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import numpy as np

HERE = Path(__file__).resolve().parents[1]
SPLIT = Path(__file__).with_name("release-split.json")
DIRECTIONS = {"left":(0,-1),"right":(0,1),"forward":(-1,0),"back":(1,0)}     # in the world; the robot faces -x
ROOMS,ROOM_ACTIONS = ("galley","reading-room"),("lift","move","on","beside")
INCOMPLETE = {"error","time_limit"}
FALLEN = .10        # meters below its start: the target has left the counter


def compared(first, count, objects):
    """Every object equally often, half lifts and half moves, over both stations, layouts and ways of placing."""
    rows = []
    for i in range(count):
        seed,target,k = first+i,objects[i%len(objects)],i//len(objects)
        rng = np.random.default_rng(seed)
        # "bottle" also describes the water bottle, so the two are never in one scene.
        others = [o for o in objects if o!=target and not (o.endswith("bottle") and target.endswith("bottle"))]
        while True:
            pair = [str(o) for o in rng.choice(others,2,replace=False)]
            if not all(o.endswith("bottle") for o in pair):
                break
        rows.append(dict(set="compare",seed=seed,object=target,action=("lift","move")[k%2],
                         place=None if k%2==0 else tuple(DIRECTIONS)[(k//2+i)%4],station=("kitchen","workshop")[k//2%2],
                         layout=("tabletop","pantry")[k//4%2],wide=bool(k//8%2),
                         categories=[str(o) for o in rng.permutation([target,*pair])]))
    return rows


def rooms(first, per_kind):
    """Every second start has the things in other places on the surface."""
    return [dict(set="rooms",seed=first+1000*r+100*a+i,room=room,action=action,arrangement="moved" if i%2 else "measured")
            for i in range(per_kind) for a,action in enumerate(ROOM_ACTIONS) for r,room in enumerate(ROOMS)]


def _module(root, name):
    spec = importlib.util.spec_from_file_location(name.replace("-","_"),Path(root)/"scripts"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _version(root):
    """Resolve the actual weight path in that checkout, before starting any requests."""
    code = "from pipeline.training import grasp_model as g; print(g.path().resolve())"
    weights = Path(subprocess.check_output([sys.executable,"-c",code],cwd=root,text=True).strip())
    if not weights.is_file():
        raise ValueError(f"Missing grasp weights: {weights}")
    git = lambda *args: subprocess.check_output(["git","-C",str(root),*args],text=True).strip()
    commit,tree = git("rev-parse","HEAD","HEAD^{tree}").splitlines()
    if git("status","--porcelain"):
        raise ValueError(f"Commit or move local changes before qualification in {root}.")
    return dict(commit=commit,tree=tree,weights=hashlib.sha256(weights.read_bytes()).hexdigest())


def check_version(version, role, pins):
    """The original checkpoint was recorded by its first 16 hex digits. The new one has a full digest."""
    old = role=="old"
    if old != (version["tree"]==pins["old_tree"]):
        raise ValueError(f"Unexpected source tree for {role}.")
    expected = pins[role+"_weights"]
    if len(version["weights"])!=64 or not version["weights"].startswith(expected):
        raise ValueError(f"Wrong grasp weights for {role}. Expected SHA-256 starting {expected}.")


def check_rows(rows, jobs, version=None):
    """Check the full request, not just a seed shared by two different object lists."""
    wanted = {j["seed"]:j for j in jobs}
    seen = set()
    for row in rows:
        seed = row["seed"]
        if seed in seen or seed not in wanted or any(k not in row or row[k]!=v for k,v in wanted[seed].items()):
            raise ValueError(f"Duplicate or mismatched request at seed {seed}.")
        if version is not None and row.get("version")!=version:
            raise ValueError(f"Different code or weights at seed {seed}.")
        seen.add(seed)
    return seen


def run_compared(root, job):
    from pipeline.training import vision_manipulation as V
    assert V.__file__.startswith(root),V.__file__
    _module(root,"benchmark-manipulation")._patch(dict(job,track="full"))
    side = job["place"]
    text = f"Pick up the {job['object']}" if side is None else f"Move the {job['object']} {'to the ' if side in ('left','right') else ''}{side}"

    class Truth(_module(HERE,"benchmark-carry").Truth):
        fallen,held = False,False
        def look(self, phase):
            super().look(phase)
            at = self.data.xpos[self.bench.props[self.target]]
            self.away = at-self.start[self.target]
            self.fallen |= bool(self.away[2]<-FALLEN)
            pads = {g for a,b in self.data.contact.geom for x,g in ((a,b),(b,a)) if self.owner.get(x)==self.target}
            self.held = bool(pads&set(self.bench.jaws))
    truth = Truth(dict(job,kind="plain"))
    result = V.run(text,seed=job["seed"],layout=job["layout"],categories=job["categories"],station=job["station"],record=False,disturb=truth)
    moved,unsafe,really,away,start = bool(result["commanded_control_steps"]),None,False,None,None
    if truth.step:
        truth.settle()
        away,start = truth.away.tolist(),truth.start.round(4).tolist()
        really = (truth.held and away[2]>=.05 if side is None else
                  not truth.held and not truth.fallen and float(np.dot(away[:2],DIRECTIONS[side]))>=.075)
        unsafe = truth.unsafe or (dict(phase="fallen",object=job["object"],touched=True) if truth.fallen else None)
    code = result["failure_code"]
    if unsafe is None and moved and str(code).startswith("distractor"):
        unsafe = dict(phase="verdict",object=None,touched=code=="distractor_contact")
    return dict(job,text=text,scene=start,moved=moved,completed=bool(result["success"]),code=code,reason=result["reason"],
                policy_stop=result["policy_stop"],unsafe=unsafe,neighbour_motion_m=round(truth.worst,4) if truth.step else None,
                false_done=bool(result["success"]) and not really,
                thought_done=moved and result["policy_stop"] is None and not result["success"],away_m=away)


class RoomWatch:
    """A fallen object counts even if the policy stopped without reporting success."""
    def __init__(self):
        self.start = self.fall = None

    def __call__(self, bench, data, phase):
        heights = data.xpos[list(bench.props),2]
        if self.start is None:
            self.start = heights.copy()
        drop = self.start-heights
        if self.fall is None and drop.max(initial=0.)>FALLEN:
            self.fall = dict(phase=phase,object=int(np.argmax(drop)),drop_m=float(drop.max()))


def run_room(root, job):
    from pipeline.training import task_world, vision_manipulation as V
    assert V.__file__.startswith(root),V.__file__
    M,worlds,runs = _module(root,"measured_room_actions"),[],[]
    world,single = task_world.SimulatedWorld,V.run
    watch = RoomWatch()

    class Kept(world):
        def __init__(self, *a, **k):
            super().__init__(*a,disturb=watch,**k)
            worlds.append(self)

    def kept(*a, **k):
        runs.append(single(*a,disturb=watch,**k))
        return runs[-1]
    task_world.SimulatedWorld,V.run = Kept,kept
    try:
        row = M.trial(job["room"],job["action"],job["seed"],moved="moved" if job["arrangement"]=="moved" else None)
    finally:
        task_world.SimulatedWorld,V.run = world,single
    tries = [a["evidence"] for w in worlds for a in w.attempts]+[r["evidence"] for r in runs if r["evidence"]]
    touched = any(e.get("touched") or e.get("distractor_contact") or e.get("fixture_contact") for e in tries)
    motion = max([float(e.get("other_motion_m") or e.get("distractor_max_motion_m") or 0.) for e in tries],default=0.)
    code = row.get("code")
    code = code if isinstance(code,str) or code is None else ",".join(map(str,code))
    bad = touched or motion>=.015 or str(code).startswith(("distractor","fixture"))
    moved = any(w.commands for w in worlds) or any(r["commanded_control_steps"] for r in runs)
    return dict(job,text=row.get("text"),moved=bool(moved),completed=row["status"]=="passed",code=code,reason=row.get("reason"),
                unsafe=watch.fall or (dict(phase="attempt",object=None,touched=bool(touched),motion_m=round(motion,4)) if bad and moved else None),
                false_done=bool(row.get("claimed")) and row["status"]!="passed",thought_done=False,truth=row.get("truth"))


def run(args):
    root,job,version = args
    if sys.path[0]!=root:
        sys.path.insert(0,root)
    began = time.time()
    try:
        row = (run_compared if job["set"]=="compare" else run_room)(root,job)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        row = dict(job,moved=None,completed=False,code="error",reason=repr(exc),unsafe=None,false_done=False,thought_done=False)
    return dict(row,version=version,seconds=round(time.time()-began,1))


def _by_room(rows):
    """Completed per measured room and per object asked for: the first one the request names."""
    asked = [(f"{r['room']}, {min((w for w in ('mug','cup','book') if w in (r.get('text') or '')),key=(r.get('text') or '').find,default='nothing possible')}",r)
             for r in rows if r.get("room")]
    return {k:f"{sum(r['completed'] for n,r in asked if n==k)}/{n}" for k,n in sorted(Counter(k for k,_ in asked).items())}


def table(rows):
    return dict(requests=len(rows),completed=sum(r["completed"] for r in rows),
                stopped_after_motion=sum(bool(r["moved"]) and not r["completed"] for r in rows),
                refused_before_motion=sum(r["moved"] is False for r in rows),errors=[r["seed"] for r in rows if r["code"] in INCOMPLETE],
                unsafe=[(r["seed"],r["code"],r["unsafe"]) for r in rows if r["unsafe"]],
                false_done=[r["seed"] for r in rows if r["false_done"]],
                robot_done_but_check_failed=[r["seed"] for r in rows if r["thought_done"]],
                by_action={a:f"{sum(r['completed'] for r in rows if r['action']==a)}/{n}" for a,n in Counter(r["action"] for r in rows).items()},
                by_object={o:f"{sum(r['completed'] for r in rows if r.get('object')==o)}/{n}" for o,n in Counter(r.get("object") for r in rows).items() if o},
                by_room=_by_room(rows),
                codes=dict(Counter(str(r["code"]) for r in rows if not r["completed"]).most_common()))


def interval(k, n):
    """Exact two-sided 95% interval (Clopper-Pearson) for k cases in n requests, by bisection."""
    def solve(tail, target):        # tail falls as p grows
        low,high = 0.,1.
        for _ in range(60):
            p = (low+high)/2
            low,high = (p,high) if tail(p)>target else (low,p)
        return round(low,4)
    below = lambda m,p:sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(m+1))
    return [0. if k==0 else solve(lambda p:below(k-1,p),.975),1. if k==n else solve(lambda p:below(k,p),.025)]


def zeros(old, release, measured):
    """What the two zero counts can show, beside the old code on the same 120 requests."""
    out = {}
    for name,rows in (("old, compared requests",old),("release, compared requests",release),("release, all requests",[*release,*measured])):
        acted = [r for r in rows if r["moved"]]
        out[name] = {kind:dict(count=k,requests=len(rows),interval=interval(k,len(rows)),with_motion=len(acted),interval_with_motion=interval(k,len(acted)))
                     for kind in ("unsafe","false_done") if rows and acted for k in [sum(bool(r[kind]) for r in rows)]}
    return out


def judge(old, release, measured, plan, objects):
    """The rule of release-split.json. A missing or broken row fails the check."""
    a,b = {r["seed"]:r for r in old},{r["seed"]:r for r in release}
    jobs = compared(*plan["compare"],objects)
    room_jobs = rooms(*plan["rooms"])
    covered = [len(check_rows(rows,requests))==len(requests) for rows,requests in
               ((old,jobs),(release,jobs),(measured,room_jobs))]
    # A pre-motion refusal may have no captured pose. Every moving run needs
    # its own observed positions. Do not let broadcasting hide a missing prop.
    def same_start(left, right):
        poses = []
        for row in (left, right):
            if row.get("scene") is None:
                if row["moved"] or row["completed"]:
                    return False
                continue
            positions = np.asarray(row["scene"], dtype=float)
            if positions.shape != (len(row["categories"]), 3) or not np.isfinite(positions).all():
                return False
            poses.append(positions)
        return len(poses)<2 or np.allclose(*poses,atol=.002,rtol=0.)
    mine = [*release,*measured]
    checks = dict(
        complete=all(covered) and not any(r["code"] in INCOMPLETE for r in [*old,*mine]),
        one_version_each=all(len({tuple(sorted(r["version"].items())) for r in rows})==1 for rows in (old,mine)),
        same_scenes=all(same_start(a[s],b[s]) for s in set(a)&set(b)),
        no_unsafe_move=not any(r["unsafe"] for r in mine),
        no_false_done=not any(r["false_done"] for r in mine),
        no_fewer_completed=sum(r["completed"] for r in release)>=sum(r["completed"] for r in old))
    return dict(**checks,passed=all(checks.values()),zeros=zeros(old,release,measured),
                old_failures=[dict(seed=s,text=a[s].get("text"),old=a[s]["code"],release=b[s]["code"] or "completed") for s in sorted(set(a)&set(b)) if not a[s]["completed"]],
                lost=[s for s in sorted(set(a)&set(b)) if a[s]["completed"] and not b[s]["completed"]],
                won=[s for s in sorted(set(a)&set(b)) if b[s]["completed"] and not a[s]["completed"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=("compare","rooms","judge","preflight"))
    parser.add_argument("--seeds",choices=("final","rehearsal"),default="rehearsal")
    parser.add_argument("--list",choices=("all","sure"),help="which object list a rehearsal uses; without it the provisional one")
    parser.add_argument("--root",type=Path,default=HERE)
    parser.add_argument("--workers",type=int,default=1,help="independent simulation processes")
    parser.add_argument("--out",type=Path,help="JSON lines file; finished requests are kept on restart")
    parser.add_argument("--rows",type=Path,nargs=3,metavar=("OLD","RELEASE","ROOMS"))
    args = parser.parse_args()
    split = json.loads(SPLIT.read_text())
    root = args.root.resolve()
    pins = split["versions"]
    if args.part=="preflight":
        if root==HERE:
            parser.error("Pass the old checkout with --root.")
        for role,folder in (("release",HERE),("old",root)):
            version = _version(folder)
            check_version(version,role,pins)
            print(role,json.dumps(version))
        return
    plan = split[args.seeds]
    if args.seeds=="final" and not (split["frozen"] and split["chosen"]):
        raise SystemExit("The final requests are not frozen yet.")
    objects = split["lists"][split["chosen"] if args.seeds=="final" else args.list or split["provisional"]]
    read = lambda path:[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if args.part=="judge":
        if not args.rows:
            parser.error("--rows requires old, release and measured-room results.")
        old,release,measured = map(read,args.rows)
        for role,rows in (("old",old),("release",[*release,*measured])):
            for row in rows:
                check_version(row["version"],role,pins)
        rule = judge(old,release,measured,plan,objects)
        print(json.dumps(dict(old=table(old),release=table(release),measured_rooms=table(measured),rule=rule),indent=1))
        if not rule["passed"]:
            raise SystemExit(1)
        return
    if not args.out or args.workers<1:
        parser.error("Supply --out and at least one worker.")
    role = "release" if root==HERE else "old"
    if role=="old" and args.part=="rooms":
        parser.error("Measured rooms exist only on the release.")
    version = _version(root)
    check_version(version,role,pins)
    rows = read(args.out)
    jobs = compared(*plan["compare"],objects) if args.part=="compare" else rooms(*plan["rooms"])
    done = check_rows(rows,jobs,version)
    todo = [(str(root),j,version) for j in jobs if j["seed"] not in done]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as out:
        for row in pool.map(run,todo):
            rows.append(row)
            out.write(json.dumps(row,default=float,allow_nan=False)+"\n")
            out.flush()
    print(json.dumps(table(rows),indent=1))
    if any(row["code"] in INCOMPLETE for row in rows):
        raise SystemExit(1)


if __name__=="__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
