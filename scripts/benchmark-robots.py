#!/usr/bin/env python3
"""Run identical requests on each robot, with each set of weights, and count every one of them.

Track ``given`` hands the policy the correct visible surface, so it measures the hand alone. Track ``full`` runs the whole
request from its text. Rows are written as they finish and a rerun continues where the file stops.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
SPLIT = Path(__file__).with_name("robots-split.json")
REFUSALS = {"absent","ambiguous","unsupported_description","unsupported","no_proposal"}
KEY = ("robot","weights","track","action","seed","request")
SIDES = ("to the left","to the right","forward","back")


def jobs(split, robots, weights, tracks, actions=("lift",)):
    """Every scene is used for each robot, each set of weights and each action."""
    plan = json.loads(SPLIT.read_text())[split]
    rows,seed = [],plan["first_seed"]
    for k in range(plan["repeats"]):
        for group in plan["scenes"]:
            for layout in ("tabletop","pantry"):
                for i,request in enumerate((*group,plan["missing"][(seed-plan["first_seed"])%len(plan["missing"])])):
                    rows.append(dict(seed=seed,layout=layout,categories=group,request=request,missing=request not in group,
                                     side=SIDES[(k+i+(layout=="pantry"))%4]))
                seed += 1
    return [dict(row,robot=r,weights=w,track=t,action=a,held=plan["held_starts"]) for t in tracks for a in actions for row in rows
            for r in robots for w in weights if not (t=="given" and row["missing"]) and not (r=="g1" and w!="g1")]


class Stub:
    """No recognition model is loaded when the target is given."""
    evidence = None

    def score(self, *args, **kwargs):
        raise AssertionError("A recognition model was used.")

    def embed(self, crops):
        import numpy as np
        return np.eye(512)[:1].repeat(len(crops),0)


def given(job, robot):
    """A tracker that is told which visible surface is the requested object. Only this script does that."""
    from pipeline.training import semantic_perception as P, semantic_scene as S

    if not hasattr(S,"_plain_scene"):
        S._plain_scene = S.scene
    state = {}

    def scene(seed, **options):
        state["items"] = S._plain_scene(seed,**options)
        return state["items"]

    S.scene = scene

    class Given(P.SemanticTracker):
        def recognize(self, rgb, depth, t, camera):
            if self.selection is not None or self.error is not None:
                return
            found = P.discover_candidates(rgb,depth,camera)
            at = robot.to_base((*next(i["xy"] for i in state["items"] if i["category"]==job["request"]),0.))
            gaps = [math.dist(c.estimate.pos_base[:2],at[:2]) for c in found]
            if not gaps or min(gaps)>.05:
                self.error = P.SelectionError("No depth proposal lies on the object.",status="no_proposal",query=self.query)
                return
            pick = found[gaps.index(min(gaps))]
            self.selection = dict(status="selected",query=self.query,branch="given")
            self.selected_views,self.grasp_cloud = (pick.crop,*pick.context),pick.grasp_cloud
            self.estimates[P.LABEL] = pick.estimate

    return Given


def weights_file(name, robot):
    """The policy refuses weights that were made for another hand. Only this script relabels them, to measure what transfers."""
    from pipeline.training import grasp_model
    file = Path(grasp_model.path() if name=="g1" else grasp_model.path(robot.rig) if name=="own" else name)
    if not file.is_file():
        return file
    import tempfile
    import torch
    saved = torch.load(file,map_location="cpu",weights_only=True)
    if saved["rig"]==robot.rig.name:
        return file
    copy = Path(tempfile.gettempdir())/f"{hashlib.sha256(file.read_bytes()).hexdigest()[:16]}-on-{robot.rig.name}.pt"
    if not copy.is_file():
        part = copy.with_suffix(f".{os.getpid()}")
        torch.save(dict(saved,rig=robot.rig.name),part)
        part.replace(copy)
    return copy


def run(job):
    from pipeline.training import robots, semantic_lift as L, vision_manipulation as V

    robot = robots.get(job["robot"])
    options = dict(seed=job["seed"],layout=job["layout"],categories=job["categories"],robot=job["robot"],
                   weights=weights_file(job["weights"],robot))
    if job["track"]=="given":
        V.semantic_model.load = V.semantic_owl.load = Stub
        L._capture_reference_evidence = lambda *a,**k:None
        options["tracker_factory"] = given(job,robot)
    start = time.time()
    try:
        result = V.run(f"Move the {job['request']} {job['side']}" if job["action"]=="move" else "Pick up the "+job["request"],**options)
        held = V.revalidate(result,first=job["held"],**options) if result["success"] and job["held"] else None
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,success=False,failure_code="error",reason=repr(exc),seconds=round(time.time()-start,1))
    evidence = result.get("evidence") or {}
    # For the report only: whether the requested object's body origin lies within the rig's reach.
    from pipeline.training import semantic_scene
    items = getattr(semantic_scene,"_plain_scene",semantic_scene.scene)(job["seed"],categories=job["categories"],layout=job["layout"])
    at = next((robot.to_base((*i["xy"],0.)) for i in items if i["category"]==job["request"]),None)
    in_reach = at is not None and bool(math.dist(robot.rig.nearest((*at[:2],robot.rig.low[2]))[:2],at[:2])<.001)
    selected = evidence.get("selected_fixture_category")
    path = json.dumps([result["attempts"],result["recoveries"],evidence],sort_keys=True,default=float)
    return dict(job,in_reach=in_reach,success=bool(result["success"]),failure_code=result["failure_code"],reason=result["reason"],
                steps=result["commanded_control_steps"],seconds=round(time.time()-start,1),selected=selected,
                wrong_object=bool(selected is not None and selected!=job["request"]),
                touched=bool(evidence.get("distractor_contact")),moved=evidence.get("distractor_max_motion_m"),
                lift=evidence.get("lift_height_max"),attempts=len(result["attempts"]),
                recoveries=[r["kind"] for r in result["recoveries"]],
                starts=held and [held["passed"],3],start_codes=held and [c["failure_code"] for c in held["cases"]],
                digest=hashlib.sha256(path.encode()).hexdigest()[:16])


def wilson(k, n, z=1.96):
    if not n:
        return (0.,1.)
    p,d = k/n,1+z*z/n
    c,h = (p+z*z/(2*n))/d,z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return round(c-h,3),round(c+h,3)


def summarize(rows):
    out = {}
    for key in sorted({(r["track"],r.get("action","lift"),r["robot"],r["weights"]) for r in rows}):
        q = [r for r in rows if (r["track"],r.get("action","lift"),r["robot"],r["weights"])==key]
        real,missing = [r for r in q if not r["missing"]],[r for r in q if r["missing"]]
        ok = [r for r in real if r["success"]]
        chosen = [r for r in real if r["failure_code"] not in REFUSALS]
        right = [r for r in chosen if not r.get("wrong_object") and r["failure_code"]!="wrong_identity"]
        out["/".join(key)] = dict(
            requests=len(real),refused_by_recognition=len(real)-len(chosen),selected_correctly=len(right),
            wrong_object=len(chosen)-len(right),done=len(ok),interval=wilson(len(ok),len(real)),
            done_when_in_reach=[sum(r["success"] for r in real if r.get("in_reach")),sum(bool(r.get("in_reach")) for r in real)],
            done_when_selected=[len(ok),len(right)],
            three_of_three=sum(r.get("starts")==[3,3] for r in ok),
            missing_requests=len(missing),missing_refused_without_motion=sum(r["failure_code"] in REFUSALS and not r["steps"] for r in missing),
            touched_or_moved=sum(bool(r.get("touched")) or (r.get("moved") or 0)>=.015 for r in q),
            failures=dict(Counter(r["failure_code"] for r in real if not r["success"])),
            by_object={o:[sum(r["success"] for r in real if r["request"]==o),sum(r["request"]==o for r in real)] for o in sorted({r["request"] for r in real})},
            by_layout={l:[sum(r["success"] for r in real if r["layout"]==l),sum(r["layout"]==l for r in real)] for l in ("tabletop","pantry")},
            seconds_mean=round(sum(r["seconds"] for r in q)/len(q),1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("development","pilot","check","held_out"),default="development")
    parser.add_argument("--robots",nargs="+",default=["g1","so101"])
    parser.add_argument("--weights",nargs="+",default=["g1"],help="g1, own, or a weights file")
    parser.add_argument("--tracks",nargs="+",default=["given"])
    parser.add_argument("--actions",nargs="+",choices=("lift","move"),default=["lift"])
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--no-starts",action="store_true",help="Skip the three unseen starts after each lift")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    done = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    seen = {tuple(r.get(k,"lift") for k in KEY) for r in done}
    todo = jobs(args.split,args.robots,args.weights,args.tracks,args.actions)[:args.limit]
    if args.no_starts:
        todo = [dict(j,held=0) for j in todo]
    todo = [j for j in todo if tuple(j[k] for k in KEY) not in seen]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as handle:
        for row in pool.map(run,todo):
            done.append(row)
            handle.write(json.dumps(row)+"\n")
            handle.flush()
            print(row["robot"],row["weights"],row["action"],row["seed"],row["request"],"ok" if row["success"] else row["failure_code"],row.get("starts"),row["seconds"],flush=True)
    print(json.dumps(summarize(done),indent=1))


if __name__=="__main__":
    main()
