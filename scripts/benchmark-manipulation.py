#!/usr/bin/env python3
"""Compare the vision policy with the bounded search on identical recorded scenes.

Track ``full`` runs the whole request, so a perception refusal counts as a failure. Track ``given`` supplies the
correct visible surface to both controllers to isolate manipulation. It exists only in this script.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
SPLIT = Path(__file__).with_name("manipulation-split.json")
REFUSALS = {"absent","ambiguous","unsupported_description","unsupported","no_proposal"}


def jobs(split, tracks, controllers, limit=None):
    plan = json.loads(SPLIT.read_text())
    part,rows = plan[split],[]
    seed = part["first_seed"]
    for group in part["objects"]:
        for name in group:
            for k in range(part["scenes_per_object"]):
                rows.append(dict(seed=seed,layout=plan["layouts"][k%2],wide=k%4>=2,categories=group,object=name))
                seed += 1
    if limit:
        rows = rows[::max(1,len(rows)//limit)][:limit]
    return [dict(row,track=t,controller=c,held=part["held_starts"]) for row in rows for t in tracks for c in controllers]


def _patch(job):
    """Give both controllers the same scene, and in the given track the same correct surface."""
    import numpy as np
    from pipeline.training import semantic_perception as P, semantic_scene as S
    from pipeline.training.kitchen_manipulation_physics import BASE

    if not hasattr(S,"_catalogue_scene"):
        S._catalogue_scene = S.scene
        P._recognize = P.SemanticTracker.recognize
    state = {}

    def scene(seed, **options):
        items = S._catalogue_scene(seed,**options)
        if job["wide"]:
            rng = np.random.default_rng(seed+99)
            for item in items:
                item["yaw"] = float(rng.uniform(-math.pi,math.pi))
            S._place(items,S._footprints(items),rng)
        state["items"] = items
        return items

    def recognize(self, rgb, depth, t, camera):
        if self.selection is not None or self.error is not None:
            return
        found = P.discover_candidates(rgb,depth,camera)
        at = next(i["xy"] for i in state["items"] if i["category"]==job["object"])
        gaps = [math.hypot(BASE[0]-c.estimate.pos_base[0]-at[0],BASE[1]-c.estimate.pos_base[1]-at[1]) for c in found]
        if not gaps or min(gaps)>.05:
            self.error = P.SelectionError("No depth proposal lies on the object.",status="no_proposal",query=self.query)
            return
        pick = found[gaps.index(min(gaps))]
        self.selection = dict(status="selected",query=self.query,branch="given")
        self.selected_views,self.grasp_cloud = (pick.crop,*pick.context),pick.grasp_cloud
        self.estimates[P.LABEL] = pick.estimate

    S.scene = scene
    P.SemanticTracker.recognize = recognize if job["track"]=="given" else P._recognize


def run(job):
    from pipeline.training import semantic_lift as L, vision_manipulation as V

    _patch(job)
    task = "Pick up the "+job["object"]
    scene = dict(seed=job["seed"],layout=job["layout"],categories=job["categories"])
    start = time.time()
    try:
        if job["controller"]=="search":
            L.SEARCH_SECONDS = 600     # its trial and step budgets still apply, on any machine and under any load
            result = L.discover(task,record=True,**scene)
            replay = lambda seed: L.evaluate(result,pose_seed=seed,record=True,allow_replan=False)
        else:
            result = V.run(task,**scene)
            replay = lambda seed: V.run(task,skill=result,pose_seed=seed,**scene)
        held = []
        if result["success"]:
            for seed in job["held"]:
                r = replay(seed)
                held.append(dict(success=bool(r["success"]),failure_code=r["failure_code"]))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,success=False,failure_code="error",reason=repr(exc),held_out=[],seconds=time.time()-start)
    evidence = result.get("evidence") or {}
    selected = evidence.get("selected_fixture_category")
    return dict(job,success=bool(result["success"]),failure_code=result["failure_code"],reason=result["reason"],
                trials=result.get("trials"),steps=result["commanded_control_steps"],held_out=held,
                seconds=round(time.time()-start,1),wrong_contact=bool(evidence.get("distractor_contact")),
                wrong_object=bool(selected is not None and selected!=job["object"]),lift=evidence.get("lift_height_max"),
                attempts=result.get("attempts"),recoveries=result.get("recoveries"))


def wilson(k, n, z=1.96):
    if not n:
        return (0.,1.)
    p,d = k/n,1+z*z/n
    c,h = (p+z*z/(2*n))/d,z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return round(c-h,3),round(c+h,3)


def mcnemar(b, c):
    n = b+c
    return 1. if not n else min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n)


def summarize(rows):
    out = {}
    for track in sorted({r["track"] for r in rows}):
        table = {}
        for controller in sorted({r["controller"] for r in rows}):
            q = [r for r in rows if r["track"]==track and r["controller"]==controller]
            if not q:
                continue
            ok = [r for r in q if r["success"]]
            acted = [r for r in q if r["failure_code"] not in REFUSALS]
            all_held = sum(len(r["held_out"])==3 and all(h["success"] for h in r["held_out"]) for r in ok)
            table[controller] = dict(
                requests=len(q),success=len(ok),interval=wilson(len(ok),len(q)),refused=len(q)-len(acted),
                success_when_selected=[len(ok),len(acted)],three_of_three=all_held,
                held_starts=[sum(h["success"] for r in ok for h in r["held_out"]),sum(len(r["held_out"]) for r in ok)],
                wrong_contact=sum(bool(r.get("wrong_contact")) for r in q),wrong_object=sum(bool(r.get("wrong_object")) for r in q),
                failures=dict(Counter(r["failure_code"] for r in q if not r["success"])),
                held_failures=dict(Counter(h["failure_code"] for r in ok for h in r["held_out"] if not h["success"])),
                search_trials_mean=round(sum(r.get("trials") or 0 for r in q)/len(q),1),
                control_steps_mean=round(sum(r.get("steps") or 0 for r in q)/len(q)),
                by_pose={k:[sum(r["success"] for r in q if r["wide"]==w),sum(r["wide"]==w for r in q)] for k,w in (("standard",False),("wide",True))},
                by_layout={l:[sum(r["success"] for r in q if r["layout"]==l),sum(r["layout"]==l for r in q)] for l in ("tabletop","pantry")},
                by_object={o:[sum(r["success"] for r in q if r["object"]==o),sum(r["object"]==o for r in q)] for o in sorted({r["object"] for r in q})})
        if {"policy","search"}<=set(table):
            pair = {}
            for r in rows:
                if r["track"]==track:
                    pair.setdefault(r["seed"],{})[r["controller"]] = r
            full = [p for p in pair.values() if len(p)==2]
            three = lambda r: r["success"] and len(r["held_out"])==3 and all(h["success"] for h in r["held_out"])
            for name,good in (("paired",lambda r:r["success"]),("paired_three_of_three",three)):
                b = sum(good(p["policy"]) and not good(p["search"]) for p in full)
                c = sum(good(p["search"]) and not good(p["policy"]) for p in full)
                table[name] = dict(scenes=len(full),policy_only=b,search_only=c,p=round(mcnemar(b,c),4))
        out[track] = table
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("development","held_out"),default="development")
    parser.add_argument("--tracks",nargs="+",choices=("given","full"),default=["given","full"])
    parser.add_argument("--controllers",nargs="+",choices=("policy","search"),default=["policy","search"])
    parser.add_argument("--limit",type=int)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--out",type=Path,required=True,help="JSON lines file; finished cases are kept on restart")
    args = parser.parse_args()
    key = lambda r:(r["seed"],r["track"],r["controller"])
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {key(r) for r in rows}
    todo = [j for j in jobs(args.split,args.tracks,args.controllers,args.limit) if key(j) not in done]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as stream:
        for row in pool.map(run,todo):
            rows.append(row)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
    print(json.dumps(summarize(rows),indent=1))


if __name__=="__main__":
    main()
