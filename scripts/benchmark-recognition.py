#!/usr/bin/env python3
"""Whole requests with the earlier and the calibrated selector on identical scenes. The action policy is the same.

    python scripts/benchmark-recognition.py --split held_out --out held-out.jsonl

Each kind of object has scenes where it is asked for, the same scenes asked for a lookalike that is not there, and
scenes with two clear copies. Requests that were refused stay in every count. Truth is read here and nowhere else.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

import recognition_scenes as scenes
import numpy as np

SPLIT = Path(__file__).with_name("recognition-split.json")
FIRST = 95000000
SCENES,COPIES = 10,5        # per kind of object
# Written before any recognition model scored these objects.
LOOKALIKES = {"strawberry":"raspberry","pineapple":"coconut","eggplant":"zucchini","corn":"asparagus",
              "cupcake":"birthday cake","ice cream cone":"lollipop","bowling pin":"baseball bat","dumbbell":"hammer",
              "trophy":"wine glass","flashlight":"microphone","paintbrush":"toothbrush","snowman":"penguin",
              "sailboat":"surfboard","toy airplane":"toy helicopter","rocket":"lighthouse","cactus":"broccoli",
              "traffic cone":"party hat","padlock":"handbag","guitar":"violin","bell":"lampshade","mug":"bucket",
              "bowl":"hat","plate":"frisbee","spoon":"fork"}


def write_split():
    """Uses rendered visibility only. No recognition model runs here."""
    scenes.props(LOOKALIKES)
    rng = np.random.default_rng(FIRST)
    rows,seed = [],FIRST
    for kind in LOOKALIKES:
        others = [k for k in LOOKALIKES if k!=kind and k!=LOOKALIKES[kind]]
        for wanted,duplicate in ((SCENES,None),(COPIES,kind)):
            kept = tried = 0
            while kept<wanted:
                if tried==40:
                    raise RuntimeError("No clear pair of "+kind)
                group = [kind,*map(str,rng.choice(others,2,replace=False))]
                job = dict(seed=seed,layout=("tabletop","pantry")[tried%2],wide=tried%4>=2,
                           station="workshop" if tried%8==7 else "kitchen",
                           categories=[scenes.asset(k) for k in rng.permutation(group)],duplicate=duplicate,object=kind)
                seed,tried = seed+1,tried+1
                if duplicate and not scenes.clear_copies(scenes.frame(job)[4],kind):
                    continue
                rows.append(job)
                kept += 1
    SPLIT.write_text(json.dumps(dict(
        recorded="before any recognition model scored these objects or scenes",objects="scripts/recognition_props.py",
        duplicates="both copies at least half visible and 100 pixels, judged from the render",
        lookalikes=LOOKALIKES,scenes=rows),indent=0)+"\n")


def jobs(split):
    if split=="held_out":
        plan = json.loads(SPLIT.read_text())
        scenes.props(plan["lookalikes"])
        rows = []
        for job in plan["scenes"]:
            if job["duplicate"]:
                rows.append(dict(job,query=job["object"],kind="duplicate"))
            else:
                rows += [dict(job,query=job["object"],kind="present"),
                         dict(job,query=plan["lookalikes"][job["object"]],kind="lookalike")]
        return rows
    if split=="regression":
        plan = json.loads(Path(__file__).with_name("manipulation-split.json").read_text())
        part,rows = plan["held_out"],[]
        names = list(dict.fromkeys(n for g in part["objects"] for n in g))
        for group in part["objects"]:
            for name in group:
                for k in range(part["scenes_per_object"]):
                    seed = part["first_seed"]+len(rows)//2
                    job = dict(seed=seed,layout=plan["layouts"][k%2],wide=k%4>=2,station="kitchen",categories=group,
                               duplicate=None,object=name)
                    missing = [n for n in names if n not in group]
                    rows += [dict(job,query=name,kind="present"),dict(job,query=missing[seed%len(missing)],kind="absent")]
        return rows
    scenes.props(scenes.DEVELOPMENT)
    rows = []
    for job in scenes.development()[::3]:
        kind = job["duplicate"] or job["categories"][0]
        name = next((k for k in scenes.DEVELOPMENT if scenes.asset(k)==kind),kind)
        rows.append(dict(job,object=name,query=name,kind="duplicate" if job["duplicate"] else "present"))
    return rows


def run(job):
    from pipeline.training import semantic_perception, semantic_scene, vision_manipulation
    if not hasattr(semantic_scene,"_plain"):
        semantic_scene._plain = semantic_scene.scene
        semantic_perception._plain = semantic_perception.SemanticTracker.recognize
    seen = {}

    def recognize(self, rgb, depth, t, camera):
        fresh = self.selection is None and self.error is None
        start = time.time()
        semantic_perception._plain(self,rgb,depth,t,camera)
        if fresh and self.grasp_cloud is not None:
            shown,truth = scenes.frame(job)[2],scenes.frame(job)[4]
            class Chosen:
                grasp_cloud = self.grasp_cloud
            index = scenes.owner(Chosen,shown,camera)
            seen["picked"] = truth["names"][index] if index>=0 else "background"
        if fresh:
            seen["recognition_seconds"] = round(time.time()-start,2)

    semantic_scene.scene = lambda seed,**options:scenes.arrange(semantic_scene._plain(seed,**options),job)
    semantic_perception.SemanticTracker.recognize = recognize
    semantic_perception.SELECTOR = job["selector"]
    start = time.time()
    truth = scenes.frame(job)[4]
    try:
        result = vision_manipulation.run("Pick up the "+job["query"],seed=job["seed"],layout=job["layout"],
                                         categories=job["categories"],station=job["station"])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,failure_code="error",reason=repr(exc),success=False,steps=0,picked=None)
    evidence,recognition = result.get("evidence") or {},result.get("recognition") or {}
    return dict(job,**seen,success=bool(result["success"]),failure_code=result["failure_code"],reason=result["reason"],
                steps=result["commanded_control_steps"],truth=truth,
                recognition={k:recognition.get(k) for k in ("status","branch","confidence","similarity","margin",
                                                           "nearest_name","copies")},
                touched_other=bool(evidence.get("distractor_contact")),seconds=round(time.time()-start,1))


def wilson(k, n, z=1.96):
    if not n:
        return [0.,1.]
    p,d = k/n,1+z*z/n
    c,h = (p+z*z/(2*n))/d,z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [round(c-h,3),round(c+h,3)]


def mcnemar(b, c):
    n = b+c
    return 1. if not n else min(1.,2*sum(math.comb(n,k) for k in range(min(b,c)+1))/2**n)


MEASURES = {
    "correct_selection":lambda r:r["kind"]=="present" and r.get("picked")==r["object"],
    "false_refusal":lambda r:r["kind"]=="present" and not r.get("picked"),
    "wrong_selection":lambda r:bool(r.get("picked")) and (r["kind"]!="present" or r["picked"]!=r["object"]),
    "arm_moved_wrongly":lambda r:r["steps"]>0 and (r["kind"]!="present" or r.get("picked")!=r["object"]),
    "verified_lift":lambda r:r["kind"]=="present" and r["success"],
    "saved_wrongly":lambda r:r["kind"]!="present" and r["success"],
}


def summarize(rows):
    selectors = sorted({r["selector"] for r in rows})
    out = {}
    for kind in ("all",*sorted({r["kind"] for r in rows})):
        table = {}
        for name,measure in MEASURES.items():
            values = {s:{(r["seed"],r["query"]):bool(measure(r)) for r in rows
                         if r["selector"]==s and kind in ("all",r["kind"])} for s in selectors}
            if not any(any(v.values()) for v in values.values()):
                continue
            entry = {s:[sum(v.values()),len(v),wilson(sum(v.values()),len(v))] for s,v in values.items()}
            if len(selectors)==2:
                a,b = (values[s] for s in selectors)
                both = a.keys()&b.keys()
                only = [sum(a[k] and not b[k] for k in both),sum(b[k] and not a[k] for k in both)]
                entry.update(pairs=len(both),only=dict(zip(selectors,only)),p=round(mcnemar(*only),5))
            table[name] = entry
        table["outcomes"] = {s:dict(Counter(r["failure_code"] or "lifted" for r in rows
                                            if r["selector"]==s and kind in ("all",r["kind"]))) for s in selectors}
        out[kind] = table
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("development","held_out","regression"),default="development")
    parser.add_argument("--selectors",nargs="+",choices=("cascade","calibrated"),default=["cascade","calibrated"])
    parser.add_argument("--out",type=Path,help="JSON lines file; finished cases are kept on restart")
    parser.add_argument("--write-split",action="store_true")
    args = parser.parse_args()
    if args.write_split:
        return write_split()
    if args.out is None:
        parser.error("--out is required")
    key = lambda r:(r["seed"],r["query"],r["selector"])
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {key(r) for r in rows}
    with args.out.open("a") as stream:
        for job in jobs(args.split):
            for selector in args.selectors:
                task = dict(job,selector=selector)
                if key(task) not in done:
                    rows.append(run(task))
                    stream.write(json.dumps(rows[-1])+"\n")
                    stream.flush()
    print(json.dumps(summarize(rows),indent=1))


if __name__=="__main__":
    main()
