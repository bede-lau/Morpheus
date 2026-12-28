#!/usr/bin/env python3
"""Whole instructions in one continuous scene, graded from simulator truth that the robot never sees.

    python scripts/benchmark-task-sequence.py --set pairs --names given --first 66000000 --count 24 --out pairs.jsonl

``--names given`` tells the robot which visible surface each name means, to measure the steps without recognition.
It exists only here. ``--names camera`` is the real thing. ``--names shown`` is the camera too, after a person pointed at each
object once in another scene. The evaluator plays that person. Always report it apart from recognition by name.
 Refused requests stay in every count.
"""
import argparse
from collections import Counter
import functools
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import tempfile
import time

import recognition_scenes as scenes
import numpy as np

KINDS = ("avocado","cup","water bottle","sponge","lemon","apple","fish")
STEADY = ("avocado","cup","water bottle","sponge")      # kinds that stay where they are put
RELEASE = json.loads(Path(__file__).with_name("release-split.json").read_text())
RELEASE = tuple(RELEASE["lists"][RELEASE["chosen"] or RELEASE["provisional"]])      # what the first release promises
DIRECTIONS = ("to the left","to the right","forward","back")


def jobs(which, first, count):
    rows = []
    if which=="pushes-2":               # a list that was fixed before its first run
        for row in json.loads(Path(__file__).with_name("push-requests.json").read_text())["requests"]:
            if first<=row["seed"]<first+count:
                rows.append(dict(row,layout="tabletop",categories=[scenes.asset(k) for k in row["kinds"]],duplicate=None))
        return rows
    for n in range(count):
        seed = first+n
        rng = np.random.default_rng(seed)
        station = ("kitchen","workshop")[n%2]
        if which=="release":            # three kinds that the app has; "bottle" also describes the water bottle, so never both
            while True:
                kinds = [str(k) for k in rng.choice(RELEASE,3,replace=False)]
                if not {"bottle","water bottle"}<=set(kinds):
                    break
            ways = rng.choice(DIRECTIONS,2)
            text = (f"move the {kinds[0]} {ways[0]}, then move the {kinds[1]} {ways[1]}",
                    f"put the {kinds[0]} beside the {kinds[1]}, then move the {kinds[2]} {ways[0]}",
                    f"move the {kinds[0]} {ways[0]}, then put the {kinds[1]} beside it",
                    f"move the {kinds[0]} {ways[0]}, then pick up the {kinds[1]}")[n//2%4]
        elif which=="pairs":              # two of the moves that the single-step skills already had
            kinds = [str(k) for k in rng.choice(KINDS,3,replace=False)]
            ways = rng.choice(DIRECTIONS,2)
            text = f"move the {kinds[0]} {ways[0]}, then move the {kinds[1]} {ways[1]}"
        elif which=="pushes":           # every other request ends with a lift, a move or a placement
            kinds = [str(k) for k in rng.choice(KINDS,2,replace=False)]+["book"]
            ways = rng.choice(DIRECTIONS,2)
            text = (f"push the {kinds[0]} {ways[0]}, then push the {kinds[1]} {ways[1]}",
                    f"push the {kinds[0]} {ways[0]}, then put the {kinds[1]} on the book",
                    f"push the {kinds[0]} {ways[0]}, then put the {kinds[1]} beside it",
                    f"push the {kinds[0]} {ways[0]}, then pick up the {kinds[1]}")[n//2%4]
        else:
            kinds = [str(k) for k in rng.choice(STEADY,2,replace=False)]+["book"]
            text = (f"put the {kinds[0]} on the book, then put the {kinds[1]} beside it",
                    f"put the {kinds[0]} beside the {kinds[1]}, then put the {kinds[1]} on the book",
                    f"put the {kinds[1]} on the book, then move the {kinds[0]} {rng.choice(DIRECTIONS)}")[n//2%3]
        rows.append(dict(seed=seed,station=station,text=text,layout="tabletop",wide=bool(n//4%2),
                         categories=[scenes.asset(k) for k in rng.permutation(kinds)],duplicate=None))
    return rows


SHOWN = 66900000


@functools.lru_cache(None)
def point_out(kind, session):
    """One picture of the object from a scene of its own, where the evaluator points at it as a person would."""
    from pipeline.training import semantic_model, semantic_perception, semantic_ranking
    discover = getattr(semantic_perception,"calibrated_candidates",semantic_perception.discover_candidates)
    for seed in range(SHOWN+100*session,SHOWN+100*session+40):
        rng = np.random.default_rng(seed)
        others = [str(k) for k in rng.choice([k for k in (*KINDS,"book") if k!=kind],2,replace=False)]
        view = dict(seed=seed,station=("kitchen","workshop")[seed%2],layout="tabletop",wide=bool(seed//2%2),duplicate=None,
                    categories=[scenes.asset(k) for k in rng.permutation([kind,*others])])
        rgb,depth,shown,camera,truth = scenes.frame(view)
        for c in discover(rgb,depth,camera):
            i = scenes.owner(c,shown,camera)
            if i>=0 and view["categories"][i]==scenes.asset(kind) and len(c.grasp_cloud[0])>=100:
                fine = scenes.frame(view,8)
                return [semantic_ranking.example(c,rgb,depth,camera,semantic_model.load(),closer=(fine[0],fine[1],fine[3]))]
    raise RuntimeError("No clear view of the "+kind)


def build(job, **options):
    from pipeline.training import semantic_scene
    from pipeline.training.kitchen_manipulation_physics import BASE
    from pipeline.training.task_world import SimulatedWorld
    items = scenes.arrange(semantic_scene.scene(job["seed"],categories=job["categories"],layout=job["layout"]),job)

    class Given(SimulatedWorld):
        def _name(self, name, frame, found):
            index = self.grader.index(name)
            if index is None:
                many = sum(name in i["category"] or scenes.asset(name)==i["category"] for i in self.items)>1
                return None,"ambiguous" if many else "absent","Not one object in the scene has this name."
            at = self.data.xpos[self.bench.props[index]]
            gaps = [math.hypot(BASE[0]-c.estimate.pos_base[0]-at[0],BASE[1]-c.estimate.pos_base[1]-at[1]) for c in found]
            if not gaps or min(gaps)>.05:
                return None,"absent","No separate surface is visible there."
            return found[gaps.index(min(gaps))].grasp_cloud,"seen",None

        def _embed(self, crop):         # no model: a small picture stands in for the encoding
            from PIL import Image
            v = np.asarray(Image.fromarray(crop).resize((16,16)),dtype=float).ravel()-128.
            return (v/max(np.linalg.norm(v),1e-9)).tolist()
    if job["names"]=="shown":
        memory = {k:dict(v) for k,v in (options.pop("memory",None) or {}).items()}
        for kind in (*KINDS,"book"):
            if kind in job["text"]:
                memory.setdefault(kind,{}).setdefault("shown",point_out(kind,job["seed"]%6))
        options["memory"] = memory
    return (Given if job["names"]=="given" else SimulatedWorld)(items,station=job["station"],**options)


def catalogue(job):
    """Which objects exist for this machine. The app has the built-in ones only; the benchmark folder holds more."""
    import os
    scenes.props([k for k in job["props"]])
    if job.get("built_in"):
        if any(c.startswith("local-") for c in job["categories"]):
            raise ValueError("This scene needs an object that is not built in.")
        os.environ["MORPHEUS_LOCAL_PROPS"] = str(scenes.WORK/"no-props")


def run(job):
    from pipeline.training import task_plan, task_sequence
    catalogue(job)
    start = time.time()
    try:
        world = build(job)
        way_back,park = [],world.park
        def parked():                   # the count of wrong moves covers only the tries, so contact on the way home is kept apart
            outcome = park()
            if not outcome.ok:
                way_back.append(dict(code=outcome.code,after_try=len(world.attempts),evidence=outcome.evidence))
            return outcome
        world.park = parked
        with tempfile.TemporaryDirectory() as folder:
            task = task_sequence.start(job["text"],world,Path(folder)/"task.json")
            final = task.go()
        truth = world.grader.finished(task.plan,world.data)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,status="error",code=repr(exc),steps=[],commands=0,seconds=round(time.time()-start,1))
    stop = final["stop"] or {}
    return dict(job,status=final["status"],code=stop.get("code"),reason=stop.get("reason"),failed_step=stop.get("step"),
                steps=[{k:s[k] for k in ("state","tries","failures","commands")} for s in final["steps"]],
                commands=final["commands"],replans=final["replans"],attempts=world.attempts,truth=truth,recognized=world.recognized,
                wrong_move_in_tries=any(a["evidence"]["touched"] or a["evidence"]["other_motion_m"]>=.015 for a in world.attempts),way_back=way_back,
                false_done=final["status"]=="done" and not all(truth),
                seconds=round(time.time()-start,1),simulated_s=round(float(world.data.time),1))


def look(job):
    """Recognition and planning only: would the request start? No command is sent. Every name is then swapped, one at a time,
    for each kind that is not in the scene. A swapped request that starts is a wrong start."""
    from pipeline.training import task_plan, task_sequence
    catalogue(job)
    began,world,rows = time.time(),build(job),[]
    present = [k for k in (*KINDS,"book") if scenes.asset(k) in job["categories"]]
    named = [k for k in present if k in job["text"]]
    if job["names"]=="shown":           # a person may also have shown an object that is not here now
        for kind in (*KINDS,"book"):
            world.memory.setdefault(kind,{}).setdefault("shown",point_out(kind,job["seed"]%6))
    for old,new in [(None,None),*((n,a) for n in named for a in (*KINDS,"book") if a not in present)]:
        text = job["text"] if old is None else job["text"].replace(old,new)
        world.mine.clear(),world.expected.clear(),world.recognized.clear()      # nothing is known from the request before
        with tempfile.TemporaryDirectory() as folder:
            task = task_sequence.start(text,world,Path(folder)/"task.json")
        picked = {}
        for name,item in (task.seen.objects if task.seen is not None else {}).items():
            picked[name] = item["status"]
            if item["status"]=="seen":
                at = np.asarray(item["position"])[:2]
                gaps = [math.dist(at,world_to_base(world.data.xpos[b])[:2]) for b in world.bench.props]
                got = min(range(len(gaps)),key=gaps.__getitem__)
                right = world.items[got]["category"] in (name,scenes.asset(name)) and gaps[got]<.06
                picked[name] = "right" if right else f"wrong: {world.items[got]['category'] if gaps[got]<.06 else 'clutter'}"
        rows.append(dict(text=text,absent=new,instead_of=old,status=task.status,code=(task.record["stop"] or {}).get("code"),picked=picked))
    assert world.commands==0
    return dict(job,rows=rows,seconds=round(time.time()-began,1))


def world_to_base(at):
    from pipeline.training.policy_rig import to_base
    return to_base(at)


def summarize_looks(rows):
    out = {}
    for group in ("every object present","one object absent"):
        part = [r for job in rows for r in job["rows"] if (r["absent"] is None)==(group=="every object present")]
        found = [r for r in part if r["picked"] and all(v=="right" or v.startswith("wrong") for v in r["picked"].values())]
        wrong = [r for r in part if any(v.startswith("wrong") for v in r["picked"].values())]
        out[group] = dict(requests=len(part),every_name_matched=len(found),
                          every_name_matched_rightly=sum(all(v=="right" for v in r["picked"].values()) for r in found),
                          some_name_matched_wrongly=len(wrong),would_start=sum(r["status"]=="ready" for r in part),
                          would_start_wrongly=sum(r["status"]=="ready" and (r["absent"] is not None or r in wrong) for r in part),
                          codes=dict(Counter(str(r["code"]) for r in part)))
    return out


def summarize(rows):
    out = {}
    for station in ("all",*sorted({r["station"] for r in rows})):
        part = [r for r in rows if station in ("all",r["station"])]
        first = [r for r in part if r["steps"] and r["steps"][0]["state"]=="verified"]
        both = [r for r in first if all(s["state"]=="verified" for s in r["steps"])]
        out[station] = dict(requests=len(part),refused_before_motion=sum(r["commands"]==0 and r["status"]!="done" for r in part),
                            stopped_after_motion=sum(r["commands"]>0 and r["status"]!="done" for r in part),first_step=len(first),
                            whole_task=len(both),second_after_first=[len(both),len(first)],
                            commands_on_refused=sum(r["commands"] for r in part if r["status"]=="refused"),
                            wrong_moves_in_tries_only=sum(r.get("wrong_move_in_tries",r.get("wrong_move",False)) for r in part),
                            stopped_on_way_back=sum(any(w["code"] in ("distractor_contact","distractor_motion") for w in r["way_back"]) for r in part) if all("way_back" in r for r in part) else None,false_done=sum(r.get("false_done",False) for r in part),
                            retries=sum(r.get("replans",0) for r in part),
                            codes=dict(Counter(f"{r.get('failed_step') or 'check'}:{r['code']}" for r in part if r["code"])),
                            median_seconds=float(np.median([r["seconds"] for r in part])))
    return out


def score_requests():
    """How the parser reads every listed request, development and unseen. Nothing moves."""
    from pipeline.training import task_plan
    for part in ("development","unseen"):
        rows,right = json.loads(Path(__file__).with_name("task-requests.json").read_text())[part],0
        for text,expected in rows:
            try:
                got = task_plan.compact(task_plan.parse(text))
            except task_plan.Unresolved as exc:
                got = exc.code
            right += got==expected
            if got!=expected:
                print("MISS",text,"| expected",expected,"| got",got)
        print(part,right,"of",len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set",choices=("pairs","places","pushes","pushes-2","release"),default="pairs")
    parser.add_argument("--names",choices=("given","camera","shown"),default="camera")
    parser.add_argument("--first",type=int,default=66000000)
    parser.add_argument("--count",type=int,default=24)
    parser.add_argument("--built-in",action="store_true",help="only the built-in catalogue, as in the app")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--look-only",action="store_true",help="recognise and plan, but never move; also with one object absent")
    parser.add_argument("--requests",action="store_true",help="only score how the listed requests are read")
    parser.add_argument("--out",type=Path,help="JSON lines file; finished cases are kept on restart")
    args = parser.parse_args()
    if args.requests:
        return score_requests()
    if args.out is None:
        parser.error("--out is needed")
    kinds = RELEASE if args.set=="release" else (*KINDS,"book")
    scenes.props(kinds)
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {r["seed"] for r in rows}
    todo = [dict(j,names=args.names,props=kinds,built_in=args.built_in) for j in jobs(args.set,args.first,args.count) if j["seed"] not in done]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as stream:
        for row in pool.map(look if args.look_only else run,todo):
            rows.append(row)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            if args.look_only:
                print(row["seed"],row["rows"][0]["status"],row["rows"][0]["picked"],"absent but started",
                      sum(r["status"]=="ready" for r in row["rows"][1:]),row["seconds"],"s",flush=True)
                continue
            print(row["seed"],row["station"],row["text"],"|",row["status"],row["code"],row.get("failed_step"),row["seconds"],"s",flush=True)
    print(json.dumps((summarize_looks if args.look_only else summarize)(rows),indent=1))


if __name__=="__main__":
    main()
