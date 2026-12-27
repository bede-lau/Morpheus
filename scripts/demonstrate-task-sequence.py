#!/usr/bin/env python3
"""Whole tasks in both rooms: a first run, three unseen starts, and a replay of the saved task in a new process.

    python scripts/demonstrate-task-sequence.py --names camera --first 66200000 --out demo.jsonl

Every request below runs in both rooms, and every start is reported. Nothing is run again to get a better result.
A task is saved only if its first run and all three unseen starts were verified, by the camera and by the grader.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import recognition_scenes as scenes

spec = importlib.util.spec_from_file_location("task_benchmark",Path(__file__).with_name("benchmark-task-sequence.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

ROOMS = ("kitchen","workshop")
REQUESTS = (
    ("put the cup on the book, then put the sponge beside it",("cup","sponge","book")),
    ("put the sponge beside the avocado, then move the cup back",("sponge","avocado","cup")),
    ("move the avocado to the right and after that put the cup on the book",("avocado","cup","book")),
)
STARTS = ("first","unseen-1","unseen-2","unseen-3","replay")


def child(job):
    """One start in a process of its own. A replay is given the saved file and nothing else."""
    from pipeline.training import task_sequence
    scenes.props((*bench.KINDS,"book"))
    begun = time.time()
    folder = Path(job["folder"])
    memory = {}
    room = bench.build(job)
    if job["start"]=="replay":
        entry = task_sequence.load_skill(folder/"task-sequences.json",job["text"],room)
        if entry is None:
            return dict(status="refused",code="not_saved",truth=[],commands=0,attempts=[],steps=[],replans=0)
        memory = room.memory = entry["memory"]
    task = task_sequence.start(job["text"],room,folder/(job["start"]+".json"))
    final = task.go()
    truth = room.grader.finished(task.plan,room.data)
    if final["status"]=="done" and all(truth):
        (folder/(job["start"]+".learned.json")).write_text(json.dumps(room.learned))
    stop = final["stop"] or {}
    return dict(status=final["status"],code=stop.get("code"),failed_step=stop.get("step"),truth=truth,commands=final["commands"],
                replans=final["replans"],steps=[{k:s[k] for k in ("state","tries","failures")} for s in final["steps"]],
                attempts=room.attempts,remembered=sorted(memory),seconds=round(time.time()-begun,1))


def whole(row):
    return row["status"]=="done" and bool(row["truth"]) and all(row["truth"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child",type=json.loads,help=argparse.SUPPRESS)
    parser.add_argument("--names",choices=("given","camera"),default="camera")
    parser.add_argument("--first",type=int,default=66200000)
    parser.add_argument("--rooms",nargs="+",choices=ROOMS,default=ROOMS)
    parser.add_argument("--requests",type=int,nargs="+",default=list(range(len(REQUESTS))))
    parser.add_argument("--out",type=Path,required=True,help="JSON lines file; finished starts are kept on restart")
    args = parser.parse_args()
    if args.child:
        args.out.write_text(json.dumps(child(args.child)))
        return
    from pipeline.training import task_sequence
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {(r["room"],r["request"],r["start"]):r for r in rows}
    for name in args.rooms:
        for n in args.requests:
            text,kinds = REQUESTS[n]
            folder = args.out.with_suffix("")/f"{name}-{n}"
            folder.mkdir(parents=True,exist_ok=True)
            for k,start in enumerate(STARTS):
                if (name,n,start) in done:
                    continue
                earlier = [done[name,n,s] for s in STARTS[:4] if (name,n,s) in done]
                if start=="replay" and all(map(whole,earlier)):
                    records = [task_sequence.load(folder/(s+".json")) for s in STARTS[:4]]
                    learned = json.loads((folder/"first.learned.json").read_text())
                    task_sequence.save_skill(folder/"task-sequences.json",records[0],records[1:],memory=learned)
                job = dict(seed=args.first+100*ROOMS.index(name)+10*n+k,station=name,text=text,layout="tabletop",wide=False,
                           categories=[scenes.asset(c) for c in kinds],duplicate=None,names=args.names,start=start,folder=str(folder))
                result = folder/(start+".result.json")
                result.unlink(missing_ok=True)
                try:
                    subprocess.run([sys.executable,__file__,"--child",json.dumps(job),"--out",str(result)],check=True,timeout=300)
                    row = json.loads(result.read_text())
                except (subprocess.SubprocessError,OSError) as exc:
                    row = dict(status="error",code=type(exc).__name__,truth=[],commands=0,attempts=[],steps=[],replans=0)
                row = dict(room=name,request=n,start=start,seed=job["seed"],names=args.names,text=text,**row)
                row["wrong_move_in_tries"] = any(a["evidence"]["touched"] or a["evidence"]["other_motion_m"]>=.015 for a in row["attempts"])
                done[name,n,start] = row
                rows.append(row)
                with args.out.open("a") as stream:
                    stream.write(json.dumps(row)+"\n")
                print(name,n,start,row["seed"],row["status"],row["code"],row["truth"],row.get("seconds"),"s",flush=True)
    for name in args.rooms:
        for n in args.requests:
            part = {s:done[name,n,s] for s in STARTS}
            print(name,n,"unseen starts whole:",sum(whole(part[s]) for s in STARTS[1:4]),"of 3, replay:",whole(part["replay"]),
                  "wrong moves in the tries only, not on the way back:",sum(r["wrong_move_in_tries"] for r in part.values()))


if __name__=="__main__":
    main()
