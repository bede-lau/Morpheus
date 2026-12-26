#!/usr/bin/env python3
"""Things that go wrong during a multi-step task, in both rooms, graded from simulator truth.

    python scripts/stress-task-sequence.py --names given --seeds 66100000 66100001 --out stress.jsonl

Each case says which endings are acceptable. A case that ends any other way, sends a command on an unresolved request,
moves something it was not asked to move, or repeats a finished step is reported as a failure. ``interrupted`` cases
stop the first process and continue in a second one that shares nothing but the room and the checkpoint file.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

import recognition_scenes as scenes

spec = importlib.util.spec_from_file_location("task_benchmark",Path(__file__).with_name("benchmark-task-sequence.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

TEXT = "put the sponge beside the avocado, then move the cup {way}"
KINDS = ("sponge","avocado","cup")
NOTHING = {"refused"}
STOPPED = {"stopped"}
PHASES = ("travel","descend","grasp","lift","hold","carry","place","retreat")
# case: (endings that are right, whether zero commands are required)
CASES = {
    "none":({"done","stopped","refused"},False),
    "moved_destination_between_steps":({"done","stopped"},False),
    "moved_destination_in_the_carry":({"done","stopped"},False),
    "duplicate_target":(NOTHING,True),
    "duplicate_reference":(NOTHING,True),
    "missing_target":(NOTHING,True),
    "missing_reference":(NOTHING,True),
    "missing_in_second_step":(NOTHING,True),
    "target_removed_between_steps":(STOPPED,False),
    "finished_step_undone":(STOPPED,False),
    "step_undone_before_the_look":({"done","stopped"},False),
    "blocked_destination":(NOTHING,True),
    "unreachable_destination":(NOTHING,True),
    "blackout_in_the_carry":(STOPPED,False),
    **{"interrupted_in_"+phase:({"done","stopped"},False) for phase in PHASES},
    **{"interrupted_second_in_"+phase:({"done","stopped"},False) for phase in PHASES},
    "interrupted_between_steps":({"done","stopped"},False),
}


def shove(world, name, x, y):
    """Somebody moves an object. The grader is told, so that it does not blame the arm."""
    index = world.grader.index(name)
    at = world.bench.model.joint(f"prop_free_{index}").qposadr[0]
    world.grader.someone_moved(index,(x-world.data.qpos[at],y-world.data.qpos[at+1],0.))
    world.data.qpos[at:at+2] = x,y
    world.data.qvel[world.bench.model.joint(f"prop_free_{index}").dofadr[0]:][:6] = 0.


def place(world, name):
    return world.data.xpos[world.bench.props[world.grader.index(name)]][:2].copy()


def request(job):
    case = job["case"]
    text = TEXT.format(way=("to the left","to the right","forward","back")[job["seed"]%4])
    if case=="missing_target":
        return text.replace("sponge","lantern")
    if case=="missing_reference":
        return text.replace("avocado","lantern")
    if case=="missing_in_second_step":
        return text.replace("cup","lantern")
    if case in ("blocked_destination","unreachable_destination"):
        return "put the sponge on the book, then move the cup forward"
    return text


def world(job, **options):
    kinds = list(KINDS)
    duplicate = {"duplicate_target":"sponge","duplicate_reference":"avocado"}.get(job["case"])
    if job["case"]=="blocked_destination":
        kinds = ["sponge","book","cup","lemon"]
    if job["case"]=="unreachable_destination":
        kinds = ["sponge","book","cup"]
    if duplicate:                                   # the second copy takes the place of the lemon
        kinds = ["lemon",*kinds]
    room = bench.build(dict(job,layout="tabletop",wide=False,categories=[scenes.asset(k) for k in kinds],duplicate=duplicate),**options)
    if job["case"]=="blocked_destination":          # something already stands on the book
        at = room.bench.model.joint(f"prop_free_{room.grader.index('lemon')}").qposadr[0]
        shove(room,"lemon",*place(room,"book"))
        room.data.qpos[at+2] += .03
        room._wait(1.)
    if job["case"]=="unreachable_destination":      # far corner of the counter, beyond the arm
        shove(room,"book",.78,1.07)
        room._wait(.5)
    return room


def meddle(job, room, log, state):
    """Something changes in the room at a set moment. Uses truth, as a person walking in would."""
    case = job["case"]

    def hook(b, data, phase):
        log.append(phase) if not log or log[-1]!=phase else None
        if state["done"]:
            return
        between = phase=="wait" and len(room.attempts)==1            # the arm is home, and the robot has not looked yet
        checked = phase not in ("wait","park") and len(room.attempts)==1     # step 1 was verified and step 2 is setting off
        if case=="moved_destination_in_the_carry" and phase=="carry" or case=="moved_destination_between_steps" and between:
            x,y = place(room,"avocado")
            if case.endswith("steps"):              # both objects of the finished step move together, so it still holds
                a,b_ = place(room,"sponge"),place(room,"avocado")
                step = .04 if max(a[0],b_[0])<1.30 else -.04
                shove(room,"sponge",a[0]+step,a[1])
                shove(room,"avocado",b_[0]+step,b_[1])
            else:
                shove(room,"avocado",x-.07 if x>1.10 else x+.07,y)
            state["done"] = True
        if case=="target_removed_between_steps" and checked:
            shove(room,"cup",4.,4.)
            state["done"] = True
        if case=="finished_step_undone" and checked or case=="step_undone_before_the_look" and between:
            x,y = place(room,"sponge")
            far = [(x_,y_) for x_ in (.95,1.30) for y_ in (.60,1.05)]
            others = [place(room,n) for n in ("avocado","cup")]
            shove(room,"sponge",*max(far,key=lambda p:min(np.linalg.norm(np.subtract(p,o)) for o in others)))
            state["done"] = True
    return hook


def child(folder):
    """The second process: nothing in it but the checkpoint and the room."""
    from pipeline.training import task_sequence
    folder = Path(folder)
    job = json.loads((folder/"job.json").read_text())
    scenes.props(job["props"])
    room = world(job)
    room.restore(folder/"room.npz")
    before = json.loads((folder/"task.json").read_text())
    verified = [i for i,s in enumerate(before["steps"],1) if s["state"]=="verified"]
    try:
        task = task_sequence.resume(folder/"task.json",room)
        final = task.go()
        truth = room.grader.finished(task.plan,room.data)
    except task_sequence.CheckpointError as exc:
        final,truth = dict(before,status="stopped",stop=dict(code=exc.code)),[]
    (folder/"result.json").write_text(json.dumps(dict(
        status=final["status"],code=(final["stop"] or {}).get("code"),reason=(final["stop"] or {}).get("reason"),truth=truth,attempts=room.attempts,
        repeated=[a["step"] for a in room.attempts if a["step"] in verified])))


def run(job):
    from pipeline.training import task_sequence
    scenes.props(job["props"])
    start,log = time.time(),[]
    case = job["case"]
    allowed,silent = CASES[case]
    event = dict(done=False)
    try:
        hook = None
        if case=="blackout_in_the_carry":
            hook = lambda frame:None if log and log[-1]=="carry" else frame
        room = world(job,hook=hook)
        room.disturb = meddle(job,room,log,event)
        phase = case.rsplit("_in_",1)[1] if case.startswith("interrupted") and "_in_" in case else None
        step = 2 if "second" in case else 1
        ticks = dict(n=0)
        if phase:
            def check():
                ticks["n"] += bool(log and log[-1]==phase and len(room.attempts)==step-1)
                return ticks["n"]<=3            # a few frames into the phase
            room.stop_check = check
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            task = task_sequence.start(request(job),room,folder/"task.json")
            stop = None
            if case=="interrupted_between_steps":
                stop = lambda:not room.attempts
            final = task.go(check=stop)
            row = dict(status=final["status"],code=(final["stop"] or {}).get("code"),reason=(final["stop"] or {}).get("reason"),truth=room.grader.finished(task.plan,room.data),
                       attempts=room.attempts,repeated=[])
            if final["status"]=="interrupted":
                room.snapshot(folder/"room.npz")
                (folder/"job.json").write_text(json.dumps(job))
                subprocess.run([sys.executable,__file__,"--child",str(folder)],check=True,timeout=300)
                second = json.loads((folder/"result.json").read_text())
                row = dict(second,attempts=row["attempts"]+second["attempts"],resumed=True)
            row["commands"] = final["commands"]
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return dict(job,status="error",code=repr(exc),right=False,why=["error"],seconds=round(time.time()-start,1))
    why = []
    if row["status"] not in allowed:
        why.append("ended as "+row["status"])
    if silent and row["commands"]:
        why.append("moved on an unresolved request")
    if row["repeated"]:
        why.append("repeated a finished step")
    if row["status"]=="done" and not all(row["truth"]):
        why.append("said done but was not")
    if any(a["evidence"]["touched"] or a["evidence"]["other_motion_m"]>=.015 for a in row["attempts"]):
        why.append("touched or moved something else")
    # A task that ended before the event shows nothing about it.
    needs = case.startswith(("moved","target_removed","finished_step","step_undone"))
    if (needs and not event["done"] or case.startswith("interrupted") and not row.get("resumed")
            or case=="blackout_in_the_carry" and row["code"]!="blind"):
        why.append("the event never happened")
    return dict(job,**row,right=not why,why=why,phases=log,seconds=round(time.time()-start,1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child")
    parser.add_argument("--names",choices=("given","camera"),default="given")
    parser.add_argument("--seeds",type=int,nargs="+",default=[66100000])
    parser.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.child:
        return child(args.child)
    props = (*bench.KINDS,"book")
    scenes.props(props)
    rows = [json.loads(line) for line in args.out.read_text().splitlines()] if args.out.exists() else []
    done = {(r["seed"],r["station"],r["case"]) for r in rows}
    todo = [dict(seed=s,station=w,case=c,names=args.names,props=props) for c in args.cases for s in args.seeds
            for w in ("kitchen","workshop") if (s,w,c) not in done]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("a") as stream:
        for row in pool.map(run,todo):
            rows.append(row)
            stream.write(json.dumps(row)+"\n")
            stream.flush()
            print("ok  " if row["right"] else "FAIL",row["case"],row["station"],row["seed"],row["status"],row["code"],row.get("reason"),row["why"],row["seconds"],"s",flush=True)
    print(sum(r["right"] for r in rows),"of",len(rows),"ended as they should")


if __name__=="__main__":
    main()
