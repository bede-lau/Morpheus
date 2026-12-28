#!/usr/bin/env python3
"""One request from its text to a saved skill, then replay it from three new starts in a fresh process.

learn: recognise, grasp, verified lift, three unseen starts, save. replay: load the file and run three other starts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def show(stage, result):
    evidence = result.get("evidence") or {}
    print(json.dumps(dict(stage=stage,pid=os.getpid(),start=result.get("pose_seed"),success=bool(result["success"]),
                          failure_code=result["failure_code"],lift=evidence.get("lift_height_max"),
                          hold_s=evidence.get("lift_terminal_hold_s"),neighbour_contact=evidence.get("distractor_contact"),
                          commands=result["commanded_control_steps"])),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot",default="so101")
    parser.add_argument("--request",default="avocado")
    parser.add_argument("--props",default="avocado,cup,apple")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--layout",default="tabletop")
    parser.add_argument("--learn-starts",type=int,default=907)
    parser.add_argument("--replay-starts",type=int,default=4242)
    parser.add_argument("--library",type=Path,required=True)
    parser.add_argument("--only-replay",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args()
    from pipeline.training import vision_manipulation as V

    task = "Pick up the "+args.request
    scene = dict(seed=args.seed,layout=args.layout,categories=args.props.split(","),robot=args.robot)
    if args.only_replay:
        skill = V.load_skill(args.library,task,args.robot)
        if skill is None:
            raise SystemExit("No saved skill could be loaded.")
        held = V.revalidate(skill,first=args.replay_starts,**scene)
        for case in held["cases"]:
            show("replay",case)
        print(f"replay {held['passed']}/3")
        raise SystemExit(0 if held["passed"]==3 else 1)
    result = V.run(task,**scene)
    show("learn",result)
    if not result["success"]:
        raise SystemExit(1)
    held = V.revalidate(result,first=args.learn_starts,**scene)
    for case in held["cases"]:
        show("unseen start",case)
    if held["passed"]!=3:
        raise SystemExit("Not saved: "+f"{held['passed']}/3 unseen starts.")
    V.save_skill(args.library,result,held)
    print("saved",args.library,flush=True)
    # A new interpreter shares nothing with this one but the file.
    raise SystemExit(subprocess.run([sys.executable,__file__,*sys.argv[1:],"--only-replay"]).returncode)


if __name__=="__main__":
    main()
