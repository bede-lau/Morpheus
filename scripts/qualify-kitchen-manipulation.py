#!/usr/bin/env python3
"""Run the public kitchen manipulation qualification matrix."""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PROMPTS = {
    "open": "Open the cupboard",
    "lift": "Pick up the unfamiliar object",
    "angle": "Open the cupboard to 55 degrees",
    "numbered": "Pick up unfamiliar object 314",
    "combined": "Open the cupboard and pick up the unfamiliar object inside",
}
PHYSICS = {
    "baseline": {},
    "friction-20%": {"friction_scale": .8},
    "friction+20%": {"friction_scale": 1.2},
    "4ms": {"timestep": .004},
    "6ms": {"timestep": .006},
    "15iterations": {"iterations": 15},
    "40iterations": {"iterations": 40},
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--observation", choices=("camera","state"), default="camera")
    parser.add_argument("--blind", type=int, default=12, metavar="N",
                        help="evaluate lift and combined on N independent scene/object seed pairs (default: 12)")
    parser.add_argument("--json", type=Path, help="write detailed case results to this file")
    args = parser.parse_args(argv)
    if not 0<=args.blind<=64:
        parser.error("--blind must be between 0 and 64")

    import mujoco
    from pipeline.training.kitchen_manipulation import discover, evaluate, lift_replay_span, revalidate

    print(f"MuJoCo {mujoco.__version__}; observation={args.observation}", flush=True)
    print(f"{'Prompt':10} {'Physics':14} {'Seed':>4} {'Cold':>6} {'Held':>5} "
          f"{'Frozen':>6} {'Replan':>6} {'Trials':>6} {'Steps':>7} {'Seconds':>8}", flush=True)
    rows = []
    baseline = {}
    for name in dict.fromkeys(args.prompts):
        for condition, physics in PHYSICS.items():
            if args.baseline_only and condition != "baseline":
                continue
            for seed in dict.fromkeys(args.seeds):
                start = time.monotonic()
                skill = discover(PROMPTS[name], seed=seed, physics=physics, record=True,
                                 observation=args.observation)
                cold = skill["status"] == "passed"
                if cold and condition=="baseline":
                    baseline.setdefault(name,skill)
                held = revalidate(skill, starts=3, seed=907, physics=physics, record=True) if cold else None
                seconds = time.monotonic() - start
                row = dict(prompt=name, task=PROMPTS[name], condition=condition, physics=physics,
                           seed=seed, cold=cold, passed=cold and held["passed"] == held["total"],
                           held=held, seconds=seconds, trials=skill["trials"], steps=skill["steps"],
                           segments=len(skill["segments"]), variation=skill["variation"],
                           evidence=skill["evidence"], reason=skill["reason"],
                           perception=skill.get("perception"))
                if skill["evidence"] and any(goal["type"] == "lift" for goal in skill["goals"]):
                    row.update(lift_hold_s=skill["evidence"]["lift_terminal_hold_s"],
                               lift_replay_span_s=lift_replay_span(skill["frames"]))
                rows.append(row)
                held_cells = f'{held["passed"]}/3 {held["as_is"]:6} {held["replanned"]:6}' if held else "-/3      -      -"
                print(f"{name:10} {condition:14} {seed:4} {skill['status']:>6} {held_cells:>19} "
                      f"{skill['trials']:6} {skill['steps']:7} {seconds:8.2f}", flush=True)
    passed = sum(row["passed"] for row in rows)
    print(f"Qualified: {passed}/{len(rows)}", flush=True)
    rng = random.Random("camera-qualification-blind-v1")
    pairs = [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(args.blind)]
    blind = []
    for name in ("lift","combined"):
        if not pairs or name not in args.prompts:
            continue
        skill = baseline.get(name)
        entries = []
        for seed,object_seed in pairs:
            if skill is None:
                result = discover(PROMPTS[name],seed=seed,object_seed=object_seed,
                                  observation=args.observation,record=True)
                mode,success = "cold",result["status"]=="passed"
            else:
                result = evaluate(skill,seed=seed,object_seed=object_seed,allow_replan=True,
                                  record=True,phase="validate")
                mode,success = result["mode"],result["success"]
            evidence = result.get("evidence")
            entry = dict(prompt=name,seed=seed,object_seed=object_seed,success=success,mode=mode,
                         variation=result["variation"],evidence=evidence,perception=result.get("perception"))
            if evidence:
                entry.update(lift_hold_s=evidence["lift_terminal_hold_s"],
                             lift_replay_span_s=lift_replay_span(result["frames"]))
            entries.append(entry)
        blind.extend(entries)
        print(f'Blind {name}: {sum(row["success"] for row in entries)}/{len(entries)} '
              f'({sum(row["success"] and row["mode"]=="frozen" for row in entries)} frozen, '
              f'{sum(row["success"] and row["mode"]=="replanned" for row in entries)} replanned)', flush=True)
    lifts = [case for row in rows+blind for case in (row, *((row.get("held") or {}).get("cases", [])))
             if case.get("success", case.get("cold")) and "lift_hold_s" in case]
    if lifts:
        print(f'Minimum lift: {min(case["lift_hold_s"] for case in lifts):.3f}s physics, '
              f'{min(case["lift_replay_span_s"] for case in lifts):.3f}s replay', flush=True)
    if args.json:
        args.json.write_text(json.dumps({"mujoco": mujoco.__version__, "observation": args.observation,
                                         "cases": rows, "blind": blind}, indent=2, allow_nan=False)+"\n")
    return 0 if passed == len(rows) and all(row["success"] for row in blind) else 1


if __name__ == "__main__":
    sys.exit(main())
