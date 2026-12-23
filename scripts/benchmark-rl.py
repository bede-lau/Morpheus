"""Run paired native MuJoCo policy evaluations without any LLM calls."""
import argparse
import json
import platform
import sys
from pathlib import Path

import mujoco
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.benchmark_rl import PLANS, arm, kitchen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("kitchen", "arm", "both"), default="kitchen")
    parser.add_argument("--starts", type=int, default=3)
    parser.add_argument("--updates", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17, help="SO-101 optimization seed")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/benchmark-rl"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    suites = []
    if args.suite != "arm":
        suites.extend(kitchen(robot, args.starts) for robot in PLANS)
    if args.suite != "kitchen":
        suites.append(arm(args.updates, args.seed))
    for suite in suites:
        for row in suite:
            row.update(torch=torch.__version__, mujoco=mujoco.__version__, machine=platform.machine())
            path = args.out / f"{row['robot']}-{row['policy']}.json"
            path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
