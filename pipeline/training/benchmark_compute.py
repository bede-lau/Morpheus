"""Matched SO-101 PPO runs. Explicit --paid is required for every Modal job."""
import argparse
import json
import os
import platform
import time

import mujoco
import torch

from . import compute, so101_ppo as ppo


def benchmark(target, seed, updates, sensor):
    torch.set_num_threads(1)
    setup = {"device": target, "sensor": sensor}
    if target in compute.GPUS:
        setup.update(device="modal", gpu=target, consent=True)
    meta = {"target": target, "updates": updates, "seed": seed, "sensor": sensor,
            "native": mujoco.__version__, "torch": str(torch.__version__),
            "hardware": platform.processor() or platform.machine()}
    start = time.monotonic()
    def report(point, clip):
        if point["update"] == 1:
            meta["firstUpdateSeconds"] = round(time.monotonic() - start, 3)
        if "solverLimitedWorlds" in point:
            meta["solverLimitedWorlds"] = meta.get("solverLimitedWorlds", 0) + point["solverLimitedWorlds"]
        if point["update"] == 0:
            meta["firstPreviewSeconds"] = round(time.monotonic() - start, 3)
        if point["update"] in (1, updates) or point["update"] % 10 == 0:
            print(json.dumps(dict(update=point["update"], target=target,
                                  elapsed=round(time.monotonic()-start, 2),
                                  placed=point["placed"])), flush=True)
    _, best, _, rows = compute.train(report, lambda: None, setup, seed=seed,
                                     updates=updates, notify=meta.update)
    elapsed = time.monotonic() - start
    count = sum(r["placed"] for r in rows)
    meta.update(seconds=round(elapsed, 3), selected=best, placed=count, trials=len(rows),
                lifted=sum(r["lifted"] for r in rows), episodes=updates * ppo.BATCH,
                qualified=count / len(rows) >= .80,
                meanErrorMm=round(sum(r["error"] for r in rows)*1000/len(rows), 3))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+", choices=["cpu", "cuda", *compute.GPUS])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--updates", type=int, default=ppo.UPDATES)
    parser.add_argument("--sensor", choices=["state","camera"], default="state")
    parser.add_argument("--paid", action="store_true")
    args = parser.parse_args()
    if any(target in compute.GPUS for target in args.targets):
        if not args.paid:
            parser.error("Cloud GPU time costs money. Pass --paid to submit.")
        os.environ["MORPHEUS_MODAL"] = "1"
    for target in args.targets:
        result = benchmark(target, args.seed, args.updates, args.sensor)
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
