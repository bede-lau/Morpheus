"""Typed lifts in the built-in kitchen, one after another: "Pick up the fish" with two other things on the counter. Simulation only.

    python scripts/kitchen_lifts.py --objects fish truck --first 64902000 --count 8 --out lifts.jsonl [--controller vision] [--seeds 18]
Rows already in the file are skipped, so a stopped run carries on. `--controller search` is what the page uses by default."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OBJECTS = ["fish", "avocado", "water bottle", "toy car", "lantern", "truck", "stereo", "helmet", "chair", "cup", "lemon", "sponge", "bottle", "apple", "tape roll"]


def scene(name):
    if name == "fish":
        return "helmet", "fish", "chair"
    i = OBJECTS.index(name)
    return OBJECTS[(i + 4) % len(OBJECTS)], name, OBJECTS[(i + 9) % len(OBJECTS)]


def main():
    from pipeline.training import discovery_backdrop, semantic_lift, vision_manipulation
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", nargs="+", choices=OBJECTS, default=OBJECTS)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="*", default=[])
    parser.add_argument("--controller", choices=("search", "vision"), default="search")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not discovery_backdrop.registered_status()["registered_kitchen"]:
        raise SystemExit("The kitchen scan is missing here, so the pictures would show a stand-in background.")
    done = {(r["object"], r["seed"], r["mode"]) for r in map(json.loads, args.out.read_text().splitlines())} if args.out.exists() else set()
    for name in args.objects:
        for seed in (*args.seeds, *range(args.first, args.first + args.count)):
            if (name, seed, args.controller) in done:
                continue
            began, options = time.monotonic(), dict(seed=seed, categories=scene(name))
            task = "Pick up the " + name
            result = semantic_lift.discover(task, **options) if args.controller == "search" else vision_manipulation.run(task, record=False, **options)
            evidence = result.get("evidence") or {}
            row = dict(object=name, seed=seed, mode=args.controller, ok=bool(result["success"]), code=result.get("failure_code"), reason=result.get("reason"),
                       trials=result.get("trials"), how=result.get("grasp_recovery"), attempts=len(result.get("attempts") or []),
                       height=evidence.get("lift_height_max"), hold=evidence.get("lift_terminal_hold_s"), wall=round(time.monotonic() - began, 1),
                       segments=[list(p) for p in result.get("segments") or []])
            with args.out.open("a") as out:
                out.write(json.dumps(row, default=float) + "\n")
            print("passed" if row["ok"] else "failed", name, seed, row["code"], row["how"], row["wall"], flush=True)


if __name__ == "__main__":
    main()
