"""Issue 34, end to end without a browser: measure, save, edit one size, reopen, compile, touch, move freely and learn a push.

    python scripts/calibrated-room-demo.py --room galley --out output/room-demo
    python scripts/calibrated-room-demo.py --room reading-room --out output/room-demo

Simulation only. Prints and saves every measured error, including failed runs.
"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import calibrated_room as rooms, room_physics                      # noqa: E402
from pipeline.training.discovery_physics import build                            # noqa: E402
from pipeline.training.discovery_service import DiscoveryJobs                    # noqa: E402
from pipeline.training.room_service import RoomStore, StaleRoom                  # noqa: E402

FIXTURES = ROOT / "tests/fixtures/rooms"
EDITS = {"galley": ("tea-box", 1, .07), "reading-room": ("candle", 2, .085)}      # object, axis, metres. Chosen before the first run.
SEED = 64_000_000


def upload(store, name):
    temporary = store.folder / "scans" / "upload-demo"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_bytes((FIXTURES / f"{name}.spz").read_bytes())
    store.add_scan(temporary, f"{name}.spz")
    return store.create(json.loads((FIXTURES / f"{name}.json").read_text()))


def measure(store, record, ident):
    """Sizes of the solid body in the room, in Discover, and as sent to the replay. Then contact and free motion."""
    item = next(o for o in record["objects"] if o["id"] == ident)
    cell = store.cell(record)
    shown = next(o for o in cell.objects if o.ident == ident)
    sizes = dict(record=item["dimensions"], roomBody=room_physics.collider_dimensions(room_physics.compile_scene(record), ident).tolist(),
                 discoverBody=room_physics.collider_dimensions(build(cell), "object_" + shown.name).tolist(), replay=list(shown.dimensions))
    return dict(digest=record["digest"], revision=record["revision"], sizes=sizes,
                worstErrorM=max(float(np.abs(np.subtract(v, item["dimensions"])).max()) for v in sizes.values()),
                push=room_physics.probe(record, ident, miss=False), around=room_physics.probe(record, ident, miss=True))


async def learn(jobs, record, task, seed):
    begun = time.monotonic()
    run = jobs.launch(record["id"], task, seed=seed, room_digest=record["digest"])
    await jobs.task
    done = jobs.read(run["id"])
    frames = done["frames"]
    drawn = {o["name"]: o.get("dimensions") for o in frames[-1]["objects"]} if frames else {}
    return dict(task=task, seed=seed, run=run["id"], status=done["status"], error=done.get("error"), failureCode=done.get("failure_code"),
                unseenStarts=f"{done['revalidation']['passed']}/{done['revalidation']['total']}", trials=done["progress"]["trial"], frames=len(frames),
                revision=done["room_revision"]["revision"], drawnSizes=drawn, seconds=round(time.monotonic() - begun, 1))


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--room", choices=EDITS, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "output/room-demo")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tasks", type=int, default=2, help="how many of the suggested tasks to learn in each version")
    args = parser.parse_args()
    folder = args.out / args.room
    store = RoomStore(args.out / "rooms")
    jobs = DiscoveryJobs(folder / "runs", store)
    jobs.storage.mkdir(parents=True, exist_ok=True)
    ident, axis, metres = EDITS[args.room]
    truth = json.loads((FIXTURES / f"{args.room}.json").read_text())["truth"]
    before = upload(store, args.room)
    fit = before["calibration"]
    result = dict(room=args.room, id=before["id"], scale=dict(fitted=fit["scale"], truth=truth["metresPerUnit"], relativeError=fit["scale"] / truth["metresPerUnit"] - 1),
                  residual=fit["residual"], uncertainty=fit["uncertainty"], independentCheck=fit["checkResult"], cameraRegistration=before["cameraRegistration"],
                  removals=before["removals"], tolerances=dict(dimensionM=rooms.DIMENSION_TOLERANCE_M))
    checks = store.check(before, before["digest"])
    result["before"] = dict(measure(store, before, ident), ready=checks["ready"], problems=checks["problems"])
    result["before"]["runs"] = [await learn(jobs, before, task, args.seed + i) for i, task in enumerate(checks["workArea"]["examples"][:args.tasks])]
    store.change(before["id"], dict(baseDigest=before["digest"], objects=rooms.resize(before, ident, axis, metres)["objects"]))
    after = RoomStore(store.folder).load(before["id"])                          # reopened from disk
    old, new = (next(o for o in r["objects"] if o["id"] == ident) for r in (before, after))
    result["edit"] = dict(object=ident, axis="xyz"[axis], before=old["dimensions"], after=new["dimensions"],
                          untouchedAxesEqual=all(a == b for i, (a, b) in enumerate(zip(old["dimensions"], new["dimensions"])) if i != axis),
                          otherObjectsEqual=[o for o in before["objects"] if o["id"] != ident] == [o for o in after["objects"] if o["id"] != ident])
    checks = store.check(after, after["digest"])
    result["after"] = dict(measure(store, after, ident), ready=checks["ready"], problems=checks["problems"], cameraRegistration=after["cameraRegistration"]["status"])
    try:
        jobs.launch(before["id"], checks["workArea"]["examples"][0], seed=SEED, room_digest=before["digest"])
        result["staleJob"] = "started, which is wrong"
    except StaleRoom as exc:
        result["staleJob"] = f"refused: {exc}"
    result["after"]["runs"] = [await learn(jobs, after, task, args.seed + 100 + i) for i, task in enumerate(checks["workArea"]["examples"][:args.tasks])]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
