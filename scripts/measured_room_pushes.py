#!/usr/bin/env python3
"""Different pushes in the synthetic measured rooms: object, direction and distance vary, not only the seed.

Learning a push uses no random number, so the same request always gives the same program. Repeating it with another seed only
tests other unseen starts. Each row says how many tries the search made and whether it ended on tries or at the safety stop
on time. A push or a start that the safety stop ended counts as `ran_out_of_time`.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.training import discovery, scan_room  # noqa: E402
from pipeline.training.discovery_requests import parse_request  # noqa: E402
from pipeline.training.room_service import RoomStore  # noqa: E402

FIXTURES = ROOT / "tests/fixtures/rooms"
STARTS = 3


def cell(name):
    store = RoomStore(Path(tempfile.mkdtemp()))
    upload = store.folder / "scans/upload"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes((FIXTURES / f"{name}.spz").read_bytes())
    store.add_scan(upload, name + ".spz")
    return store.cell(store.create(json.loads((FIXTURES / f"{name}.json").read_text())))


def different(room, seed, count):
    """Pushes that the room allows, no two alike, the least used object first and in random order otherwise."""
    texts = scan_room.examples(room, limit=None, distances=(.06, .08, .10), every=True)
    rng = np.random.default_rng(seed)
    by_object = {}
    for text in rng.permutation(texts).tolist():
        by_object.setdefault(next(o.name for o in room.objects if f" {o.name} " in text), []).append(text)
    rows, queues = [], list(by_object.values())
    while len(rows) < count and any(queues):
        rows += [q.pop() for q in queues if q]
    return rows[:count], len(texts)


def late(skill, held):
    """Did the safety stop end the learning, or a start that then failed?"""
    ends = [skill["metrics"]] if held is None else [c["metrics"] for c in held["cases"] if not c["success"]]
    return any((e.get("search") or {}).get("stopped") == "time" for e in ends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", nargs="+", default=["galley", "reading-room"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=8, help="different pushes per room")
    parser.add_argument("--requests", nargs="+", help="learn these instead of drawing some")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for i, name in enumerate(args.rooms):
        room = cell(name)
        texts, possible = (args.requests, None) if args.requests else different(room, args.seed + 1000 * i, args.count)
        for k, text in enumerate(texts):
            goals, seed = parse_request(room, text), args.seed + 1000 * i + k
            began, load = time.monotonic(), os.getloadavg()[0]
            skill = discovery.discover(room, goals, seed=seed)
            held = discovery.revalidate(room, skill, goals, starts=STARTS, seed=seed) if skill["status"] == "passed" else None
            search = skill["metrics"]["search"]
            code = None if held and held["success"] else "ran_out_of_time" if late(skill, held) else "not_learned" if held is None else "unseen_starts"
            row = dict(room=name, text=text, seed=seed, possible=possible, status="failed" if code else "passed", code=code, reason=skill["reason"], **search,
                       error=skill["metrics"].get("error"), held=held and [held["passed"], held["total"]], load=round(load, 1), wall=round(time.monotonic() - began, 1),
                       starts=held and [dict(success=c["success"], reason=c["metrics"]["reason"], search=c["metrics"].get("search")) for c in held["cases"]])
            print(json.dumps(row), flush=True)
            if args.out:
                with args.out.open("a") as out:
                    out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
