#!/usr/bin/env python3
"""Every kind of request in both synthetic measured rooms: the rooms with things to handle, and the runs that count.

The rooms are the committed test rooms. Their plain shapes are swapped for models that the camera can recognise, the way a
person does it in the Builder, and the galley's fridge and the bookcase get a hinged door. Sizes, weights and grip are in the record.
"""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import calibrated_room as rooms  # noqa: E402
from pipeline.training import room_manipulation, scan_room  # noqa: E402

FIXTURES = ROOT / "tests/fixtures/rooms"
# label, model, size in metres, solid shape, weight, place on the surface in room metres, turn
MUG, CUP = ("kitchenware_mug_b01", (.074, .1078, .085), "cylinder", .21), ("kitchenware_cup_a01", (.0726, .0726, .113), "cylinder", .16)
BOOK = ("morpheus_book", (.12, .165, .0243), "box", .22)
LARGE = (.16, .22, .0324), .45     # the first test book, m and kg; the galley camera often does not pick it out
THINGS = {
    "galley": [("mug", *MUG, (.16, .88), .3), ("book", *BOOK, (-.14, .93), -math.pi / 2)],
    "reading-room": [("cup", *CUP, (.05, -.20), 0.), ("book", *BOOK, (.04, .12), 0.)],
}
DOORS = {
    "galley": dict(id="fridge-door", label="fridge door", collider="fridge", hinge="right",
                   panel=dict(position=[1.35, .660, 1.25], size=[.48, .03, .90]), handle=[1.17, .600, 1.05], reviewed=True),
    "reading-room": dict(id="cabinet-door", label="cabinet door", collider="bookcase", hinge="left",
                         panel=dict(position=[-1.0, 1.21, 1.20], size=[.44, .02, .60]), handle=[-.84, 1.155, 1.05], reviewed=True),
}


def furnished(name, *, moved=None, large=False):
    """The record of a test room with things to handle. ``moved`` gives other places on the surface by label."""
    record = json.loads((FIXTURES / f"{name}.json").read_text())
    height = next(c["position"][2] + c["size"][2] / 2 for c in record["environment"]["colliders"] if c.get("role") == "surface")
    replaced = [o["replaces"] for o in record["objects"]]
    objects = []
    for i, (label, asset, size, shape, mass, at, yaw) in enumerate(THINGS[name]):
        x, y, yaw = (moved or {}).get(label, (*at, yaw))
        if label == "book" and large:
            size, mass = LARGE
        objects.append(dict(id=label.replace(" ", "-"), label=label, assetId=asset, position=[x, y, height + size[2] / 2], quaternion=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
                            dimensions=list(size), shape=shape, massKg=mass, movable=True, reviewed=True, replaces=replaced[i] if i < len(replaced) else None))
    return dict(record, objects=objects, doors=[copy.deepcopy(DOORS[name])])


def store_with(name, folder=None, **options):
    from pipeline.training.room_service import RoomStore
    store = RoomStore(Path(folder or tempfile.mkdtemp()))
    upload = store.folder / "scans/upload"
    upload.parent.mkdir(parents=True, exist_ok=True)
    upload.write_bytes((FIXTURES / f"{name}.spz").read_bytes())
    store.add_scan(upload, name + ".spz")
    return store, store.create(furnished(name, **options))


def scattered(name, seed):
    """Another arrangement of the same things: anywhere on the surface where they do not touch, whether or not the hand reaches it."""
    rng = np.random.default_rng(seed)
    box = scan_room.work_cell(rooms.normalise(dict(furnished(name))) | dict(id="room", digest="d", revision=1, statics=_statics(name)), None)
    cell = np.array(box.cell).reshape(4, 4).T
    x0, y0, x1, y1 = box.surface
    for _ in range(2000):
        spots, taken = {}, []
        for label, _, size, *_ in THINGS[name]:
            radius = max(size[:2]) / 2
            at = rng.uniform((x0 + radius + .02, y0 + radius + .02), (x1 - radius - .02, y1 - radius - .02))
            blocked = any(math.hypot(*(max(r[k] - at[k], at[k] - r[k + 2], 0) for k in range(2))) < radius + .03 for r, _ in box.obstacles)
            if blocked or any(math.dist(at, other) < radius + far + .04 for other, far in taken):
                break
            taken.append((at, radius))
            x, y, _, _ = np.linalg.inv(cell) @ (*at, 0., 1.)
            spots[label] = float(x), float(y), float(rng.uniform(-math.pi, math.pi)) if size[0] != size[1] else 0.
        else:
            return spots
    raise RuntimeError("No arrangement was found.")


def turned(name, seed):
    """The measured places, with the book turned any way at all."""
    return {label: (*at, float(np.random.default_rng([seed, 2]).uniform(-math.pi, math.pi)) if label == "book" else yaw) for label, *_, at, yaw in THINGS[name]}


def facing(place):
    """Which side of the book the robot looks at. Its spine is on the low side of its own x axis."""
    from pipeline.training.kitchen_manipulation_physics import BASE
    book = next((o for o in place.items if o["category"] == "book"), None)
    if book is None:
        return None
    to_robot = np.subtract(BASE[:2], book["xy"])
    along = -float(np.array((math.cos(book["yaw"]), math.sin(book["yaw"]))) @ to_robot) / math.hypot(*to_robot)
    return "spine" if along > math.sqrt(.5) else "pages" if along < -math.sqrt(.5) else "end"


def _statics(name):
    record = rooms.normalise(furnished(name))
    return rooms.resolve_statics(record["environment"]["colliders"], record["objects"])[0]


def other_door(name, seed):
    """The same fridge with another front: hinge side, width, handle height and weight."""
    rng = np.random.default_rng(seed)
    door = copy.deepcopy(DOORS[name])
    width, side = float(rng.uniform(.36, .48)), int(rng.choice((-1, 1)))
    x, _, z = door["panel"]["position"]
    door.update(hinge="right" if side < 0 else "left", massKg=float(rng.uniform(1., 5.)), damping=float(rng.uniform(.06, .14)), friction=float(rng.uniform(.02, .04)))
    door["panel"]["size"][0] = width
    door["handle"] = [x + side * (width / 2 - float(rng.uniform(.04, .07))), door["handle"][1], float(rng.uniform(1.0, 1.12))]
    return door


def trial(name, action, seed, *, moved, budget=300., book="small"):
    """One start of one kind of request. The request is drawn from what the room says is possible; refusals before that are counted apart."""
    import time
    from pipeline.training import kitchen_manipulation, vision_manipulation
    began = time.monotonic()
    check = lambda: time.monotonic() - began < budget
    row = dict(room=name, action=action, seed=seed, arrangement=moved or "as measured")
    if action == "open":
        store, record = store_with(name)
        if moved:
            record = store.change(record["id"], dict(baseDigest=record["digest"], doors=[other_door(name, seed)]))
        door, task = room_manipulation.named_door(record, "open the " + record["doors"][0]["label"])
        try:
            place = room_manipulation.door_place(record, door, store.scan(record["source"]["sha256"]))
        except room_manipulation.NoDoor as exc:
            return dict(row, status="refused", code=exc.code, reason=str(exc))
        skill = kitchen_manipulation.discover(task, seed=seed, place=place, check=check)
        held = kitchen_manipulation.revalidate(skill, seed=seed % 2 ** 32, place=place, check=check) if skill["status"] == "passed" else None
        success = held is not None and held["passed"] == held["total"]
        return dict(row, text="Open the " + door["label"], status="passed" if success else "failed", code=skill.get("failure_code") or (None if success else "held_starts" if held else "no_program"),
                    reason=skill["reason"], trials=skill["trials"], held=held and [held["passed"], held["total"]], evidence=skill["evidence"], seconds=round(time.monotonic() - began, 1))
    spots = {"moved": scattered, "turned": turned}[moved](name, seed) if moved else None
    store, record = store_with(name, moved=spots, large=book == "large")
    place = room_manipulation.workplace(record, store.scan(record["source"]["sha256"]))
    row.update(book=book, facing=facing(place), bookTurnDeg=round(math.degrees(spots["book"][2])) if spots else None)
    rows = [r for r in place.actions() if r["action"] == action]
    ready = [r for r in rows if r["ready"]]
    if not ready:
        return dict(row, status="refused", code=sorted({r["code"] for r in rows}), reason="Nothing of this kind is possible in this arrangement.")
    chosen = ready[int(np.random.default_rng([seed, 1]).integers(len(ready)))]
    row.update(text=chosen["text"], possible=len(ready))
    if action in ("lift", "move"):
        result = vision_manipulation.run(chosen["text"], room=place, pose_seed=seed, record=False, check=check)
        return dict(row, status="passed" if result["success"] else "failed", code=result["failure_code"], reason=result["reason"], evidence=_short(result["evidence"]),
                    recognition=(result.get("recognition") or {}).get("status"), matched={k: v for k, v in (result.get("recognition") or {}).items() if k in ("matched_by", "confidence", "picture")}, seconds=round(time.monotonic() - began, 1))
    from pipeline.training import task_sequence
    from pipeline.training.task_world import SimulatedWorld
    world = SimulatedWorld(place.variation(seed)["semantic_objects"], station=place, check=check)
    task = task_sequence.start(chosen["text"], world, Path(tempfile.mkdtemp()) / "task.json")
    final = task.go(check=check)
    truth = world.grader.finished(task.plan, world.data)
    stop = final["stop"] or {}
    success = final["status"] == "done" and all(truth)
    if final["status"] == "interrupted":
        # The only cancellation source in this harness is the per-room wall-clock budget.
        stop = dict(code="time_limit", reason=f"The measured-room run exceeded {budget:g} seconds.")
    return dict(row, status="passed" if success else "failed", code=stop.get("code") or (None if success else "final_check"), reason=stop.get("reason"), claimed=final["status"] == "done",
                truth=[bool(t) for t in truth], replans=final["replans"], matched=dict(world.matched), seconds=round(time.monotonic() - began, 1))


def _short(evidence):
    return {k: v for k, v in (evidence or {}).items() if k not in ("object", "hinge") and not isinstance(v, (list, dict))}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", nargs="+", default=list(THINGS))
    parser.add_argument("--actions", nargs="+", default=["lift", "move", "on", "beside", "open"])
    parser.add_argument("--seed", type=int, help="first seed; without it the script only lists what can be asked")
    parser.add_argument("--count", type=int, default=4, help="starts per room and action; every second one has the things in other places")
    parser.add_argument("--arrangements", nargs="+", choices=("measured", "turned", "moved"), default=["measured", "moved"], help="taken in turn; “turned” keeps the places and turns the book any way")
    parser.add_argument("--book", choices=("small", "large"), default="small")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for name in args.rooms if args.seed is None else ():
        store, record = store_with(name)
        place = room_manipulation.workplace(record, store.scan(record["source"]["sha256"]))
        print(name, "low", place.low, "surface", place.area.surface)
        for row in place.actions():
            print("  ", "yes" if row["ready"] else "no ", row["text"], "" if row["ready"] else f"({row['code']}) {row['reason']}")
    if args.seed is None:
        return
    done = set()
    if args.out and args.out.exists():          # carry on after an interrupted run
        done = {(r["room"], r["action"], r["seed"]) for r in map(json.loads, args.out.read_text().splitlines())}
    for i in range(args.count):
        for action in args.actions:
            for name in args.rooms:
                seed = args.seed + 1000 * list(THINGS).index(name) + 10000 * ["lift", "move", "on", "beside", "open"].index(action) + i
                if (name, action, seed) in done:
                    continue
                kind = args.arrangements[i % len(args.arrangements)]
                row = trial(name, action, seed, moved=None if kind == "measured" else kind, book=args.book)
                print(row["status"], name, action, row["arrangement"], row.get("facing"), row.get("text"), row.get("code"), row.get("reason"), row.get("seconds"), flush=True)
                if args.out:
                    with args.out.open("a") as out:
                        out.write(json.dumps(row, default=float) + "\n")


if __name__ == "__main__":
    main()
