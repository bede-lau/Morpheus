"""Revisit 320 objects after a database restart, a shuffle and held-out substitutions.

Only registered camera arrays enter the mapper. Each substituted mesh is absent
from the enrollment frame. Any reused ID on its matched box counts as an error,
even if that ID came from an unpaired proposal rather than a scored object.
"""

import argparse
import json
import os
import runpy
import sqlite3
import tempfile
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

clutter = runpy.run_path(str(Path(__file__).with_name("benchmark-room-clutter.py")))
pairs = runpy.run_path(str(Path(__file__).with_name("benchmark-room-cameras.py")))[
    "pairs"
]


def make_scene(names, seed, replace, *, split_seed=None):
    labels = sorted(names)
    if not 2 <= replace < 80 or len(labels) < replace + 2:
        raise ValueError(
            "Reserve 2 to 79 substitutions and at least two original meshes"
        )
    rng = np.random.default_rng(seed)
    # A fixed split holds the same donors out of every camera's enrollment.
    split = rng if split_seed is None else np.random.default_rng(split_seed)
    split.shuffle(labels)
    # Reject renamed copies before splitting so a held-out mesh cannot leak.
    fingerprints = {
        sha256(clutter["local_props"].load(name).triangles.tobytes()).digest()
        for name in labels
    }
    if len(fingerprints) != len(labels):
        raise ValueError("Expected distinct mesh geometry")
    before = clutter["fixture"](labels[replace:], seed)
    held = clutter["fixture"](labels[:replace], seed + 1)
    # The renderer varies each instance's geometry but shares the original
    # contiguous face-color buffer across all copies of a source mesh.
    unique = {}
    for piece in held:
        unique.setdefault(id(piece[0][1]), piece)
    if len(unique) != replace:
        raise ValueError("Could not identify one instance per held-out mesh")
    after = list(before)
    changed = sorted(rng.choice(80, size=replace, replace=False).tolist())
    for index, item in zip(changed, unique.values(), strict=True):
        after[index] = item
    return before, after, set(changed)


def score(first, last, before_boxes, after_boxes, changed):
    def assigned(report, boxes):
        hits = pairs(boxes, report["detections"])
        return {i: d["id"] for i, d in hits.items() if d["id"] is not None}, hits

    original, _ = assigned(first, before_boxes)
    current, hits = assigned(last, after_boxes)
    prior = {row["id"] for row in first["objects"]}
    prior.update(d["id"] for d in first["detections"] if d["id"] is not None)
    owners = {v: k for k, v in original.items()}
    if len(owners) != len(original) or len(set(current.values())) != len(current):
        raise ValueError("Duplicate ID in matched boxes")
    moved = set(range(80)) - changed
    stationary = set(range(80, len(before_boxes)))
    correct = {
        i for i, key in current.items() if i not in changed and original.get(i) == key
    }
    recycled = {i for i, key in current.items() if key in prior}
    wrong = {
        i
        for i in recycled
        if i in changed or (current[i] in owners and owners[current[i]] != i)
    }
    uncertain = recycled - correct - wrong
    matched = {id(d) for d in hits.values()}
    fragments = [
        d for d in last["detections"] if id(d) not in matched and d["id"] in prior
    ]
    # Fragments entirely within a replacement's box are suspicious, but box
    # containment alone does not prove ownership. Keep these separate.
    suspicious = []
    for d in fragments:
        x, y, u, v = d["box"]
        for i in changed:
            b = after_boxes[i]
            if b and b[0] <= x and b[1] <= y and b[2] >= u and b[3] >= v:
                suspicious.append(d["id"])
                break
    return {
        "prior_ids": len(prior),
        "prior_matched": len(original),
        "replacements": len(changed),
        "replacement_located": len(changed & hits.keys()),
        "replacement_assigned": len(changed & current.keys()),
        "replacement_reuse": len(changed & recycled),
        "moved": len(moved),
        "moved_enrolled": len(moved & original.keys()),
        "moved_recovered": len(moved & correct),
        "stationary_enrolled": len(stationary & original.keys()),
        "stationary_recovered": len(stationary & correct),
        "wrong_owner": len(wrong),
        "unknown_prior_owner": len(uncertain),
        "unpaired_reused": len(fragments),
        "replacement_fragment_ids": sorted(suspicious),
        "errors": [
            {
                "target": i,
                "id": current[i],
                "source": owners.get(current[i]),
                "substitution": i in changed,
            }
            for i in sorted(wrong)
        ],
    }


def audit_surfaces(frames, reports, changed, owner_maps):
    """Give replacement surfaces a new owner even though they reuse a slot."""
    history = {}
    audits = []
    for (obs, boxes, _), report in zip(frames, reports, strict=True):
        owners = owner_maps[obs["stamp"]]
        if audits:
            owners = owners.copy()
            owners[np.isin(owners, list(changed))] += len(boxes)
        audits.append(
            clutter["audit_anchors"](obs, report["detections"], owners, history)
        )
    return audits


def read_only_revisit(db, scan, frame):
    """A new angle can change unrelated owners. Score it in a disposable map."""
    with tempfile.TemporaryDirectory() as folder:
        trial = Path(folder) / "extra-view.sqlite"
        with (
            closing(
                sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
            ) as source,
            closing(sqlite3.connect(trial)) as target,
        ):
            source.backup(target)
        scan(frame, trial)


def evaluate(
    frames,
    changed,
    db,
    bank,
    relocate,
    *,
    owner_maps=None,
    revisit=None,
    check_height=False,
    match_height=False,
):
    bank.encoder.clear_cache()
    reports = []
    times = []

    def scan(obs, path=db):
        with clutter["RoomMapper"](
            path,
            "substitutions",
            vocabulary=bank,
            visual_memory=True,
            reproject=True,
            steady=True,
            multiview=True,
            support_levels=True,
            relocate=relocate,
            check_height=check_height,
            match_height=match_height,
        ) as mapper:
            start = perf_counter()
            reports.append(mapper.submit(**obs, boxes=[]).result())
            times.append(round((perf_counter() - start) * 1000, 1))

    for obs, _, _ in frames:
        scan(obs)
    requests = [
        r
        for r in reports[-1].get("requests", ())
        if r.get("reason") == "identity_disputed" and r["action"] == "change_view"
    ]
    followup = None
    if requests and revisit is not None:
        # Acquire before scoring. The sensor receives no reference identities.
        followup, pixels = revisit()
        frame = followup[0]
        if frame["stamp"] <= frames[-1][0]["stamp"] or np.allclose(
            frame["world_from_camera"], frames[-1][0]["world_from_camera"]
        ):
            raise ValueError("Expected a fresh capture from a different pose")
        read_only_revisit(db, scan, frame)
    result = dict(
        relocate=relocate,
        elapsed_ms=times[:2],
        disputed_requests=len(requests),
        anchors=audit_surfaces(frames, reports[:2], changed, owner_maps)
        if owner_maps is not None
        else None,
        **score(*reports[:2], frames[0][1], frames[1][1], changed),
    )
    if followup is not None:
        target_boxes = {tuple(r["box"]) for r in requests}
        targets = [
            i
            for i, d in pairs(frames[1][1], reports[1]["detections"]).items()
            if tuple(d["box"]) in target_boxes
        ]
        initial = pairs(frames[0][1], reports[0]["detections"])
        final = pairs(followup[1], reports[2]["detections"])
        result["revisit"] = {
            "committed": False,
            "elapsed_ms": times[2],
            "targets": [
                {
                    "index": i,
                    "replacement": i in changed,
                    "original_id": initial.get(i, {}).get("id"),
                    "current_id": final.get(i, {}).get("id"),
                }
                for i in targets
            ],
            "anchors": audit_surfaces(
                [*frames, followup],
                reports,
                changed,
                {**owner_maps, frame["stamp"]: pixels},
            )[-1]
            if owner_maps is not None
            else None,
            **score(reports[0], reports[2], frames[0][1], followup[1], changed),
        }
    return result


def second_angle(draw, pieces):
    """Move the sensor 14.7 cm across the worktops without moving the objects."""
    owners = {}
    view = clutter["render"](draw, pieces, 7, camera=1, owner_maps=owners)
    view[0]["stamp"] = 8
    return view, owners[7]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("--vocabulary", required=True, type=Path)
    p.add_argument("--seed", type=int, default=78001)
    p.add_argument("--replace", type=int, default=12)
    p.add_argument("--check-height", action="store_true")
    p.add_argument(
        "--match-height",
        action="store_true",
        help="Compare height veto alone with height-assisted recovery. Both arms use relocation",
    )
    p.add_argument(
        "--reinspect",
        action="store_true",
        help="Take one additional view when identity evidence conflicts",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    names = clutter["local_props"].listing()
    before, after, changed = make_scene(names, args.seed, args.replace)
    with tempfile.TemporaryDirectory() as tmp:
        draw = clutter["compile_renderer"](tmp)
        owner_maps = {}
        frames = [
            clutter["render"](draw, before, 0, owner_maps=owner_maps),
            clutter["render"](draw, after, 7, owner_maps=owner_maps),
        ]
        encoder = clutter["FastEmbedding"](survey=True)
        try:
            encoder.warmup()
            bank = clutter["OpenVocabulary"](
                encoder, args.vocabulary.read_text().splitlines()
            )
            for enabled in (False, True):
                db = Path(tmp) / f"{int(enabled)}.sqlite"
                relocate = enabled or args.match_height
                check_height = args.match_height or (enabled and args.check_height)
                result = evaluate(
                    frames,
                    changed,
                    db,
                    bank,
                    relocate,
                    owner_maps=owner_maps,
                    check_height=check_height,
                    match_height=enabled and args.match_height,
                    revisit=(lambda: second_angle(draw, after))
                    if args.reinspect
                    else None,
                )
                print(
                    json.dumps(
                        dict(
                            seed=args.seed,
                            mesh_count=len(names),
                            check_height=check_height,
                            match_height=enabled and args.match_height,
                            **result,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
        finally:
            encoder.close()


if __name__ == "__main__":
    main()
