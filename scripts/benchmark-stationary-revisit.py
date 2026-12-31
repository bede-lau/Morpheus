"""Paired stationary revisit after restart, one JSON line per sensor.

benchmark-stationary-revisit.py ASSETS --vocabulary words.txt --seed 69072830
    --sensor 0-0.npz [--sensor 1-0.npz ...] [--require-ten] [--manifest manifest.json]

One sparse enrollment supplies four independent SQLite restores. Cached SigLIP 2
crop vectors are shared by exact image digest. This is an accuracy test, not a
latency comparison. Only camera arrays are provided to the mapper.
"""

import argparse
import json
import os
import runpy
import sys
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

bench = runpy.run_path(str(Path(__file__).with_name("benchmark-mapper-return.py")))
scene = bench["scene"]
RoomMapper = bench["RoomMapper"]
FastEmbedding = bench["FastEmbedding"]
OpenVocabulary = bench["OpenVocabulary"]
SLOTS = 320
DONORS = 12
SHIFT_MM = 60


def fixtures(names, seed):
    labels = sorted(names)
    if len(labels) < DONORS + 2:
        raise ValueError("Need twelve donor meshes and at least two original meshes")
    hashes = [
        sha256(scene["local_props"].load(n).triangles.tobytes()).digest()
        for n in labels
    ]
    if len(set(hashes)) != len(labels):
        raise ValueError("A renamed mesh could leak into the control")
    # Same split and original geometry as benchmark-room-substitutions.py.
    np.random.default_rng(seed).shuffle(labels)
    originals = scene["fixture"](labels[DONORS:], seed)
    donors = scene["fixture"](labels[:DONORS], seed + 1)
    if len(originals) != SLOTS or len(donors) != SLOTS:
        raise ValueError("Expected 320 occupied slots")
    swapped = [
        (mesh, prior[1].copy(), lo, hi)
        for prior, (mesh, _, lo, hi) in zip(originals, donors, strict=True)
    ]
    return originals, swapped


def capture(draws, pieces, k, pose, stamp):
    # Scene time stays at zero. t=7 would permute the first eighty slots.
    maps = {}
    frame, boxes, _ = scene["render"](
        draws[0], pieces, 0, sensor_k=k, camera=pose, owner_maps=maps
    )
    detail, _, _ = scene["render"](
        draws[1], pieces, 0, sensor_k=k, camera=pose, robot_detail=True
    )
    frame["stamp"] = detail["stamp"] = stamp
    if not np.array_equal(frame["world_from_camera"], detail["world_from_camera"]) or (
        stamp and not np.array_equal(frame["world_from_camera"], pose)
    ):
        raise ValueError("Unregistered revisit")
    return frame, detail, boxes, maps[0]


def observe(folder, bank, images, enabled):
    frame, detail, boxes, pixels = images
    with RoomMapper(
        folder / "native.sqlite",
        "room",
        vocabulary=bank,
        visual_memory=True,
        reproject=True,
        support_levels=True,
        relocate=True,
        follow_moves=True,
        geometry_preview=True,
        latest_keyframe=True,
        preview_history=True,
        preview_checkpoint=folder / "preview.sqlite",
        cell_landmarks=True,
        stationary_revisit=enabled,
    ) as mapper:
        prior = {r["id"] for r in bench["_native_snapshot"](mapper)}
        job = mapper.submit(**frame, preview_detail=detail, check_detail_splits=True)
        job.result()
        report = job.mapped.result()
        job.preview.result()
    if report["stamp"] != frame["stamp"]:
        raise ValueError("Stale mapped report")
    rows = report["detections"]
    verified, claims, duplicates = bench["_owner_evidence"](frame, pixels, boxes, rows)
    objects = report["objects"]
    observed = {r["id"] for r in rows if r["id"] is not None}
    observed.update(r["id"] for r in objects if r["last_seen"] == frame["stamp"])
    return {
        "prior": prior,
        "saved": {r["id"] for r in objects},
        "observed": observed,
        "verified": verified,
        "claims": claims,
        "duplicates": duplicates,
        "visible": {i for i, box in enumerate(boxes) if box is not None},
    }


def grade(initial, current, *, substitute):
    old = initial["saved"] | initial["observed"]
    if initial["prior"] or not initial["saved"] or current["prior"] != initial["saved"]:
        raise ValueError("Restart did not restore the full original inventory")
    first, last = initial["verified"], current["verified"]
    matched = sorted(first.items() & last.items()) if not substitute else []
    used = current["observed"] & old
    if substitute:
        # Includes partial, disputed and unpaired proposals, even with no ray.
        wrong = used
    else:
        wrong = {
            key
            for key in used
            if key in current["duplicates"]
            or len(
                initial["claims"].get(key, set()) | current["claims"].get(key, set())
            )
            > 1
        }
    return {
        "visible": len(current["visible"]),
        "initial_visible_again": len(first.keys() & current["visible"]),
        "verified": len(last),
        "retained": len(matched),
        "pairs": matched,
        "used_old": len(used),
        "false_reuse": len(wrong),
        "false_reuse_ids": sorted(wrong),
    }


def simulate(draws, bank, names, k, seed, folder):
    bank.encoder.clear_cache()
    originals, donors = fixtures(names, seed)
    source = folder / "enrollment"
    source.mkdir()
    initial = capture(draws, originals, k, 0, 0)
    pose = bench["_revisit_pose"](initial[0]["world_from_camera"], SHIFT_MM)
    baseline = observe(source, bank, initial, True)
    result = {
        "seed": seed,
        "slots": SLOTS,
        "donor_meshes": DONORS,
        "offset_mm": SHIFT_MM,
        "cell_landmarks": True,
        "initial": len(baseline["verified"]),
        "enrolled": len(baseline["saved"]),
        "baseline": {"stationary_revisit": False},
        "candidate": {"stationary_revisit": True},
    }
    for condition, pieces in (("positive", originals), ("replacement", donors)):
        images = capture(draws, pieces, k, pose, 1)
        for arm in ("baseline", "candidate"):
            target = folder / f"{condition}-{arm}"
            target.mkdir()
            bench["_clone_checkpoint"](source, target)
            current = observe(target, bank, images, result[arm]["stationary_revisit"])
            result[arm][condition] = grade(
                baseline, current, substitute=condition == "replacement"
            )
    a, b = result["baseline"], result["candidate"]
    result["gain"] = b["positive"]["retained"] - a["positive"]["retained"]
    result["passed"] = bool(
        result["gain"] >= 0
        and b["positive"]["retained"]
        and b["replacement"]["verified"]
        and not b["replacement"]["false_reuse"]
        and not b["positive"]["false_reuse"]
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--sensor", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, help="Optional profile names keyed by sensor SHA-256"
    )
    parser.add_argument("--require-ten", action="store_true")
    args = parser.parse_args()
    hashes = [sha256(path.read_bytes()).hexdigest() for path in args.sensor]
    if len(set(hashes)) != len(hashes) or (args.require_ten and len(hashes) != 10):
        parser.error("Expected distinct sensor files and the requested count")
    profiles = {}
    if args.manifest:
        entries = json.loads(args.manifest.read_text())
        profiles = {row["sha256"]: row["profile"] for row in entries}
        if (
            len(entries) != len(profiles)
            or not set(hashes) <= profiles.keys()
            or len({profiles[k] for k in hashes}) != len(hashes)
        ):
            parser.error("Missing or duplicate camera profile")
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    props = scene["local_props"]
    words = args.vocabulary.read_bytes()
    failed = False
    props.load = lru_cache(60)(props.load)
    with TemporaryDirectory() as root:
        detail = Path(root) / "detail"
        detail.mkdir()
        draws = (
            scene["compile_renderer"](root, robot_sensor=True),
            scene["compile_renderer"](detail),
        )
        names = sorted(props.listing())
        with closing(FastEmbedding(survey=True, cache=1536)) as encoder:
            encoder.warmup()
            bank = OpenVocabulary(encoder, words.decode("utf-8").splitlines())
            for i, (sensor, digest) in enumerate(zip(args.sensor, hashes, strict=True)):
                with np.load(sensor, allow_pickle=False) as data:
                    if data["rgb"].shape != (480, 640, 3):
                        parser.error("Expected a native 640 by 480 sensor")
                    k = data["intrinsics"]
                with TemporaryDirectory(dir=root) as work:
                    row = simulate(draws, bank, names, k, args.seed + i, Path(work))
                row["sensor_sha256"] = digest
                row["profile"] = profiles.get(digest)
                row["vocabulary_sha256"] = sha256(words).hexdigest()
                print(json.dumps(row, allow_nan=False), flush=True)
                failed |= not row["passed"]
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
