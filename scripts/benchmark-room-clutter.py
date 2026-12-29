"""Controlled RGB-D survey of 320 physically rendered, repeated household meshes.

Use a directory of validated local GLB props. Names, world poses, visibility
buffers and fixture sizes are evaluation data. Only registered camera frames
enter RoomMapper. No physics, contact or hidden surface inference is tested.
"""

import argparse
import ctypes
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training import local_props
from pipeline.training.fast_embedding import FastEmbedding
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.room_mapper import RoomMapper

W, H = 1600, 1200
K = np.array([[1010.0, 0, 799.5], [0, 1010.0, 599.5], [0, 0, 1.0]])


def compile_renderer(tmp, *, robot_sensor=False):
    width, height = (640, 480) if robot_sensor else (W, H)
    out = Path(tmp) / "clutter.so"
    source = Path(__file__).with_name("room_clutter.c")
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O3",
            "-shared",
            "-fPIC",
            str(source),
            "-lm",
            "-o",
            str(out),
        ],
        check=True,
    )
    draw = ctypes.CDLL(str(out)).draw_clutter
    draw.restype = None
    array = np.ctypeslib.ndpointer
    draw.argtypes = [ctypes.c_int] * 4 + [
        array(dtype=np.float32, ndim=3, flags="C_CONTIGUOUS"),
        array(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS"),
        array(dtype=np.float64, shape=(3, 4), flags="C_CONTIGUOUS"),
        array(
            dtype=np.float32, shape=(height, width), flags=("C_CONTIGUOUS", "WRITEABLE")
        ),
        array(
            dtype=np.uint8,
            shape=(height, width, 3),
            flags=("C_CONTIGUOUS", "WRITEABLE"),
        ),
        array(
            dtype=np.int32, shape=(height, width), flags=("C_CONTIGUOUS", "WRITEABLE")
        ),
    ]
    return draw


def mesh_data(t, c):
    t = np.ascontiguousarray(t, dtype=np.float32)
    c = np.ascontiguousarray(c, dtype=np.uint8)
    if (
        t.ndim != 3
        or t.shape[1:] != (3, 3)
        or c.shape != (len(t), 3)
        or not 0 < len(t) <= 32000
        or not np.isfinite(t).all()
    ):
        raise ValueError("Invalid triangle or colour buffer")
    return t, c


def plane(x0, x1, y0, y1, z, color):
    vertices = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return mesh_data(vertices[[[0, 1, 2], [2, 3, 0]]], [color, color])


def fixture(names, seed):
    rng = np.random.default_rng(seed)
    models = []
    for name in names:
        mesh = local_props.load(name)
        models.append(mesh_data(mesh.triangles, mesh.colors))
    if len(models) < 2:
        raise ValueError("Supply at least two distinct meshes")
    order = rng.permutation(np.arange(320) % len(models))
    pieces = []
    for i in range(320):
        triangles, colors = models[order[i]]
        a = rng.uniform(-np.pi, np.pi)
        s = rng.uniform(0.065, 0.099)
        R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        rotated = triangles @ (R * s).T
        bound = np.max(np.abs(rotated[:, :, :2]))
        if bound > 0.048:
            rotated *= 0.048 / bound
        low = rotated.min((0, 1))
        high = rotated.max((0, 1))
        pieces.append(
            (mesh_data(rotated, colors), rng.uniform(-0.005, 0.005, 2), low, high)
        )
    return pieces


def render(
    draw,
    pieces,
    t,
    *,
    owner_maps=None,
    camera=None,
    sensor_k=None,
    robot_detail=False,
    motion_order=None,
):
    """Use the full-size draw for robot detail, with the robot's 640×480 K."""
    from scripts.room_zoom import raster

    if type(robot_detail) is not bool or (robot_detail and sensor_k is None):
        raise ValueError("robot_detail must be boolean and requires a 640×480 sensor_k")
    width, height, intrinsics = (W, H, K) if sensor_k is None else (640, 480, sensor_k)
    if sensor_k is not None:
        from pipeline.training.room_inventory import _View

        intrinsics = _View(None, sensor_k, np.eye(4)).k
        if robot_detail:
            if not (0 <= intrinsics[0, 2] < width and 0 <= intrinsics[1, 2] < height):
                raise ValueError("Expected a principal point inside the 640×480 sensor")
            # Pixel centres follow (u + 0.5) * scale - 0.5 on both axes.
            width, height = W, H
            intrinsics = (
                np.array([[2.5, 0, 0.75], [0, 2.5, 0.75], [0, 0, 1]]) @ intrinsics
            )
    rgb, z, owner, matrix, bounds = raster(
        draw,
        pieces,
        t,
        width,
        height,
        intrinsics,
        plane,
        camera=camera,
        motion_order=motion_order,
    )
    y, x = np.nonzero(owner >= 0)
    ids = owner[y, x]
    lo = np.full((320, 2), [width, height])
    hi = np.zeros((320, 2), int)
    xy = np.stack((x, y), axis=1)
    np.minimum.at(lo, ids, xy)
    np.maximum.at(hi, ids, xy + 1)
    boxes = [
        [*lo[i], *hi[i]] if n >= 16 else None
        for i, n in enumerate(np.bincount(ids, minlength=320))
    ]
    z[~np.isfinite(z)] = 0
    if owner_maps is not None:
        # Evaluation only. Never save owner labels with the camera arrays.
        owner_maps[t] = owner
    return (
        {
            "rgb": rgb,
            "depth": z,
            "intrinsics": intrinsics,
            "world_from_camera": matrix,
            "stamp": t,
        },
        boxes,
        bounds,
    )


def audit_anchors(obs, detections, pixels, history):
    """Check every ID against its actual surface ray, even unpaired fragments."""
    pose = obs["world_from_camera"]
    k = obs["intrinsics"]
    owners = []
    wrong = []
    uncertain = 0
    background = 0
    for d in detections:
        key = d["id"]
        if key is None:
            continue
        if d["position"] is None:
            uncertain += 1
            continue
        camera = (np.asarray(d["position"]) - pose[:3, 3]) @ pose[:3, :3]
        uvz = k @ camera
        if not np.isfinite(uvz).all() or uvz[2] <= 0:
            uncertain += 1
            continue
        x, y = np.rint(uvz[:2] / uvz[2]).astype(int)
        if not (
            0 <= y < pixels.shape[0] and 0 <= x < pixels.shape[1]
        ) or not np.isclose(obs["depth"][y, x], camera[2], atol=1e-5, rtol=0):
            uncertain += 1
            continue
        owner = int(pixels[y, x])
        if owner < 0:
            background += 1
        else:
            owners.append(owner)
        old = history.setdefault(key, owner)
        if old != owner:
            wrong.append([key, old, owner])
    return {
        "unique_meshes": len(set(owners)),
        "extra_ids": len(owners) - len(set(owners)),
        "background": background,
        "unscored": uncertain,
        "wrong": wrong,
    }


def route_score(sequence):
    """Cumulative checks on the same covered, removed and moved instances.

    The first 80 slots undergo removal. Count a slot even if never enrolled.
    A visible span is compared with the mesh extent only for evaluation.
    """
    if len(sequence) != 8:
        raise ValueError("A route needs all eight exposures")
    covered = {i for i, box in enumerate(sequence[3][0][:80]) if box is None}
    result = {"covered_and_removed": len(covered)}
    ids = sequence[0][1]
    passing = covered & ids.keys()
    result["enrolled"] = len(passing)
    for t, key in [
        (1, "view_two"),
        (2, "view_three"),
        (3, "occluded"),
        (4, "first_clear"),
        (5, "missing"),
        (6, "restart"),
        (7, "moved"),
    ]:
        _, seen, states, _, _ = sequence[t]
        if t in (3, 4, 5):
            expected = {3: "occluded", 4: "unconfirmed", 5: "missing"}[t]
            passing = {i for i in passing if states.get(ids[i]) == expected}
        else:
            passing = {i for i in passing if seen.get(i) == ids[i]}
        result[key] = len(passing)
    positions = set.intersection(*(sequence[t][3] for t in (0, 1, 2, 6, 7)))
    sizes = set.intersection(*(sequence[t][4] for t in (0, 1, 2, 6, 7)))
    result["inside_5mm"] = len(passing & positions)
    result["span_within_10mm"] = len(passing & positions & sizes)
    return result


def evaluate(
    frames,
    db,
    bank,
    enabled,
    *,
    relocate=False,
    owner_maps=None,
    clearance_m=None,
    check_height=False,
    match_height=False,
):
    pair = runpy.run_path(str(Path(__file__).with_name("benchmark-room-cameras.py")))[
        "pairs"
    ]
    bank.encoder.clear_cache()
    original = {}
    owners = {}
    anchor_history = {}
    with_gap = set()
    sequence = []
    for start, end in ((0, 6), (6, 8)):
        with RoomMapper(
            db,
            "clutter",
            vocabulary=bank,
            visual_memory=True,
            reproject=True,
            steady=True,
            multiview=True,
            expand_depth=True,
            support_levels=enabled,
            relocate=relocate,
            clearance_m=clearance_m,
            check_height=check_height,
            match_height=match_height,
        ) as mapper:
            for obs, boxes, bounds in frames[start:end]:
                t = obs["stamp"]
                begin = perf_counter()
                reports = mapper.submit(**obs, boxes=[]).result()
                elapsed = round((perf_counter() - begin) * 1000, 1)
                ds = reports["detections"]
                matched = pair(boxes, ds)
                seen = {i: d["id"] for i, d in matched.items() if d["id"] is not None}
                if not t:
                    original.update(seen)
                status = {r["id"]: r["status"] for r in reports["objects"]}
                if t == 3:
                    with_gap = {i for i in original if boxes[i] is None}
                errors = 0
                spans = []
                outside = []
                positioned, sized = set(), set()
                for i, key in seen.items():
                    errors += int(owners.setdefault(key, i) != i)
                    row = matched[i]
                    if row["position"] is not None:
                        low, high = bounds[i]
                        outside.append(
                            max(
                                float(np.max(low - row["position"])),
                                float(np.max(row["position"] - high)),
                                0,
                            )
                        )
                        spans.append(
                            np.abs(np.array(row["visible_span"]) - (high - low)).max()
                        )
                        if outside[-1] <= 0.005:
                            positioned.add(i)
                        if spans[-1] <= 0.010:
                            sized.add(i)
                sequence.append((boxes, seen, status, positioned, sized))
                yield {
                    **({"route": route_score(sequence)} if t == 7 else {}),
                    "support_levels": enabled,
                    "clearance_m": clearance_m,
                    "check_height": check_height or match_height,
                    "match_height": match_height,
                    "false_missing": sum(
                        status.get(k) == "missing"
                        for i, k in original.items()
                        if t not in (4, 5) or i >= 80
                    ),
                    "stamp": t,
                    "visible": sum(b is not None for b in boxes),
                    "regions": len(ds),
                    "located": len(matched),
                    "assigned": len(seen),
                    "same_as_first": sum(original.get(i) == k for i, k in seen.items()),
                    "removed_with_id": sum(i < 80 for i in original),
                    "occluded_expected": len(with_gap),
                    "occluded": sum(
                        status.get(original[i]) == "occluded" for i in with_gap
                    ),
                    "missing": sum(
                        status.get(k) == "missing"
                        for i, k in original.items()
                        if i < 80
                    ),
                    "returned": sum(
                        original.get(i) == k for i, k in seen.items() if i < 80
                    ),
                    "wrong_owner": errors,
                    "anchors": audit_anchors(obs, ds, owner_maps[t], anchor_history)
                    if owner_maps is not None
                    else None,
                    "named": sum(
                        bool(d.get("suggested_name")) for d in matched.values()
                    ),
                    "surface_samples": len(spans),
                    "anchor_outside_5mm": sum(x > 0.005 for x in outside),
                    "visible_span_mae_worst_axis_mm": round(
                        1000 * float(np.mean(spans)), 2
                    )
                    if spans
                    else None,
                    "elapsed_ms": elapsed,
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path, help="Directory of validated local GLBs")
    p.add_argument("--vocabulary", type=Path, required=True)
    p.add_argument("--seed", type=int, default=43703)
    p.add_argument("--clearance-m", type=float)
    p.add_argument("--check-height", action="store_true")
    p.add_argument(
        "--match-height",
        action="store_true",
        help="Compare height veto alone with height-assisted recovery. Both arms use --relocate",
    )
    p.add_argument("--save-views", type=Path)
    p.add_argument(
        "--relocate",
        action="store_true",
        help="Compare multi-level survey with and without translation recovery",
    )
    args = p.parse_args()
    if (args.check_height or args.match_height) and not args.relocate:
        p.error("--check-height or --match-height requires --relocate")
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    names = sorted(local_props.listing())
    pieces = fixture(names, args.seed)
    with tempfile.TemporaryDirectory() as tmp:
        draw = compile_renderer(tmp)
        owner_maps = {}
        frames = [render(draw, pieces, t, owner_maps=owner_maps) for t in range(8)]
        if args.save_views:
            args.save_views.mkdir(exist_ok=False, parents=True)
            for obs, _, _ in frames:
                np.savez(args.save_views / f"{obs['stamp']}.npz", **obs)
        encoder = FastEmbedding(survey=True)
        try:
            encoder.warmup()
            bank = OpenVocabulary(encoder, args.vocabulary.read_text().splitlines())
            for enabled in (False, True):
                relocate = args.match_height or (enabled and args.relocate)
                for record in evaluate(
                    frames,
                    Path(tmp) / f"{int(enabled)}.sqlite",
                    bank,
                    enabled or args.relocate,
                    relocate=relocate,
                    clearance_m=args.clearance_m,
                    check_height=args.match_height or (enabled and args.check_height),
                    match_height=enabled and args.match_height,
                    owner_maps=owner_maps,
                ):
                    print(
                        json.dumps(
                            {
                                "mesh_count": len(names),
                                "relocate": relocate,
                                "seed": args.seed,
                                **record,
                            },
                            allow_nan=False,
                        ),
                        flush=True,
                    )
        finally:
            encoder.close()


if __name__ == "__main__":
    main()
