"""Capture a fresh 65-frame, two-gap camera sweep in the simulator.

The same physical props swap once, then return to the original slots.
The camera keeps moving in one direction. No exposure is reused.
"""

import argparse
import json
import runpy
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
base = runpy.run_path(str(HERE / "render-continuous.py"))
VIEWS, WRISTS = base["ALL_VIEWS"], base["WRISTS"]
LEAVE, BACK, LEAVE_AGAIN, BACK_AGAIN, COUNT = base["LEAVE"], 29, 50, 56, 65
DETAIL_REQUEST_CAP = 24


def _detail_frames(frames):
    if (
        len(frames) > DETAIL_REQUEST_CAP
        or any(type(t) is not int or not 0 <= t < COUNT for t in frames)
        or len(set(frames)) != len(frames)
    ):
        raise ValueError("Invalid detail frame selection")
    return tuple(sorted(frames))


def _read_detail_plan(path, clips):
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate detail plan key")
        return fields

    plan = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(plan, dict) or plan.keys() != clips:
        raise ValueError("Detail plan must match the selected camera clips")
    result = {}
    for clip, requests in plan.items():
        if not isinstance(requests, list) or len(requests) > DETAIL_REQUEST_CAP:
            raise ValueError(f"Invalid detail request count for {clip}")
        pairs = set()
        for request in requests:
            if not isinstance(request, dict) or request.keys() != {
                "id",
                "start",
                "frame",
                "box",
            }:
                raise ValueError(f"Invalid detail request for {clip}")
            ident, start, frame, box = (
                request[k] for k in ("id", "start", "frame", "box")
            )
            if (
                type(ident) is not int
                or ident < 0
                or type(start) is not int
                or type(frame) is not int
                or not 0 <= start < frame < COUNT
                or not isinstance(box, list)
                or len(box) != 4
                or any(
                    type(x) not in (int, float) or not isfinite(x) or x < 0 for x in box
                )
                or not (box[0] < box[2] and box[1] < box[3])
                or (ident, frame) in pairs
            ):
                raise ValueError(f"Invalid or duplicate detail request for {clip}")
            pairs.add((ident, frame))
        result[clip] = _detail_frames({frame for _, frame in pairs})
    return result


def visible(t, i):
    if i == 2:
        return t >= base["ENTRIES"][i]
    return base["ENTRIES"][i] <= t < LEAVE or BACK <= t < LEAVE_AGAIN or t >= BACK_AGAIN


def arrange(t, poses, initial, *, route="default"):
    for i, pose in enumerate(poses):
        pose[:] = initial[i]
        if BACK <= t < LEAVE_AGAIN and i < 2:
            pose[:2] = initial[1 - i, :2]
        if route == "oblique":
            # Hold the mesh orientation and placement seed fixed while
            # changing how the props cross the moving line of sight.
            pose[0] += 0.0025 * np.sin(0.17 * t + i)
            pose[1] += 0.0055 * np.cos(0.22 * t - i)
        else:
            pose[1] += 0.008 * np.sin(0.28 * t + i)
        if not visible(t, i):
            pose[1] += 5


def offsets(view, n, *, route="default"):
    # Wrist offsets turn the robot base in radians. Other offsets move
    # the camera laterally in metres within its calibrated working range.
    extent = (
        WRISTS[view][-1]
        if view in WRISTS
        else {
            "pantry": 0.014,
            "so101": 0.008,
            "go2": 0.018,
            "stretch": 0.017,
            "panda": 0.009,
        }[view]
    )
    phase = np.linspace(0, 1, COUNT)
    if route == "oblique":
        # Offset the two trials toward opposite sides. These coefficients
        # keep every sample distinct from either original sweep. The slope
        # is >= 0.457 in u and |offset| <= 0.89 of the calibrated extent.
        u = 2 * phase - 1
        return extent * (0.735 * u + (-1) ** n * (0.155 + 0.139 * (1 - u**2)))
    if route != "default":
        raise ValueError("Unknown camera route")
    return extent * (2 * phase - 1 + (-1) ** n * 0.09 * np.sin(2 * np.pi * phase))


def _boxes(t, rgb, masks):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or len(masks) != 3:
        raise ValueError("Expected an RGB frame with three registered masks")
    boxes = []
    for i, mask in enumerate(masks):
        if mask.shape != rgb.shape[:2] or mask.dtype != np.bool_:
            raise ValueError("Unexpected camera mask")
        y, x = np.nonzero(mask)
        if bool(x.size) != visible(t, i):
            raise RuntimeError(f"Unexpected visibility at frame {t}, slot {i}")
        boxes.append(
            [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
            if x.size
            else None
        )
    return boxes


def render(
    root,
    so101,
    view,
    n,
    *,
    objects=None,
    panda=None,
    robosuite=None,
    textures=False,
    route="default",
    detail_frames=(),
):
    detail_frames = _detail_frames(detail_frames)
    if objects is not None and (len(objects) != 6 or len(set(objects)) != 6):
        raise ValueError("Expected two disjoint triples of local prop names")
    props = (
        base["SWAP_SETS"][n] if objects is None else tuple(objects[3 * n : 3 * n + 3])
    )
    seed = (266000 if objects is None else 267000) + 10 * n + VIEWS.index(view)
    path = offsets(view, n, route=route)
    dest = root / f"{view}-{n}"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    rig = runpy.run_path(str(HERE / "render-temporal-rgb.py"))
    args = SimpleNamespace(
        scene=view,
        so101=so101,
        panda=panda,
        robosuite=robosuite,
        wrist=WRISTS.get(view),
        textures=textures,
        props=props,
        index=0,
        arrange=partial(arrange, route=route),
        occlude=False,
        seed=seed,
        motion=[0.0] * COUNT,
        camera_offsets=path,
    )
    root.mkdir(parents=True, exist_ok=True)
    # Only publish fully captured clips. Partial exposures must not be
    # mistaken for a complete recording by a parallel benchmark process.
    with TemporaryDirectory(dir=root.parent) as temporary:
        folder = Path(temporary) / dest.name
        folder.mkdir()
        if detail_frames:
            args.detail_frames = detail_frames
            args.rgbd_folder = folder
        frames = []
        sensor = rig["kitchen" if view == "pantry" else "robot"]
        for t, (rgb, masks) in enumerate(sensor(args)):
            frames.append(_boxes(t, rgb, masks))
            if t in detail_frames:
                h, w = rgb.shape[:2]
                with Image.open(folder / f"detail-{t}.png", formats=("PNG",)) as image:
                    if image.mode != "RGB" or image.size != (3 * w, 3 * h):
                        raise ValueError(f"Invalid detail readout at frame {t}")
                    image.verify()
            Image.fromarray(rgb).save(folder / f"{t}.png", compress_level=1)
            if t % 20 == 0:
                print(dest.name, t, flush=True)
        if len(frames) != COUNT:
            raise RuntimeError("Incomplete two-gap exposure sequence")
        if detail_frames and {p.name for p in folder.glob("detail-*.png")} != {
            f"detail-{t}.png" for t in detail_frames
        }:
            raise ValueError("Unexpected detail readouts")
        truth = {
            "camera": view,
            "textured": textures,
            "miniature": False,
            "seed": seed,
            "objects": props,
            "return_frame": BACK,
            "second_return_frame": BACK_AGAIN,
            "frames": frames,
            "relocated": True,
            "continuous_distractor": True,
            "independent_trajectory": True,
            "camera_offsets": path.tolist(),
        }
        if route != "default":
            truth["route"] = route
        (folder / "truth.json").write_text(json.dumps(truth, allow_nan=False))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--objects", nargs=6)
    parser.add_argument(
        "--route",
        choices=("default", "oblique"),
        default="default",
        help="Oblique uses a separate camera sweep and diagonal prop motion",
    )
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=base["VIEWS"])
    parser.add_argument("--sets", nargs="+", type=int, choices=(0, 1), default=(0, 1))
    parser.add_argument("--so101", type=Path)
    parser.add_argument("--robosuite", type=Path)
    parser.add_argument("--panda", type=Path)
    parser.add_argument("--textures", action="store_true")
    parser.add_argument(
        "--detail-plan", type=Path, help="JSON from compare-active-detail.py plan"
    )
    args = parser.parse_args(argv)
    if "so101" in args.views and not args.so101:
        parser.error("--so101 is required for the SO-101 view")
    if "panda" in args.views and not args.panda:
        parser.error("--panda is required for the Panda view")
    if WRISTS.keys() & set(args.views) and not args.robosuite:
        parser.error("--robosuite is required for wrist views")
    if len(set(args.views)) != len(args.views) or len(set(args.sets)) != len(args.sets):
        parser.error("Duplicate views or sets")
    plan = {}
    if args.detail_plan is not None:
        clips = {f"{view}-{n}" for n in args.sets for view in args.views}
        try:
            plan = _read_detail_plan(args.detail_plan, clips)
        except (OSError, ValueError, OverflowError) as exc:
            parser.error(f"Invalid detail plan: {exc}")
        for clip in sorted(clips):
            dest = args.root / clip
            if dest.exists() or dest.is_symlink():
                raise FileExistsError(dest)
    for n in args.sets:
        for view in args.views:
            render(
                args.root,
                args.so101,
                view,
                n,
                objects=args.objects,
                panda=args.panda,
                robosuite=args.robosuite,
                textures=args.textures,
                route=args.route,
                detail_frames=plan.get(f"{view}-{n}", ()),
            )


if __name__ == "__main__":
    main()
