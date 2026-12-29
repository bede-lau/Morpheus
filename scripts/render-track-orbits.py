"""Stage one anonymous optical inspection per two-gap simulation clip.

This is an offline camera probe. It assumes a freely positioned virtual sensor,
not a reachable robot pose. Only the RGB-D exposure and displayed box drive
the request. Render assets specify the original fixtures, never the target.
"""

import argparse
import hashlib
import json
import runpy
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image


def orbit(box, depth, transform, fx, fy, cx, cy, *, opposite=False):
    """Estimate the target from central measured rays, orbit and optically zoom."""
    x, y, u, v = box
    h, w = depth.shape
    if not (
        np.isfinite([fx, fy, cx, cy]).all()
        and 0 <= x < u <= w
        and 0 <= y < v <= h
        and fx > 0
        and fy > 0
    ):
        raise ValueError("Expected a calibrated, in-frame target")
    dx, dy = 0.22 * (u - x), 0.22 * (v - y)
    roi = depth[round(y + dy) : round(v - dy), round(x + dx) : round(u - dx)]
    valid = np.isfinite(roi) & (roi > 0)
    if not roi.size or valid.sum() < max(4, roi.size / 2):
        raise ValueError("Insufficient measured depth")
    z = float(np.median(roi[valid]))
    ray = np.array([((x + u - 1) / 2 - cx) / fx, ((y + v - 1) / 2 - cy) / fy, 1])
    target = transform[:3, 3] + transform[:3, :3] @ ray * z
    direction = transform[:3, 3] - target
    distance = np.linalg.norm(direction)
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid camera geometry")
    offset = -np.pi / 4 if opposite else np.pi / 4
    azimuth = np.arctan2(direction[1], direction[0]) + offset
    elev = np.deg2rad(25)
    unit = np.array(
        [np.cos(azimuth) * np.cos(elev), np.sin(azimuth) * np.cos(elev), np.sin(elev)]
    )
    right = np.cross(-unit, [0, 0, 1])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(-unit, right), -unit], axis=1)
    pose[:3, 3] = target + unit * distance * 0.65
    size = z * max((u - x) / fx, (v - y) / fy)
    focal = 0.61 * min(h, w) * 0.65 * distance / size
    angle = np.arccos(np.clip((direction / distance) @ unit, -1, 1))
    return pose, float(focal), float(np.rad2deg(angle))


def _capture(args, cfg, view, trial, selected, native):
    t = selected["frame"]
    kitchen = view == "pantry"
    seed = 267000 + 10 * trial + cfg["VIEWS"].index(view)
    path = cfg["offsets"](view, trial, route=args.route)

    def inspect(rgb, depth, transform, fx, fy, cx, cy, *, capture):
        if rgb.dtype != native.dtype or not np.array_equal(rgb, native):
            return None
        if depth.shape != rgb.shape[:2]:
            raise ValueError("Mismatched RGB and depth")
        pose, focal, angle = orbit(
            selected["box"],
            depth,
            transform,
            fx,
            fy,
            cx,
            cy,
            opposite=getattr(args, "opposite_orbit", False),
        )
        tic = perf_counter()
        for attempt, factor in enumerate((1.0, 0.75, 0.5, 0.25) if kitchen else (1.0,)):
            image = capture(pose, focal * factor)
            if image is not None:
                break
        else:
            raise ValueError("No side exposure included the registered background")
        return image, {
            "seed": seed,
            "optical_attempts": attempt + 1,
            "change_deg": angle,
            "focal_px": focal * factor,
            "render_ms": 1000 * (perf_counter() - tic),
        }

    sensor = runpy.run_path(str(args.scripts / "render-temporal-rgb.py"))[
        "kitchen" if kitchen else "robot"
    ]
    # Direct initialization is cheaper. If the renderer retains state,
    # retry the full prefix. Neither path accepts a single different byte.
    for start in (t, 0):
        settings = SimpleNamespace(
            scene=view,
            so101=args.so101,
            panda=args.panda,
            robosuite=args.robosuite,
            wrist=cfg["WRISTS"].get(view),
            textures=True,
            props=args.objects[3 * trial : 3 * trial + 3],
            index=0,
            arrange=lambda j, poses, initial, start=start: cfg["arrange"](
                j + start, poses, initial, route=args.route
            ),
            occlude=False,
            seed=seed,
            motion=[0.0] * (t + 1 - start),
            camera_offsets=path[start : t + 1],
            rgbd_frames={t - start},
            inspect_rgbd=inspect,
        )
        with closing(sensor(settings)) as generator:
            for _ in range(t - start):
                next(generator)
            _, result = next(generator)
            if result is not None:
                image, info = result
                if getattr(args, "opposite_orbit", False):
                    info["azimuth_offset_deg"] = -45
                return image, dict(info, replay_start=start)
    raise ValueError("Native replay did not reproduce the original pixels")


def select(rows, index):
    from pipeline.training.track_views import select_views

    runs = select_views(rows)
    # Alternate the first two sightings by camera and trial, before grading.
    rank = (index ^ (index // 2)) % 2
    if rank >= len(runs):
        raise ValueError("Missing preselected track")
    run = runs[rank]
    return run, run["views"][0]


def _save(image, destination):
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB exposure")
    h, w = image.shape[:2]
    length = min(h, w)
    square = image[
        (h - length) // 2 : (h + length) // 2, (w - length) // 2 : (w + length) // 2
    ]
    crop = Image.fromarray(square).resize((224, 224), Image.Resampling.LANCZOS)
    name = hashlib.sha256(crop.tobytes()).hexdigest() + ".png"
    crop.save(destination / name)
    return name


def stage(args):
    sys.path.insert(0, str(args.scripts.resolve().parent))
    cfg = runpy.run_path(str(args.scripts / "render-two-gaps.py"))
    if len(set(args.objects)) != 6:
        raise ValueError("Expected six distinct render assets")
    clips = sorted(args.reports.glob("*.json"))
    if {p.stem for p in clips} != {
        f"{view}-{n}" for view in cfg["VIEWS"] for n in (0, 1)
    }:
        raise ValueError("Expected both trials of all camera profiles")
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("Expected input reports and a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as parent:
        target = Path(parent) / "probe"
        images = target / "images"
        images.mkdir(parents=True)
        manifest = []
        for index, path in enumerate(clips):
            clip = path.stem
            view, trial = clip.rsplit("-", 1)
            data = json.loads(path.read_text())
            if (
                view not in cfg["VIEWS"]
                or trial not in ("0", "1")
                or data["clip"] != clip
                or data["start_frame"] != 0
                or len(data["rows"]) != cfg["COUNT"]
            ):
                raise ValueError("Mismatched two-gap track report")
            need = "robosuite" if view in cfg["WRISTS"] else view
            if need in ("robosuite", "panda", "so101") and getattr(args, need) is None:
                raise ValueError(f"Missing --{need} asset path for {view}")
            run, selected = select(data["rows"], index)
            with Image.open(
                args.root / clip / f"{selected['frame']}.png", formats=("PNG",)
            ) as source:
                native = np.asarray(source.convert("RGB"))
            image, info = _capture(args, cfg, view, int(trial), selected, native)
            manifest.append(
                dict(
                    clip=clip,
                    run=run,
                    path=_save(image, images),
                    native_sha256=hashlib.sha256(native.tobytes()).hexdigest(),
                    **info,
                )
            )
        (target / "manifest.json").write_text(
            json.dumps(manifest, allow_nan=False, indent=2)
        )
        target.rename(args.output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent)
    for key in ("root", "reports", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("so101", "robosuite", "panda"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--objects", nargs=6, required=True)
    parser.add_argument("--route", choices=("default", "oblique"), default="default")
    parser.add_argument(
        "--opposite-orbit",
        action="store_true",
        help="Inspect from -45 degrees instead of +45 at the same elevation.",
    )
    result = stage(parser.parse_args())
    print(
        json.dumps({"clips": len(result), "unique": len({r["path"] for r in result})})
    )


if __name__ == "__main__":
    main()
