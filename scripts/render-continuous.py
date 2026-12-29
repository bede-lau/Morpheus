"""Render moving RGB clips with staggered entries, an empty interval, and returns."""

import argparse
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

SETS = (("bear", "bus", "lamp"), ("dinosaur", "sneaker", "clock"))
SHORT_SETS = (("boat", "elephant", "flashlight"), ("robot", "helicopter", "headphones"))
SWAP_SETS = (("train", "cactus", "screwdriver"), ("mug", "speaker", "hair-dryer"))
VIEWS = ("pantry", "go2", "so101")
# Native RoboSuite eye_in_hand cameras. Joint angles are in radians. The
# work surface is z=0, the three slots straddle each camera's central ray.
# Values are (joint pose, slot centre xy, slot spacing, prop scale, yaw swing).
WRISTS = {
    "iiwa": ([0, 0.4, 0, -1.52, 0, 1.1, 0], (0.65, 0), 0.17, 0.057, 0.022),
    "ur5e": (
        [-0.47, -1.735, 2.15, -2.1, -1.59, -1.991],
        (0.50, -0.09),
        0.13,
        0.077,
        0.026,
    ),
    "kinova3": (
        [0, 0.36, 0, 1.30, 0, 1.60, -1.57],
        (0.435, -0.025),
        0.20,
        0.048,
        0.018,
    ),
    "jaco": (
        [3.192, 3.68, 0, 1.55, 0.05, 3.94, 3.142],
        (0.65, -0.04),
        0.14,
        0.067,
        0.017,
    ),
    "xarm7": ([0, -0.22, 0, 1.06, 0, 1.23, 0.32], (0.395, 0.015), 0.19, 0.044, 0.028),
}
ALL_VIEWS = (*VIEWS, "stretch", "panda", *WRISTS)
EXTRA_SETS = (("dog", "hammer", "keyboard"), ("scissors", "toaster", "airplane"))
COUNT = 86
ENTRIES = (4, 9, 14)
LEAVE = 23
RETURN = 75


def visible(t, i, back=RETURN, *, continuous_distractor=False):
    if continuous_distractor and i == 2:
        return t >= ENTRIES[i]
    return ENTRIES[i] <= t < LEAVE or t >= back


def render(
    root,
    so101,
    view,
    n,
    *,
    short_gap=False,
    swap=False,
    extra=False,
    miniature=False,
    panda=None,
    robosuite=None,
    objects=None,
    rgbd_frames=(),
    detail_frames=(),
    textures=False,
    stationary=False,
    continuous_distractor=False,
):
    if miniature and view != "so101":
        raise ValueError("Miniature fixtures require the SO-101 front camera")
    if continuous_distractor and (stationary or short_gap):
        raise ValueError("A continuous distractor requires a six-frame swap")
    extra = extra or objects is not None
    swap = swap or extra or continuous_distractor
    back = LEAVE + 6 if swap else LEAVE + 4 if short_gap else RETURN
    count = back + (COUNT - RETURN)
    if any(t < 0 or t >= count for t in (*rgbd_frames, *detail_frames)):
        raise ValueError("RGB-D or inspection frame index outside clip")
    props = (SWAP_SETS if swap else SHORT_SETS if short_gap else SETS)[n]
    if extra:
        props = EXTRA_SETS[n]
    if objects is not None:
        if len(objects) != 6 or len(set(objects)) != 6:
            raise ValueError("Expected two disjoint triples of local prop names")
        props = tuple(objects[3 * n : 3 * n + 3])
    rig = runpy.run_path(str(Path(__file__).with_name("render-temporal-rgb.py")))
    folder = root / f"{view}-{n}"
    folder.mkdir(parents=True, exist_ok=False)

    def arrange(t, poses, initial):
        for i, pose in enumerate(poses):
            pose[:] = initial[i]
            if continuous_distractor and t >= back:
                if i < 2:
                    pose[:2] = initial[1 - i, :2]
            elif not stationary and t >= back and (n or swap):
                shift = -1 if swap and not n else 1
                pose[:2] = initial[(i + shift) % len(poses), :2]
            if not stationary:
                pose[1] += 0.008 * np.sin(0.28 * t + i)
            if not visible(t, i, back, continuous_distractor=continuous_distractor):
                pose[1] += 5

    speed = {
        "pantry": 0.014,
        "so101": 0.008,
        "go2": 0.018,
        "stretch": 0.017,
        "panda": 0.009,
        **{name: config[-1] for name, config in WRISTS.items()},
    }[view]
    seed = (
        (266000 if swap else 264000 if short_gap else 263000)
        + 10 * n
        + ALL_VIEWS.index(view)
        + 1000 * extra
    )
    offsets = speed * np.sin(0.31 * np.arange(count) + n)
    # Keep adjacent samples resolvable at a sinusoidal turning point.
    if view != "pantry":
        for i in range(1, count):
            if abs(offsets[i] - offsets[i - 1]) < 1e-5:
                offsets[i] = offsets[i - 1] + np.copysign(
                    2e-5, offsets[i] - offsets[i - 1]
                )
    args = SimpleNamespace(
        rgbd_folder=folder,
        rgbd_frames=rgbd_frames,
        detail_frames=detail_frames,
        textures=textures,
        props=props,
        scene=view,
        miniature=miniature,
        so101=so101,
        panda=panda,
        wrist=WRISTS.get(view),
        robosuite=robosuite,
        index=0,
        arrange=arrange,
        occlude=False,
        seed=seed,
        motion=[0.0] * count,
        camera_offsets=offsets,
    )
    frames = []
    for t, (rgb, masks) in enumerate(
        rig["kitchen" if view == "pantry" else "robot"](args)
    ):
        Image.fromarray(rgb).save(folder / f"{t}.png", compress_level=1)
        boxes = []
        for i, mask in enumerate(masks):
            y, x = np.nonzero(mask)
            if bool(x.size) != visible(
                t, i, back, continuous_distractor=continuous_distractor
            ):
                raise RuntimeError(f"Unexpected visibility {view} {n} {t} {i}")
            boxes.append(
                [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]
                if x.size
                else None
            )
        frames.append(boxes)
        if t % 20 == 0:
            print(folder.name, t, flush=True)
    if len(frames) != count:
        raise RuntimeError("Incomplete clip")
    (folder / "truth.json").write_text(
        json.dumps(
            {
                "camera": view,
                "textured": textures,
                "miniature": miniature,
                "seed": seed,
                "objects": props,
                "return_frame": back,
                "frames": frames,
                "relocated": bool(n or swap) and not stationary,
                **({"stationary": True} if stationary else {}),
                **({"continuous_distractor": True} if continuous_distractor else {}),
            }
        )
    )


def replacements(root, source, view, n):
    """Join opposite sets after the empty interval and retain six distinct labels."""
    first = source / f"{view}-{n}"
    other = source / f"{view}-{1 - n}"
    a, b = (
        json.loads((folder / "truth.json").read_text()) for folder in (first, other)
    )
    if set(a["objects"]) & set(b["objects"]) or a["camera"] != b["camera"]:
        raise ValueError("Expected disjoint objects from one camera")
    if a.get("continuous_distractor") or b.get("continuous_distractor"):
        raise ValueError("Replacement clips require an empty interval")
    if a.get("miniature", False) != b.get("miniature", False):
        raise ValueError("Mismatched prop scales")
    if a.get("textured", False) != b.get("textured", False):
        raise ValueError("Mismatched camera materials")
    if a.get("stationary", False) != b.get("stationary", False):
        raise ValueError("Mismatched motion controls")
    back = a.get("return_frame", RETURN)
    if back != b.get("return_frame", RETURN) or len(a["frames"]) != len(b["frames"]):
        raise ValueError("Mismatched replacement timelines")
    folder = root / first.name
    folder.mkdir(parents=True, exist_ok=False)
    frames = []
    for k in range(len(a["frames"])):
        src = first if k < back else other
        (folder / f"{k}.png").symlink_to((src / f"{k}.png").resolve(strict=True))
        rgbd = src / f"{k}.npz"
        if rgbd.is_file():
            (folder / f"{k}.npz").symlink_to(rgbd.resolve(strict=True))
        detail = src / f"detail-{k}.png"
        if detail.is_file():
            (folder / detail.name).symlink_to(detail.resolve(strict=True))
        frames.append(
            a["frames"][k] + [None] * 3 if k < back else [None] * 3 + b["frames"][k]
        )
    (folder / "truth.json").write_text(
        json.dumps(
            {
                "camera": view,
                "miniature": a.get("miniature", False),
                "textured": a.get("textured", False),
                "frames": frames,
                "objects": a["objects"] + b["objects"],
                "replacements": True,
                **({"stationary": True} if a.get("stationary") else {}),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument(
        "--continuous-distractor",
        action="store_true",
        help="Keep the third prop visible while the first two disappear for six frames and swap",
    )
    parser.add_argument(
        "--stationary",
        action="store_true",
        help="Move only the camera and return each prop to its original position after the gap",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--so101", type=Path)
    mode.add_argument("--replacements-from", type=Path)
    parser.add_argument(
        "--miniature",
        action="store_true",
        help="Render SO-101 props at one third scale without resizing the camera image",
    )
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument(
        "--swap",
        action="store_true",
        help="Rotate two new sets in opposite directions after six hidden frames",
    )
    trial.add_argument(
        "--short-gap",
        action="store_true",
        help="Use alternate props and a four-frame absence",
    )
    trial.add_argument(
        "--extra", action="store_true", help="Six additional objects, with swaps"
    )
    trial.add_argument(
        "--objects",
        nargs=6,
        help="Render two disjoint triples of local props, with swaps",
    )
    parser.add_argument("--panda", type=Path, help="RoboSuite Panda robot.xml")
    parser.add_argument(
        "--robosuite", type=Path, help="RoboSuite models/assets/robots directory"
    )
    parser.add_argument("--views", nargs="+", choices=ALL_VIEWS, default=VIEWS)
    parser.add_argument(
        "--textures",
        action="store_true",
        help="Use the original embedded GLB base-color image on the object",
    )
    parser.add_argument(
        "--detail-frames",
        nargs="+",
        type=int,
        default=(),
        help="Save independent 3x-resolution RGB readouts at these frames",
    )
    parser.add_argument(
        "--rgbd-frames",
        nargs="+",
        type=int,
        default=(),
        help="Export registered NPZ observations for these frame numbers",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        type=int,
        choices=range(len(SETS)),
        default=range(len(SETS)),
    )
    a = parser.parse_args()
    if a.continuous_distractor and (a.stationary or a.short_gap or a.replacements_from):
        parser.error(
            "--continuous-distractor requires a six-frame swap in an original clip"
        )
    if (a.rgbd_frames or a.detail_frames or a.textures) and a.replacements_from:
        parser.error(
            "Capture textures, RGB-D and inspection views with the source cameras"
        )
    if a.miniature and (a.views != ["so101"] or a.replacements_from):
        parser.error("--miniature requires --views so101 and original clips")
    if not a.replacements_from:
        if "so101" in a.views and not a.so101:
            parser.error("--so101 is required for the SO-101 view")
        if WRISTS.keys() & set(a.views) and not a.robosuite:
            parser.error("--robosuite is required for additional wrist views")
    if "panda" in a.views and not a.replacements_from and not a.panda:
        parser.error("--panda is required for the Panda view")
    if a.stationary and a.swap:
        parser.error("A stationary control cannot request a swap")
    if (
        a.short_gap or a.swap or a.extra or a.objects or a.stationary
    ) and a.replacements_from:
        parser.error("Replacement timing is inherited from the source clips")
    for n in a.sets:
        for view in a.views:
            if a.replacements_from:
                replacements(a.root, a.replacements_from, view, n)
            else:
                render(
                    a.root,
                    a.so101,
                    view,
                    n,
                    short_gap=a.short_gap,
                    swap=a.swap,
                    extra=a.extra,
                    miniature=a.miniature,
                    panda=a.panda,
                    robosuite=a.robosuite,
                    objects=a.objects,
                    rgbd_frames=a.rgbd_frames,
                    detail_frames=a.detail_frames,
                    textures=a.textures,
                    stationary=a.stationary,
                    continuous_distractor=a.continuous_distractor,
                )
