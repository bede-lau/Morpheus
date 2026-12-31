"""Join registered occupied clips at first return, preserving the control's ID.

The two inputs must use the same render schedule, camera and set index.
By default both targets change. With --replace-one, one must keep the same
asset name and list position while the other changes.
Keep both source directories. Output pixels link to their unmodified renders.
"""

import argparse
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

schedule = runpy.run_path(str(Path(__file__).with_name("render-continuous.py")))
CAMERAS = schedule["ALL_VIEWS"]
LEAVE = schedule["LEAVE"]
BACK = LEAVE + 6
COUNT = BACK + schedule["COUNT"] - schedule["RETURN"]


def _read(folder):
    truth = json.loads((folder / "truth.json").read_text())
    objects = truth["objects"]
    if (
        truth.get("continuous_distractor") is not True
        or truth.get("relocated") is not True
        or truth.get("replacements")
        or truth.get("stationary")
        or truth["return_frame"] != BACK
        or not isinstance(objects, list)
        or len(objects) != 3
        or any(not isinstance(o, str) or not o.strip() for o in objects)
        or len(truth["frames"]) != COUNT
        or type(truth["seed"]) is not int
        or type(truth["textured"]) is not bool
        or type(truth["miniature"]) is not bool
    ):
        raise ValueError(f"Invalid occupied camera sequence in {folder}")
    return truth


def _rgb(path):
    with Image.open(path) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError(f"Expected RGB PNG {path}")
        return np.asarray(image)


def _registered(path, image):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"intrinsics", "world_from_camera", "rgb", "depth"}:
            raise ValueError(f"Expected registered camera data in {path}")
        k, pose, depth = data["intrinsics"], data["world_from_camera"], data["depth"]
        if (
            k.shape != (3, 3)
            or pose.shape != (4, 4)
            or not np.isfinite(k).all()
            or not np.isfinite(pose).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], (0, 0, 1))
            or not np.allclose(pose[3], (0, 0, 0, 1))
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(pose[:3, :3]) < 0
            or depth.shape != image.shape[:2]
            or not np.isfinite(depth).all()
            or np.min(depth) < 0
            or not np.any(depth > 0)
            or not np.array_equal(data["rgb"], image)
        ):
            raise ValueError(f"Invalid registration in {path}")
        return k, pose, depth


def _boxes(boxes, t, width, height):
    if not isinstance(boxes, list) or len(boxes) != 3:
        raise ValueError(f"Invalid slots at {t}")
    for i, box in enumerate(boxes):
        if (box is not None) != schedule["visible"](
            t, i, BACK, continuous_distractor=True
        ):
            raise ValueError(f"Invalid visibility at {t}")
        if box is not None and (
            not isinstance(box, list)
            or len(box) != 4
            or not all(type(n) is int for n in box)
            or not 0 <= box[0] < box[2] <= width
            or not 0 <= box[1] < box[3] <= height
        ):
            raise ValueError(f"Invalid box at {t}")


def join(first, second, output, camera, *, replace_one=False):
    a, b = _read(first), _read(second)
    changed = [i for i in range(2) if a["objects"][i] != b["objects"][i]]
    objects = a["objects"] + [b["objects"][i] for i in changed]
    if (
        any(a[key] != b[key] for key in ("camera", "miniature", "textured", "seed"))
        or a["camera"] != camera
        or a["objects"][2] != b["objects"][2]
        or len(changed) != (1 if replace_one else 2)
        or len({" ".join(n.casefold().replace("-", " ").split()) for n in objects})
        != len(objects)
    ):
        raise ValueError(
            "Expected distinct replacements in the requested slots and one shared control from the same camera"
        )

    def files(folder):
        return {p.name for p in folder.iterdir() if p.suffix in (".png", ".npz")}

    names = files(first)
    registered = {t for t in range(COUNT) if f"{t}.npz" in names}
    native = {f"{t}.png" for t in range(COUNT)}
    allowed = (
        native
        | {f"{t}.npz" for t in registered}
        | {f"detail-{t}.png" for t in range(COUNT)}
    )
    if (
        names != files(second)
        or not native <= names <= allowed
        or BACK not in registered
        or not any(t < LEAVE for t in registered)
        or not any(LEAVE <= t < BACK for t in registered)
    ):
        raise ValueError(
            "Expected matching native, detail and registered frame schedules"
        )
    output.mkdir()
    frames = []
    shape = None
    for t, (left, right) in enumerate(zip(a["frames"], b["frames"], strict=True)):
        images = [_rgb(src / f"{t}.png") for src in (first, second)]
        shape = shape or images[0].shape
        if any(im.shape != shape for im in images):
            raise ValueError("Camera dimensions changed")
        detail = f"detail-{t}.png"
        if detail in names:
            for folder in (first, second):
                with Image.open(folder / detail) as image:
                    if (
                        image.format != "PNG"
                        or image.mode != "RGB"
                        or image.size != (3 * shape[1], 3 * shape[0])
                    ):
                        raise ValueError(f"Invalid detail image at {t}")
                    image.verify()
        for boxes in (left, right):
            _boxes(boxes, t, shape[1], shape[0])
        if left[2] != right[2]:
            raise ValueError(f"Control box changed at {t}")
        gap = LEAVE <= t < BACK
        if gap:
            # MuJoCo near/far clipping and shading can depend on the hidden
            # geometry. Allow small render noise over both scene and control.
            delta = np.abs(images[0].astype(np.int16) - images[1])
            x, y, u, v = left[2]
            if delta.mean() > 2 or delta[y:v, x:u].mean() > 2:
                raise ValueError(f"Gap appearance changed at {t}")
        if t in registered:
            (k, p, d), (k2, p2, d2) = (
                _registered(src / f"{t}.npz", rgb)
                for src, rgb in zip((first, second), images, strict=True)
            )
            if not np.array_equal(k, k2) or not np.array_equal(p, p2):
                raise ValueError(f"Camera calibration or pose changed at {t}")
            if gap and not np.allclose(d, d2, atol=0.001, rtol=0):
                raise ValueError(f"Gap depth changed at {t}")
        src = first if t < BACK else second
        for name in (f"{t}.png", f"detail-{t}.png", f"{t}.npz"):
            if name in names:
                (output / name).symlink_to((src / name).resolve(strict=True))
        # summarize-continuous treats 0..2 as prior owners and >=3 as new.
        if t < BACK:
            frames.append(left + [None] * len(changed))
        else:
            current = right.copy()
            for i in changed:
                current.append(current[i])
                current[i] = None
            frames.append(current)
    truth = dict(a, frames=frames, objects=objects, replacements=True)
    (output / "truth.json").write_text(json.dumps(truth, allow_nan=False))


def build(first, second, root, *, sets=(0,), require_ten=False, replace_one=False):
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    if not sets or len(set(sets)) != len(sets) or not set(sets) <= {0, 1}:
        raise ValueError("Expected distinct set indices 0 and/or 1")
    clips = []
    for n in sets:
        cameras = [c for c in CAMERAS if (second / f"{c}-{n}").is_dir()]
        if not cameras or (require_ten and len(cameras) != len(CAMERAS)):
            raise ValueError(f"Incomplete second camera set {n}")
        clips.extend((c, f"{c}-{n}") for c in cameras)
    with TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp) / "clips"
        staged.mkdir()
        for camera, name in clips:
            join(
                first / name,
                second / name,
                staged / name,
                camera,
                replace_one=replace_one,
            )
        staged.rename(root)
    return len(clips)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "root"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--sets", nargs="+", type=int, choices=(0, 1), default=[0])
    parser.add_argument("--require-ten", action="store_true")
    parser.add_argument(
        "--replace-one",
        action="store_true",
        help="Require one returning target in its original list slot and one new target",
    )
    args = parser.parse_args()
    print(json.dumps({"clips": build(**vars(args))}))
