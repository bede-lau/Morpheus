"""Fixed-path synthetic replay of production preview, independent of reconstruction.

Only the grader sees ownership. Use the calibrated benchmark's publication,
box/ray matching and persistence checks, including its stamp-5 primary. The
two post-restart cameras are fixed for pairing, not an active-view evaluation.
"""

import runpy
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

_AUDIT = runpy.run_path(str(Path(__file__).with_name("benchmark-preview-inventory.py")))
_COUNT = 320
_CHANGED = frozenset(range(12))
_RETURN = 7


def build_preview(*, fx, fy, cx=320, cy=240, seed=248701020):
    """Draw 320 isolated horizontal patches, a vacancy, and a shuffled return."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(11, 18, size=(3, _COUNT, 2))
    colors = rng.integers(25, 235, size=(3, _COUNT, 3), dtype=np.uint8)
    depths = rng.uniform(0.94, 1.04, size=(3, _COUNT)).astype(np.float32)
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    slots = np.arange(_COUNT)
    order = rng.permutation(80)
    slots[order] = np.roll(order, 1)

    def render(stamp, shift, *, replace_all=False):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = [shift / fx, 0, 1.1]
        rgb = np.full((480, 640, 3), 120, np.uint8)
        depth = np.full((480, 640), 1.1, np.float32)
        pixels = np.full(depth.shape, -1, np.int16)
        boxes = [None] * _COUNT
        for owner in range(_COUNT):
            if stamp == 1 and owner < 80:
                continue
            slot = slots[owner] if stamp >= 2 else owner
            # Originals, mixed replacements, and full replacements are disjoint.
            donor = 2 if replace_all else int(stamp >= 2 and owner in _CHANGED)
            z = depths[donor, owner]
            w, h = sizes[donor, owner]
            # Physical sizes scale with depth and camera pitch. Translation
            # shifts the projected centre by shift / z pixels before sampling.
            x = int(32 * (slot % 20) + 16 - w // 2 - round(shift / float(z)))
            y = int(30 * (slot // 20) + 15 - h // 2)
            window = np.s_[y : y + h, x : x + w]
            rgb[window] = colors[donor, owner]
            depth[window] = z
            pixels[window] = owner
            boxes[owner] = (x, y, int(x + w), int(y + h))
        for array in (rgb, depth, k, pose, pixels):
            array.setflags(write=False)
        frame = {
            "stamp": stamp,
            "rgb": rgb,
            "depth": depth,
            "intrinsics": k,
            "world_from_camera": pose,
        }
        return frame, boxes, None, pixels

    shifts = (0, 0, 1, 0, -3, 2, -1, 4, -4)
    samples = tuple(render(t, shift) for t, shift in enumerate(shifts))
    donors = tuple(
        render(t, shifts[t], replace_all=True)[0] for t in range(_RETURN, len(shifts))
    )
    return samples, donors


def run_preview(fixture, preview_module):
    """Time only PersistentPreview + inventory, including the durable writes."""
    samples, donors = fixture
    times, observations, reuse = [], [], []

    def record(writer, seq, frame):
        started = perf_counter()
        report = writer(seq, frame)
        state = writer.inventory()
        times.append(1000 * (perf_counter() - started))
        return _AUDIT["published"](report, state), state

    def open_preview(path, saved=None):
        writer = preview_module.PersistentPreview(
            path, "room", history=True, revisit=True
        )
        if saved is not None and writer.inventory() != dict(
            saved,
            live=False,
            records=[dict(r, current=False) for r in saved["records"]],
        ):
            raise ValueError("Preview history changed on restart")
        return writer

    with TemporaryDirectory() as folder:
        database = Path(folder) / "preview.sqlite"
        negative = Path(folder) / "negative.sqlite"
        writer = open_preview(database)
        state = None
        for t in range(_RETURN):
            if t == 3:
                writer = open_preview(database, state)
            obs, state = record(writer, t if t < 3 else t - 3, samples[t][0])
            observations.append(obs)
        with (
            closing(sqlite3.connect(database)) as source,
            closing(sqlite3.connect(negative)) as target,
        ):
            source.backup(target)
        writer = open_preview(database, state)
        control = open_preview(negative, state)
        returns = zip(samples[_RETURN:], donors, strict=True)
        for seq, (sample, donor) in enumerate(returns):
            obs, state = record(writer, seq, sample[0])
            observations.append(obs)
            other, _ = record(control, seq, donor)
            reuse.append(sum(row["id"] is not None for row in other["detections"]))

    result, wrong, verified = _AUDIT["grade"](samples, observations, _CHANGED)
    return {
        "all_camera_ms": times,
        "total": _COUNT,
        "survivors": result["eligible"],
        "movers": 80 - len(_CHANGED),
        "replacements": len(_CHANGED),
        "initial": len(verified[0]),
        "initial_pairs": sorted([i, key] for i, key in verified[0].items()),
        "retained": result["persistent"],
        "pairs": result["pairs"],
        "stationary": result["stationary"],
        "moved": result["moved"],
        "revisit_verified": result["revisit"],
        "revisit_abstentions": result["eligible"] - result["revisit"],
        "unretained": result["eligible"] - result["persistent"],
        "wrong_ids": wrong,
        "donor_reuse": sum(reuse),
        "reuse_by_exposure": reuse,
        "passed": result["persistent"] > 0 and not wrong and not any(reuse),
    }
