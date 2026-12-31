"""Time CPU landmark capture on one registered simulated RGB-D NPZ.

Proposal extraction, verification, disk I/O and inference are outside the
timers. Both totals run ordinary capture, then try a fallback only on misses.
The old fallback redundantly checked ordinary capture before sorting pixels.
"""

import argparse
import json
import platform
import sys
from hashlib import file_digest
from pathlib import Path
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.training.angle_survey import _Capture
from pipeline.training.preview_detail import _frame
from pipeline.training.room_reprojection import SIDE, N, Reprojection


def _stable(camera, i):
    """Frozen reference for the original standalone capture_cells algorithm."""
    d = camera.detections[i]
    if d["partial"] or d["position"] is None or d["mask"] is None:
        return None
    x, y, u, v = d["box"]
    w, h = u - x, v - y
    if min(w, h) < SIDE or camera.capture(i) is not None:
        return None
    depth = camera.view.depth[y:v, x:u]
    dy, dx = np.nonzero(d["mask"] & np.isfinite(depth) & (depth > 0))
    if len(dx) < N * 0.6:
        return None
    sx, sy = (2 * dx + 1) * SIDE, (2 * dy + 1) * SIDE
    col, row = sx // (2 * w), sy // (2 * h)
    error = (sx - (2 * col + 1) * w) ** 2 + (sy - (2 * row + 1) * h) ** 2
    order = np.argsort(error, kind="stable")
    cells, first = np.unique((row * SIDE + col)[order], return_index=True)
    if len(cells) < N * 0.6:
        return None
    selected = order[first]
    px, py = dx[selected] + x, dy[selected] + y
    rays = np.column_stack((px, py, np.ones(len(cells)))) @ camera.view.rays.T
    data = np.zeros((N, 6), dtype="<f4")
    data[:, 3] = -1
    data[cells, :3] = camera.view.origin + rays * camera.view.depth[py, px, None]
    data[cells, 3:] = camera.rgb[py, px]
    if not np.isfinite(data).all():
        raise ValueError("Landmark coordinates exceed storage range")
    return data.tobytes()


def benchmark(source, *, samples=30, warmups=3, seed=1240):
    if samples < 1 or warmups < 1:
        raise ValueError("Expected positive samples and warmups")
    with Path(source).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            frame = _frame(archive, snapshot=False)
    base = _Capture(frame)
    camera = Reprojection(base.rgb, base.view, base.rows)
    indices = range(len(base.rows))
    ordinary = [camera.capture(i) for i in indices]
    misses = [i for i in indices if ordinary[i] is None]
    stable = [_stable(camera, i) for i in misses]
    optimized = [camera.capture_cells_after_miss(i) for i in misses]
    changed = sum(a != b for a, b in zip(stable, optimized, strict=True))
    accepted = sum(value is not None for value in stable)

    def total(fallback):
        return [camera.capture(i) or fallback(camera, i) for i in indices]

    fast = Reprojection.capture_cells_after_miss
    methods = {
        "ordinary": lambda: [camera.capture(i) for i in indices],
        "stable_fallback": lambda: [_stable(camera, i) for i in misses],
        "optimized_fallback": lambda: [fast(camera, i) for i in misses],
        "stable_total": lambda: total(_stable),
        "optimized_total": lambda: total(fast),
    }
    timings = {name: [] for name in methods}
    rng = np.random.default_rng(seed)
    for trial in range(warmups + samples):
        for name in rng.permutation(list(methods)):
            start = perf_counter_ns()
            result = methods[name]()
            elapsed = perf_counter_ns() - start
            del result
            if trial >= warmups:
                timings[name].append(elapsed / 1e6)
    return {
        "scope": "CPU landmark capture per exposure, excluding proposal extraction",
        "source_sha256": digest,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": seed,
        "samples_per_arm": samples,
        "warmups_per_arm": warmups,
        "proposals": len(indices),
        "ordinary_accepted": len(indices) - len(misses),
        "ordinary_misses": len(misses),
        "stable_accepted": accepted,
        "optimized_accepted": sum(value is not None for value in optimized),
        "changed_blobs": changed,
        "passed": accepted > 0 and changed == 0,
        "timings_ms": {
            name: {"p50": float(np.median(v)), "p95": float(np.percentile(v, 95))}
            for name, v in timings.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1240)
    args = parser.parse_args(argv)
    try:
        report = benchmark(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(main())
