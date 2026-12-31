r"""Compare the v9 core with the working-tree reconstruction on frozen synthetic data.

Run from a checkout containing commit 386e2c5, with NumPy and OpenCV installed:
    python scripts/qa-pr55-paired.py --pairs 6 > /tmp/pr55.json

Each profile uses one discarded warmup per arm, then alternating AB/BA pairs.
Archive time includes reconstruct, fresh SQLite save, reload and surfaces.
Preview is a separate unchanged-code control, timing preview + inventory only.
Accuracy and identity count each fixture once, regardless of timing repeats.
Exit 1 for a preservation failure. Add --require-targets to also fail on any
profile's geometry miss or observed preview p95 increase. Even a clean run
does not qualify the calibrated split. See docs/DENSE_PERCEPTION_HANDOFF.md
for the registered inputs. To replay separately on each checkout with all
ten --sensor paths in the same order, a fresh archive per arm, and the
same local model and panel assets (shell array sensors includes each flag):

    python scripts/benchmark-mapper-inventory.py "$assets" "${sensors[@]}" \
        --manifest "$manifest" --vocabulary "$words" --distinct-scans "$scans" \
        --seed 248702020 --split-seed 248702991 --moved-views 4 --archive "$archive"
    python scripts/benchmark-preview-inventory.py "$panel" "${sensors[@]}" \
        --manifest "$manifest" --seed "$panel_seed" --follow-requests

Use 248701020, 248703020 and 346892001 for the respective preview panels.
For comparable center scores apply the current grade_cloud to both archives
during replay. The historical mapper by itself does not report centers.
"""

import argparse
import json
import os
import platform
import runpy
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

import cv2
import numpy as np

from pipeline.training import inspection_cloud, preview_memory

BASE = "386e2c5b158d04e1ac18492e73b434961eeacb9b"
SOURCE = "pipeline/training/inspection_cloud.py"
ARMS = ("before", "after")
TARGETS = {"span_mm": (5.0, 17.0), "center_mm": (2.5, 7.25)}


def baseline():
    """Load just the changed file and verify the shared production dependencies."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    if subprocess.run(
        ["git", "cat-file", "-e", BASE], cwd=ROOT, check=False
    ).returncode:
        raise ValueError(f"Need local v9 commit {BASE} for the historical core")
    changed = git(
        "diff", "--name-only", BASE, "--", "pipeline/**/*.py", f":(exclude){SOURCE}"
    )
    if changed:
        raise ValueError(
            f"Expected unchanged preview and shared dependencies: {changed.decode()}"
        )
    source = git("show", f"{BASE}:{SOURCE}")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "inspection_cloud.py"
        path.write_bytes(source)
        namespace = runpy.run_path(str(path), run_name="pipeline.training._pr55_v9")
    return SimpleNamespace(**namespace)


def stats(values):
    if not len(values):
        return {"n": 0, "median": None, "p95": None}
    median, p95 = np.percentile(values, [50, 95])
    return {"n": len(values), "median": float(median), "p95": float(p95)}


def accuracy(errors):
    result = {name: stats(values) for name, values in errors.items()}
    result["missed"] = [
        f"{name}.{stat}"
        for name, limits in TARGETS.items()
        for stat, limit in zip(("median", "p95"), limits, strict=True)
        if result[name][stat] is None or result[name][stat] > limit
    ]
    return result


def paired_times(runs):
    before, after = (np.asarray(runs[arm]) for arm in ARMS)
    return {
        "before": stats(before),
        "after": stats(after),
        "paired_delta": stats(after - before),
        "p95_change": float(np.percentile(after, 95) - np.percentile(before, 95)),
    }


def compare_clouds(before, after, shape):
    """Compare complete records, including RGB, float bits, ID and witness."""
    if before.dtype != after.dtype:
        raise ValueError("Archive point format changed")
    # A camera pixel can supply at most one point. Index by measured ray so
    # reordering is harmless and a different witness counts as a lost core ray.
    lookup = np.full(shape, -1, np.int32)
    for points in (before, after):
        x, y = points["pixel"].T
        lookup.fill(-1)
        lookup[points["view"], y, x] = np.arange(len(points))
        if np.count_nonzero(lookup >= 0) != len(points):
            raise ValueError("Duplicate archived ray")
    x, y = before["pixel"].T
    match = lookup[before["view"], y, x]
    found = match >= 0
    raw = np.dtype(f"V{before.dtype.itemsize}")
    same = before.view(raw)[found] == after.view(raw)[match[found]]
    old, new = (set(map(int, p["preview_id"])) for p in (before, after))
    return {
        "lost_core_points": len(before) - int(same.sum()),
        "lost_ids": sorted(old - new),
        "new_ids": sorted(new - old),
    }


def archive(module, inputs):
    frames, reports, inventory = inputs
    scope = {k: inventory[k] for k in ("room_id", "reference_digest", "stamp")}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "cloud.sqlite"
        start = perf_counter()
        cloud = module.reconstruct(frames, reports, inventory)
        built = perf_counter()
        cloud.save(path)
        restored = module.InspectionCloud.load(path, **scope)
        restored.surfaces()
        end = perf_counter()
        if cloud.points.tobytes() != restored.points.tobytes():
            raise ValueError("SQLite round-trip changed measured rays")
    return restored, (built - start) * 1000, (end - start) * 1000


def order(pairs):
    for i in range(pairs):
        yield from (ARMS if i % 2 == 0 else ARMS[::-1])


def by_gap(points, samples, groups, errors):
    """Stratify only fully verified scores, without feeding labels into reconstruction."""
    # grade_cloud emits one error per verified surface in ascending preview ID.
    # For a pure surface any of its source pixels identifies the same owner.
    first = points[np.unique(points["preview_id"], return_index=True)[1]]
    owners = np.empty(len(first), dtype=int)
    for view, (_, _, pixels) in enumerate(samples[3:]):
        selected = first["view"] == view
        x, y = first["pixel"][selected].T
        owners[selected] = pixels[y, x]
    labels = groups[owners]
    return {
        str(label): accuracy(
            {k: np.asarray(v)[labels == label] for k, v in errors.items()}
        )
        for label in np.unique(labels)
    }


def archive_profile(scene, modules, grade, pairs, groups):
    samples, reports, inventory, bounds = scene
    frames = [s[0] for s in samples[3:]]
    inputs = frames, reports[3:], inventory
    clouds, scores, errors, digests = {}, {}, {}, {}
    times = {
        name: {arm: [] for arm in ARMS} for name in ("reconstruct_ms", "archive_ms")
    }
    for arm, module in modules.items():
        cloud, _, _ = archive(module, inputs)
        clouds[arm] = cloud.points
        digests[arm] = sha256(cloud.points).hexdigest()
        score = grade(cloud, samples, reports, bounds, [], ())
        errors[arm] = {
            "span_mm": score.pop("errors_mm"),
            "center_mm": score.pop("center_errors_mm"),
        }
        # The calibrated grader's motion split by slot doesn't apply to plates.
        scores[arm] = {
            **{
                k: v
                for k, v in score.items()
                if k not in ("moved", "span_axis_errors_mm")
            },
            "points_sha256": digests[arm],
            "abstentions": len(bounds) - score["verified"],
            **accuracy(errors[arm]),
        }
        if (
            score["passed"]
            and not score["unverified_ids"]
            and score["verified"] == len(bounds)
        ):
            scores[arm]["by_depth_gap"] = by_gap(
                cloud.points, samples, groups, errors[arm]
            )
    for arm in order(pairs):
        cloud, build, total = archive(modules[arm], inputs)
        if sha256(cloud.points).hexdigest() != digests[arm]:
            raise ValueError(f"{arm} reconstruction changed between repeats")
        times["reconstruct_ms"][arm].append(build)
        times["archive_ms"][arm].append(total)
    audit = compare_clouds(
        clouds["before"], clouds["after"], (len(frames), *frames[0]["depth"].shape)
    )
    passed = not any(audit.values()) and all(
        s["passed"] and not s["unverified_ids"] and s["verified"] == len(bounds)
        for s in scores.values()
    )
    return (
        {
            "owners": len(bounds),
            **scores,
            **audit,
            "preserved": passed,
            **{name: paired_times(values) for name, values in times.items()},
        },
        errors,
        times,
    )


def preview_profile(fixture, run, pairs):
    # Identical sources are checked in baseline(). Each invocation opens
    # independent SQLite state, including the two full-replacement exposures.
    times = {arm: [] for arm in ARMS}
    scores = {}
    for arm in (*ARMS, *order(pairs)):
        row = run(fixture, preview_memory)
        elapsed = row.pop("all_camera_ms")
        if arm not in scores:
            scores[arm] = row
        elif row != scores[arm]:
            raise ValueError(f"{arm} preview identity changed between repeats")
        else:
            times[arm].extend(elapsed)
    before, after = (scores[arm] for arm in ARMS)
    lost = {}
    for key in ("initial_pairs", "pairs"):
        old, new = (set(map(tuple, s.pop(key))) for s in (before, after))
        lost[f"lost_{key}"] = sorted(old - new)
    passed = not any(lost.values()) and all(s["passed"] for s in scores.values())
    return {**scores, **lost, "preserved": passed, "camera_ms": paired_times(times)}, {
        "camera_ms": times
    }


def benchmark(pairs):
    if pairs < 1:
        raise ValueError("Need at least one timed pair")
    cv2.setNumThreads(1)
    modules = {"before": baseline(), "after": inspection_cloud}
    scenes = runpy.run_path(str(ROOT / "scripts/qa-pr55-scenes.py"))
    preview = runpy.run_path(str(ROOT / "scripts/qa-pr55-preview.py"))
    grade = runpy.run_path(str(ROOT / "scripts/benchmark-mapper-inventory.py"))[
        "grade_cloud"
    ]
    profiles, pooled = {}, {}
    errors = {arm: {name: [] for name in TARGETS} for arm in ARMS}
    for name, (fx, fy, cx, cy) in scenes["PROFILES"].items():
        archived, measurements, offline = archive_profile(
            scenes["scene"](name), modules, grade, pairs, scenes["gap_groups"]()
        )
        fixture = preview["build_preview"](fx=fx, fy=fy, cx=cx, cy=cy)
        control, live = preview_profile(fixture, preview["run_preview"], pairs)
        profiles[name] = {
            "intrinsics_px": [fx, fy, cx, cy],
            "archive": archived,
            "preview": control,
        }
        for arm in ARMS:
            for metric, values in measurements[arm].items():
                errors[arm][metric].extend(values)
            for metric, runs in (offline | live).items():
                pooled.setdefault(metric, {k: [] for k in ARMS})[arm].extend(runs[arm])

    totals = {}
    for arm in ARMS:
        totals[arm] = {
            **accuracy(errors[arm]),
            "archive": {
                key: sum(p["archive"][arm][key] for p in profiles.values())
                for key in ("verified", "points", "abstentions", "witness_conflicts")
            },
            "preview": {
                key: sum(p["preview"][arm][key] for p in profiles.values())
                for key in (
                    "initial",
                    "total",
                    "retained",
                    "survivors",
                    "moved",
                    "movers",
                    "stationary",
                    "revisit_abstentions",
                    "unretained",
                    "donor_reuse",
                )
            },
        }
    pooled_times = {metric: paired_times(runs) for metric, runs in pooled.items()}
    geometry_misses = [
        n for n, p in profiles.items() if p["archive"]["after"]["missed"]
    ]
    preview_increases = [
        n for n, p in profiles.items() if p["preview"]["camera_ms"]["p95_change"] > 0
    ]
    if totals["after"]["missed"]:
        geometry_misses.append("pooled")
    if pooled_times["camera_ms"]["p95_change"] > 0:
        preview_increases.append("pooled")
    return {
        "scope": "One synthetic 320-plate layout across profiles. Separate fixed-path, unchanged preview control. No calibrated qualification.",
        "base": BASE,
        "candidate_sha256": sha256((ROOT / SOURCE).read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
        "pairs": pairs,
        "targets_median_p95": TARGETS,
        "profiles": profiles,
        "pooled": {
            **totals,
            **pooled_times,
            "lost_core_points": sum(
                p["archive"]["lost_core_points"] for p in profiles.values()
            ),
        },
        "preserved": all(
            p[key]["preserved"]
            for p in profiles.values()
            for key in ("archive", "preview")
        ),
        "geometry_misses": geometry_misses,
        "preview_p95_increases": preview_increases,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--require-targets", action="store_true")
    args = parser.parse_args()
    result = benchmark(args.pairs)
    print(json.dumps(result, allow_nan=False, indent=2))
    misses = result["geometry_misses"] or result["preview_p95_increases"]
    return int(not result["preserved"] or (args.require_targets and bool(misses)))


if __name__ == "__main__":
    sys.exit(main())
