"""Compare the pinned PR #57 guard and its parent on generated RGB-D only.

    python scripts/qa-pr57-paired.py output/pr57-run

Requires local Git objects, cc and the vision environment. The output directory
must be new. Each repetition reverses the order of the two serial workers per
panel. Both enable recall and follow live requests. Timing is all_camera_ms
(preview plus inventory, excluding render, restart and grading), after building
the vote kernel. Seven history calls precede alternating live and donor calls.
Each panel reports pooled per-call p95, paired guard-minus-parent deltas
and enrollment-only latency. Only the first pass counts for quality. Each
camera has 320 enrollment slots, then 308 eligible after 12 replacements
(68 moved and 240 stationary). A witness is a verified retained measurement.
Incomplete or divergent replays fail before summary.json is written.
A completed diagnostic can contain wrong IDs. Inspect the per-camera JSONL
and summary.json for errors, unmatched slots, losses and gains.
"""

import argparse
import io
import json
import os
import runpy
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve()
REVISIONS = {
    "parent": "e6585e935a5c673f4a3ca4bf109b1ed16cc4a4d8",
    "guard": "c3dde3623b32088f5fc0cece12f010cddd2b1909",
}
SEEDS = (346892001, 248701020, 248703020)
PROFILES = (
    "g1-pantry",
    "go2",
    "iiwa",
    "jaco",
    "kinova3",
    "panda",
    "so101",
    "stretch",
    "ur5e",
    "xarm7",
)


def snapshot(revision, target):
    archive = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=tar",
            revision,
            "--",
            "pipeline/*.py",
            "pipeline/*.c",
            "scripts/*.py",
            "scripts/*.c",
        ],
        cwd=HERE.parents[1],
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        source.extractall(target, filter="data")


def fingerprint(frame):
    digest = sha256()
    for key in ("rgb", "depth", "intrinsics", "world_from_camera"):
        array = np.ascontiguousarray(frame[key])
        digest.update(str((key, array.shape, array.dtype.str)).encode())
        digest.update(array)
    return digest.hexdigest()


def worker(assets, base_seed):
    # Reuse the original CLI's catalogue checks, renderer and per-camera setup.
    benchmark = runpy.run_path(
        str(Path.cwd() / "scripts/benchmark-preview-inventory.py")
    )
    from pipeline.training import angle_survey, survey_votes

    if not Path(angle_survey.__file__).resolve().is_relative_to(Path.cwd()):
        raise RuntimeError("Loaded preview code outside the pinned source tree")
    native = survey_votes.kernel() is not None
    capture = runpy.run_path(str(HERE.with_name("qa-pr57-identity.py")))["run"]
    render = benchmark["scene"]["render"]
    hashes = []

    def observe(*args, **kwargs):
        result = render(*args, **kwargs)
        hashes.append(fingerprint(result[0]))
        return result

    def measured(*args, **kwargs):
        hashes.clear()
        row = capture(benchmark, *args, **kwargs)
        return dict(
            row,
            base_seed=base_seed,
            frame_sha256=hashes.copy(),
            native_votes=native,
            numpy=np.__version__,
            opencv=benchmark["cv2"].__version__,
        )

    benchmark["scene"]["render"] = observe
    benchmark["main"].__globals__["run"] = measured
    sys.argv = [
        benchmark["__file__"],
        str(assets / "props"),
        "--manifest",
        str(assets / "manifest.json"),
        "--seed",
        str(base_seed),
        "--follow-requests",
        "--recall",
    ]
    for profile in PROFILES:
        sys.argv.extend(["--sensor", str(assets / "sensors" / f"{profile}.npz")])
    # A nonzero grade (e.g. the parent's known errors) is evidence. Exceptions
    # still propagate, and the coordinator checks completeness independently.
    benchmark["main"]()


def validate(rows, seed):
    if len(rows) != len(PROFILES):
        raise ValueError(f"Incomplete panel {seed}")
    for i, row in enumerate(rows):
        if (row["base_seed"], row["seed"], row["profile"]) != (
            seed,
            seed + i,
            PROFILES[i],
        ):
            raise ValueError(f"Unexpected seed or camera at {seed}+{i}")
        n = 1 + row["follow_ups"]
        times = row["all_camera_ms"]
        if not (
            1 <= n <= 4
            and len(row["reuse_by_exposure"]) == n
            and len(times) == len(row["frame_sha256"]) == 7 + 2 * n
            and np.isfinite(times).all()
            and min(times) >= 0
        ):
            raise ValueError(f"Bad exposure or timing data for {seed}+{i}")


def timing(parent, guard, calls=slice(None)):
    a, b = (
        np.concatenate([r["all_camera_ms"][calls] for r in rows])
        for rows in (parent, guard)
    )
    return {
        "paired_calls": len(a),
        "parent_p95_ms": float(np.percentile(a, 95)),
        "guard_p95_ms": float(np.percentile(b, 95)),
        "median_paired_delta_ms": float(np.median(b - a)),
        "p95_paired_delta_ms": float(np.percentile(b - a, 95)),
    }


def paired(panel, seed, previous=None):
    for arm, rows in panel.items():
        validate(rows, seed)
        if previous is not None:
            for old, new in zip(previous[arm], rows, strict=True):
                if old.keys() != new.keys() or any(
                    old[k] != new[k] for k in old if k != "all_camera_ms"
                ):
                    raise ValueError(f"Replay changed for {arm} {new['seed']}")
    parent, guard = panel["parent"], panel["guard"]
    for a, b in zip(parent, guard, strict=True):
        for key in ("frame_sha256", "native_votes", "numpy", "opencv"):
            if a[key] != b[key]:
                raise ValueError(f"Unpaired {key} for {a['profile']} seed {a['seed']}")
    return {
        "order": list(panel),
        **timing(parent, guard),
        "enrollment": timing(parent, guard, slice(0, 1)),
    }


def quality(panel, compare):
    scenes = [
        {"seed": a["seed"], "profile": a["profile"], **compare(a, b)}
        for a, b in zip(panel["parent"], panel["guard"], strict=True)
    ]
    totals = {}
    for field in (
        "enrolled",
        "initial",
        "primary",
        "persistent",
        "moved",
        "stationary",
        "witness",
    ):
        counts = [scene[field] for scene in scenes]
        totals[field] = {
            key: sum(
                len(r[key]) if isinstance(r[key], list) else r[key] for r in counts
            )
            for key in counts[0]
        }
    for field in ("identity_error_ids", "unverified_measurement_ids"):
        totals[field] = {
            key: sum(len(scene[field][key]) for scene in scenes)
            for key in ("added", "removed")
        }
    for arm, rows in panel.items():
        reuse = [count for row in rows for count in row["reuse_by_exposure"]]
        totals[arm] = {
            "identity_errors": sum(len(r["identity_error_ids"]) for r in rows),
            "unverified_measurements": sum(
                len(r["unverified_measurement_ids"]) for r in rows
            ),
            "donor_id_claims": sum(reuse),
            "donor_exposures_with_reuse": sum(n > 0 for n in reuse),
            "donor_exposures": len(reuse),
        }
    return {"totals": totals, "scenes": scenes}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--repeats", type=int, default=2, help="Timing passes per panel (default 2)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        action="append",
        help="Select a ten-camera panel, repeat for multiple panels (default all three)",
    )
    args = parser.parse_args()
    seeds = args.seed or SEEDS
    if args.repeats < 1 or len(set(seeds)) != len(seeds):
        parser.error("Expected positive repeats and distinct base seeds")
    output = args.output.absolute()
    output.mkdir(parents=True)
    compare = runpy.run_path(str(HERE.with_name("qa-pr57-identity.py")))["compare"]
    report = {
        "revisions": REVISIONS,
        "recall": True,
        "follow_requests": True,
        "panels": {},
    }
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0"
    )
    with TemporaryDirectory(dir=output) as folder:
        root = Path(folder)
        for arm, revision in REVISIONS.items():
            snapshot(revision, root / arm)
        assets = root / "assets"
        subprocess.run(
            [
                sys.executable,
                root / "guard/scripts/make-surrogate-inventory.py",
                assets,
            ],
            check=True,
            env=env,
        )
        for index, seed in enumerate(seeds):
            first = None
            timings = []
            for repeat in range(args.repeats):
                panel = {}
                order = list(REVISIONS)
                if (index + repeat) % 2:
                    order.reverse()
                for arm in order:
                    path = output / f"{seed}-{repeat + 1}-{arm}.jsonl"
                    print(f"Running {path.name}", file=sys.stderr, flush=True)
                    with path.open("x") as stream:
                        subprocess.run(
                            [sys.executable, HERE, "--worker", assets, str(seed)],
                            cwd=root / arm,
                            stdout=stream,
                            env=env,
                            check=True,
                        )
                    panel[arm] = [
                        json.loads(line) for line in path.read_text().splitlines()
                    ]
                timings.append(paired(panel, seed, first))
                if first is None:
                    first = panel
                    report["panels"][seed] = {
                        **quality(panel, compare),
                        "timings": timings,
                    }
                print(json.dumps(timings[-1]), file=sys.stderr, flush=True)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
