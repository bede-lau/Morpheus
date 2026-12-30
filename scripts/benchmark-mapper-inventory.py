"""Replay registered camera pairs through RoomMapper.inspect_inventory.

Each sensor consumes one seed and a fresh SQLite room. One warmed SigLIP 2
encoder is shared. Scores refer only to preview identities verified by both
box and measured ray. Elapsed time includes rendering and both restarts.

With --archive NEW --baseline-archive OLD, independently regrade the earlier
SQLite cloud against the same held-out pixels and bounds. The paired report
identifies verified owners whose center error grew by more than 3 mm.
"""

import argparse
import json
import os
import runpy
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

preview = runpy.run_path(
    str(Path(__file__).with_name("benchmark-preview-inventory.py"))
)
bench = preview["bench"]
scene = bench["scene"]
SHAPES = ((480, 640), (1200, 1600))


def cameras(manifest, sensors):
    """Check all inputs before opening the model or producing partial results."""
    entries = json.loads(manifest.read_text())
    if not isinstance(entries, list) or len(entries) != 10:
        raise ValueError("Expected a ten-camera manifest")
    profiles = {}
    for row in entries:
        digest, name = row["sha256"], row["profile"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or bytes.fromhex(digest).hex() != digest
            or digest in profiles
            or not isinstance(name, str)
            or not name.strip()
            or name.strip() in profiles.values()
        ):
            raise ValueError("Expected distinct registered camera hashes and profiles")
        profiles[digest] = name.strip()
    result = []
    for sensor in sensors:
        data = sensor.read_bytes()
        digest = sha256(data).hexdigest()
        if digest not in profiles:
            raise ValueError("Unregistered or repeated sensor")
        with np.load(BytesIO(data), allow_pickle=False) as source:
            rgb, k = source["rgb"], source["intrinsics"]
        if rgb.shape != (*SHAPES[0], 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected 640 by 480 RGB sensor")
        from pipeline.training.room_inventory import _View

        _View(None, k, np.eye(4))
        result.append((profiles.pop(digest), digest, k))
    return result


def grade(samples, reports, changed):
    """Score every exposure, including short sweeps without a fifth stamp."""
    errors, origins, verified = set(), {}, []
    for stamp, (sample, report) in enumerate(zip(samples, reports, strict=True)):
        frame, boxes, pixels = sample
        if frame["stamp"] != stamp or report["stamp"] != stamp:
            raise ValueError("Preview and rendered stamps differ")
        rows = [dict(r, id=r["preview_id"]) for r in report["regions"]]
        found, claims, duplicates = bench["_owner_evidence"](frame, pixels, boxes, rows)
        if stamp == 0:
            enrolled = set(claims)
        errors.update(claims.keys() - enrolled)
        errors.update(duplicates)
        for key, owners in claims.items():
            for owner in owners:
                if (
                    owner < 0
                    or (stamp and owner in changed)
                    or origins.setdefault(key, owner) != owner
                ):
                    errors.add(key)
        verified.append(found)
    if not 5 <= len(verified) <= 7:
        raise ValueError("Expected one through three active follow-ups")
    original = {
        (slot, key)
        for slot, key in verified[0].items()
        if slot not in changed and key not in errors
    }
    matches = [original.intersection(v.items()) for v in verified[3:]]
    moved = [sum(slot < 80 for slot, _ in pairs) for pairs in matches]
    return {
        "initial": len(verified[0]),
        "first_return": len(matches[0]),
        "persistent": len(matches[-1]),
        "moved": moved[-1],
        "stationary": len(matches[-1]) - moved[-1],
        "persistent_by_return": list(map(len, matches)),
        "moved_by_return": moved,
        "identity_error_ids": sorted(errors),
        "passed": not errors and moved[-1] > 0,
    }


def grade_cloud(cloud, samples, reports, bounds, optical, changed):
    """Compare archived samples against withheld owner maps and source pixels."""
    keys = []
    for (frame, boxes, pixels), report in zip(samples, reports, strict=True):
        rows = [dict(r, id=r["preview_id"]) for r in report["regions"]]
        keys.append(bench["_owner_evidence"](frame, pixels, boxes, rows)[0])
    eligible = {
        k: slot
        for slot, k in keys[-1].items()
        if slot not in changed and keys[0].get(slot) == k
    }
    pts = cloud.points
    views = samples[3:] + optical
    owners = np.full(len(pts), -1, dtype=int)
    measured = np.empty((len(pts), 3), dtype=float)
    source_rays = np.empty(len(pts), dtype=np.int64)
    pixel_offset = 0
    origins = np.array([f["world_from_camera"][:3, 3] for f, _, _ in views], float)
    if len(pts) and max(pts["view"].max(), pts["witness"].max()) >= len(views):
        raise ValueError("Invalid reconstruction provenance")
    for i, (f, _, pixels) in enumerate(views):
        which = pts["view"] == i
        p = pts[which]
        x, y = p["pixel"].T
        h, w = pixels.shape
        if np.any((x >= w) | (y >= h)):
            raise ValueError("Source outside frame")
        source_rays[which] = pixel_offset + y * w + x
        pixel_offset += pixels.size
        if not np.array_equal(f["rgb"][y, x], p["rgb"]):
            raise ValueError("Unobserved reconstructed colour")
        depth = f["depth"][y, x]
        if not np.all(np.isfinite(depth) & (depth > 0)):
            raise ValueError("Invalid source depth")
        # Recreate the measured ray before float32 archive rounding. At a
        # half-pixel boundary that rounding can change the witness pixel.
        pose = np.asarray(f["world_from_camera"], dtype=float)
        rays = pose[:3, :3] @ np.linalg.inv(np.asarray(f["intrinsics"], dtype=float))
        xyz = np.column_stack([x, y, np.ones(len(x))]) @ rays.T
        xyz = xyz * depth[:, None] + pose[:3, 3]
        if not np.allclose(xyz, p["xyz"], rtol=0, atol=2e-6):
            raise ValueError("Unobserved reconstructed geometry")
        measured[which] = xyz
        owners[which] = pixels[y, x]
    # Reproject each saved ray into its claimed independent witness.
    # Simulator labels never enter the inspection or its persistence layer.
    bad_witness = np.zeros(len(pts), dtype=bool)
    for j, (f, _, pixels) in enumerate(views):
        selected = pts["witness"] == j
        p = pts[selected]
        pose = np.asarray(f["world_from_camera"], dtype=float)
        cam = (measured[selected] - pose[:3, 3]) @ pose[:3, :3]
        uv = cam @ f["intrinsics"].T
        if np.any(cam[:, 2] <= 0):
            raise ValueError("Witness behind camera")
        x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
        h, w = pixels.shape
        if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
            raise ValueError("Witness outside frame")
        # A matching owner map alone cannot corroborate a measured ray.
        independent = np.linalg.norm(origins - pose[:3, 3], axis=1) >= 0.001
        depth = f["depth"][y, x]
        color_delta = f["rgb"][y, x].astype(np.int16) - p["rgb"]
        bad_witness[selected] = ~(
            independent[p["view"]]
            & np.isfinite(depth)
            & (depth > 0)
            & (np.abs(depth - cam[:, 2]) <= 0.002)
            & np.all(np.abs(color_delta) <= 25, axis=1)
            & (pixels[y, x] == owners[selected])
        )
    witness_conflicts = int(np.count_nonzero(bad_witness))
    insufficient = []
    wrong = []
    distinct = set()
    unverified = []
    errors = []
    center_errors = []
    center_measurements = []
    span_axis_errors = []
    movers = 0
    conflicts = []
    order = np.argsort(pts["preview_id"])
    start = 0
    for item in cloud.surfaces():
        k = item["preview_id"]
        end = start + item["samples"]
        indices = order[start:end]
        slots = np.unique(owners[indices])
        start = end
        if len(slots) != 1 or slots[0] < 0 or int(slots[0]) in changed:
            conflicts.append(k)
        else:
            distinct.add(int(slots[0]))
        # Repeating the same source pixel cannot establish a 24-ray surface.
        enough = len(np.unique(source_rays[indices])) >= 24
        if not enough:
            insufficient.append(k)
        if k not in eligible:
            unverified.append(k)
            continue
        slot = eligible[k]
        if len(slots) != 1 or slots[0] != slot:
            wrong.append(k)
            continue
        if not enough or bad_witness[indices].any():
            unverified.append(k)
            continue
        lo, hi = bounds[slot]
        errors.append(float(1000 * np.max(np.abs((hi - lo) - item["visible_span_m"]))))
        span_axis_errors.append(
            (1000 * np.abs((hi - lo) - item["visible_span_m"])).tolist()
        )
        center = 0.5 * (np.array(item["lower_m"]) + item["upper_m"])
        offset = center - 0.5 * (lo + hi)
        center_errors.append(float(1000 * np.linalg.norm(offset)))
        center_measurements.append(
            {
                "owner_slot": int(slot),
                "preview_id": int(k),
                "error_mm": center_errors[-1],
                "offset_mm": (1000 * offset).tolist(),
            }
        )
        movers += int(slot < 80)
    return {
        "points": len(pts),
        "physical_owners": len(distinct),
        "witness_conflicts": witness_conflicts,
        "insufficient_ray_ids": insufficient,
        "verified": len(errors),
        "moved": movers,
        "wrong_ids": wrong,
        "mixed_or_invalid": conflicts,
        "unverified_ids": unverified,
        "errors_mm": errors,
        "center_errors_mm": center_errors,
        "center_measurements": center_measurements,
        "span_axis_errors_mm": span_axis_errors,
        "passed": bool(errors)
        and not insufficient
        and not wrong
        and not conflicts
        and not witness_conflicts,
    }


def compare_centers(baseline, candidate):
    """Pair verified owner and preview identities, independent of report order."""

    def index(score):
        measurements = score["center_measurements"]
        count = len(measurements)
        if (
            count != score["verified"]
            or len({m["owner_slot"] for m in measurements}) != count
            or len({m["preview_id"] for m in measurements}) != count
        ):
            raise ValueError("Incomplete or duplicate center measurements")
        return {(m["owner_slot"], m["preview_id"]): m for m in measurements}

    before, after = index(baseline), index(candidate)
    paired = before.keys() & after.keys()
    regressions = 0
    outliers = []
    for key in sorted(paired):
        a, b = before[key], after[key]
        delta = b["error_mm"] - a["error_mm"]
        regressions += int(delta > 0)
        if delta > 3.0:
            outliers.append(
                {
                    "owner_slot": key[0],
                    "preview_id": key[1],
                    "baseline_mm": a["error_mm"],
                    "candidate_mm": b["error_mm"],
                    "delta_mm": delta,
                    "baseline_offset_mm": a["offset_mm"],
                    "candidate_offset_mm": b["offset_mm"],
                }
            )
    return {
        "paired": len(paired),
        "baseline_only": [before[k] for k in sorted(before.keys() - paired)],
        "candidate_only": [after[k] for k in sorted(after.keys() - paired)],
        "regressions": regressions,
        "regressions_over_3mm": sorted(outliers, key=lambda r: -r["delta_mm"]),
        "complete": bool(paired)
        and baseline["passed"]
        and candidate["passed"]
        and before.keys() == after.keys(),
    }


def grade_baseline(path, cloud, grading_inputs):
    """Read a matching historical cloud without modifying its archive."""
    from pipeline.training.inspection_cloud import InspectionCloud

    try:
        baseline = InspectionCloud.load(
            path,
            room_id=cloud.room_id,
            reference_digest=cloud.reference_digest,
            stamp=cloud.stamp,
        )
    except KeyError as exc:
        raise ValueError("No matching baseline room, reference and stamp") from exc
    return grade_cloud(baseline, *grading_inputs), sha256(
        baseline.points.tobytes()
    ).hexdigest()


def check_archives(archive, baseline):
    if baseline is None:
        return
    if archive is None or not Path(baseline).is_file():
        raise ValueError("Expected --archive and an existing --baseline-archive")
    if Path(archive).exists() and Path(archive).samefile(baseline):
        raise ValueError("Candidate and baseline archives must be separate files")


def run(
    path,
    draws,
    bank,
    labels,
    k,
    seed,
    *,
    moved_views=0,
    archive=None,
    baseline_archive=None,
    distinct=None,
    split_seed=None,
):
    if type(moved_views) is not int or not 0 <= moved_views <= 4:
        raise ValueError("Expected a moved view budget between zero and four")
    check_archives(archive, baseline_archive)
    optical, bounds, inspections = [], [], []
    start = perf_counter()
    bank.encoder.clear_cache()
    calls = bank.encoder.network_calls
    split = {"split_seed": split_seed} if split_seed is not None else {}
    before, after, changed = bench["survey"]["sub"]["make_scene"](
        labels, seed, 12, **split
    )
    if distinct is not None:
        audit = runpy.run_path(str(Path(__file__).with_name("distinct_scans.py")))
        origins = audit["assignment"](distinct, before, after, changed)
    samples, reports, requests = [], [], []

    def mapper():
        return bench["RoomMapper"](
            path / "native.sqlite",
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
            preview_revisit=True,
            preview_checkpoint=path / "preview.sqlite",
        )

    def render(t, pose):
        pair = []
        for draw, shape in zip(draws, SHAPES, strict=True):
            owners = {}
            frame, boxes, extent = scene["render"](
                draw,
                before if t == 0 else after,
                t,
                owner_maps=owners,
                sensor_k=k,
                camera=pose,
                robot_detail=bool(pair),
            )
            if frame["rgb"].shape != (*shape, 3) or (
                isinstance(pose, np.ndarray)
                and not np.array_equal(frame["world_from_camera"], pose)
            ):
                raise ValueError("Unexpected simulated resolution or camera pose")
            frame["stamp"] = len(samples)
            pair.append(frame)
        samples.append((frame, boxes, owners[t]))
        bounds.append(extent)
        return pair

    def capture(pose):
        if not 4 <= len(samples) <= 6 + moved_views:
            raise ValueError("Unexpected active camera request")
        requests.append(pose.copy())
        return render(7, pose)

    cloud = None

    def inspect(room, t):
        nonlocal cloud
        options = {"moved_views": moved_views} if moved_views and t == 7 else {}
        if archive is not None and t == 7:
            options["reconstruct"] = True
        result = room.inspect_inventory(*render(t, 0), capture_pair=capture, **options)
        if options.get("reconstruct"):
            cloud = result["reconstruction"]
        if options.get("moved_views"):
            inspections.extend(result["moved_inspections"])
            count = len(inspections)
            if count > moved_views or count > len(requests):
                raise ValueError("Invalid number of side observations")
            if count:
                optical.extend(samples[-count:])
                del samples[-count:]
                del requests[-count:]
        state = result["inventory"]
        for mapped, report in zip(result["mapped"], result["previews"], strict=True):
            if (
                mapped["stamp"] != report["stamp"]
                or any("preview_id" in r for r in mapped["detections"])
                or any("id" in r for r in report["regions"])
            ):
                raise ValueError("Native and preview streams crossed")
            reports.append(report)
        if len(reports) != len(samples) or state["room_id"] != "room":
            raise ValueError("Unexpected room or incomplete preview reports")
        preview["published"](reports[-1], state)
        return state

    def restored(room, saved):
        expected = dict(
            saved,
            live=False,
            records=[dict(r, current=False) for r in saved["records"]],
        )
        if room.preview_inventory() != expected:
            raise ValueError("Reopened inventory changed or was marked live")

    with mapper() as room:
        for t in (0, 3, 4):
            saved = inspect(room, t)
    with mapper() as room:
        restored(room, saved)
        final = inspect(room, 7)
        if final["reference_digest"] != saved["reference_digest"]:
            raise ValueError("Preview reference changed")
        for pose, report in zip(requests, reports[3:-1], strict=True):
            if not np.array_equal(pose, report.get("inspection_pose")):
                raise ValueError("Did not follow the requested inspection pose")
    with mapper() as room:
        restored(room, final)
    calls = bank.encoder.network_calls - calls
    if calls <= 0:
        raise ValueError("No encoder inference during replay")
    summary = grade(samples, reports, changed)
    if archive is not None:
        from pipeline.training.inspection_cloud import InspectionCloud

        grading_inputs = (
            samples,
            reports,
            bounds[samples[-1][0]["stamp"]],
            optical,
            changed,
        )
        if baseline_archive is not None:
            # Check the baseline scope and measured rays before appending any data.
            started = perf_counter()
            baseline, digest = grade_baseline(baseline_archive, cloud, grading_inputs)
            baseline_seconds = perf_counter() - started
        cloud.save(archive)
        restored_cloud = InspectionCloud.load(
            archive,
            room_id=final["room_id"],
            reference_digest=final["reference_digest"],
            stamp=final["stamp"],
        )
        if not np.array_equal(restored_cloud.points, cloud.points):
            raise ValueError("Stored reconstruction changed")
        summary.update(
            room_id=cloud.room_id,
            reference_digest=cloud.reference_digest,
            stamp=cloud.stamp,
            points_sha256=sha256(cloud.points.tobytes()).hexdigest(),
            fixture="shelf",
            instances=len(samples[0][1]),
        )
        summary["reconstruction"] = grade_cloud(restored_cloud, *grading_inputs)
        summary["passed"] &= summary["reconstruction"]["passed"]
        if baseline_archive is not None:
            comparison = compare_centers(baseline, summary["reconstruction"])
            comparison["baseline_points_sha256"] = digest
            comparison["baseline_seconds"] = baseline_seconds
            comparison["baseline_failures"] = {
                k: baseline[k]
                for k in (
                    "wrong_ids",
                    "mixed_or_invalid",
                    "witness_conflicts",
                    "insufficient_ray_ids",
                )
            }
            summary["center_comparison"] = comparison
            summary["passed"] &= comparison["complete"]
    if moved_views or distinct is not None:
        owners = [
            bench["_owner_evidence"](
                f,
                pixels,
                boxes,
                [dict(r, id=r["preview_id"]) for r in report["regions"]],
            )[0]
            for (f, boxes, pixels), report in zip(samples, reports, strict=True)
        ]
    if distinct is not None:
        cloud_ids = None
        if archive is not None:
            c = summary["reconstruction"]
            excluded = set(c["wrong_ids"] + c["mixed_or_invalid"] + c["unverified_ids"])
            cloud_ids = set(map(int, restored_cloud.points["preview_id"])) - excluded
        if split_seed is not None:
            summary["split_seed"] = split_seed
        summary["scan_manifest_sha256"] = distinct[0]
        summary["distinct"] = audit["counts"](
            origins,
            changed,
            owners[0],
            owners[-1],
            summary["identity_error_ids"],
            cloud_ids,
        )
        totals = list(summary["distinct"].values())
        if (
            sum(g["single_frame"] for g in totals) != summary["initial"]
            or sum(g["retained"] for g in totals) != summary["persistent"]
            or sum(g["moved"] for g in totals) != summary["moved"]
            or (
                archive is not None
                and sum(g["reconstructed"] for g in totals)
                != summary["reconstruction"]["verified"]
            )
        ):
            raise ValueError("Scan split disagrees with independent grader")
    if moved_views:
        from pipeline.training.inspection_evidence import grade_moved

        persistent = [
            (slot, key)
            for slot, key in owners[-1].items()
            if owners[0].get(slot) == key
            and slot not in changed
            and key not in summary["identity_error_ids"]
        ]

        def sample(record):
            frame, boxes, pixels = record
            return frame, boxes, bounds[frame["stamp"]], pixels

        proof = grade_moved(
            list(map(sample, samples[3:])),
            reports[3:],
            list(map(sample, optical)),
            inspections,
            owners=owners[3:],
            persistent=persistent,
            changed=changed,
            owner_evidence=bench["_owner_evidence"],
        )
        summary["moved_inspection"] = {**proof, "views": len(optical)}
        summary["passed"] &= proof["passed"]
    return {
        **summary,
        "seed": seed,
        "frames": len(samples),
        "follow_ups": len(requests),
        "records": len(final["records"]),
        "current": sum(r["current"] for r in final["records"]),
        "encoder_calls": calls,
        "elapsed_seconds": perf_counter() - start,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--sensor", type=Path, required=True, action="append")
    parser.add_argument("--seed", type=int, required=True, help="Increment per sensor")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--moved-views", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Append immutable historical RGB-D reconstructions to this local SQLite file",
    )
    parser.add_argument(
        "--baseline-archive",
        type=Path,
        help="Regrade an earlier SQLite archive against this replay and compare verified centers",
    )
    parser.add_argument(
        "--distinct-scans",
        type=Path,
        help="Manifest for 320 different scan geometries plus 12 reserves",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        help="Reserve a fixed set of 12 scans across all cameras",
    )
    args = parser.parse_args(argv)
    if args.split_seed is not None and (args.split_seed < 0 or not args.distinct_scans):
        parser.error("--split-seed requires --distinct-scans and a nonnegative seed")
    try:
        check_archives(args.archive, args.baseline_archive)
        inputs = cameras(args.manifest, args.sensor)
        words = args.vocabulary.read_bytes()
        labels = words.decode("utf-8").splitlines()
        if args.seed < 0 or len(labels) < 2 or not args.assets.is_dir():
            raise ValueError("Expected nonnegative seed, vocabulary and mesh directory")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    os.environ["MORPHEUS_SIGLIP_DEVICE"] = args.device
    props = scene["local_props"]
    props.load = lru_cache(332 if args.distinct_scans else 60)(props.load)
    names = sorted(props.listing())
    distinct = None
    if args.distinct_scans:
        audit = runpy.run_path(str(Path(__file__).with_name("distinct_scans.py")))
        distinct = audit["audit"](args.distinct_scans, names, props.load)
    failed = False
    with TemporaryDirectory() as root:
        detail = Path(root) / "detail"
        detail.mkdir()
        draws = (
            scene["compile_renderer"](root, robot_sensor=True),
            scene["compile_renderer"](detail),
        )
        with closing(bench["FastEmbedding"](survey=True)) as encoder:
            encoder.warmup()
            if not encoder.warmed or encoder.device != args.device:
                raise RuntimeError("Requested encoder did not start")
            bank = bench["OpenVocabulary"](encoder, labels)
            for i, (profile, digest, k) in enumerate(inputs):
                with TemporaryDirectory(dir=root) as folder:
                    row = run(
                        Path(folder),
                        draws,
                        bank,
                        names,
                        k,
                        args.seed + i,
                        **(
                            {"distinct": distinct, "split_seed": args.split_seed}
                            if distinct
                            else {}
                        ),
                        **(
                            {"archive": args.archive}
                            if args.archive is not None
                            else {}
                        ),
                        **(
                            {"baseline_archive": args.baseline_archive}
                            if args.baseline_archive is not None
                            else {}
                        ),
                        **(
                            {"moved_views": args.moved_views}
                            if args.moved_views
                            else {}
                        ),
                    )
                row.update(
                    profile=profile,
                    sensor_sha256=digest,
                    device=encoder.device,
                    vocabulary_sha256=sha256(words).hexdigest(),
                )
                print(json.dumps(row, allow_nan=False), flush=True)
                failed |= not row["passed"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
