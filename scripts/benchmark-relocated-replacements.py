"""Negative control for a side inspection of a 320-piece RGB-D scene.

Run the original trajectory unchanged. Only after the last primary exposure
replace every moved survivor with a held-out donor at its new location.
Neither the preview nor the surface estimator sees ownership or slot data.
"""

import argparse
import json
import os
import runpy
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
audit = runpy.run_path(str(HERE / "grade-relocated-surfaces.py"))


def substitute(after, changed):
    """Keep the recipient's jitter and use the donor's mesh and local bounds."""
    donors = sorted(set(changed))
    if len(after) != 320 or len(donors) != 12 or not set(donors) <= set(range(80)):
        raise ValueError("Expected twelve held-out donors among the first 80 pieces")
    result = list(after)
    for n, slot in enumerate(sorted(set(range(80)) - set(donors))):
        mesh, _, lo, hi = after[donors[n % len(donors)]]
        result[slot] = (mesh, after[slot][1], lo, hi)
    return result


def score(original, previous, current, measured, side, records, replaced):
    """Distinguish raw side ID reuse from inferred geometry on a substitute."""
    views = [
        audit["_View"](report, records[report["stamp"]], original["stamp"])
        for report in (original, previous, current, side)
    ]
    first, prior, last, extra = views
    tracked = set()
    for slot in replaced & first.visible & prior.visible & last.visible:
        rows = [v.matches.get(slot) for v in views[:3]]
        if any(
            r is None
            or r.get("preview_id") is None
            or v.rays[id(r)] != slot
            or audit["_unsafe"](r)
            or v.boxes[tuple(r["box"])] is None
            for v, r in zip(views[:3], rows, strict=True)
        ):
            continue
        if len({r["preview_id"] for r in rows}) != 1:
            continue
        # Use only original and primary bounds. The donor's dimensions may
        # have changed, so it cannot define the pre-substitution denominator.
        lo, hi = np.asarray(last.bounds[slot]) - first.bounds[slot]
        if (
            np.array_equal(prior.bounds[slot], last.bounds[slot])
            and np.allclose(lo, hi, rtol=0, atol=1e-6)
            and np.linalg.norm(lo) > audit["TOLERANCE"]
            and audit["_shift_error"](rows, lo) is not None
        ):
            tracked.add(slot)

    visible = tracked & extra.visible
    reused = {}
    for key, row in extra.ids.items():
        box, ray = extra.evidence(row)
        # An unmatched fragment can still anchor an old ID to a donor.
        if box in replaced or ray in replaced:
            reused[key] = {"id": key, "box_owner": box, "anchor_owner": ray}
    # Every original survivor was replaced. There is no legal new claim,
    # including anonymous side matches and claims lacking a scorable box.
    claims = [
        row.get("preview_id")
        for row in measured["regions"]
        if "relocated_surface" in row
    ]
    return {
        "replaced": len(replaced),
        "visible_replacements": len(replaced & extra.visible),
        "tracked": len(tracked),
        "tracked_owners": sorted(tracked),
        "tracked_visible": len(visible),
        "tracked_visible_owners": sorted(visible),
        "side_id_reuse": len(reused),
        "side_reuse_evidence": list(reused.values()),
        "surface_transfers": len(claims),
        "surface_ids": claims,
        "passed": bool(visible) and not reused and not claims,
    }


def negative_inspection(
    preview,
    reports,
    route,
    changed,
    inspect,
    recalled,
    *,
    remeasure_moved,
    additional_angles=0,
    close_relocated=False,
):
    """Replace only the scene argument of the standard renderer."""
    from pipeline.training.relocated_surfaces import measure, next_pose
    from pipeline.training.revisit_geometry import propose_pose

    if not remeasure_moved or additional_angles not in (0, 1, 2, 3):
        raise ValueError("Expected a bounded relocated-object inspection")
    last = reports[-1]["stamp"]
    base = route[last][0]
    pose = propose_pose(base)
    if pose is None:
        return {"attempted": False, "passed": False, "reason": "no_foreground"}
    draw, detail, after, sensor, frame = inspect.args
    if frame is not base:
        raise ValueError("Inspection must follow the last primary frame")
    replaced_scene = substitute(after, changed)
    observations = []
    attempts = []
    stamp = last

    def capture(pose):
        nonlocal stamp
        image, *truth = inspect.func(draw, detail, replaced_scene, sensor, base, pose)
        if image["stamp"] != last + 1 or reports[-2]["stamp"] != last - 1:
            raise ValueError("Expected both final primary views and the next side view")
        stamp += 1
        camera = dict(image, stamp=stamp)
        return (camera, *truth), preview(stamp, camera)

    def check(record, side, measured):
        # The last two genuine primary views define eligibility throughout.
        # A missing ID after the swap must never erase the original challenge.
        return score(
            reports[0],
            reports[-2],
            reports[-1],
            measured,
            side,
            {**route, side["stamp"]: record},
            set(range(80)) - changed,
        )

    for offset in range(1, additional_angles + 2):
        if offset > 1:
            pose = next_pose(base, observations)
            if pose is None:
                break
        record, side = capture(pose)
        measured = measure(
            route[last - 1][0], reports[-2], base, reports[-1], record[0], side
        )
        observations.append(measured)
        attempts.append(check(record, side, measured))
    result = {"attempted": True, **attempts[0]}
    if additional_angles:
        result["additional_views"] = attempts[1:]
        result["passed"] = all(row["passed"] for row in attempts)
    if close_relocated:
        from pipeline.training.relocated_surfaces import close_pose

        close = close_pose(base, reports[-1])
        result["close_sides"] = []
        if close is None:
            result["close_view"] = {"attempted": False, "passed": False}
            result["passed"] = False
            return result
        detail_record, detail_report = capture(close)
        close_check = check(detail_record, detail_report, detail_report)
        result["close_view"] = {"attempted": True, "stamp": stamp, **close_check}
        visible = set(close_check["tracked_visible_owners"])
        for angle in (23, -23):
            pose = propose_pose(detail_record[0], angle=angle)
            outcome = {"angle": angle, "attempted": False, "passed": False}
            if pose is not None:
                record, side = capture(pose)
                measured = measure(
                    base, reports[-1], detail_record[0], detail_report, record[0], side
                )
                outcome.update(check(record, side, measured))
                common = visible.intersection(outcome["tracked_visible_owners"])
                outcome.update(
                    attempted=True,
                    stamp=stamp,
                    paired_visible=len(common),
                    paired_visible_owners=sorted(common),
                    passed=outcome["passed"] and bool(common),
                )
            result["close_sides"].append(outcome)
        result["passed"] = (
            result["passed"]
            and close_check["passed"]
            and all(row["passed"] for row in result["close_sides"])
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--sensor", type=Path, required=True)
    parser.add_argument("--detail-endpoints", action="store_true")
    parser.add_argument(
        "--detail-return-sequence",
        action="store_true",
        help="Extend --detail-endpoints to all three final route exposures",
    )
    parser.add_argument(
        "--lateral-return",
        action="store_true",
        help="Request the final two poses from the first return view's measured depth",
    )
    parser.add_argument(
        "--close-relocated",
        action="store_true",
        help="Inspect the substituted scene from a close pose and both side angles",
    )
    parser.add_argument("--additional-angles", choices=(1, 2, 3), type=int, default=0)
    parser.add_argument("--geometry-stamps", type=int, nargs="+")
    args = parser.parse_args()
    route = runpy.run_path(str(HERE / "benchmark-survey-translation.py"))
    if args.detail_return_sequence or args.lateral_return:
        try:
            selected = route["_selected_stamps"](args.geometry_stamps)
            route["_detail_stamps"](
                selected,
                args.detail_endpoints,
                args.detail_return_sequence,
                args.lateral_return,
            )
        except ValueError as exc:
            parser.error(str(exc))
    with np.load(args.sensor, allow_pickle=False) as data:
        if data["rgb"].shape != (480, 640, 3):
            parser.error("Expected a 640 × 480 robot frame")
        sensor = data["intrinsics"]
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    # This runpy namespace is private. Do not patch the regular benchmark
    # or change how the reference, primary route or camera poses are built.
    route["trial"].__globals__["_reinspect"] = negative_inspection
    scene = route["scene"]
    props = scene["local_props"]
    props.load = lru_cache(60)(props.load)
    names = sorted(props.listing())
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        draw = scene["compile_renderer"](tmp, robot_sensor=True)
        detail = None
        if args.detail_endpoints:
            directory = Path(tmp) / "detail"
            directory.mkdir()
            detail = scene["compile_renderer"](directory)
        for seed in args.seed:
            trial = route["trial"](
                draw,
                names,
                seed,
                True,
                sensor_k=sensor,
                grade_geometry=True,
                geometry_stamps=args.geometry_stamps,
                detail_draw=detail,
                detail_return_sequence=args.detail_return_sequence,
                lateral_return=args.lateral_return,
                revisit_geometry=True,
                remeasure_moved=True,
                additional_angles=args.additional_angles,
                close_relocated=args.close_relocated,
            )
            result = trial["geometry"]["reinspection"]
            if args.detail_return_sequence:
                result = {**result, "detail_stamps": trial["detail_stamps"]}
            if args.lateral_return:
                result = {**result, "lateral_return": trial["lateral_return"]}
            print(json.dumps({"seed": seed, **result}, allow_nan=False), flush=True)
            failed |= not result["passed"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
