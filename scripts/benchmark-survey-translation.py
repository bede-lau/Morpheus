"""Stress read-only motion recovery on 320-object registered RGB-D surveys.

Ground truth is used only for evaluation. This isolates association, without
the live detector, naming model or persistent inventory.
"""

import argparse
import json
import os
import runpy
import sys
import tempfile
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pipeline.training.angle_survey import AngleSurvey, GeometryPreview, _Capture

sub = runpy.run_path(str(HERE / "benchmark-room-substitutions.py"))
scene = sub["clutter"]
# Each scene time is rendered from a different registered pose. At time 7
# the moved objects stay put while the camera visits six viewpoints.
ROUTE = (
    (1, 0, 42),
    (1, 180, 42),
    (3, 0, 40),
    (4, 0, 40),
    (5, 180, 40),
    (7, 0, 42),
    (7, 180, 42),
    (7, 90, 25),
    (7, 0, 0),
    (7, 1, 0),
    (7, 2, 0),
)


def proposal_stages(capture, boxes, moved):
    """Score raw proposals before any splitting or association, in evaluator space."""
    visible = {i for i in moved if boxes[i] is not None}
    # Pair the full frame so a displaced item cannot steal its neighbour's box.
    rows = [{"box": row["box"], "index": j} for j, row in enumerate(capture.rows)]
    paired = {i: r["index"] for i, r in sub["pairs"](boxes, rows).items()}
    proposed = visible.intersection(paired)
    # cloud() excludes samples shared by overlapping masks, just as _profiles does.
    sampled = {i for i in proposed if len(capture.cloud(paired[i])) >= 48}
    supported = {
        i
        for i in sampled
        if (level := capture.rows[paired[i]]["support_z"]) is not None
        and np.isfinite(level)
    }
    return visible, proposed, sampled, supported


def moved_stages(moved, reference, current, recovered):
    """Track the same instances through each gate. Keep raw recovery independent."""
    visible, proposed, sampled, supported = reference
    now, found, enough, grounded = current
    profiles = supported & grounded
    return {
        "moved": moved,
        "reference_visible": visible,
        "both_visible": visible & now,
        "reference_paired_when_both_visible": proposed & now,
        "both_paired": proposed & found,
        "both_48_samples": sampled & enough,
        "both_profiles": profiles,
        "recovered_with_profiles": profiles & recovered,
        # These independent totals do not require a pass at every earlier stage.
        "reference_paired": proposed,
        "reference_profile": supported,
        "return_visible": now,
        "return_paired": found,
        "return_profile": grounded,
        "recovered": recovered,
    }


def coverage_counts(stages):
    return {name: len(objects) for name, objects in stages.items()}


def coverage_summary(views):
    """Take unions and intersections by object, never sums over repeated poses."""
    return {
        "any_view": {
            key: len(set.union(*(view[key] for view in views))) for key in views[0]
        },
        "all_views": {
            key: len(set.intersection(*(view[key] for view in views)))
            for key in views[0]
        },
        "final": coverage_counts(views[-1]),
    }


def _selected_stamps(stamps):
    if stamps is None:
        return list(range(len(ROUTE) + 1))
    selected = list(stamps)
    if (
        len(selected) < 2
        or any(type(t) is not int for t in selected)
        or selected[0] != 0
        or selected != sorted(set(selected))
        or selected[-1] > len(ROUTE)
    ):
        raise ValueError(
            "Expected stamp 0 and increasing observation stamps on this route"
        )
    return selected


def _geometry_selection(
    grade_geometry,
    geometry_stamps,
    restart_before,
    inspect_restart=False,
    sensor=None,
    revisit_restart=False,
    history_restart=False,
):
    if history_restart and restart_before is None:
        raise ValueError("--history-restart requires --restart-before")
    if revisit_restart and not inspect_restart:
        raise ValueError("--revisit-restart requires --inspect-restart")
    if not grade_geometry and geometry_stamps is not None:
        raise ValueError("--geometry-stamps requires --grade-geometry")
    if not grade_geometry and restart_before is not None:
        raise ValueError("--restart-before requires --grade-geometry")
    selected = _selected_stamps(geometry_stamps) if grade_geometry else []
    if restart_before is not None and (
        type(restart_before) is not int or restart_before not in selected[1:]
    ):
        raise ValueError("--restart-before must be a selected nonzero stamp")
    if inspect_restart and (
        not grade_geometry or sensor is None or restart_before != selected[-1]
    ):
        raise ValueError(
            "--inspect-restart requires --sensor, --grade-geometry and --restart-before at the final selected stamp"
        )
    return selected


def _percentiles(samples):
    values = (
        np.percentile(samples, [50, 90, 95], axis=0).tolist() if samples else [None] * 3
    )
    return {"count": len(samples), "p50": values[0], "p90": values[1], "p95": values[2]}


def _detail_stamps(selected, endpoints, return_sequence, lateral_return=False):
    if type(lateral_return) is not bool:
        raise ValueError("Expected a boolean for --lateral-return")
    if lateral_return and not return_sequence:
        raise ValueError("--lateral-return requires --detail-return-sequence")
    if type(return_sequence) is not bool:
        raise ValueError("Expected a boolean for --detail-return-sequence")
    if return_sequence:
        if not endpoints:
            raise ValueError("--detail-return-sequence requires --detail-endpoints")
        required = [0, *range(len(ROUTE) - 2, len(ROUTE) + 1)]
        if len(ROUTE) < 3 or not set(required).issubset(selected):
            raise ValueError(
                "--detail-return-sequence requires stamp 0 and the final three route stamps"
            )
        return required
    return [min(selected), max(selected)] if endpoints else []


def _detail_endpoints(route, draw, before, after, stamps=None):
    """Take registered optical measurements without changing the live route."""
    from pipeline.training.preview_detail import registered_detail

    result = route.copy()
    for stamp in stamps if stamps is not None else (min(route), max(route)):
        native = route[stamp][0]
        scene_time = ROUTE[stamp - 1][0] if stamp else 0
        owners = {}
        detail, boxes, bounds = scene["render"](
            draw,
            after if stamp else before,
            scene_time,
            owner_maps=owners,
            camera=native["world_from_camera"],
            sensor_k=native["intrinsics"],
            robot_detail=True,
        )
        detail["stamp"] = stamp
        result[stamp] = (
            registered_detail(native, detail),
            boxes,
            bounds,
            owners[scene_time],
        )
    return result


def _inspection(draw, detail_draw, after, sensor_k, last, pose):
    """Render exactly one requested view. Scene time stays frozen."""
    stamp = last["stamp"]
    scene_time = ROUTE[stamp - 1][0]
    owners = {}
    camera = np.asarray(pose, dtype=float)
    frame, boxes, bounds = scene["render"](
        detail_draw if detail_draw is not None else draw,
        after,
        scene_time,
        owner_maps=owners,
        camera=camera,
        sensor_k=sensor_k,
        robot_detail=detail_draw is not None,
    )
    if (
        frame["depth"].shape != last["depth"].shape
        or not np.allclose(frame["intrinsics"], last["intrinsics"])
        or not np.allclose(frame["world_from_camera"], camera)
    ):
        raise ValueError(
            "Inspection must use the requested pose and the last scored sensor"
        )
    frame["stamp"] = stamp + 1
    return frame, boxes, bounds, owners[scene_time]


def _restart_preview(
    frames,
    restart_before,
    inspect=None,
    *,
    revisit_restart=False,
    history_restart=False,
):
    from pipeline.training.preview_memory import PersistentPreview

    if (
        type(restart_before) is not int
        or restart_before <= 0
        or restart_before not in frames
    ):
        raise ValueError("Expected a nonzero restart stamp present on this route")
    if inspect is not None and restart_before != max(frames):
        raise ValueError("Inspection requires restarting at the final selected stamp")
    reports = []
    extras = []
    open_preview = (
        partial(PersistentPreview, revisit=True)
        if revisit_restart
        else PersistentPreview
    )
    sightings = None
    if history_restart:
        open_preview = partial(open_preview, history=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "preview.sqlite"
        room_id = "survey"
        preview = open_preview(path, room_id)
        offset = 0
        for stamp, frame in frames.items():
            if stamp == restart_before:
                del preview
                checkpoint_bytes = path.stat().st_size
                preview = open_preview(path, room_id)
                # Only the local sequence restarts. A gap between selected
                # exposures still interrupts the stream after reopening.
                offset = stamp
            reports.append(preview(stamp - offset, frame))
        report = reports[-1]
        for sequence in range(1, 4 if revisit_restart else 2):
            pose = report.get("inspection_pose")
            if inspect is None or pose is None:
                break
            # The callback always renders the final route's scene and sensor.
            # Assign a fresh observation stamp without advancing scene time.
            frame, *labels = inspect(pose)
            frame = dict(frame, stamp=restart_before + sequence)
            report = preview(sequence, frame)
            extras.append((report, (frame, *labels)))
        if history_restart:
            expected = preview.history()
            del preview
            # No new camera input may repair an incomplete checkpoint.
            sightings = open_preview(path, room_id).history()
            if sightings != expected:
                raise RuntimeError("Preview history changed on final reopen")
    return (
        reports,
        {"restart_before": restart_before, "sqlite_bytes": checkpoint_bytes},
        extras,
        sightings,
    )


def _inspection_coverage(first, revisits):
    """Count actual physical owners, separating route coverage from the last view."""
    initial = set(first["verified_owners"])
    seen = initial.copy()
    current = initial
    for report in revisits:
        current = set(report["verified_owners"])
        seen.update(current)
    return {
        "first": len(initial),
        "ever": len(seen),
        "last": len(current),
        "added_at_least_once": len(seen - initial),
        "missing_at_end": len(initial - current),
        "new_at_end": len(current - initial),
    }


def _close_views(preview, reports, route, changed, inspect, audit, start):
    """Recenter optically. The previous wide frame still owns the IDs."""
    from pipeline.training.relocated_surfaces import close_pose, measure
    from pipeline.training.revisit_geometry import propose_pose

    last = len(ROUTE)
    base = route[last][0]
    begin = perf_counter()
    pose = close_pose(base, reports[-1])
    if pose is None:
        return []
    aimed = perf_counter()
    image, *truth = inspect(pose)
    acquired = perf_counter()
    close = dict(image, stamp=start)
    primary = preview(start, close)
    ready = perf_counter()
    setup = ready - acquired + aimed - begin
    setup_render = acquired - aimed
    scores = []
    for sign in (1, -1):
        begin = perf_counter()
        requested = propose_pose(close, angle=sign * 23)
        if requested is None:
            break
        aimed = perf_counter()
        side, *pixels = inspect(requested)
        acquired = perf_counter()
        stamp = start + 1 + len(scores)
        camera = dict(side, stamp=stamp)
        other = preview(stamp, camera)
        claim = measure(base, reports[-1], close, primary, camera, other)
        end = perf_counter()
        observations = {
            0: route[0],
            last: route[last],
            start: (close, *truth),
            stamp: (camera, *pixels),
        }
        score = audit["grade"](
            reports[0], reports[-1], primary, claim, other, observations, changed
        )
        scores.append(
            {
                **score,
                "stamp": stamp,
                "close_stamp": start,
                "processing_ms": 1000 * (end - acquired + aimed - begin + setup),
                "render_ms": 1000 * (acquired - aimed + setup_render),
            }
        )
        setup = setup_render = 0
    return scores


def _reinspect(
    preview,
    reports,
    route,
    changed,
    inspect,
    recalled,
    *,
    remeasure_moved=False,
    additional_angles=0,
    close_relocated=False,
):
    """Observe one new side angle after timing. Keep its claims separate."""
    from pipeline.training.revisit_geometry import propose_pose, renew

    last = len(ROUTE)
    base = route[last][0]
    started = perf_counter()
    pose = propose_pose(base)
    if pose is None:
        return {"attempted": False, "passed": False, "reason": "no_foreground"}
    requested = perf_counter()
    extra = inspect(pose)
    acquired = perf_counter()
    frame = extra[0]
    if frame["stamp"] != last + 1:
        raise ValueError("Expected one new exposure after the route")
    side = preview(last + 1, frame)
    renewed = renew(base, reports[-1], frame, side)
    finished = perf_counter()
    grader = runpy.run_path(str(HERE / "grade-revisit-geometry.py"))
    records = {0: route[0], last: route[last], last + 1: extra}
    result = grader["grade"](
        reports[0], reports[-1], renewed, side, records, changed, recalled=recalled
    )
    if remeasure_moved:
        from pipeline.training.relocated_surfaces import measure

        prior = last - 1
        records[prior] = route[prior]
        begin = perf_counter()
        measured = measure(route[prior][0], reports[-2], base, reports[-1], frame, side)
        elapsed = 1000 * (perf_counter() - begin)
        audit = runpy.run_path(str(HERE / "grade-relocated-surfaces.py"))
        moved = audit["grade"](
            reports[0], reports[-2], reports[-1], measured, side, records, changed
        )
        result["relocated"] = {**moved, "processing_ms": elapsed}
        if additional_angles:
            from pipeline.training.relocated_surfaces import next_pose

            observations = [measured]
            additional = []
            for offset in range(2, additional_angles + 2):
                begin = perf_counter()
                requested_pose = next_pose(base, observations)
                if requested_pose is None:
                    break
                requested_at = perf_counter()
                image, *truth = inspect(requested_pose)
                rendered = perf_counter()
                stamp = last + offset
                camera = dict(image, stamp=stamp)
                other = preview(stamp, camera)
                claim = measure(
                    route[prior][0], reports[-2], base, reports[-1], camera, other
                )
                observations.append(claim)
                end = perf_counter()
                observation = {k: records[k] for k in (0, prior, last)}
                observation[stamp] = (camera, *truth)
                score = audit["grade"](
                    reports[0],
                    reports[-2],
                    reports[-1],
                    claim,
                    other,
                    observation,
                    changed,
                )
                additional.append(
                    {
                        **score,
                        "stamp": stamp,
                        "processing_ms": 1000 * (end - rendered + requested_at - begin),
                        "render_ms": 1000 * (rendered - requested_at),
                    }
                )
            result["relocated"]["additional_views"] = additional
        if close_relocated:
            angles = result["relocated"].setdefault("additional_views", [])
            angles.extend(
                _close_views(
                    preview,
                    reports,
                    route,
                    changed,
                    inspect,
                    audit,
                    last + 2 + len(angles),
                )
            )
    return {
        **result,
        "attempted": True,
        "processing_ms": 1000 * (requested - started + finished - acquired),
        "render_ms": 1000 * (acquired - requested),
    }


def _grade_geometry(
    route,
    changed,
    restart_before=None,
    inspect=None,
    *,
    revisit_restart=False,
    history_restart=False,
    reinspect=None,
    remeasure_moved=False,
    additional_angles=0,
    close_relocated=False,
):
    # Preserve gaps in the original exposure sequence. Only camera inputs
    # cross into the actual preview, never renderer IDs or reference boxes.
    frames = {stamp: record[0] for stamp, record in route.items()}
    if revisit_restart and inspect is None:
        raise ValueError("--revisit-restart requires --inspect-restart")
    restart = {}
    extras = []
    sightings = None
    if restart_before is None:
        if history_restart:
            raise ValueError("--history-restart requires --restart-before")
        if inspect is not None:
            raise ValueError("Inspection requires restarting the preview")
        preview = GeometryPreview()
        reports = [preview(stamp, frame) for stamp, frame in frames.items()]
    else:
        if reinspect is not None:
            raise ValueError("Side measurement requires uninterrupted preview history")
        reports, restart, extras, sightings = _restart_preview(
            frames,
            restart_before,
            inspect,
            revisit_restart=revisit_restart,
            history_restart=history_restart,
        )
    grader = runpy.run_path(str(HERE / "grade-preview-geometry.py"))

    def evaluate(observations, records, *, history=None):
        score = (
            grader["grade"]
            if history is None
            else partial(grader["grade_sightings"], sightings=history)
        )
        return score(
            observations,
            {stamp: record[0] for stamp, record in records.items()},
            {stamp: record[1] for stamp, record in records.items()},
            {stamp: record[2] for stamp, record in records.items()},
            {stamp: record[3] for stamp, record in records.items()},
            changed=changed,
        )

    result = evaluate(reports, route)
    if reinspect is not None:
        restart["reinspection"] = _reinspect(
            preview,
            reports,
            route,
            changed,
            reinspect,
            result["per_stamp"][-1].get("recalled_span_owners", ()),
            remeasure_moved=remeasure_moved,
            additional_angles=additional_angles,
            close_relocated=close_relocated,
        )
    if extras:
        full_reports = reports + [report for report, _ in extras]
        full_route = {**route, **{record[0]["stamp"]: record for _, record in extras}}
    else:
        full_reports, full_route = reports, route
    if sightings is not None:
        restart["history"] = evaluate(full_reports, full_route, history=sightings)
    if inspect is not None:
        restart["inspection"] = None
        if revisit_restart:
            restart["revisits"] = []
        if extras:
            # Use the same history for ownership and recall checks without
            # giving the original route credit for an extra exposure.
            extended = evaluate(full_reports, full_route)
            shots = extended["per_stamp"][len(reports) :]
            restart["inspection"] = shots[0]
            if revisit_restart:
                restart["revisits"] = shots[1:]
                restart["inspection_coverage"] = _inspection_coverage(
                    shots[0], shots[1:]
                )
    result["axis_absolute_errors_mm"] = np.abs(result["axis_errors_mm"]).tolist()
    for metric in ("height", "paired_span_z"):
        result[f"{metric}_absolute_error_mm"] = np.abs(
            result[f"{metric}_error_mm"]
        ).tolist()
    return {
        "stamps": list(frames),
        **restart,
        **{
            key: _percentiles(value) if key.endswith("_mm") else value
            for key, value in result.items()
        },
    }


def _supplemental(route, changed, inspect, *, recovery=None):
    """Inspect a frozen scene with fresh poses after timing the live route."""
    from pipeline.training.preview_enrollment import SupplementalSurvey

    if not route or max(route) != len(ROUTE):
        raise ValueError("Supplemental inspection needs the final route exposure")
    primary = GeometryPreview()
    frames = {t: item[0] for t, item in route.items()}
    primary_reports = [primary(t, frame) for t, frame in frames.items()]
    base = frames[max(route)]
    pose = np.asarray(base["world_from_camera"])
    survey = SupplementalSurvey()
    last = max(route)
    records = {last: route[last]}
    samples, durations = [], []
    if recovery:
        from pipeline.training.preview_reconciliation import Reconciliation

        started = perf_counter()
        reconciliation = Reconciliation(
            frames[0],
            primary_reports[0],
            primary.cleared_ids(),
            shared_motion=recovery == "motion",
        )
        setup_ms = 1000 * (perf_counter() - started)
        recovered, checks = [], []
    for i, (x, y) in enumerate(
        [(0, 0), (-0.035, 0), (0.035, 0), (0, -0.030), (0, 0.030), (-0.012, 0.015)]
    ):
        stamp = last + i
        if i:
            requested = pose.copy()
            requested[:3, 3] += pose[:3, :3] @ [x, y, 0]
            frame, *audit = inspect(requested)
            frame = dict(frame, stamp=stamp)
            records[stamp] = (frame, *audit)
            primary_reports.append(primary(stamp, frame))
        started = perf_counter()
        samples.append(survey(i, records[stamp][0], primary_reports[-1]))
        durations.append(1000 * (perf_counter() - started))
        if recovery:
            started = perf_counter()
            recovered.append(
                reconciliation(
                    i, records[stamp][0], samples[-1], primary=primary_reports[-1]
                )
            )
            checks.append(1000 * (perf_counter() - started))

    # Evaluate only after every prediction. Neither mesh labels nor replacement
    # indices are accessible to either of the survey objects.
    def columns(data):
        return [{t: record[k] for t, record in data.items()} for k in range(4)]

    baseline = runpy.run_path(str(HERE / "grade-preview-geometry.py"))["grade"](
        primary_reports, *columns({**route, **records}), changed
    )
    grade = runpy.run_path(str(HERE / "grade-supplemental-survey.py"))["grade"]
    reference = set(baseline["per_stamp"][0]["verified_owners"])
    summary = grade(samples, *columns(records), reference, changed)
    if recovery:
        audit = runpy.run_path(str(HERE / "grade-preview-reconciliation.py"))["grade"]
        metrics = audit(
            primary_reports[0], recovered, *columns({0: route[0], **records}), changed
        )
        summary["reconciliation"] = dict(
            metrics, method=recovery, setup_ms=setup_ms, elapsed_ms=checks
        )
    summary["supplemental_ms"] = durations
    summary["primary"] = baseline["per_stamp"][-len(samples) :]
    return summary


def _supplemental_failed(result):
    recovery = result.get("reconciliation", {})
    if recovery.get("errors") or recovery.get("unscored"):
        return True
    return any(
        result[key]
        for key in (
            "primary_collision",
            "false_link",
            "wrong_anchor",
            "duplicate_physical",
        )
    ) or any(_geometry_failed(view) for view in result["primary"])


def trial(
    draw,
    names,
    seed,
    follow,
    *,
    use_footprints=True,
    sensor_k=None,
    grade_geometry=False,
    geometry_stamps=None,
    detail_draw=None,
    detail_return_sequence=False,
    lateral_return=False,
    restart_before=None,
    inspect_restart=False,
    revisit_restart=False,
    history_restart=False,
    supplemental_survey=False,
    revisit_geometry=False,
    remeasure_moved=False,
    additional_angles=0,
    close_relocated=False,
    recovery=None,
):
    if recovery is not None and (
        not supplemental_survey or recovery not in ("motion", "shape")
    ):
        raise ValueError("Choose a supplemental recovery method")
    if detail_draw is not None and (sensor_k is None or not grade_geometry):
        raise ValueError(
            "Detail endpoints require sensor intrinsics and geometry scoring"
        )
    selected = _geometry_selection(
        grade_geometry,
        geometry_stamps,
        restart_before,
        inspect_restart,
        sensor_k,
        revisit_restart,
        history_restart,
    )
    detail_stamps = _detail_stamps(
        selected, detail_draw is not None, detail_return_sequence, lateral_return
    )
    if supplemental_survey and (sensor_k is None or len(ROUTE) not in selected):
        raise ValueError("Supplemental inspection needs a graded final sensor view")
    if close_relocated and not remeasure_moved:
        raise ValueError("Close inspection requires relocation measurement")
    if additional_angles not in (0, 1, 2, 3) or (
        additional_angles and not remeasure_moved
    ):
        raise ValueError("Additional angles require relocation measurement")
    if remeasure_moved and (not revisit_geometry or len(ROUTE) - 1 not in selected):
        raise ValueError("Relocation needs a side measurement and both final views")
    if revisit_geometry and (
        sensor_k is None or len(ROUTE) not in selected or restart_before is not None
    ):
        raise ValueError(
            "Side measurement needs a graded final sensor view without restart"
        )
    geometry = {}
    before, after, changed = sub["make_scene"](names, seed, 12)
    maps = {}
    frame, boxes, bounds = scene["render"](
        draw, before, 0, owner_maps=maps, sensor_k=sensor_k
    )
    reference = _Capture(frame)
    base = []
    for i, row in enumerate(reference.rows, 1):
        record = {k: row[k] for k in ("box", "position", "visible_span", "partial")}
        base.append(dict(record, id=i, depth_proposal=True))
    survey = AngleSurvey(
        {"stamp": 0, "detections": base},
        frame,
        follow_moves=follow,
        use_footprints=use_footprints,
    )
    history = {}
    if grade_geometry:
        geometry[0] = frame, boxes, bounds, maps[0]
    initial = scene["audit_anchors"](frame, base, maps.pop(0), history)
    original = {r["id"]: i for i, r in sub["pairs"](boxes, base).items()}
    reports = []
    returns = []
    requested = None
    for index, (t, angle, tilt) in enumerate(ROUTE, 1):
        if requested is not None:
            pose = requested[index - len(ROUTE) + 1]
        else:
            pose = survey.poses(azimuth=angle, tilt=tilt)[1] if tilt else angle
        obs, targets, locations = scene["render"](
            draw, after, t, owner_maps=maps, camera=pose, sensor_k=sensor_k
        )
        obs["stamp"] = index
        if lateral_return and index == len(ROUTE) - 2:
            from pipeline.training.preview_detail import return_poses

            requested = return_poses(obs)
            if requested is None:
                raise ValueError("--lateral-return needs valid measured depth")
        elif requested is not None and not np.allclose(obs["world_from_camera"], pose):
            raise ValueError("Renderer did not use the requested lateral return pose")
        start = perf_counter()
        rows = survey.observe(obs)["detections"]
        elapsed = 1000 * (perf_counter() - start)
        owners = maps.pop(t)
        if index in selected:
            # The existing anchor audit remaps substitutions below. The
            # geometry scorer instead needs the original physical slots.
            geometry[index] = obs, targets, locations, owners.copy()
        owners[np.isin(owners, list(changed))] += len(boxes)
        audit = scene["audit_anchors"](obs, rows, owners, history.copy())
        hits = {
            i: d for i, d in sub["pairs"](targets, rows).items() if d["id"] is not None
        }
        correct = {
            i
            for i, d in hits.items()
            if i not in changed and original.get(d["id"]) == i
        }
        wrong = [
            i
            for i, d in hits.items()
            if i in changed or (d["id"] in original and i not in correct)
        ]
        moved = {i for i in correct if i < 80 and t == 7}
        if t == 7:
            returns.append((obs, targets, moved, index))
        errors = []
        for i in sorted(moved):
            if "translation_m" in hits[i]:
                actual = locations[i][0] - bounds[i][0]
                errors.append(
                    float(1000 * np.linalg.norm(actual - hits[i]["translation_m"]))
                )
        reports.append(
            {
                "exposure": index,
                "scene_time": t,
                "ms": elapsed,
                "anchors": audit,
                "proposals": len(rows),
                "matched_ids": len(hits),
                "same_owner": len(correct),
                "wrong_boxes": sorted(wrong),
                "replacement_transfers": len(changed.intersection(hits)),
                "moved_recovered": len(moved),
                "moved_rechecked": sum(
                    bool(hits[i].get("rechecked_translation")) for i in moved
                ),
                "translation_errors_mm": errors,
            }
        )
    # Replay only after the last timed observation. Raw masks are unavailable
    # in the public report, which may instead contain partial overlap rows.
    originals = set(range(80)) - changed
    enrolled = proposal_stages(reference, boxes, originals)
    coverage = []
    for obs, targets, moved, index in returns:
        current = proposal_stages(_Capture(obs), targets, originals)
        stages = moved_stages(originals, enrolled, current, moved)
        reports[index - 1]["moved_coverage"] = coverage_counts(stages)
        coverage.append(stages)
    if detail_stamps:
        geometry = _detail_endpoints(
            geometry, detail_draw, before, after, detail_stamps
        )
    inspect = None
    if inspect_restart:
        inspect = partial(
            _inspection, draw, detail_draw, after, sensor_k, geometry[restart_before][0]
        )
    return {
        **({"detail_stamps": detail_stamps} if detail_stamps else {}),
        **({"lateral_return": True} if lateral_return else {}),
        "seed": seed,
        "follow_moves": follow,
        "use_footprints": follow and use_footprints,
        "initial": initial,
        "reference_proposals": len(base),
        "matched_reference_boxes": len(original),
        "resolution": list(frame["rgb"].shape[1::-1]),
        "intrinsics": frame["intrinsics"].tolist(),
        "moved": 80 - len(changed),
        "moved_coverage": coverage_summary(coverage),
        "views": reports,
        **(
            {
                "supplemental": _supplemental(
                    geometry,
                    changed,
                    partial(
                        _inspection,
                        draw,
                        detail_draw,
                        after,
                        sensor_k,
                        geometry[len(ROUTE)][0],
                    ),
                    recovery=recovery,
                )
            }
            if supplemental_survey
            else {}
        ),
        **(
            {
                "geometry": _grade_geometry(
                    geometry,
                    changed,
                    restart_before,
                    inspect,
                    revisit_restart=revisit_restart,
                    history_restart=history_restart,
                    remeasure_moved=remeasure_moved,
                    additional_angles=additional_angles,
                    close_relocated=close_relocated,
                    reinspect=partial(
                        _inspection,
                        draw,
                        detail_draw,
                        after,
                        sensor_k,
                        geometry[len(ROUTE)][0],
                    )
                    if revisit_geometry
                    else None,
                )
            }
            if grade_geometry
            else {}
        ),
    }


def _geometry_failed(geometry):
    if "reinspection" in geometry and not geometry["reinspection"].get("passed"):
        return True
    check = geometry.get("reinspection", {})
    if "relocated" in check:
        first = check["relocated"]
        angles = (first, *first.get("additional_views", ()))
        if any(
            v.get("errors", 1) or v.get("side_identity_errors", 0) for v in angles
        ) or not any(v.get("verified", 0) and v.get("passed") for v in angles):
            return True
    history = geometry.get("history", {})
    if any(
        history.get(key, 0)
        for key in ("wrong", "wrong_measurements", "replacements", "missing")
    ):
        return True
    return any(
        record.get(key, 0)
        for record in (
            geometry,
            geometry.get("inspection") or {},
            *geometry.get("revisits", ()),
        )
        for key in ("wrong_owner", "wrong_anchor", "replacement_reuse", "bad_recall")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument(
        "--grade-geometry",
        action="store_true",
        help="Replay the standard geometry preview after timing and audit world-space errors",
    )
    parser.add_argument(
        "--geometry-stamps",
        type=int,
        nargs="+",
        help="Observation indices to replay, starting at 0. Defaults to the entire route.",
    )
    parser.add_argument(
        "--restart-before",
        type=int,
        metavar="STAMP",
        help="Reopen a private SQLite preview before this selected nonzero geometry stamp",
    )
    parser.add_argument(
        "--recover-original",
        choices=("motion", "shape"),
        help="Check original IDs on supplemental regions across two displaced exposures",
    )
    parser.add_argument(
        "--close-relocated",
        action="store_true",
        help="Acquire a closer primary and two oblique exposures at the moved anchors",
    )
    parser.add_argument(
        "--additional-angles",
        type=int,
        choices=(1, 2, 3),
        default=0,
        help="Target remaining translated items from up to three more registered poses",
    )
    parser.add_argument(
        "--remeasure-moved",
        action="store_true",
        help="Measure relocated items from the last two exposures and the new side view",
    )
    parser.add_argument(
        "--revisit-geometry",
        action="store_true",
        help="Check fresh spans at one additional registered side pose after timing",
    )
    parser.add_argument(
        "--supplemental-survey",
        action="store_true",
        help="Test separate candidate IDs across five new simulated poses after the route",
    )
    parser.add_argument(
        "--history-restart",
        action="store_true",
        help="Reopen after the last exposure and audit saved sightings across the full route",
    )
    parser.add_argument(
        "--inspect-restart",
        action="store_true",
        help="Grade one requested sensor view separately after restarting at the final scored stamp",
    )
    parser.add_argument(
        "--revisit-restart",
        action="store_true",
        help="Allow up to two more requested views after --inspect-restart",
    )
    parser.add_argument(
        "--sensor",
        type=Path,
        help="Use the intrinsics of a 640 × 480 robot NPZ on the synthetic camera route",
    )
    parser.add_argument(
        "--detail-endpoints",
        action="store_true",
        help="Also render registered 1600 x 1200 RGB-D at the first and last scored exposure",
    )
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
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--stationary-only", action="store_true")
    controls.add_argument(
        "--without-footprints",
        action="store_true",
        help="Run the previous translation search on the same seeds",
    )
    args = parser.parse_args()
    if args.recover_original and not args.supplemental_survey:
        parser.error("--recover-original requires --supplemental-survey")
    if args.close_relocated and not args.remeasure_moved:
        parser.error("--close-relocated requires --remeasure-moved")
    if args.additional_angles and not args.remeasure_moved:
        parser.error("--additional-angles requires --remeasure-moved")
    if args.remeasure_moved and (
        not args.revisit_geometry
        or (args.geometry_stamps and len(ROUTE) - 1 not in args.geometry_stamps)
    ):
        parser.error("--remeasure-moved needs --revisit-geometry and both final stamps")
    if args.revisit_geometry and (
        not args.grade_geometry
        or not args.sensor
        or args.restart_before is not None
        or (args.geometry_stamps and len(ROUTE) not in args.geometry_stamps)
    ):
        parser.error(
            "--revisit-geometry requires graded final sensor exposure without restart"
        )
    if args.supplemental_survey and (
        not args.grade_geometry
        or not args.sensor
        or (args.geometry_stamps and len(ROUTE) not in args.geometry_stamps)
    ):
        parser.error(
            "--supplemental-survey needs --grade-geometry, --sensor and the final exposure"
        )
    if args.detail_endpoints and not (args.grade_geometry and args.sensor):
        parser.error("--detail-endpoints requires --grade-geometry and --sensor")
    try:
        selected = _geometry_selection(
            args.grade_geometry,
            args.geometry_stamps,
            args.restart_before,
            args.inspect_restart,
            args.sensor,
            args.revisit_restart,
            args.history_restart,
        )
        _detail_stamps(
            selected,
            args.detail_endpoints,
            args.detail_return_sequence,
            args.lateral_return,
        )
    except ValueError as exc:
        parser.error(str(exc))
    sensor_k = None
    if args.sensor:
        with np.load(args.sensor, allow_pickle=False) as data:
            if data["rgb"].shape != (480, 640, 3):
                parser.error("Expected a 640 × 480 robot frame")
            sensor_k = data["intrinsics"]
    cv2.setNumThreads(1)
    os.environ["MORPHEUS_LOCAL_PROPS"] = str(args.assets)
    props = scene["local_props"]
    props.load = lru_cache(60)(props.load)
    labels = sorted(props.listing())
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        renderer = scene["compile_renderer"](tmp, robot_sensor=sensor_k is not None)
        detail_draw = None
        if args.detail_endpoints:
            # Keep the shared libraries distinct, their array bounds differ.
            separate = Path(tmp) / "detail"
            separate.mkdir()
            detail_draw = scene["compile_renderer"](separate)
        for seed in args.seed:
            result = trial(
                renderer,
                labels,
                seed,
                not args.stationary_only,
                use_footprints=not args.without_footprints,
                sensor_k=sensor_k,
                grade_geometry=args.grade_geometry,
                geometry_stamps=args.geometry_stamps,
                restart_before=args.restart_before,
                inspect_restart=args.inspect_restart,
                revisit_restart=args.revisit_restart,
                history_restart=args.history_restart,
                supplemental_survey=args.supplemental_survey,
                revisit_geometry=args.revisit_geometry,
                remeasure_moved=args.remeasure_moved,
                additional_angles=args.additional_angles,
                close_relocated=args.close_relocated,
                recovery=args.recover_original,
                detail_draw=detail_draw,
                detail_return_sequence=args.detail_return_sequence,
                lateral_return=args.lateral_return,
            )
            print(json.dumps(result, allow_nan=False), flush=True)
            failed |= any(
                v["wrong_boxes"] or v["anchors"]["wrong"] or v["replacement_transfers"]
                for v in result["views"]
            )
            if args.supplemental_survey:
                failed |= _supplemental_failed(result["supplemental"])
            if args.grade_geometry:
                failed |= _geometry_failed(result["geometry"])
    raise SystemExit(int(failed))
