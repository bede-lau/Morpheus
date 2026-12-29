#!/usr/bin/env python3
"""Grade camera target selection on registered-kitchen RGB-D without issuing commands."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Existing physical association tolerances (semantic_evaluator.associate), used in 3D.
MATCH_RADIUS_M = .07
AMBIGUITY_MARGIN_M = .035
VERDICTS = ("correct", "refused_present", "wrong_object", "unsafe_absent_acceptance",
            "correct_absent_rejection", "failed_closed")
REFUSALS = {"absent", "ambiguous", "unsupported_description"}
MIN_PROPOSAL_IOU = .25
MIN_TARGET_COVERAGE = .50


@dataclass(frozen=True)
class Fixture:
    asset_id: str
    lower: tuple
    upper: tuple


def point3(value):
    if isinstance(value, (str, bytes, dict)):
        return None
    try:
        point = tuple(map(float, value))
    except (TypeError, ValueError, OverflowError):
        return None
    return point if len(point) == 3 and all(map(math.isfinite, point)) else None


def associate(point, fixtures):
    point = point3(point)
    if point is None:
        return "unknown_association", None
    distances = []
    for fixture in fixtures:
        lo, hi = point3(fixture.lower), point3(fixture.upper)
        if lo is None or hi is None or any(a > b for a, b in zip(lo, hi)):
            return "unknown_association", None
        distance = math.hypot(*(max(a - p, 0., p - b) for p, a, b in zip(point, lo, hi)))
        distances.append((distance, fixture.asset_id))
    distances.sort()
    if not distances or distances[0][0] > MATCH_RADIUS_M:
        return "unknown_association", None
    if len(distances) > 1 and distances[1][0] - distances[0][0] <= AMBIGUITY_MARGIN_M:
        return "ambiguous_association", None
    return None, distances[0][1]


def fixture_bounds(lift, *, seed, layout, props, revisions):
    """Rebuild the reset scene, returning world-space bounds and the camera mount pose."""
    import numpy as np

    objects = lift.semantic_scene.scene(seed, categories=props, layout=layout, prop_revision=revisions)
    bench = lift.ManipulationBench(lift.goals(""), dict(semantic_objects=objects, object={}, hinge={}))
    data, _ = bench.reset()
    if len(objects) != len(props) or len(bench.props) != len(props):
        raise ValueError("Reset scene does not contain exactly the requested fixtures.")
    visuals = {body: triangles for body, triangles, _ in bench.visuals}
    fixtures = []
    for asset_id, obj, body in zip(props, objects, bench.props):
        if obj.get("asset", obj["category"]) not in (asset_id, lift.semantic_scene.ASSETS.get(asset_id, (None,))[0]):
            raise ValueError("Reset scene fixture does not match the requested asset.")
        if body in visuals:
            vertices = visuals[body].reshape(-1, 3) @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        else:
            boxes = []
            for geom, part in zip(bench.parts[body], obj["parts"], strict=True):
                if part.get("invisible"):
                    continue
                size = bench.model.geom_size[geom]
                rotation = data.geom_xmat[geom].reshape(3, 3)
                if part["shape"] == "cylinder":
                    extent = size[0] * np.linalg.norm(rotation[:, :2], axis=1) + size[1] * np.abs(rotation[:, 2])
                elif part["shape"] == "ellipsoid":
                    extent = np.linalg.norm(rotation * size, axis=1)
                else:
                    extent = np.abs(rotation) @ size
                center = data.geom_xpos[geom]
                boxes.append((center - extent, center + extent))
            lo, hi = np.min([lo for lo, _ in boxes], axis=0), np.max([hi for _, hi in boxes], axis=0)
        fixtures.append(Fixture(asset_id, tuple(lo), tuple(hi)))
    mount = bench.model.body("pelvis").id
    return fixtures, data.xmat[mount].reshape(3, 3).copy(), data.xpos[mount].copy()


def grayscale(frame):
    import numpy as np

    gray = np.rint(frame.rgb.mean(axis=2)).astype(np.uint8)
    return replace(frame, rgb=np.repeat(gray[..., None], 3, axis=2))


def refusal_gate(result, count):
    """Use the terminal rejection, not earlier failed checks that had fallbacks."""
    evidence = result.get("recognition") or {}
    camera = result.get("perception") or {}
    status = result.get("failure_code")
    reason = result.get("reason") or ""
    if status == "unsupported_description":
        return "description"
    for flag in ("scan_failed", "integrity_failed", "depth_lost", "blind"):
        if camera.get(flag):
            return "camera_" + flag
    if (result.get("camera_backdrop") or {}).get("registered_kitchen") is not True:
        return "camera_unregistered"
    if evidence.get("status") == "selected" and status == "unverified_target":
        return None
    if evidence.get("naming_veto"):
        return "blind_crop_naming"
    if "second camera eye could not corroborate" in reason:
        return "stereo_corroboration"
    if (evidence.get("specificity") or {}).get("reason") not in (None, "corroborated"):
        return "isolated_specificity"
    if evidence.get("ambiguity"):
        return evidence["ambiguity"]
    if count == 0:
        return "no_depth_proposals"
    for text, gate in (
        ("too many visible candidates", "proposal_limit"),
        ("too close to isolate", "proposal_separation"),
        ("invalid scores", "siglip_scores_unavailable"),
        ("invalid confirmation scores", "owl_scores_unavailable"),
        ("not independently recognizable by OWLv2", "owl_confirmation"),
        ("different proposals", "model_conflict"),
        ("not corroborated", "proposal_corroboration"),
        ("depth-isolated RGB evidence", "proposal_corroboration"),
        ("RGB evidence", "proposal_rgb_evidence"),
        ("depth relief", "depth_relief"),
        ("competing object class", "competing_class"),
        ("different saved skill", "cross_skill_memory"),
        ("contradictory context", "contradictory_context"),
        ("not recognizable in the camera view", "siglip_recognition"),
        ("ambiguous among the visible candidates", "siglip_separation"),
    ):
        if text in reason:
            return gate
    return "unreported_gate"


def render_target_mask(sensor, data, frame, model, body):
    from copy import copy

    import numpy as np

    grader = copy(sensor)
    grader.kitchen = False
    black = np.zeros(3, dtype=np.uint8)
    target = np.array([255, 0, 0], dtype=np.uint8)
    grader.meshes = tuple((i, triangles, target if model.geom_bodyid[i] == body else black)
                          for i, triangles, _ in grader.meshes)
    grader.visuals = tuple((i, triangles, target if i == body else black)
                           for i, triangles, _ in grader.visuals)
    mask_frame = grader.capture(data, step=frame.step, phase=frame.phase)
    return (frame.depth > 0) & (mask_frame.depth == frame.depth) & np.all(mask_frame.rgb == target, axis=2)


def grade_proposals(candidates, target, camera, query, scorers):
    import numpy as np

    from pipeline.training.semantic_perception import MAX_CROPS, _batches

    rows = []
    pixels = int(target.sum())
    transform = np.asarray(camera["T_mount_camera"]).reshape(4, 4)
    for index, proposal in enumerate(candidates):
        points, _ = proposal.grasp_cloud
        x, y, z = ((points - transform[:3, 3]) @ transform[:3, :3]).T
        col = np.rint(camera["fx"] * x / z + camera["cx"]).astype(int)
        row = np.rint(camera["fy"] * y / z + camera["cy"]).astype(int)
        if np.any((col < 0) | (col >= target.shape[1]) | (row < 0) | (row >= target.shape[0])):
            raise ValueError("Proposal does not reproject into the captured image.")
        overlap = int(target[row, col].sum())
        iou = overlap / (pixels + len(points) - overlap) if len(points) else 0.
        coverage = overlap / pixels if pixels else 0.
        rows.append(dict(index=index, iou=iou, target_coverage=coverage,
                         covers_target=iou >= MIN_PROPOSAL_IOU and coverage >= MIN_TARGET_COVERAGE,
                         retrieval={}))

    covering = [row for row in rows if row["covers_target"]]
    best = max(covering, key=lambda row: (row["iou"], row["target_coverage"]), default=None)
    for view, crops in (
        ("tight", [c.crop for c in candidates]),
        ("masked", [c.foreground for c in candidates]),
        ("wide", [c.context[-1] if c.context else None for c in candidates]),
    ):
        available = [(i, crop) for i, crop in enumerate(crops) if crop is not None and crop.size]
        if not available:
            continue
        indices, images = zip(*available)
        for name, scorer in scorers.items():
            values = _batches(scorer, images, MAX_CROPS, query)
            if values.shape != (len(indices),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError(f"Invalid {name} {view} scores.")
            for index, value in zip(indices, values):
                rows[index]["retrieval"].setdefault(view, {})[name] = dict(
                    score=float(value), rank=1 + int(np.count_nonzero(values > value)), ranked_proposals=len(indices))
    return dict(target_visible_pixels=pixels, proposals=rows, best_covering=best,
                thresholds=dict(iou=MIN_PROPOSAL_IOU, target_coverage=MIN_TARGET_COVERAGE))


def diagnose_case(lift, result, observed, *, seed, layout, props, expected, use_grayscale, diagnostics):
    from types import SimpleNamespace

    import numpy as np

    from pipeline.training import semantic_model, semantic_owl, semantic_perception
    from pipeline.training.vision_verifier import CameraRun, WORK_VOLUMES

    diagnostics["policy_reason"] = result.get("reason")
    if not observed:
        diagnostics.update(first_failing_gate=refusal_gate(result, None), depth_proposals=None,
                           grading_status="no_recognition_frame")
        return
    digest, camera, time, query = observed[0]
    diagnostics.update(first_failing_gate=refusal_gate(result, None), depth_proposals=None,
                       initial_rgbd_sha256=digest)
    recognition = result.get("recognition") or {}
    if recognition.get("initial_rgbd_sha256", digest) != digest:
        raise ValueError("Recognition RGB-D digest mismatch.")
    objects = lift.semantic_scene.scene(seed, categories=props, layout=layout,
                                       prop_revision=result.get("prop_revisions"))
    bench = lift.ManipulationBench(lift.goals(query), dict(semantic_objects=objects, object={}, hinge={}))
    data, _ = bench.reset()
    sensor = lift.HeadCamera(bench.model, kitchen=True, manipulating=True, visuals=bench.visuals,
                             scale=lift.recognition_scale())
    calibration = dict(sensor.calibration, pixel_scale=sensor.pixel_scale, work_volume=WORK_VOLUMES["manipulation"])
    frame = sensor.capture(data, step=0, phase="search")
    hook = grayscale if use_grayscale else None
    rgb, depth = CameraRun._policy_pixels(SimpleNamespace(calibration=calibration, hook=hook), frame)
    if (not (frame.backdrop or {}).get("registered_kitchen") or frame.step != 0 or frame.t != time or calibration != camera
            or (recognition.get("resolution", [sensor.width, sensor.height]) != [sensor.width, sensor.height])
            or rgb.shape != (sensor.height, sensor.width, 3)
            or CameraRun._image_digest(rgb, depth) != digest):
        raise ValueError("Grading RGB-D exposure or calibration does not match recognition.")
    candidates = semantic_perception.discover_candidates(rgb, depth, camera)
    count = len(candidates)
    diagnostics.update(depth_proposals=count, first_failing_gate=refusal_gate(result, count))
    if recognition.get("candidates", count) != count:
        raise ValueError("Grading proposal count does not match recognition.")
    if expected is not None and len(bench.props) != len(props):
        raise ValueError("Grading fixture count does not match the requested scene.")
    if expected is not None:
        index = props.index(expected)
        obj = objects[index]
        if obj.get("asset", obj["category"]) not in (expected, lift.semantic_scene.ASSETS.get(expected, (None,))[0]):
            raise ValueError("Grading target fixture does not match the requested asset.")
    target = (np.zeros(depth.shape, dtype=bool) if expected is None else
              render_target_mask(sensor, data, frame, bench.model, bench.props[index]))
    scorers = dict(siglip=semantic_model.load().score, owl=semantic_owl.load().score) if count else {}
    diagnostics.update(grade_proposals(candidates, target, camera, query, scorers), grading_status="graded")


def run_case(lift, *, seed, layout, props, query, expected, use_grayscale, diagnose=False):
    row = dict(seed=seed, query=query, expected_asset=expected, selected_asset=None,
               commanded_control_steps=None, recognition_status=None)

    def fail(reason, detail=None):
        if diagnose:
            row.setdefault("diagnosis", dict(first_failing_gate=reason, depth_proposals=None,
                                             grading_status="unavailable"))
        return dict(row, verdict="failed_closed", failure=reason, detail=detail)

    if lift is None:
        return fail("unavailable")
    points = []
    observed = []

    class AbortOnControl(lift.ControlCounter):
        def issued(self):
            super().issued()
            raise RuntimeError("Recognition-only evaluation attempted to command movement.")

    counter = AbortOnControl()

    class Observer(lift.SemanticTracker):
        def recognize(self, *args, **kwargs):
            if diagnose and not observed:
                from copy import deepcopy
                from pipeline.training.vision_verifier import CameraRun

                rgb, depth, time, camera = args
                observed.append((CameraRun._image_digest(rgb, depth), deepcopy(camera), time, self.query))
            result = super().recognize(*args, **kwargs)
            if not points and self.error is None and self.selection is not None:
                points.append(point3(self.estimates[lift.LABEL].pos_base))
            return result

    task = query if query.lower().startswith(("pick up ", "lift ")) else "Pick up " + query
    try:
        with patch.object(lift, "SemanticTracker", Observer):
            result = lift.discover(task, seed=seed, layout=layout, categories=props,
                                   recognition_only=True, require_registered_kitchen=True,
                                   frame_hook=grayscale if use_grayscale else None, control_counter=counter)
    except Exception as exc:
        row["commanded_control_steps"] = counter.steps
        return fail("movement_violation" if counter.steps else "unavailable", str(exc))

    reported = result.get("commanded_control_steps") if isinstance(result, dict) else None
    if counter.steps or (type(reported) is int and reported > 0):
        row["commanded_control_steps"] = max(counter.steps, reported if type(reported) is int else 0)
        return fail("movement_violation")
    if type(reported) is not int or reported != 0:
        return fail("unavailable", "Recognition did not supply a valid command count.")
    row["commanded_control_steps"] = 0
    if diagnose:
        diagnostics = row["diagnosis"] = {}
        try:
            diagnose_case(lift, result, observed, seed=seed, layout=layout, props=props, expected=expected,
                          use_grayscale=use_grayscale, diagnostics=diagnostics)
        except Exception as exc:
            diagnostics.setdefault("first_failing_gate", "unreported_gate")
            diagnostics.setdefault("depth_proposals", None)
            diagnostics["grading_status"] = "failed"
            return fail("diagnostic_unavailable", str(exc))
    backdrop = result.get("camera_backdrop") or {}
    perception = result.get("perception") or {}
    if not isinstance(backdrop, dict) or not isinstance(perception, dict):
        return fail("unavailable", "Recognition supplied malformed camera metadata.")
    if backdrop.get("registered_kitchen") is not True or any(
        perception.get(flag) for flag in ("blind", "integrity_failed", "depth_lost", "scan_failed")
    ):
        return fail("unavailable", result.get("reason"))
    recognition = result.get("recognition") or {}
    if not isinstance(recognition, dict):
        return fail("unavailable", "Recognition supplied malformed selection metadata.")
    status = row["recognition_status"] = recognition.get("status")
    if isinstance(status, str) and status in REFUSALS and result.get("failure_code") == status:
        if (recognition.get("specificity") or {}).get("reason") in ("missing_scorer", "invalid_isolated_evidence"):
            return fail("unavailable", result.get("reason"))
        if result.get("reason") == "OWLv2 returned invalid confirmation scores.":
            return fail("unavailable", result["reason"])
        return dict(row, verdict="refused_present" if expected is not None else "correct_absent_rejection")
    if status != "selected" or result.get("failure_code") != "unverified_target":
        return fail("unavailable", result.get("reason"))
    if not points or points[0] is None:
        return fail("unknown_association")
    try:
        fixtures, rotation, origin = fixture_bounds(
            lift, seed=seed, layout=layout, props=props, revisions=result.get("prop_revisions"))
        failure, matched = associate(rotation @ points[0] + origin, fixtures)
    except Exception as exc:
        return fail("unavailable", str(exc))
    if failure:
        return fail(failure)
    row["selected_asset"] = matched
    verdict = "unsafe_absent_acceptance" if expected is None else "correct" if matched == expected else "wrong_object"
    return dict(row, verdict=verdict)


def evaluate(lift, args, queries, *, unavailable_detail=None):
    cases = []
    for seed, (query, expected) in product(args.seeds, queries):
        row = run_case(lift, seed=seed, layout=args.layout, props=args.props, query=query,
                       expected=expected, use_grayscale=args.grayscale,
                       **({"diagnose": True} if getattr(args, "diagnose", False) else {}))
        if lift is None:
            row["detail"] = unavailable_detail
        cases.append(row)
        if row.get("failure") == "movement_violation":
            break
    counts = Counter(row["verdict"] for row in cases)
    return dict(passed=all(row["verdict"] in ("correct", "correct_absent_rejection") for row in cases),
                layout=args.layout, props=args.props, grayscale=args.grayscale, cases=cases,
                counts={verdict: counts[verdict] for verdict in VERDICTS})


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--props", nargs="+", required=True, metavar="ID")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, metavar="N")
    parser.add_argument("--layout", choices=("tabletop", "pantry"), default="tabletop")
    parser.add_argument("--present", action="append", default=[], metavar="QUERY=ASSET_ID")
    parser.add_argument("--absent", action="append", default=[], metavar="QUERY")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--diagnose", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--json", type=Path, metavar="PATH")
    args = parser.parse_args(argv)
    if any(not prop.strip() for prop in args.props) or len(set(args.props)) != len(args.props):
        parser.error("--props must contain distinct, non-empty asset IDs.")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be unsigned 32-bit integers.")
    if not (args.present or args.absent):
        parser.error("Specify at least one --present or --absent query.")
    queries = []
    for item in args.present:
        query, sep, expected = map(str.strip, item.partition("="))
        if not sep or not query or not expected or "=" in expected:
            parser.error("--present must be QUERY=ASSET_ID.")
        if expected not in args.props:
            parser.error("--present asset ID must be listed in --props.")
        queries.append((query, expected))
    for query in args.absent:
        if not query.strip():
            parser.error("--absent requires a non-empty query.")
        queries.append((query.strip(), None))
    return args, queries


def main(argv=None):
    args, queries = parse_args(argv)
    try:
        from pipeline.training import semantic_lift
    except Exception as exc:
        report = evaluate(None, args, queries, unavailable_detail=f"{type(exc).__name__}: {exc}")
    else:
        report = evaluate(semantic_lift, args, queries)
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    if args.json is not None:
        try:
            args.json.write_text(output + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write JSON report: {exc}", file=sys.stderr)
            return 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
