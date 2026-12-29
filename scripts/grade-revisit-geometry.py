"""Offline audit of one frozen side inspection. Never pass truth into inference.

The primary and side exposures must independently recover the reference mesh.
Remembered spans count as prior coverage, not proof of their source exposures.
The full-route grader audits those separately. Errors are reported per new
surface, including redundant remeasurements of already covered objects.
The identity gate separately counts every proven mismatch in both return
views, even when the inspection abstains from measuring that object.
"""

import runpy
from collections import Counter
from pathlib import Path

import numpy as np

base = runpy.run_path(str(Path(__file__).with_name("grade-preview-geometry.py")))

IDENTITY_FAULTS = ("replacement_reuse", "wrong_owner", "wrong_anchor")
IDENTITY = (*IDENTITY_FAULTS, "unscored")
FAULTS = (*IDENTITY, "invalid_pair", "wrong_dimensions")


def _audit(report, record, origin, changed):
    """Pair all boxes before filtering by ID, then verify each depth ray."""
    frame, boxes, bounds, pixels = record
    if (
        report["reference_stamp"] != 0
        or frame["stamp"] != report["stamp"]
        or pixels.shape != frame["depth"].shape
    ):
        raise ValueError("Mismatched camera observation")
    rows = report["regions"]
    matches = {id(row): i for i, row in base["pairs"](boxes, rows).items()}
    found, rejected = {}, {}
    for row in rows:
        key = row["preview_id"]
        if key is None:
            continue
        if type(key) is not int or key <= 0 or key in found or key in rejected:
            raise ValueError("Expected unique positive integer preview IDs")
        slot = matches.get(id(row))
        ray = base["_owner"](frame, pixels, base["_xyz"](row.get("position")))
        expected = slot if origin is None else origin.get(key)
        if slot in changed or ray in changed:
            rejected[key] = "replacement_reuse"
        elif expected is not None and slot is not None and slot != expected:
            rejected[key] = "wrong_owner"
        elif ray is not None and any(
            x is not None and x != ray for x in (slot, expected)
        ):
            rejected[key] = "wrong_anchor"
        elif expected is None or ray is None or slot is None or slot not in bounds:
            rejected[key] = "unscored"
        else:
            found[key] = slot
    return found, rejected


def _valid(surface, stamp):
    from pipeline.training.preview_memory import _valid as valid_surface

    if not isinstance(surface, dict) or "stamp" in surface:
        return False
    try:
        return valid_surface(dict(surface, stamp=stamp), stamp - 1, stamp)
    except (ValueError, TypeError, OverflowError):
        return False


def _unsafe(row):
    return (
        row.get("depth_proposal") is not True
        or row.get("partial") is not False
        or "translation_m" in row
        or any(row.get(f) for f in ("identity_disputed", "recently_moved", "uncertain"))
    )


def _parallax(before, after, row, other):
    # The sampled cloud centre used by the survey is unavailable here.
    # At the midpoint of the two anchors, require at least half the 15°
    # survey minimum. A tiny translation or axial motion cannot qualify.
    centre = (base["_xyz"](row["position"]) + base["_xyz"](other["position"])) / 2
    a = centre - before["world_from_camera"][:3, 3]
    b = centre - after["world_from_camera"][:3, 3]
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b) >= np.deg2rad(7.5)


def _primary_only(report):
    return {
        **report,
        "regions": [
            {k: v for k, v in row.items() if k not in ("revisit_surface", "side_stamp")}
            for row in report["regions"]
        ],
    }


def grade(original, current, renewed, side, records, changed=(), *, recalled=None):
    """Return JSON-safe, per-rig counts. Fail on any unsupported new claim."""
    now, later = current["stamp"], side["stamp"]
    if original["stamp"] != 0 or now <= 0 or later != now + 1:
        raise ValueError("Expected a reference, primary and next side exposure")
    if _primary_only(renewed) != current:
        raise ValueError("Renewal changed the primary report")
    changed = set(changed)
    origin, first_bad = _audit(original, records[0], None, set())
    primary, primary_bad = _audit(current, records[now], origin, changed)
    second, side_bad = _audit(side, records[later], origin, changed)
    original_rows = {row["preview_id"]: row for row in original["regions"]}
    side_rows = {row["preview_id"]: row for row in side["regions"]}
    before, after = records[now][0], records[later][0]
    registered = (
        before["depth"].shape == after["depth"].shape
        and np.allclose(before["intrinsics"], after["intrinsics"], rtol=0, atol=1e-5)
        and not np.array_equal(
            before["world_from_camera"][:3, 3], after["world_from_camera"][:3, 3]
        )
    )
    out = dict.fromkeys(FAULTS, 0)
    out.update(
        revisit_claims=0,
        axis_errors_mm=[],
        worst_axis_mm=[],
        height_error_mm=[],
        matched_reference=len(origin),
        verified=len(primary),
        side_verified=len(second),
    )
    for name, bad in (("current", primary_bad), ("side", side_bad)):
        counts = Counter(bad.values())
        out[name] = {k: counts[k] for k in IDENTITY}
    fresh, remembered, measured = set(), set(), set()
    for row in renewed["regions"]:
        key = row["preview_id"]
        slot = primary.get(key)
        if slot is not None and not _unsafe(original_rows[key]) and not _unsafe(row):
            if _valid(row.get("observed_surface"), now):
                fresh.add(slot)
            prior = row.get("remembered_surface")
            if (
                isinstance(prior, dict)
                and type(prior.get("stamp")) is int
                and 0 < prior["stamp"] < now
            ) and _valid(
                {k: v for k, v in prior.items() if k != "stamp"}, prior["stamp"]
            ):
                remembered.add(slot)
        if "revisit_surface" not in row and "side_stamp" not in row:
            continue
        out["revisit_claims"] += 1
        bad = {m[key] for m in (first_bad, primary_bad, side_bad) if key in m}
        if slot is None or key not in second:
            out[next((k for k in IDENTITY if k in bad), "unscored")] += 1
            continue
        bounds = np.asarray(records[now][2][slot], dtype=float)
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[1] < bounds[0])
        ):
            raise ValueError("Invalid world bounds")
        if (
            not registered
            or _unsafe(original_rows[key])
            or _unsafe(row)
            or _unsafe(side_rows[key])
            or not _parallax(before, after, row, side_rows[key])
            or type(row.get("side_stamp")) is not int
            or row["side_stamp"] != later
            or not np.array_equal(bounds, records[later][2][slot])
        ):
            out["invalid_pair"] += 1
            continue
        surface = row.get("revisit_surface")
        if not _valid(surface, later):
            out["wrong_dimensions"] += 1
            continue
        extent = bounds[1] - bounds[0]
        with np.errstate(over="ignore"):
            error = 1000 * (np.asarray(surface["span_m"], float) - extent)
            height = 1000 * (
                surface.get("height_above_support_m", extent[2]) - extent[2]
            )
        if not np.isfinite(error).all() or not np.isfinite(height):
            out["wrong_dimensions"] += 1
            continue
        out["axis_errors_mm"].append(error.tolist())
        out["worst_axis_mm"].append(float(np.max(np.abs(error))))
        if "height_above_support_m" in surface:
            out["height_error_mm"].append(float(height))
        # An incomplete surface can understate the true extent. Overreach
        # beyond renderer depth precision (10 micrometres) is impossible.
        if np.any(error > 0.01) or height > 0.01:
            out["wrong_dimensions"] += 1
            continue
        measured.add(slot)
    # The three selected exposures alone cannot verify a historical measurement.
    # When the full route has been scored, use only its source-verified recalls.
    out["history_checked"] = recalled is not None
    if recalled is not None:
        out["excluded_recalls"] = len(remembered.difference(recalled))
        remembered.intersection_update(recalled)
    coverage = fresh | remembered
    for name, group in (
        ("verified", set(primary.values())),
        ("fresh", fresh),
        ("remembered", remembered),
        ("revisit_verified", measured),
        ("newly_measured", measured - coverage),
        ("verified_union", coverage | measured),
    ):
        out[name] = len(group)
        out[name + "_owners"] = sorted(group)
    worst = out["worst_axis_mm"]
    out["p90_mm"] = float(np.percentile(worst, 90)) if worst else None
    for limit in (10, 20):
        out[f"over_{limit}mm"] = sum(x > limit + 1e-9 for x in worst)
    out["errors"] = sum(out[k] for k in FAULTS)
    out["identity_errors"] = sum(
        out[view][fault] for view in ("current", "side") for fault in IDENTITY_FAULTS
    )
    out["passed"] = bool(measured) and not out["errors"] and not out["identity_errors"]
    return out
