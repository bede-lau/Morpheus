"""Offline geometry audit. Never import this module into camera inference.

Use renderer bounds and raw owner images indexed by observation stamp, not by
scene time (several camera poses can share one scene time). A visible surface
anchor is not a predicted object centre. Report that offset separately from
distance outside the actual mesh's world-space bounding box.
"""

import json
import runpy
from collections import Counter
from copy import deepcopy
from numbers import Integral, Real
from pathlib import Path

import numpy as np

pairs = runpy.run_path(str(Path(__file__).with_name("benchmark-room-cameras.py")))[
    "pairs"
]


def _xyz(value):
    xyz = np.asarray(value, dtype=float)
    return xyz if xyz.shape == (3,) and np.isfinite(xyz).all() else None


def _owner(frame, pixels, point):
    if point is None:
        return None
    pose = frame["world_from_camera"]
    camera = (point - pose[:3, 3]) @ pose[:3, :3]
    projected = frame["intrinsics"] @ camera
    if projected[2] <= 0 or not np.isfinite(projected).all():
        return None
    x, y = np.rint(projected[:2] / projected[2]).astype(int)
    if not (0 <= x < pixels.shape[1] and 0 <= y < pixels.shape[0]):
        return None
    if not np.isclose(frame["depth"][y, x], camera[2], atol=1e-5, rtol=0):
        return None
    return int(pixels[y, x])


def _recall(t, rows, origin, history, bad, verified, bounds):
    """Compare each recall with a fresh, scored observation at its exact stamp."""
    spans, heights = set(), set()
    wrong = unknown = 0
    for row in rows:
        claim = row.get("remembered_surface")
        if not isinstance(claim, dict):
            continue
        key = row["preview_id"]
        stamp = claim.get("stamp")
        if (
            not isinstance(stamp, Integral)
            or isinstance(stamp, bool)
            or not 0 < stamp < t
            or key in bad
            or row.get("partial")
            or "translation_m" in row
            or row.get("observed_surface") is not None
        ):
            wrong += 1
            continue
        if key is None:
            unknown += 1
            continue
        source = history.get(key)
        if source is None or source[0] != stamp:
            wrong += 1
            continue
        _, owner, surface, valid_height, rejected = source
        expected = {**surface, "stamp": int(stamp)}
        if rejected or json.dumps(claim, sort_keys=True) != json.dumps(
            expected, sort_keys=True
        ):
            wrong += 1
            continue
        if owner is None or origin.get(key) not in verified:
            unknown += 1
            continue
        if owner != origin[key] or not np.array_equal(
            bounds[stamp][owner], bounds[t][owner]
        ):
            wrong += 1
            continue
        spans.add(owner)
        if valid_height:
            heights.add(owner)
    return {
        "recalled_spans": len(spans),
        "recalled_heights": len(heights),
        "recall_unscored": unknown,
        "bad_recall": wrong,
        "recalled_span_owners": sorted(spans),
        "recalled_height_owners": sorted(heights),
    }


def grade_sightings(previews, frames, boxes, bounds, owners, sightings, changed=()):
    """Audit detached SQLite records at their source exposure, never at today's pose."""
    from pipeline.training.preview_memory import _valid as valid_surface

    out = dict.fromkeys(
        (
            "records",
            "verified",
            "wrong",
            "unresolved",
            "historical",
            "current",
            "replacements",
            "measurements",
            "verified_measurements",
            "wrong_measurements",
            "unresolved_measurements",
        ),
        0,
    )
    changed = set(changed)
    latest, samples, moved = {}, {}, {}
    published, measured = {}, {}
    for preview in previews:
        t = preview["stamp"]
        rows = preview["regions"]
        matches = {id(row): i for i, row in pairs(boxes[t], rows).items()}
        for row in rows:
            key = row["preview_id"]
            if key is None:
                continue
            if "translation_m" in row:
                moved[key] = t
            if row.get("partial") or row.get("identity_disputed"):
                continue
            point = _xyz(row.get("position"))
            if point is None:
                continue
            owner = _owner(frames[t], owners[t], point)
            match = matches.get(id(row))
            if (key, t) in samples:
                raise ValueError("Duplicate observation for preview identity")
            surface = row.get("observed_surface")
            samples[key, t] = (point, owner, match, surface)
            if surface is not None:
                measured[key] = t
                published[key] = {**surface, "stamp": t}
            else:
                published[key] = row.get("remembered_surface")
            latest[key] = t

    def status(key, t):
        if (key, t) not in samples:
            return "wrong"
        _, owner, match, _ = samples[key, t]
        if t and (owner in changed or match in changed):
            return "wrong"
        if owner is not None and match is not None and owner != match:
            return "wrong"
        first = samples.get((key, 0))
        if (
            first is None
            or first[1] is None
            or first[1] != first[2]
            or first[1] not in bounds[0]
        ):
            return "unresolved"
        if any(i is not None and i != first[1] for i in (owner, match)):
            return "wrong"
        if owner is None or match is None or owner not in bounds[t]:
            return "unresolved"
        return "verified"

    counts = Counter(
        r["preview_id"] for r in sightings if type(r.get("preview_id")) is int
    )
    out["missing"] = len(latest.keys() - counts.keys())
    for record in sightings:
        out["records"] += 1
        key, t = record.get("preview_id"), record.get("last_seen")
        verdict = "wrong"
        if (
            type(key) is int
            and key > 0
            and counts[key] == 1
            and type(t) is int
            and latest.get(key) == t
        ):
            point, owner, match, _ = samples[key, t]
            if t and (owner in changed or match in changed):
                out["replacements"] += 1
            xyz = record.get("position")
            if (
                isinstance(xyz, list)
                and len(xyz) == 3
                and all(type(v) in (float, int) for v in xyz)
                and np.array_equal(point, xyz)
            ):
                verdict = status(key, t)
        out[verdict] += 1
        if verdict == "verified":
            out["current" if t == max(frames) else "historical"] += 1
        if "measurement" not in record:
            continue
        out["measurements"] += 1
        claim = record["measurement"]
        stamp = claim.get("stamp") if isinstance(claim, dict) else None
        result = "wrong"
        if (
            verdict != "wrong"
            and type(stamp) is int
            and 0 < stamp <= t
            and moved.get(key, -1) < stamp
            and valid_surface(claim, 0, t)
            and measured.get(key) == stamp
            and json.dumps(published[key], sort_keys=True)
            == json.dumps(claim, sort_keys=True)
            and (key, stamp) in samples
        ):
            surface = samples[key, stamp][3]
            if surface and json.dumps(claim, sort_keys=True) == json.dumps(
                {**surface, "stamp": stamp}, sort_keys=True
            ):
                result = status(key, stamp)
                if result == "verified" and verdict == "unresolved":
                    result = "unresolved"
                if result == "verified":
                    i = samples[key, stamp][1]
                    if any(
                        not np.array_equal(bounds[stamp][i], mesh[i])
                        for when, mesh in bounds.items()
                        if stamp < when <= t and i in mesh
                    ):
                        result = "wrong"
        out[result + "_measurements"] += 1
    return out


def grade(previews, frames, boxes, bounds, owners, changed=()):
    """Score one route from stamp zero. All distances in the output are mm.

    Pass raw owner maps and the set of mesh slots replaced after the first
    exposure. A slot occupied by a replacement can never retain its old ID.
    Error lists include every eligible measurement, without best-view selection.

    per_stamp includes only supplied frames. A localized box has a measured
    ray on the correct mesh, even when unnamed, untracked or misidentified.
    Verified owners additionally have a correct ID. Eligible return owners
    were enrolled on the reference, remain unchanged and have a scoreable
    box now. Span and height counts are nested subsets of recovered owners.
    """
    changed = set(changed)
    history = {}
    recall = []
    has_claims = False
    origin = {}
    measured = set()
    height_measured = set()
    located = set()
    visible = set()
    out = {
        "per_stamp": [],
        "objects": len(boxes[0]),
        "views": 0,
        "matched_reference": 0,
        "wrong_owner": 0,
        "wrong_anchor": 0,
        "replacement_reuse": 0,
        "unresolved": 0,
        "positions": 0,
        "measurements": 0,
        "height_measurements": 0,
        "height_error_mm": [],
        "paired_span_z_error_mm": [],
        "under_axes": [0, 0, 0],
        "over_axes": [0, 0, 0],
        "axis_errors_mm": [],
        "worst_axis_mm": [],
        "anchor_to_center_mm": [],
        "anchor_outside_mm": [],
        "translation_errors_mm": [],
    }
    last = -1
    for report in previews:
        t = report["stamp"]
        if t <= last or (last == -1 and t != 0) or report["reference_stamp"] != 0:
            raise ValueError("Expected ordered observations anchored at stamp zero")
        last = t
        frame = frames[t]
        if frame["stamp"] != t or owners[t].shape != frame["depth"].shape:
            raise ValueError("Mismatched camera observation")
        rows = report["regions"]
        keys = Counter(row["preview_id"] for row in rows)
        for key, count in keys.items():
            if key is not None and (
                isinstance(key, bool)
                or not isinstance(key, Integral)
                or key <= 0
                or count != 1
            ):
                raise ValueError("Expected unique positive integer preview IDs")
        matches = {id(row): i for i, row in pairs(boxes[t], rows).items()}
        out["views"] += 1
        scoreable = {i for i, b in enumerate(boxes[t]) if b}
        replacements = changed if t else set()
        eligible = (scoreable - replacements).intersection(origin.values())
        if t:
            visible.update(scoreable - changed)
        localized, unknown, verified, spans, heights = set(), set(), set(), set(), set()
        bad = set()
        errors = {
            k: out[k]
            for k in ("wrong_owner", "wrong_anchor", "replacement_reuse", "unresolved")
        }
        for row in rows:
            key = row["preview_id"]
            i = matches.get(id(row))
            anchor = _xyz(row.get("position"))
            owner = _owner(frame, owners[t], anchor)
            if i is not None and i == owner and i in bounds[t]:
                localized.add(i)
                if i not in replacements and (key is None or (t and key not in origin)):
                    unknown.add(i)
            if key is None:
                continue
            if t and (i in changed or owner in changed):
                bad.add(key)
                out["replacement_reuse"] += 1
                continue
            if t and key in origin and i is not None and origin[key] != i:
                bad.add(key)
                out["wrong_owner"] += 1
                continue
            if owner is None or (t and key not in origin):
                out["unresolved"] += 1
                continue
            if owner != origin.get(key, i) and (i is not None or key in origin):
                bad.add(key)
                out["wrong_anchor"] += 1
                continue
            if i is None or owner != i or i not in bounds[t]:
                out["unresolved"] += 1
                continue
            verified.add(i)
            if t == 0:
                origin[key] = i
                continue
            lo, hi = np.asarray(bounds[t][i], dtype=float)
            if not np.isfinite([lo, hi]).all() or (hi < lo).any():
                raise ValueError("Invalid world bounds")
            located.add(i)
            out["positions"] += 1
            out["anchor_to_center_mm"].append(
                float(1000 * np.linalg.norm(anchor - (lo + hi) / 2))
            )
            out["anchor_outside_mm"].append(
                float(1000 * np.linalg.norm(anchor - np.clip(anchor, lo, hi)))
            )
            shift = _xyz(row.get("translation_m"))
            if shift is not None:
                actual = lo - bounds[0][i][0]
                out["translation_errors_mm"].append(
                    float(1000 * np.linalg.norm(shift - actual))
                )
            surface = row.get("observed_surface")
            if not surface or row.get("partial") or "translation_m" in row:
                continue
            span = _xyz(surface.get("span_m"))
            angle = surface.get("separation_deg", 0)
            if (
                span is None
                or (span < 0).any()
                or not 15 <= angle <= 180
                or not surface.get("samples", 0) > 0
                or np.array_equal(
                    frame["world_from_camera"][:3, 3],
                    frames[0]["world_from_camera"][:3, 3],
                )
            ):
                continue
            measured.add(i)
            spans.add(i)
            error = (span - (hi - lo)) * 1000
            out["axis_errors_mm"].append(error.tolist())
            out["worst_axis_mm"].append(float(np.abs(error).max()))
            out["measurements"] += 1
            # Compare the advisory height to the raw span on the very same
            # clean observations. Omissions cannot improve raw span coverage.
            height = surface.get("height_above_support_m")
            if (
                isinstance(height, Real)
                and not isinstance(height, bool)
                and np.isfinite(height)
                and height > 0
            ):
                height_measured.add(i)
                heights.add(i)
                out["height_measurements"] += 1
                out["height_error_mm"].append(float((height - (hi[2] - lo[2])) * 1000))
                out["paired_span_z_error_mm"].append(float(error[2]))
            for axis, value in enumerate(error):
                out["under_axes"][axis] += int(value < -1e-9)
                out["over_axes"][axis] += int(value > 1e-9)
        recall.append(_recall(t, rows, origin, history, bad, verified, bounds))
        for row in rows:
            key = row["preview_id"]
            surface = row.get("observed_surface")
            claimed = isinstance(row.get("remembered_surface"), dict)
            has_claims |= claimed
            if "translation_m" in row or key in bad:
                history.pop(key, None)
                continue
            if key is None or not isinstance(surface, dict):
                continue
            owner = origin.get(key)
            history[key] = (
                t,
                owner if owner in verified else None,
                deepcopy(surface),
                owner in heights,
                claimed or (owner in verified and owner not in spans),
            )
        out["per_stamp"].append(
            {
                "stamp": int(t),
                "scoreable": len(scoreable),
                "changed_visible": len(scoreable & replacements),
                "eligible": len(eligible),
                "localized": len(localized),
                "changed_localized": len(localized & replacements),
                "unknown_localized": len(unknown),
                "verified": len(verified),
                "recovered": len(verified) if t else 0,
                "spans": len(spans),
                "heights": len(heights),
                "verified_owners": sorted(verified),
                "span_owners": sorted(spans),
                "height_owners": sorted(heights),
                **{k: out[k] - value for k, value in errors.items()},
            }
        )
    out["matched_reference"] = len(origin)
    out["visible_on_return"] = len(visible)
    out["located_objects"] = len(located)
    out["measured_objects"] = len(measured)
    out["height_measured_objects"] = len(height_measured)
    if has_claims:
        for metrics, audit in zip(out["per_stamp"], recall, strict=True):
            metrics.update(audit)
        for name in (
            "recalled_spans",
            "recalled_heights",
            "recall_unscored",
            "bad_recall",
        ):
            out[name] = sum(item[name] for item in recall)
    return out
