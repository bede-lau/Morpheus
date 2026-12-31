"""Offline grading for post-restart surface claims on the 80 moved slots.

Renderer labels are used here only, after the last camera request. A side
view can corroborate a primary ID, never establish a new persistent ID.
"""

from collections import defaultdict

import numpy as np

from .angle_survey import _Capture
from .moved_inspection import _anonymous
from .preview_memory import _valid
from .relocated_surfaces import _FIELDS, _TOLERANCE, _complete, _shift, measure


def _same_stamp(value, stamp):
    return type(value) is int and value == stamp


def _tracks(samples, previews, owners, owner_evidence):
    """A map retained from an earlier frame cannot certify a changed proposal."""
    for sample, report, verified in zip(
        samples[-2:], previews[-2:], owners[-2:], strict=True
    ):
        frame, boxes, _, pixels = sample
        rows = report["regions"]
        actual, _, _ = owner_evidence(
            frame, pixels, boxes, [dict(row, id=row["preview_id"]) for row in rows]
        )
        ids = {key for slot, key in actual.items() if verified.get(slot) == key}
        yield {
            row["preview_id"]: row
            for row in _complete(rows)
            if row["preview_id"] in ids
        }


def _side_evidence(sample, owner_evidence):
    frame, boxes, _, pixels = sample
    # Give every reconstructed proposal a temporary local index. Dropping
    # anonymous competitors could make a split or overlapping claim look unique.
    rows = [
        dict(row, id=i)
        for i, row in enumerate(_Capture(frame, geometry_only=True).rows, 1)
    ]
    found, seen, _ = owner_evidence(frame, pixels, boxes, rows)
    unique = {}
    for row in rows:
        box = tuple(row["box"])
        unique[box] = row if box not in unique else None
    return unique, found, seen


def _replay(frames, previews):
    """Regenerate claims from pixels, without cached links or submitted spans."""
    before, primary, side = frames
    anonymous = _anonymous(
        side, previews[-1]["reference_stamp"], _Capture(side, geometry_only=True)
    )
    result = measure(before, previews[-2], primary, previews[-1], side, anonymous)
    return {
        row["preview_id"]: row
        for row in result["regions"]
        if "relocated_surface" in row
    }


def _error(samples, side, slot, span):
    try:
        bounds = np.asarray([s[2][slot] for s in (*samples[-2:], side)], float)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if (
        bounds.shape != (3, 2, 3)
        or not np.isfinite(bounds).all()
        or (bounds[:, 1] < bounds[:, 0]).any()
        or not (bounds == bounds[0]).all()
    ):
        return None
    delta = np.asarray(span) - (bounds[0, 1] - bounds[0, 0])
    return float(1000 * np.max(np.abs(delta)))


def _measured(claim, prior, primary, frames, endpoint):
    old, now, later = (f["stamp"] for f in frames)
    surface = claim.get("relocated_surface")
    if not (
        _same_stamp(claim.get("relocated_previous_stamp"), old)
        and _same_stamp(claim.get("relocated_side_stamp"), later)
        and isinstance(surface, dict)
        and "stamp" not in surface
        and _valid(dict(surface, stamp=later), now, later)
        and prior is not None
        and primary is not None
        and endpoint is not None
    ):
        return False
    a, b = _shift(prior), _shift(primary)
    if a is None or b is None or np.linalg.norm(a - b) > _TOLERANCE:
        return False
    if prior.get("rechecked_translation") and primary.get("rechecked_translation"):
        return False
    # The exact sampled centre is unavailable. Match the conservative
    # midpoint parallax check used by the offline revisit grader.
    first, last, optical = (f["world_from_camera"][:3, 3] for f in frames)
    centre = (np.asarray(primary["position"]) + endpoint["position"]) / 2
    left, right = centre - last, centre - optical
    return bool(
        np.linalg.norm(first - last) >= 0.001
        and np.arctan2(np.linalg.norm(np.cross(left, right)), left @ right)
        >= np.deg2rad(7.5)
    )


def grade_moved(
    samples, previews, sides, readings, *, owners, persistent, changed, owner_evidence
):
    """Score the first corroborated angle per ID. A later conflict vetoes it.

    An empty result is an abstention. Check measured_moved for coverage.
    errors_mm corresponds to measured_ids, in ascending preview ID order.
    """
    if not 1 <= len(samples) == len(previews) == len(owners) <= 4 or len(sides) != len(
        readings
    ):
        raise ValueError("Expected matched post-restart exposures and readings")
    if any(s[0]["depth"].shape != s[3].shape for s in (*samples, *sides)):
        raise ValueError("Mismatched camera and owner-map dimensions")
    stamps = [s[0]["stamp"] for s in (*samples, *sides)]
    ref = previews[0]["reference_stamp"]
    if (
        any(type(t) is not int or t < 0 for t in [ref, *stamps])
        or stamps != sorted(set(stamps))
        or ref >= stamps[0]
        or any(
            not _same_stamp(r.get("stamp"), t)
            or not _same_stamp(r.get("reference_stamp"), ref)
            for r, t in zip(previews, stamps[: len(samples)], strict=True)
        )
    ):
        raise ValueError("Expected strictly ordered exposures from one preview")
    persistent = {tuple(pair) for pair in persistent}
    history = defaultdict(set)
    for slot, key in persistent:
        history[key].add(slot)
    for mapping in owners:
        for slot, key in mapping.items():
            history[key].add(slot)
    tracks = None
    verified, wrong, unverified = {}, set(), set()
    claims = 0
    for side, reading in zip(sides, readings, strict=True):
        rows = reading["regions"]
        stripped = [{k: v for k, v in r.items() if k not in _FIELDS} for r in rows]
        if (
            not _same_stamp(reading.get("stamp"), stamps[len(samples) - 1])
            or not _same_stamp(reading.get("reference_stamp"), ref)
            or {**reading, "regions": stripped} != previews[-1]
        ):
            raise ValueError("Measurement changed its source preview")
        requested = [r for r in rows if any(k in r for k in _FIELDS)]
        if not requested:
            continue
        claims += len(requested)
        if tracks is None:
            tracks = list(_tracks(samples, previews, owners, owner_evidence))
        frames = [s[0] for s in (*samples[-2:], side)]
        by_box, found, seen = _side_evidence(side, owner_evidence)
        replay = None
        for claim in requested:
            key = claim.get("preview_id")
            if type(key) is not int or key <= 0:
                raise ValueError("Expected a positive measured preview ID")
            slots = history[key]
            if len(slots) > 1 or any(s in changed or not 0 <= s < 80 for s in slots):
                wrong.add(key)
                continue
            if len(samples) < 2 or not slots:
                unverified.add(key)
                continue
            slot = next(iter(slots))
            box = claim.get("relocated_side_box")
            endpoint = (
                by_box.get(tuple(box))
                if (
                    isinstance(box, (tuple, list))
                    and len(box) == 4
                    and all(type(x) is int for x in box)
                )
                else None
            )
            if endpoint is None or any(m.get(slot) != key for m in owners[-2:]):
                unverified.add(key)
                continue
            index = endpoint["id"]
            if seen.get(index, set()) - {slot}:
                wrong.add(key)
                continue
            if found.get(slot) != index or not _measured(
                claim,
                tracks[0].get(key),
                tracks[1].get(key),
                frames,
                endpoint,
            ):
                unverified.add(key)
                continue
            if replay is None:
                replay = _replay(frames, previews)
            if key not in replay or any(
                claim.get(field) != replay[key].get(field) for field in _FIELDS
            ):
                unverified.add(key)
                continue
            error = _error(samples, side, slot, claim["relocated_surface"]["span_m"])
            if error is None or not np.isfinite(error):
                unverified.add(key)
            else:
                verified.setdefault(key, (slot, error))
    valid = verified.keys() - wrong - unverified
    measured = sorted(k for k in valid if (verified[k][0], k) in persistent)
    return {
        "claims": claims,
        "measured_moved": len(measured),
        "measured_ids": measured,
        "nonpersistent_moved": len(valid) - len(measured),
        "errors_mm": [verified[k][1] for k in measured],
        "wrong_ids": sorted(wrong),
        "unverified_ids": sorted(unverified - wrong),
        "passed": not (wrong or unverified),
    }
