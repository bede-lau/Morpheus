"""Audit post-move surfaces against renderer truth, never during inference.

Availability uses mesh slots with a visible box at every stamp. Gaps partition
that denominator before any claims are read. A valid anonymous side region
supports a measurement only, never a new identity.
"""

import runpy
from collections import Counter
from numbers import Integral, Real
from pathlib import Path

import numpy as np

audit = runpy.run_path(str(Path(__file__).with_name("grade-revisit-geometry.py")))
base = audit["base"]
FIELDS = {
    "relocated_surface",
    "relocated_previous_stamp",
    "relocated_side_stamp",
    "relocated_side_box",
}
FAULTS = (
    "unscored",
    "wrong_owner",
    "wrong_anchor",
    "replacement_reuse",
    "invalid_pair",
    "wrong_displacement",
    "wrong_dimensions",
)
TOLERANCE = 0.010


def _vector(value):
    if (
        not isinstance(value, (list, tuple, np.ndarray))
        or np.ndim(value) == 0
        or len(value) != 3
        or any(not isinstance(x, Real) or isinstance(x, bool) for x in value)
    ):
        return None
    return base["_xyz"](value)


class _View:
    def __init__(self, report, record, reference):
        self.frame, boxes, self.bounds, pixels = record
        if (
            report["reference_stamp"] != reference
            or report["stamp"] != self.frame["stamp"]
            or self.frame["depth"].shape != pixels.shape
        ):
            raise ValueError("Inconsistent exposure")
        self.visible = {i for i, box in enumerate(boxes) if box and i in self.bounds}
        rows = report["regions"]
        self.matches = base["pairs"](boxes, rows)
        self.slots = {id(r): i for i, r in self.matches.items()}
        self.ids, self.boxes, self.rays = {}, {}, {}
        for row in rows:
            key = row.get("preview_id")
            if key is not None:
                if type(key) is not int or key <= 0 or key in self.ids:
                    raise ValueError("Expected unique positive preview IDs")
                self.ids[key] = row
            box = tuple(row["box"])
            self.boxes[box] = row if box not in self.boxes else None
            self.rays[id(row)] = base["_owner"](
                self.frame, pixels, _vector(row.get("position"))
            )

    def evidence(self, row):
        return self.slots.get(id(row)), self.rays.get(id(row))


def _bounds(views, slot):
    boxes = np.asarray([v.bounds[slot] for v in views], float)
    if (
        boxes.shape != (4, 2, 3)
        or not np.isfinite(boxes).all()
        or (boxes[:, 1] < boxes[:, 0]).any()
    ):
        raise ValueError("Invalid renderer bounds")
    return boxes


def _stable_shift(boxes):
    delta = boxes[2] - boxes[0]
    if (
        not np.allclose(delta[0], delta[1], rtol=0, atol=1e-6)
        or not np.array_equal(boxes[1], boxes[2])
        or not np.array_equal(boxes[2], boxes[3])
        or np.linalg.norm(delta[0]) <= TOLERANCE + 1e-12
    ):
        return None
    return delta[0]


def _unsafe(row):
    return (
        row.get("depth_proposal") is not True
        or row.get("partial") is not False
        or any(row.get(k) for k in ("uncertain", "identity_disputed", "recently_moved"))
        or any(
            row.get(k) is not None
            for k in ("observed_surface", "remembered_surface", "revisit_surface")
        )
    )


def _shift_error(rows, shift):
    if shift is None or "translation_m" in rows[0]:
        return None
    estimates = []
    for row in rows[1:]:
        if row.get("preview_id") is None:
            if "translation_m" in row:
                return None
            continue
        value = _vector(row.get("translation_m"))
        if (
            value is None
            or np.linalg.norm(value) <= TOLERANCE
            or any(
                np.linalg.norm(value - prior) > TOLERANCE + 1e-12 for prior in estimates
            )
        ):
            return None
        estimates.append(value)
    errors = [float(np.linalg.norm(v - shift)) for v in estimates]
    return errors if all(e <= TOLERANCE + 1e-12 for e in errors) else None


def _link(views, rows, changed):
    evidence = [v.evidence(row) for v, row in zip(views, rows, strict=True)]
    if any(x in changed for pair in evidence for x in pair):
        return "replacement_reuse"
    slots = {slot for slot, _ in evidence if slot is not None}
    if len(slots) > 1:
        return "wrong_owner"
    if any(ray is not None and slots and ray not in slots for _, ray in evidence):
        return "wrong_anchor"
    if any(
        slot is None or ray is None or slot not in v.bounds
        for v, (slot, ray) in zip(views, evidence, strict=True)
    ):
        return "unscored"
    key = rows[2].get("preview_id")
    if key is None:
        return "unscored"
    if (
        any(r.get("preview_id") != key for r in rows[:2])
        or rows[3].get("preview_id") not in (None, key)
        or views[3].ids.get(key, rows[3]) is not rows[3]
    ):
        return "wrong_owner"
    if any(
        _unsafe(row) or v.boxes[tuple(row["box"])] is None
        for v, row in zip(views, rows, strict=True)
    ):
        return "invalid_pair"
    return None


def _availability(views, changed):
    available, tracked, ready = set(), set(), set()
    gaps = Counter(
        missing_primary=0, unsafe_primary=0, displacement=0, missing_or_unsafe_side=0
    )
    for i in set.intersection(*(v.visible for v in views)) - changed:
        shift = _stable_shift(_bounds(views, i))
        if shift is None:
            continue
        available.add(i)
        rows = [v.matches.get(i) for v in views]
        if any(
            r is None or r.get("preview_id") is None or v.rays[id(r)] != i
            for v, r in zip(views[:3], rows[:3], strict=True)
        ):
            gaps["missing_primary"] += 1
        elif len({r["preview_id"] for r in rows[:3]}) != 1 or any(
            _unsafe(r) or v.boxes[tuple(r["box"])] is None
            for v, r in zip(views[:3], rows[:3], strict=True)
        ):
            gaps["unsafe_primary"] += 1
        elif _shift_error(rows[:3], shift) is None:
            gaps["displacement"] += 1
        else:
            tracked.add(i)
            if (
                rows[3] is None
                or _link(views, rows, changed)
                or _shift_error(rows, shift) is None
            ):
                gaps["missing_or_unsafe_side"] += 1
            else:
                ready.add(i)
    return {
        "available": len(available),
        "tracked": len(tracked),
        "side_available": len(ready),
        "available_owners": sorted(available),
        "tracked_owners": sorted(tracked),
        "side_available_owners": sorted(ready),
        "gaps": dict(gaps),
    }


def _score(views, rows, claim, changed, out):
    error = _link(views, rows, changed)
    if error:
        return error
    _, prev, primary, side = views
    before, after = primary.frame, side.frame
    if (
        type(claim.get("relocated_previous_stamp")) is not int
        or type(claim.get("relocated_side_stamp")) is not int
        or claim["relocated_previous_stamp"] != prev.frame["stamp"]
        or claim.get("relocated_side_stamp") != after["stamp"]
        or before["depth"].shape != after["depth"].shape
        or not np.allclose(before["intrinsics"], after["intrinsics"], rtol=0, atol=1e-5)
        or not audit["_parallax"](before, after, rows[2], rows[3])
    ):
        return "invalid_pair"
    slot = primary.slots[id(rows[2])]
    boxes = _bounds(views, slot)
    errors = _shift_error(rows, _stable_shift(boxes))
    if errors is None:
        return "wrong_displacement"
    surface = claim.get("relocated_surface")
    if not audit["_valid"](surface, after["stamp"]):
        return "wrong_dimensions"
    low, high = boxes[2]
    extent = high - low
    with np.errstate(over="ignore"):
        delta = 1000 * (np.asarray(surface["span_m"], float) - extent)
        height = 1000 * (surface.get("height_above_support_m", extent[2]) - extent[2])
    if not np.isfinite(delta).all() or not np.isfinite(height):
        return "wrong_dimensions"
    if np.any(delta > 0.01) or height > 0.01:
        return "wrong_dimensions"
    out["axis_errors_mm"].append(delta.tolist())
    out["worst_axis_mm"].append(float(np.max(np.abs(delta))))
    point = np.asarray(rows[2]["position"])
    out["translation_errors_mm"].append(1000 * errors[1])
    out["anchor_to_center_mm"].append(
        float(1000 * np.linalg.norm(point - (low + high) / 2))
    )
    out["anchor_outside_mm"].append(
        float(1000 * np.linalg.norm(point - np.clip(point, low, high)))
    )
    out["verified_owners"].append(slot)
    return None


def grade(original, previous, current, measured, side, records, changed=()):
    reports = original, previous, current, side
    stamps = [r["stamp"] for r in reports]
    if any(type(t) is not int for t in stamps) or stamps != sorted(set(stamps)):
        raise ValueError("Expected four ordered exposures")
    stripped = [
        {k: v for k, v in r.items() if k not in FIELDS} for r in measured["regions"]
    ]
    if {**measured, "regions": stripped} != current:
        raise ValueError("Measurement altered primary preview")
    views = [_View(r, records[r["stamp"]], stamps[0]) for r in reports]
    changed = set(changed)
    out = dict.fromkeys(FAULTS, 0)
    out.update(
        _availability(views, changed),
        claims=0,
        verified_owners=[],
        worst_axis_mm=[],
        axis_errors_mm=[],
        translation_errors_mm=[],
        anchor_outside_mm=[],
        anchor_to_center_mm=[],
    )
    for row, claim in zip(current["regions"], measured["regions"], strict=True):
        if FIELDS.isdisjoint(claim):
            continue
        out["claims"] += 1
        key = row.get("preview_id")
        box = claim.get("relocated_side_box")
        other = (
            views[3].boxes.get(tuple(box))
            if isinstance(box, (list, tuple))
            and len(box) == 4
            and all(isinstance(x, Integral) and not isinstance(x, bool) for x in box)
            else None
        )
        rows = [views[0].ids.get(key), views[1].ids.get(key), row, other]
        failure = _score(views, rows, claim, changed, out)
        if failure:
            out[failure] += 1
    # Error arrays use emission order. Coverage lists use stable owner order.
    out["measurement_owners"] = out["verified_owners"].copy()
    out["verified_owners"].sort()
    out["verified"] = len(out["verified_owners"])
    out["gaps"]["no_verified_claim"] = out["side_available"] - out["verified"]
    out["errors"] = sum(out[k] for k in FAULTS)
    # Even unclaimed fragments can expose an ID transfer. A missing box
    # does not invalidate a registered ray, and missing evidence says nothing.
    owners = {}
    bad = set()
    for index, view in enumerate(views):
        for key, row in view.ids.items():
            for owner in view.evidence(row):
                if owner is None:
                    continue
                expected = owners.setdefault(key, owner)
                if expected != owner or (index > 0 and owner in changed):
                    bad.add(key)
    out["side_identity_errors"] = len(bad)
    out["passed"] = bool(out["verified"]) and not out["errors"] and not bad
    return out
