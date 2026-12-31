"""Temporary optical inspection of a frozen, registered simulation.

The primary preview supplies identities. A new static survey checks only the
two current exposures. Results describe sampled surfaces, never trusted sizes,
motion commands or updates to the map.
"""

from collections import Counter
from copy import deepcopy

import numpy as np

from .angle_survey import AngleSurvey, _Capture
from .preview_detail import _frame
from .preview_memory import _number, _stamp, _valid
from .room_inventory import _View
from .room_supports import levels


def propose_pose(frame, *, angle=23):
    """Orbit the measured foreground centre at constant range, or abstain."""
    if not _number(angle) or not 15 <= abs(angle) <= 60:
        raise ValueError("Expected a signed side angle of 15 to 60 degrees")
    capture = _Capture(_frame(frame, snapshot=False))
    anchors = [
        row["position"]
        for row in capture.rows
        if row["position"] is not None and not row["partial"]
    ]
    if not anchors:
        return None
    centre = np.median(anchors, axis=0)
    view = capture.view
    delta = centre - view.origin
    distance = np.linalg.norm(delta)
    if not np.isfinite(distance) or distance < 0.1:
        return None
    forward = delta / distance
    right = view.rotation[:, 0].copy()
    right -= (forward @ right) * forward
    norm = np.linalg.norm(right)
    if norm < 1e-6:
        return None
    right /= norm
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    pose = np.eye(4)
    pose[:3, 0] = c * right + s * forward
    pose[:3, 1] = np.cross(forward, right)
    pose[:3, 2] = c * forward - s * right
    pose[:3, 3] = centre - distance * pose[:3, 2]
    return pose


def _eligible(rows):
    # A disputed or partial duplicate still makes its sibling ambiguous.
    ids = Counter(row.get("preview_id") for row in rows)
    boxes = Counter(tuple(row["box"]) for row in rows)
    return {
        key: row
        for row in rows
        if type(key := row.get("preview_id")) is int
        and key > 0
        and ids[key] == boxes[tuple(row["box"])] == 1
        and row.get("depth_proposal") is True
        and row.get("partial") is False
        and not row.get("identity_disputed")
        and not row.get("uncertain")
        and not row.get("recently_moved")
        and "translation_m" not in row
        and row.get("position") is not None
    }


def _same(row, measured):
    # Match the camera measurement itself as well as the rectangle. A
    # resegmented mask can assign the same box to another owner's surface.
    return all(
        np.array_equal(row.get(field), measured[field])
        for field in ("box", "position", "visible_span")
    )


def _compatible(row, surface, start, end):
    span = np.asarray(surface["span_m"])
    if np.any(np.asarray(row["visible_span"]) > span + 0.008):
        return False
    if (
        row.get("observed_surface") is not None
        and row.get("remembered_surface") is not None
    ):
        return False
    for name in ("observed_surface", "remembered_surface"):
        previous = row.get(name)
        if previous is None:
            continue
        if not isinstance(previous, dict):
            return False
        if name == "observed_surface":
            if "stamp" in previous:
                return False
            previous = dict(previous, stamp=end)
        elif not _number(previous.get("stamp")) or previous["stamp"] >= end:
            return False
        if not _valid(previous, start, end):
            return False
        if np.any(np.abs(span - previous["span_m"]) > 0.008):
            return False
        height = "height_above_support_m"
        if (
            height in previous
            and height in surface
            and abs(previous[height] - surface[height]) > 0.004
        ):
            return False
    return True


def _isolated(view, box, supports):
    """A split patch can agree with itself twice. Require a clear support rim."""
    x, y, u, v = box
    h, w = view.depth.shape
    # Small fragments need additional separation before treating them as
    # individual pieces. This affects only the optional measurement pass.
    # A fixed pixel gap shrinks at higher focal length. Require the
    # projection of at least 6 mm at median optical depth to reduce the
    # chance of measuring separate lobes of a single object.
    if not (0 <= x < u <= w and 0 <= y < v <= h):
        return False
    patch = view.depth[y:v, x:u]
    samples = patch[np.isfinite(patch) & (patch > 0)]
    if not samples.size:
        return False
    projected = 0.006 * max(view.k[0, 0], view.k[1, 1]) / float(np.median(samples))
    if not np.isfinite(projected) or projected > min(w, h):
        return False
    pad = max(12 if max(u - x, v - y) < 40 else 3, int(np.ceil(projected)))
    if min(x, y, w - u, h - v) < pad:
        return False
    # Use actual depth around the entire rectangle, including its corners.
    # At simulated precision a shared thin base may lie below the foreground
    # detector's 3 mm cutoff. A missing sample is not proof of a gap.
    crop = view.depth[y - pad : v + pad, x - pad : u + pad]
    rim = np.ones(crop.shape, bool)
    rim[pad:-pad, pad:-pad] = False
    dy, dx = np.nonzero(rim)
    depth = crop[dy, dx]
    if not np.all(np.isfinite(depth) & (depth > 0)):
        return False
    a, b, c = view.rays[2]
    z = (a * (dx + x - pad) + b * (dy + y - pad) + c) * depth + view.origin[2]
    return any(np.max(np.abs(z - level)) <= 0.0006 for level in supports)


def renew(frame, report, side_frame, side_report):
    """Return a copy with optional revisit_surface and side_stamp on each row."""
    base = _frame(frame, snapshot=False)
    side = _frame(side_frame, snapshot=False)
    start = _stamp(report.get("reference_stamp"))
    now, later = base["stamp"], side["stamp"]
    if (
        not start <= now < later
        or _stamp(side_report.get("reference_stamp")) != start
        or _stamp(report.get("stamp")) != now
        or _stamp(side_report.get("stamp")) != later
        or base["depth"].shape != side["depth"].shape
        or not np.allclose(base["intrinsics"], side["intrinsics"], rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected ordered exposures of one calibrated preview")

    result = deepcopy(report)
    for row in result["regions"]:
        row.pop("revisit_surface", None)
        row.pop("side_stamp", None)
    first = _eligible(result["regions"])
    second = _eligible(side_report["regions"])
    shared = first.keys() & second.keys()
    if not shared:
        return result
    # Rebuild both captures. AngleSurvey validates the reference mask and
    # requires reciprocal depth/colour matches, without motion recovery.
    detections = [
        {
            "id": key,
            "depth_proposal": True,
            "partial": False,
            "box": first[key]["box"],
            "position": first[key]["position"],
        }
        for key in shared
    ]
    check = AngleSurvey({"stamp": now, "detections": detections}, base)
    anchors = {key: check.base.rows[i] for i, key in check.keys.items()}
    supports = levels(check.base.view)
    second_view = _View(side["depth"], side["intrinsics"], side["world_from_camera"])
    side_supports = levels(second_view)
    rows = check.observe(side)["detections"]
    counts = Counter(tuple(row["box"]) for row in rows)
    for match in rows:
        key = match["id"]
        surface = match.get("observed_surface")
        if (
            not surface
            or not _valid(dict(surface, stamp=later), now, later)
            or match["partial"]
            or counts[tuple(match["box"])] != 1
            or not _same(first[key], anchors[key])
            or not _isolated(check.base.view, first[key]["box"], supports)
            or not _same(second[key], match)
            or not _isolated(second_view, match["box"], side_supports)
            or not _compatible(first[key], surface, start, now)
            or not _compatible(second[key], surface, start, later)
        ):
            continue
        first[key].update(revisit_surface=surface, side_stamp=later)
    return result
