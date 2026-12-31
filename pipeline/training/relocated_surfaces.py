"""Measure a relocated object from three new registered exposures.

A consistent translation identifies the candidate. A separate local survey
must see the item standing still at its new location. No old size, room
record or renderer label participates in that measurement.
"""

from collections import Counter
from copy import copy, deepcopy

import numpy as np

from .angle_survey import AngleSurvey, _Capture
from .preview_detail import _frame
from .preview_memory import _number, _stamp, _valid
from .revisit_geometry import _compatible, _isolated, _same
from .room_inventory import _View
from .room_supports import levels

_TOLERANCE = 0.01
_FIELDS = (
    "relocated_surface",
    "relocated_side_box",
    "relocated_side_stamp",
    "relocated_previous_stamp",
)


def _complete(rows):
    if any(
        (r.get("preview_id") is not None and type(r["preview_id"]) is not int)
        or not isinstance(r.get("box"), (list, tuple))
        or len(r["box"]) != 4
        or any(
            not isinstance(x, (int, np.integer)) or isinstance(x, bool)
            for x in r["box"]
        )
        for r in rows
    ):
        return
    ids = Counter(r.get("preview_id") for r in rows)
    boxes = Counter(tuple(r["box"]) for r in rows)
    for row in rows:
        key = row.get("preview_id")
        if (
            "preview_id" in row
            and (key is None or (type(key) is int and key > 0 and ids[key] == 1))
            and boxes[tuple(row["box"])] == 1
            and row.get("depth_proposal") is True
            and row.get("partial") is False
            and _vector(row.get("position")) is not None
            and not any(
                row.get(k) for k in ("identity_disputed", "uncertain", "recently_moved")
            )
            and all(
                row.get(k) is None
                for k in ("observed_surface", "remembered_surface", "revisit_surface")
            )
        ):
            yield row


def _vector(values):
    if (
        not isinstance(values, (list, tuple, np.ndarray))
        or (isinstance(values, np.ndarray) and values.ndim != 1)
        or len(values) != 3
    ):
        return None
    if not all(_number(v) for v in values):
        return None
    return np.asarray(values, float)


def _shift(row):
    vector = _vector(row.get("translation_m"))
    if vector is None or np.linalg.norm(vector) <= _TOLERANCE:
        return None
    return vector


def _calibrated(first, second):
    height, width = first["depth"].shape
    rows, cols = second["depth"].shape
    ratio = rows / height
    offset = (ratio - 1) / 2
    change = np.array([[ratio, 0, offset], [0, ratio, offset], [0, 0, 1]])
    return (
        rows * width == cols * height
        and 1 <= ratio <= 4
        and np.allclose(
            change @ first["intrinsics"], second["intrinsics"], atol=1e-5, rtol=1e-7
        )
    )


def _appearance(base, index, side, view):
    """Test projected colours only on rays which see the same depth."""
    selected = slice(base.offsets[index], base.offsets[index + 1])
    owned = base.source[selected] == index
    camera = (base.world[selected][owned] - view.origin) @ view.rotation
    if not len(camera) or np.any(camera[:, 2] <= 0):
        return False
    uv = camera @ view.k.T
    x, y = np.rint(uv[:, :2] / uv[:, 2:]).astype(int).T
    h, w = view.depth.shape
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
        return False
    depth = view.depth[y, x]
    if not np.all(np.isfinite(depth) & (depth > 0)):
        return False
    aligned = np.abs(depth - camera[:, 2]) < 0.003
    diff = np.abs(side["rgb"][y, x] - base.colors[selected][owned])
    return aligned.sum() >= 12 and np.mean(np.max(diff[aligned], axis=1) <= 18) >= 0.8


def measure(previous_frame, previous_report, frame, report, side_frame, side_report):
    """Return a new primary report. A side crop cannot assign a room ID."""
    return _measure(
        _Pair(previous_frame, previous_report, frame, report), side_frame, side_report
    )


class _Pair:
    """One call's private snapshots and nothing from any side exposure."""

    def __init__(self, previous_frame, previous_report, frame, report):
        self.inputs = previous_frame, previous_report, frame, report
        self.links = None


def _measure(pair, side_frame, side_report, *, captured=None):
    previous_frame, previous_report, frame, report = pair.inputs
    before, base, side = (
        _frame(f, snapshot=False) for f in (previous_frame, frame, side_frame)
    )
    start = _stamp(report.get("reference_stamp"))
    old, now, later = before["stamp"], base["stamp"], side["stamp"]
    inputs = ((previous_report, old), (report, now), (side_report, later))
    if (
        not start < old < now < later
        or any(
            _stamp(r.get("reference_stamp")) != start or _stamp(r.get("stamp")) != t
            for r, t in inputs
        )
        or not _calibrated(before, base)
        or base["depth"].shape != side["depth"].shape
        or not _calibrated(base, side)
    ):
        raise ValueError(
            "Expected ordered, calibrated exposures from one registered preview"
        )
    result = deepcopy(report)
    for row in result["regions"]:
        for field in _FIELDS:
            row.pop(field, None)
    if (
        np.linalg.norm(
            before["world_from_camera"][:3, 3] - base["world_from_camera"][:3, 3]
        )
        < 0.001
    ):
        return result

    previous = {
        r["preview_id"]: r
        for r in _complete(previous_report["regions"])
        if r["preview_id"] is not None
    }
    current = {}
    for row in _complete(result["regions"]):
        key = row["preview_id"]
        if key not in previous:
            continue
        prior = previous[key]
        a, b = _shift(prior), _shift(row)
        if a is None or b is None or np.linalg.norm(a - b) > _TOLERANCE:
            continue
        if prior.get("rechecked_translation") and row.get("rechecked_translation"):
            continue
        current[key] = row
    if not current:
        return result

    if pair.links is None:
        detections = [
            {
                "id": key,
                "partial": False,
                "depth_proposal": True,
                "box": r["box"],
                "position": r["position"],
            }
            for key, r in current.items()
        ]
        # Preserve AngleSurvey's reference-gap veto. Never inject a raw base
        # via _capture, which is reserved for prevalidated GeometryPreview rows.
        survey = AngleSurvey({"stamp": now, "detections": detections}, base)
        prior_capture = _Capture(before)
        forward = prior_capture.matches(survey.base)
        back = survey.base.matches(prior_capture)
        indices = {key: i for i, key in survey.keys.items()}
        pair.links = (
            survey,
            prior_capture,
            forward,
            back,
            indices,
            levels(survey.base.view),
        )
    survey, prior_capture, forward, back, indices, supports = pair.links
    # Observation advances the survey stamp. Only the fixed reference and
    # its reciprocal links persist. Translation tracking is disabled here.
    survey = copy(survey)
    side_rows = {tuple(r["box"]): r for r in _complete(side_report["regions"])}
    assigned = {
        r["preview_id"]
        for r in side_report["regions"]
        if type(r.get("preview_id")) is int
    }
    side_view = _View(side["depth"], side["intrinsics"], side["world_from_camera"])
    side_supports = levels(side_view)
    matches = (
        survey.observe(side)
        if captured is None
        else survey._observe(side, None, captured=captured)
    )["detections"]
    counts = Counter(tuple(m["box"]) for m in matches)
    for match in matches:
        key = match["id"]
        surface = match.get("observed_surface")
        box = tuple(match["box"])
        if (
            key not in indices
            or not surface
            or match["partial"]
            or counts[box] != 1
            or box not in side_rows
        ):
            continue
        endpoint = side_rows[box]
        row = current[key]
        if endpoint["preview_id"] is None:
            if key in assigned or "translation_m" in endpoint:
                continue
        elif (
            endpoint["preview_id"] != key
            or (shift := _shift(endpoint)) is None
            or np.linalg.norm(shift - _shift(row)) > _TOLERANCE
            or np.linalg.norm(shift - _shift(previous[key])) > _TOLERANCE
        ):
            continue
        i = indices[key]
        j = back.get(i)
        if (
            j is None
            or forward.get(j) != i
            or not _same(previous[key], prior_capture.rows[j])
            or not _same(row, survey.base.rows[i])
            or not _same(endpoint, match)
            or not _valid(dict(surface, stamp=later), now, later)
            or not _isolated(survey.base.view, row["box"], supports)
            or not _isolated(side_view, box, side_supports)
            or not _compatible(row, surface, now, later)
            or not _compatible(endpoint, surface, now, later)
            or not _appearance(survey.base, i, side, side_view)
        ):
            continue
        row.update(
            relocated_surface=surface,
            relocated_side_stamp=later,
            relocated_previous_stamp=old,
            relocated_side_box=list(box),
        )
    return result


def next_pose(frame, observations):
    """Request at most three additional views of unresolved translated anchors.

    Each observation is a primary report returned by measure, in acquisition
    order. This function knows no renderer labels or trajectory slot numbers.
    """
    if not observations or len(observations) > 3:
        return None
    base = _frame(frame, snapshot=False)
    first = observations[0]
    if any(
        r.get("stamp") != base["stamp"]
        or r.get("reference_stamp") != first.get("reference_stamp")
        for r in observations
    ):
        raise ValueError("Expected measurements for one primary exposure")
    done = {
        row["preview_id"]
        for report in observations
        for row in report["regions"]
        if "relocated_surface" in row
    }
    positions = [
        row["position"]
        for row in _complete(first["regions"])
        if row["preview_id"] is not None
        and row["preview_id"] not in done
        and _shift(row) is not None
    ]
    if not positions:
        return None
    centre = np.median(positions, axis=0)
    pose = base["world_from_camera"]
    direction = centre - pose[:3, 3]
    distance = np.linalg.norm(direction)
    if not np.isfinite(distance) or distance < 0.1:
        return None
    # After the original positive lateral pass, inspect from the opposite
    # side and both perpendicular directions. Keep the working distance.
    axis, sign = ((0, -1), (1, 1), (1, -1))[len(observations) - 1]
    forward = direction / distance
    tangent = pose[:3, axis] - (pose[:3, axis] @ forward) * forward
    if np.linalg.norm(tangent) < 1e-6:
        return None
    tangent /= np.linalg.norm(tangent)
    angle = np.deg2rad(sign * 23)
    z = np.cos(angle) * forward - np.sin(angle) * tangent
    out = np.eye(4)
    out[:3, 2] = z
    right = np.cross(pose[:3, 1], z)
    if np.linalg.norm(right) < 1e-6:
        return None
    out[:3, 0] = right / np.linalg.norm(right)
    out[:3, 1] = np.cross(z, out[:3, 0])
    out[:3, 3] = centre - distance * z
    return out


def close_pose(frame, report):
    """Propose a closer optical view to separate crowded post-move patches.

    Simulation only. Keep the camera axes fixed and recenter the entire
    visible group so claims can be checked from high-resolution pixels.
    """
    base = _frame(frame, snapshot=False)
    if (
        not _stamp(report.get("reference_stamp"))
        < _stamp(report.get("stamp"))
        == base["stamp"]
    ):
        raise ValueError("Expected a translated preview for this frame")
    pose = np.array(base["world_from_camera"], dtype=float, copy=True)
    positions = []
    for row in _complete(report["regions"]):
        if row["preview_id"] is None or _shift(row) is None:
            continue
        xyz = np.asarray(row["position"], float)
        if (xyz - pose[:3, 3]) @ pose[:3, 2] > 0:
            positions.append(xyz)
    if not positions:
        return None
    centre = np.median(positions, axis=0)
    distance = np.linalg.norm(centre - pose[:3, 3])
    if not np.isfinite(distance) or distance < 0.2:
        return None
    pose[:3, 3] = centre - pose[:3, 2] * (0.55 * distance)
    return pose
