"""Bounded optical inspection of translated surfaces in a frozen simulation.

These are preview measurements, never trusted dimensions or robot commands.
Only the original primary stream can supply an identity.
"""

from copy import deepcopy

import numpy as np

from . import relocated_surfaces as geometry
from .angle_survey import _Capture
from .preview_detail import _frame
from .preview_memory import _stamp


def _same_camera(base, other):
    return base["depth"].shape == other["depth"].shape and geometry._calibrated(
        base, other
    )


def _history(frames, previews):
    if not (
        isinstance(frames, (list, tuple))
        and isinstance(previews, (list, tuple))
        and 1 <= len(frames) == len(previews) <= 4
    ):
        raise ValueError("Expected one to four matching preview frames")
    history = []
    reference = None
    last = None
    for i, (source, report) in enumerate(zip(frames, previews, strict=True)):
        if (
            not isinstance(report, dict)
            or not isinstance(report.get("regions"), list)
            or not all(isinstance(d, dict) for d in report["regions"])
        ):
            raise ValueError("Expected a geometry preview report")
        # Only the final pair needs to survive a callback reusing sensor buffers.
        keep = i >= len(frames) - 2
        frame = _frame(source, snapshot=keep)
        stamp = frame["stamp"]
        start = _stamp(report.get("reference_stamp"))
        if (
            stamp != _stamp(report.get("stamp"))
            or start > stamp
            or (
                last is not None
                and (
                    stamp <= last["stamp"]
                    or start != reference
                    or not _same_camera(last, frame)
                )
            )
        ):
            raise ValueError("Expected ordered, calibrated previews with one reference")
        reference, last = start, frame
        if keep:
            history.append((frame, deepcopy(report)))
    return history


def _targets(before, prior, base, report):
    # Screen requests using the same translation checks as measure. It still
    # independently validates all three sets of registered pixels before credit.
    if (
        before["stamp"] <= report["reference_stamp"]
        or np.linalg.norm(
            before["world_from_camera"][:3, 3] - base["world_from_camera"][:3, 3]
        )
        < 0.001
    ):
        return {}
    previous = {
        row["preview_id"]: row
        for row in geometry._complete(prior["regions"])
        if row["preview_id"] is not None
    }
    targets = {}
    for row in geometry._complete(report["regions"]):
        key = row["preview_id"]
        if key not in previous:
            continue
        old = previous[key]
        left, right = geometry._shift(old), geometry._shift(row)
        if (
            left is None
            or right is None
            or np.linalg.norm(left - right) > geometry._TOLERANCE
            or (old.get("rechecked_translation") and row.get("rechecked_translation"))
        ):
            continue
        targets[key] = row["position"]
    return targets


def _first_pose(frame, targets):
    # Use the same positive lateral orbit as revisit_geometry.propose_pose,
    # centred only on eligible moving patches instead of the entire room.
    pose = frame["world_from_camera"]
    centre = np.median(list(targets.values()), axis=0)
    ray = centre - pose[:3, 3]
    distance = np.linalg.norm(ray)
    if not np.isfinite(distance) or distance < 0.1 or ray @ pose[:3, 2] <= 0:
        return None
    forward = ray / distance
    tangent = pose[:3, 0] - (pose[:3, 0] @ forward) * forward
    norm = np.linalg.norm(tangent)
    if norm < 1e-6:
        return None
    tangent /= norm
    angle = np.deg2rad(23)
    out = np.eye(4)
    out[:3, 0] = np.cos(angle) * tangent + np.sin(angle) * forward
    out[:3, 1] = np.cross(forward, tangent)
    out[:3, 2] = np.cos(angle) * forward - np.sin(angle) * tangent
    out[:3, 3] = centre - distance * out[:3, 2]
    return out


def _anonymous(frame, reference, capture):
    return {
        "stamp": frame["stamp"],
        "reference_stamp": reference,
        "regions": [
            {
                **{k: r[k] for k in ("box", "position", "visible_span", "partial")},
                "preview_id": None,
                "depth_proposal": True,
            }
            for r in capture.rows
        ],
    }


def inspect_moved(frames, previews, *, capture_side, max_views=2):
    """Return one independent primary report per side exposure, in capture order.

    Supply one uninterrupted post-restart detail stream. The final two frames
    must agree on the translation. The callback receives a simulation pose
    and must return a newly stamped, registered RGB-D frame from that pose.
    No result is merged into the stream or reused as a measurement.
    """
    if type(max_views) is not int or not 0 <= max_views <= 4:
        raise ValueError("Expected a side-view budget from zero to four")
    history = _history(frames, previews)
    if not max_views or len(history) < 2:
        return []
    (before, prior), (base, report) = history
    targets = _targets(before, prior, base, report)
    if not targets:
        return []
    pose = _first_pose(base, targets)
    pair = geometry._Pair(before, prior, base, report)
    results, planning = [], []
    stamp = base["stamp"]
    while pose is not None and len(results) < max_views:
        side = _frame(capture_side(pose.copy()), snapshot=True)
        if (
            side["stamp"] <= stamp
            or not _same_camera(base, side)
            or not np.allclose(side["world_from_camera"], pose, rtol=0, atol=1e-6)
        ):
            raise ValueError(
                "Expected a fresh calibrated exposure at the requested pose"
            )
        stamp = side["stamp"]
        captured = _Capture(side, geometry_only=True)
        anonymous = _anonymous(side, report["reference_stamp"], captured)
        measured = geometry._measure(pair, side, anonymous, captured=captured)
        results.append(measured)
        if len(results) == max_views:
            break
        # Only the planner sees the filtered set. Preserve competing regions
        # for measurement, ownership checks and independent offline grading.
        focus = [d for d in measured["regions"] if d.get("preview_id") in targets]
        planning.append({**measured, "regions": focus})
        pose = geometry.next_pose(base, planning)
    return results
