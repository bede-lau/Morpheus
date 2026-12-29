"""Opt-in identity reconciliation on a frozen, registered supplemental survey.

Temporary IDs are never rewritten. Each proposed recovery must independently
explain the original reference pixels from two different camera poses.
"""

from collections import Counter

import numpy as np

from .angle_survey import _Capture
from .surface_footprints import footprints, unambiguous
from .survey_translation import _align_surface, _profiles, _surface_fit


def _join(capture, report, field):
    """Match the same measured patch, without assuming a segmentation order."""
    rows = report["regions"]
    counts = Counter(tuple(r["box"]) for r in rows)
    keys = Counter(r.get(field) for r in rows)
    index = {tuple(r["box"]): r for r in rows}
    boxes = Counter(tuple(r["box"]) for r in capture.rows)
    result = {}
    for i, patch in enumerate(capture.rows):
        box = tuple(patch["box"])
        if counts[box] != 1 or boxes[box] != 1:
            continue
        row = index[box]
        key = row.get(field)
        if (
            type(key) is int
            and key > 0
            and keys[key] == 1
            and not row.get("identity_disputed")
            and not row.get("partial")
            and "translation_m" not in row
            and row.get("position") is not None
            and np.array_equal(row["position"], patch["position"])
        ):
            result[i] = key
    return result


def _shortlist(a, left, b, right):
    """Compete with every measured patch, including occupied lookalikes."""
    dz = np.abs(a[0][:, None, 2] - b[0][None, :, 2])
    width = np.abs(a[1][:, None, :2] - b[1][None, :, :2]).max(axis=2)
    color = np.linalg.norm(a[3][:, None] - b[3][None, :], axis=2)
    cost = 1 - left @ right.T + 4 * width + 12 * dz + 0.0005 * color
    cost[~np.isfinite(cost)] = np.inf
    if min(cost.shape) < 2:
        return []
    best = cost.argmin(axis=0)
    reverse = cost.argmin(axis=1)
    js = np.arange(len(best))
    winners = cost[best, js]
    next_cost = np.minimum(
        np.partition(cost, 1, axis=0)[1], np.partition(cost, 1, axis=1)[:, 1][best]
    )
    keep = (reverse[best] == js) & (winners < 0.20) & (next_cost > winners + 0.015)
    return list(zip(best[keep].tolist(), js[keep].tolist(), strict=True))


class Reconciliation:
    """A secondary pass scoped to one original reference and one inspection."""

    def __init__(self, frame, reference, cleared_ids, *, shared_motion=False):
        if (
            frame["stamp"] != reference["stamp"]
            or reference["reference_stamp"] != frame["stamp"]
        ):
            raise ValueError("Expected the original registered reference")
        self.base = _Capture(frame)
        self.keys = _join(self.base, reference, "preview_id")
        self.available = {key for key in cleared_ids if type(key) is int}.intersection(
            self.keys.values()
        )
        self.history = []
        self.shared_motion = shared_motion
        self.frame, self.reference = frame, reference
        if not shared_motion:
            self.profiles = _profiles(self.base)
            self.features = (
                footprints(self.base, self.profiles) if self.base.rows else None
            )
        self.last = frame["stamp"]
        self.origin = None
        self.sequence = None
        self.previous = {}
        self.assigned = {}
        self.reverse = {}

    def _candidates(self, frame, report):
        if not self.available or not any(
            r.get("supplemental_id") is not None for r in report["regions"]
        ):
            return {}
        current = _Capture(frame)
        target = _join(current, report, "supplemental_id")
        if not target:
            return {}
        from .survey_votes import kernel

        self.base.vote_kernel = current.vote_kernel = kernel()
        profiles = _profiles(current)
        features = footprints(current, profiles)
        pairs = [
            (i, j)
            for i, j in _shortlist(self.profiles, self.features, profiles, features)
            if j in target and self.keys.get(i) in self.available
        ]
        if not pairs:
            return {}
        a, b = np.asarray(pairs).T
        keep = unambiguous(self.features, self.profiles, a) & unambiguous(
            features, profiles, b
        )
        found = {}
        for (i, j), ok in zip(pairs, keep, strict=True):
            if not ok:
                continue
            shift = profiles[0][j] - self.profiles[0][i]
            shift[2] = profiles[2][j] - self.profiles[2][i]
            if np.linalg.norm(shift[:2]) < 0.03:
                continue
            scale = max(self.profiles[1][i].max(), profiles[1][j].max())
            fit = _align_surface(self.base, i, current, j, shift, scale)
            if _surface_fit(fit):
                found[target[j]] = (self.keys[i], fit[0])
        return found

    def __call__(self, sequence, frame, report, *, primary=None):
        prior, self.previous = self.previous, {}
        stamp = frame["stamp"]
        if stamp != report["stamp"] or not np.isfinite(stamp) or stamp <= self.last:
            raise ValueError("Expected increasing registered camera observations")
        if self.shared_motion:
            if (
                primary is None
                or primary["stamp"] != stamp
                or primary.get("reference_stamp") != self.reference["stamp"]
            ):
                raise ValueError("Expected current primary motion evidence")
            self.available.difference_update(
                row.get("preview_id") for row in primary["regions"]
            )
            self.history = (self.history + [primary])[-6:]
        if self.origin is None:
            self.origin = stamp
        elif sequence != self.sequence + 1:
            self.available.clear()
        self.sequence = sequence
        self.last = stamp
        rows = [dict(r, recovered_id=None) for r in report["regions"]]
        out = {"stamp": stamp, "regions": rows}
        self.available.difference_update(r.get("preview_id") for r in rows)
        if stamp == self.origin or not self.available:
            return out
        pose = np.asarray(frame["world_from_camera"])[:3, 3].copy()
        if not np.isfinite(pose).all():
            raise ValueError("Invalid camera pose")
        if self.shared_motion:
            from .preview_motion import motion_votes
            from .preview_reprojection import shared_matches

            matches = shared_matches(
                self.frame,
                frame,
                self.reference,
                report,
                motion_votes(self.reference, self.history),
                self.available,
            )
        else:
            matches = self._candidates(frame, report)
        counts = Counter(row.get("supplemental_id") for row in rows)
        support = Counter(old for old, _ in matches.values())
        for row in rows:
            key = row.get("supplemental_id")
            if (
                type(key) is not int
                or key <= 0
                or counts[key] != 1
                or row.get("identity_disputed")
                or row.get("partial")
                or "translation_m" in row
                or row.get("position") is None
                or key not in matches
                or row.get("preview_id") is not None
                or row.get("enrollment_stamp") != self.origin
            ):
                continue
            old, shift = matches[key]
            if (
                type(old) is not int
                or support[old] != 1
                or np.shape(shift) != (3,)
                or not np.isfinite(shift).all()
                or old not in self.available
                or self.assigned.get(key, old) != old
                or self.reverse.get(old, key) != key
            ):
                continue
            self.previous[key] = (old, shift, pose)
            if key not in prior:
                continue
            previous, offset, center = prior[key]
            if (
                previous != old
                or np.linalg.norm(offset - shift) > 0.008
                or np.linalg.norm(center - pose) < 0.005
            ):
                continue
            self.assigned[key] = old
            self.reverse[old] = key
            row["recovered_id"] = old
        return out
