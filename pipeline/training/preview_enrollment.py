"""A bounded second enrollment pass for a stationary registered inspection."""

from collections import Counter
from copy import deepcopy

import numpy as np

from .angle_survey import GeometryPreview

_ANCHOR_DRIFT_M = 0.025


def _isolated(rows):
    """Reject both sides of a possible fragment pair, never merge them.

    Every finite anchor counts as a neighbor, including disputed, partial
    and unassigned detections. Use blocks to avoid a full pairwise matrix.
    """
    selected = np.zeros(len(rows), dtype=bool)
    if not rows:
        return selected
    points = np.asarray(
        [r["position"] if r["position"] is not None else (np.nan,) * 3 for r in rows],
        dtype=float,
    )
    valid = np.isfinite(points).all(axis=1)
    points = points[valid]
    n = len(points)
    nearest = np.full(n, np.inf)
    for start in range(0, n, 64):
        block = points[start : start + 64]
        offset = block[:, None] - points[None, :]
        squared = np.einsum("ijk,ijk->ij", offset, offset)
        indexes = np.arange(len(block))
        squared[indexes, start + indexes] = np.inf
        nearest[start : start + len(block)] = np.sqrt(squared.min(axis=1))
    threshold = 2 * _ANCHOR_DRIFT_M
    if n >= 96:
        threshold = np.clip(0.75 * np.median(nearest), threshold, 0.10)
    selected[valid] = nearest > threshold
    return selected


def _clean(row):
    return (
        not row.get("partial")
        and not row.get("identity_disputed")
        and "translation_m" not in row
        and row.get("position") is not None
    )


def _join(primary, secondary):
    """Join the same camera exposure, never the two previews' ID namespaces.

    Partial splits can change the row order. Reject duplicate boxes and
    require that both windows selected the same measured surface point.
    """
    counts = Counter(tuple(r["box"]) for r in primary)
    isolated = _isolated(primary)
    index = {tuple(r["box"]): i for i, r in enumerate(primary)}
    boxes = Counter(tuple(r["box"]) for r in secondary)
    ids = Counter(r["preview_id"] for r in secondary)
    for row in secondary:
        key = row["preview_id"]
        box = tuple(row["box"])
        if (
            key is None
            or ids[key] != 1
            or boxes[box] != 1
            or counts[box] != 1
            or not _clean(row)
        ):
            continue
        i = index[box]
        item = primary[i]
        if not isolated[i] or item["preview_id"] is not None or not _clean(item):
            continue
        if np.array_equal(item["position"], row["position"]):
            yield key, i, row


class SupplementalSurvey:
    """One enrollment window. A new scan requires a fresh instance.

    Only the original unmatched regions can qualify. An interrupted or
    contradictory track is retired for this window, including after it has
    published an ID. No names, size estimates or motion hypotheses transfer.
    """

    def __init__(self):
        self._preview = GeometryPreview()
        self._stamp = self._sequence = None
        self._candidates = {}

    def __call__(self, sequence, frame, primary):
        stamp = frame["stamp"]
        if stamp != primary["stamp"] or not np.isfinite(stamp):
            self._candidates.clear()
            raise ValueError("Expected a primary report for this camera stamp")
        regions = primary["regions"]
        output = [
            {
                "box": deepcopy(row["box"]),
                "position": deepcopy(row["position"]),
                "preview_id": row["preview_id"],
                "supplemental_id": None,
                "enrollment_stamp": None,
                **{
                    field: deepcopy(row[field])
                    for field in ("partial", "identity_disputed", "translation_m")
                    if field in row
                },
            }
            for row in regions
        ]
        result = {"stamp": stamp, "regions": output}
        initial = self._stamp is None
        if not initial and (
            sequence != self._sequence + 1
            or primary.get("reference_stamp") != self._reference
        ):
            self._candidates.clear()
        self._sequence = sequence
        if not initial and not self._candidates:
            return result

        # Start each exposure with no survivors. A missed association, a
        # newly claimed primary ID or a failed camera update must not bridge
        # to a later replacement at the same location.
        previous, self._candidates = self._candidates, {}
        secondary = self._preview(sequence, frame)
        origin = np.asarray(frame["world_from_camera"], dtype=float)[:3, 3]
        if initial:
            self._reference = primary.get("reference_stamp")
            self._stamp = stamp
            self._origin = origin.copy()
        independent = np.linalg.norm(origin - self._origin) >= 0.005 - 1e-9
        for key, i, row in _join(regions, secondary["regions"]):
            if initial:
                self._candidates[key] = (i + 1, np.array(row["position"], copy=True))
                continue
            # GeometryPreview sets observed_surface (possibly None) only
            # after direct forward and reverse votes against its seed frame.
            # A moved, split or merely predicted row cannot pass this gate.
            if key not in previous or "observed_surface" not in row:
                continue
            public_id, point = previous[key]
            if np.linalg.norm(point - row["position"]) > _ANCHOR_DRIFT_M:
                continue
            self._candidates[key] = previous[key]
            if independent:
                output[i].update(
                    supplemental_id=public_id, enrollment_stamp=self._stamp
                )
        return result
