"""Shortlist shared displacements without transferring any object identity."""

from collections import Counter, defaultdict
from numbers import Integral

import numpy as np

_TOLERANCE_M = 0.010


def _clean_ids(rows, *, measured=False):
    """A repeated ID, measured point or box cannot supply independent votes."""
    ids = Counter(row["preview_id"] for row in rows)
    boxes = Counter(tuple(row["box"]) for row in rows if row.get("box") is not None)
    points = Counter(
        tuple(row["position"]) for row in rows if row.get("position") is not None
    )
    for row in rows:
        if measured != ("translation_m" in row):
            continue
        key = row["preview_id"]
        if (
            isinstance(key, Integral)
            and not isinstance(key, bool)
            and key > 0
            and ids[key] == 1
            and not row.get("partial")
            and not row.get("identity_disputed")
            and row.get("box") is not None
            and boxes[tuple(row["box"])] == 1
            and row.get("position") is not None
            and points[tuple(row["position"])] == 1
            and len(row["position"]) == 3
            and np.isfinite(row["position"]).all()
        ):
            yield key, row


def _groups(votes):
    # Complete linkage prevents a chain of close pairs from admitting
    # incompatible endpoints. Sorting makes the partition independent of IDs.
    groups = []
    for vector in sorted(votes, key=tuple):
        for group in groups:
            if all(np.linalg.norm(vector - x) <= _TOLERANCE_M + 1e-12 for x in group):
                group.append(vector)
                break
        else:
            groups.append([vector])
    for group in sorted(groups, key=len, reverse=True):
        if len(group) > 1:
            yield np.median(group, axis=0)


def motion_votes(reference_report, primary_reports):
    """Return shared world-space translation proposals, strongest support first.

    Use measured alignments rather than subtracting anchors, which can land
    on different visible surfaces. A shift within the consensus tolerance
    of zero provides no independent evidence of motion.
    """
    stamp = reference_report["stamp"]
    empty = np.empty((0, 3), dtype=float)
    if reference_report.get("reference_stamp", stamp) != stamp:
        return empty
    origins = {key for key, _ in _clean_ids(reference_report["regions"])}
    samples = defaultdict(list)
    previous = stamp
    for report in primary_reports:
        if report.get("reference_stamp") != stamp or report["stamp"] <= previous:
            continue
        previous = report["stamp"]
        for key, row in _clean_ids(report["regions"], measured=True):
            if key not in origins:
                continue
            shift = np.asarray(row["translation_m"])
            if (
                shift.shape == (3,)
                and shift.dtype.kind in "fiu"
                and np.isfinite(shift).all()
                and np.linalg.norm(shift) > _TOLERANCE_M
            ):
                samples[key].append(shift.astype(float, copy=False))
    votes = []
    for shifts in samples.values():
        vector = np.median(shifts, axis=0)
        if np.linalg.norm(vector) > _TOLERANCE_M and np.all(
            np.linalg.norm(shifts - vector, axis=1) <= _TOLERANCE_M
        ):
            votes.append(vector)
    return np.asarray(list(_groups(votes)), dtype=float).reshape(-1, 3)
