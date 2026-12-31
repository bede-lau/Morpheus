"""Resolve overlapping silhouettes with reciprocal registered surface samples.

This pass is observational. A partial view can establish visibility, but it
must never cast a naming vote or be treated as a full size measurement.
"""

from collections import defaultdict

import numpy as np


def _independent(base):
    # A fragment's nearest neighbour may be hidden in the new view.
    # Assess isolation against the complete reference once per survey.
    if base.independent is not None:
        return base.independent
    n = len(base.rows)
    lo = np.full((n, 2), np.inf)
    hi = np.full((n, 2), -np.inf)
    valid = np.zeros(n, dtype=bool)
    if n >= 96 and getattr(base, "geometry_only", False):
        from .survey_votes import extents

        extents(base, lo, hi, valid)
    for i in range(n):
        if valid[i]:
            continue
        xy = base.cloud(i)[:, :2]
        if not len(xy):
            continue
        xy = np.sort(xy, axis=0)
        lo[i], hi[i] = xy[0], xy[-1]
        if len(xy) < 24:
            continue
        # Disconnected lobes in a single reference mask invalidate the
        # assumption that an arbitrary matching patch identifies its owner.
        cut = max(1, len(xy) // 5)
        valid[i] = np.diff(xy[cut - 1 : len(xy) - cut + 1], axis=0).max() < 0.012
    gaps = np.maximum(lo[:, None, 0] - hi[None, :, 0], lo[:, None, 1] - hi[None, :, 1])
    space = np.maximum(gaps, gaps.T)
    np.fill_diagonal(space, np.inf)
    base.independent = valid & (space.min(axis=1) >= 0.012)
    return base.independent


def _partition(base, current, parent, members, keys):
    # Reproject only measured pixels of this region, never a filled-in box.
    sl = slice(current.offsets[parent], current.offsets[parent + 1])
    points = current.world[sl]
    q = (points - base.view.origin) @ base.view.rotation @ base.view.k.T
    z = q[:, 2]
    xy = np.rint(q[:, :2] / np.maximum(z[:, None], 0.01)).astype(int)
    h, w = base.labels.shape
    valid = (
        (current.source[sl] == parent)
        & (z > 0.01)
        & (xy >= 0).all(1)
        & (xy < [w, h]).all(1)
    )
    idx = np.flatnonzero(valid)
    x, y = xy[idx].T
    owners = base.labels[y, x]
    agreement = (np.abs(base.view.depth[y, x] - z[idx]) < 0.0025) & (
        np.abs(base.rgb[y, x] - current.colors[sl][idx]).max(1) <= 18
    )
    parts = []
    for i in members:
        selected = idx[agreement & (owners == i)]
        if len(selected) < 24:
            continue
        cloud = points[selected]
        centre = np.median(cloud, axis=0)
        anchor = cloud[np.argmin(np.linalg.norm(cloud - centre, axis=1))]
        old = base.rows[i]["position"]
        if old is None or np.linalg.norm(anchor - old) > 0.025:
            continue
        pixels = current.pixels[sl][selected]
        lo, hi = pixels.min(0), pixels.max(0) + 1
        if min(hi - lo) < 5:
            continue
        parts.append(
            {
                "id": keys[i],
                "box": [*map(int, lo), *map(int, hi)],
                "position": anchor.tolist(),
                "visible_span": np.ptp(cloud, axis=0).tolist(),
                "partial": True,
                "depth_proposal": True,
                "shared_samples": len(selected),
            }
        )
    return parts


def separate_overlaps(base, current, forward, keys, rows):
    """Only substitute an unassigned region with two or more verified reads."""
    groups = defaultdict(list)
    for i, parent in forward.items():
        groups[parent].append(i)
    occupied = {r["id"] for r in rows if r["id"] is not None}
    replacements = {}
    for parent, members in groups.items():
        if (
            not 2 <= len(members) <= 6
            or rows[parent]["id"] is not None
            or any(i not in keys or keys[i] in occupied for i in members)
            or not _independent(base)[members].all()
        ):
            continue
        parts = _partition(base, current, parent, members, keys)
        if len(parts) >= 2:
            replacements[parent] = parts
    return replacements
