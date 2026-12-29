"""Optional, one-frame corroboration of a stationary RGB-D surface.

Only measured foreground pixels can vote. An anchor is a veto, never
evidence by itself. The caller still owns all association and alias gates.
"""

from collections import Counter
from math import dist

import cv2
import numpy as np

from .return_views import _agrees, _project
from .room_reprojection import N


def _points(key, patches, sparse):
    # The two formats have separate storage. Do not cherry-pick a second
    # template if the denser reference is present but fails verification.
    dense = key in sparse
    blob = (sparse if dense else patches).get(key)
    if blob is None:
        return None
    if not isinstance(blob, bytes) or len(blob) % 24:
        raise ValueError("Invalid stationary landmark")
    data = np.frombuffer(blob, dtype="<f4").reshape(-1, 6)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite stationary landmark")
    if dense:
        if not 24 <= len(data) <= 192:
            raise ValueError("Invalid stationary sample count")
    else:
        if len(data) != N:
            raise ValueError("Invalid stationary grid")
        data = data[data[:, 3] >= 0]
        if len(data) < 0.6 * N:
            return None
    if (data[:, 3:] < 0).any() or (data[:, 3:] > 255).any():
        raise ValueError("Invalid stationary RGB sample")
    return data


def _owners(camera):
    labels = np.full(camera.view.depth.shape, -1, np.int32)
    for i, row in enumerate(camera.detections):
        x, y, u, v = row["box"]
        part = labels[y:v, x:u]
        mask = row.get("mask")
        if mask is not None:
            # Even a partial or disputed second claim makes a ray ambiguous.
            part[mask] = np.where(part[mask] == -1, i, -2)
    return labels


def _candidate(camera, labels, near, points):
    x, y, same, color, free = _project(camera, points)
    view = camera.view
    if free.any():
        # Allow rounding at silhouettes, not free space through the surface.
        z = (points[free, :3] - view.origin) @ view.rotation[:, 2]
        if np.any(near[y[free], x[free]] > z + 0.008):
            return None
    owners = labels[y, x]
    claimed = owners[same & (owners != -1)]
    if not len(claimed) or claimed[0] < 0 or not np.all(claimed == claimed[0]):
        return None
    i = int(claimed[0])
    matched = same & color & (owners == i)
    if matched.sum() < 0.60 * len(points):
        return None
    # Repeated rays at low resolution must not inflate the support count.
    if len(np.unique(y[matched] * labels.shape[1] + x[matched])) < 20:
        return None
    if points[matched, 3:].std(0).mean() < 9:
        return None
    if _agrees(camera.detections[i], (x, y, same, color)):
        return i
    return None


def vote(camera, supports, records, patches, scores, *, excluded=(), sparse=None):
    """Raise only unique stationary matches. Never create or write an ID."""
    if (
        supports is None
        or supports._similarities is None
        or supports.relocation is None
        or not records
        or not camera.detections
    ):
        return set()
    sparse = {} if sparse is None else sparse
    labels = _owners(camera)
    depth = camera.view.depth
    near = cv2.erode(
        np.where(np.isfinite(depth), depth, 0).astype(np.float32),
        np.ones((3, 3), np.uint8),
    )
    # A protected or unavailable owner must still block a competing record.
    candidates = {}
    for j, old in enumerate(records):
        points = _points(old["id"], patches, sparse)
        if points is not None:
            i = _candidate(camera, labels, near, points)
            if i is not None:
                candidates[j] = i
    counts = Counter(candidates.values())
    votes = set()
    for j, i in candidates.items():
        old, row = records[j], camera.detections[i]
        key = old["id"]
        if (
            counts[i] != 1
            or key in excluded
            or old["misses"]
            or old["status"] == "missing"
            or old["name"]
            or old["dimensions"]
            or old["position"] is None
            or row.get("position") is None
            or row.get("surface_reused")
            or row.get("identity_disputed")
            or row.get("uncertain")
            or row.get("name")
            or row.get("dimensions")
            or "support_signature" not in row
            or i in supports.conflicts
            or (i, key) in supports.relocation.blocked
            or not dist(row["position"], old["position"]) <= 0.025
            or not supports._similarities[i, j] >= 0.86
            or np.float32(scores[i, j]) == np.float32(0.80)
            or not 0.43 <= scores[i, j] < 0.97
        ):
            continue
        if np.count_nonzero(scores[i] >= 0.92) > int(scores[i, j] >= 0.92):
            continue
        if np.count_nonzero(scores[:, j] >= 0.92) > int(scores[i, j] >= 0.92):
            continue
        scores[i, j] = 0.97
        votes.add((i, key))
    return votes
