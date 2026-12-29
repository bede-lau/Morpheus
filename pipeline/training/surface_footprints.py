"""Shortlist displaced instances from a shared registered point cloud.

Compare surface relief and colour in world axes. Only translations are
supported. The descriptor nominates a pair for a pixel check, never an ID.
"""

import cv2
import numpy as np

_SIDE = 16


def footprints(frame, profiles):
    """Rasterize the upper visible surface in each patch, relative to its centre."""
    centers, spans, levels, _ = profiles
    if len(centers) >= 96:
        from .survey_votes import rasterize

        size = np.maximum(0.03, np.nan_to_num(spans[:, :2]).max(1)) * 1.2
        raster = rasterize(frame, centers, size, levels)
        if raster is not None:
            return _finish(raster, len(centers))
    source = frame.source
    use = np.flatnonzero(source >= 0)
    use = use[np.isfinite(levels[source[use]])]
    return _rasterize(
        centers, spans, levels, source[use], frame.world[use], frame.colors[use]
    )


def _rasterize(centers, spans, levels, ids, world, colors):
    # A grazing view exposes more of the side. The visible vertical span
    # can change dramatically while both the footprint and top stay fixed.
    size = np.maximum(0.03, np.nan_to_num(spans[:, :2]).max(1)) * 1.2
    side = _SIDE
    xy = (world[:, :2] - centers[ids, :2]) / size[ids, None] + 0.5
    x, y = np.clip(xy * side, 0, side - 1).astype(np.int32).T
    bins = (ids * side + y) * side + x
    height = (world[:, 2] - levels[ids]) / size[ids]
    total = len(centers) * side * side
    top = np.zeros(total, np.float32)
    np.maximum.at(top, bins, height.astype(np.float32))
    # Ignore side faces hidden below the upper layer at this sampling scale.
    near = top[bins] - height < 0.05
    keys = bins[near]
    counts = np.bincount(keys, minlength=total)
    raster = np.zeros((total, 5), np.float32)
    raster[:, 0] = top
    raster[:, 4] = (counts > 0) * 0.22
    scale = 0.002 / np.maximum(counts, 1)
    for k, channel in enumerate(colors[near].T, 1):
        raster[:, k] = scale * np.bincount(keys, weights=channel, minlength=total)
    return _finish(raster, len(centers))


def _finish(raster, n):
    side = _SIDE
    # Never blur across instance boundaries.
    for image in raster.reshape(n, side, side, 5):
        cv2.GaussianBlur(image, (5, 5), 1.1, dst=image)
    vectors = raster.reshape(n, -1)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
    return vectors


def _quadrants(vectors):
    return _summarize(vectors, 8)


def _summarize(vectors, group):
    from .survey_votes import pooled

    cells = pooled(vectors, group)
    if cells is None:
        side = _SIDE // group
        blocks = vectors.reshape(len(vectors), side, group, side, group, 5)
        cells = blocks.sum((2, 4)).reshape(len(vectors), -1)
    cells /= np.maximum(np.linalg.norm(cells, axis=1, keepdims=True), 1e-6)
    return cells


def _seams(rows, levels):
    """Adjacent boxes on one support can be disconnected parts of a silhouette."""
    for axis in (0, 1):
        cross = 1 - axis
        starts = {}
        for i, row in enumerate(rows):
            if np.isfinite(levels[i]):
                starts.setdefault((row["box"][axis], levels[i]), []).append(i)
        for i, row in enumerate(rows):
            a = row["box"]
            # The two masks can have disjoint samples on the same scanline.
            for edge in range(a[axis + 2] - 1, a[axis + 2] + 2):
                for j in starts.get((edge, levels[i]), ()):
                    b = rows[j]["box"]
                    common = min(a[cross + 2], b[cross + 2]) - max(a[cross], b[cross])
                    width = min(a[cross + 2] - a[cross], b[cross + 2] - b[cross])
                    if common >= 0.70 * width:
                        yield i, j


def split_rivals(frame, profiles, candidates, vectors):
    """Veto an intact copy if another copy may be split across two masks.

    Never add detections or infer unseen pixels. Only the two fragments
    must share a support. Their counterpart can sit on another shelf.
    """
    candidates = np.asarray(candidates, dtype=int)
    rivals = np.zeros(len(candidates), dtype=bool)
    if not len(candidates) or len(frame.rows) < 3:
        return rivals
    centers, spans, levels, _ = profiles
    lower = centers[:, :2] - spans[:, :2] / 2
    upper = centers[:, :2] + spans[:, :2] / 2
    sizes, heights = spans[candidates, :2], centers[candidates, 2]
    for i, j in _seams(frame.rows, levels):
        # Screen by the approximate envelope before gathering any points.
        size = np.maximum(upper[i], upper[j]) - np.minimum(lower[i], lower[j])
        height = max(centers[i, 2], centers[j, 2])
        possible = (
            ~rivals
            & (candidates != i)
            & (candidates != j)
            & (np.abs(heights - height) <= 0.005)
            & (np.max(np.abs(sizes - size), axis=1) <= 0.008)
        )
        if not possible.any():
            continue
        # A capture contains at most 512 samples per patch. Exclude all
        # shared rays and recompute the same percentiles as a single patch.
        indices = []
        for k in (i, j):
            start, stop = frame.offsets[k : k + 2]
            indices.append(start + np.flatnonzero(frame.source[start:stop] == k))
        points = np.concatenate(indices)
        if len(points) < 48:
            continue
        world = frame.world[points]
        low, high = np.percentile(world, [1, 99], axis=0)
        extent = high - low
        center = (low + high) / 2
        center[2] = high[2] - levels[i]
        selected = np.flatnonzero(
            possible
            & (np.abs(heights - center[2]) <= 0.0025)
            & (np.max(np.abs(sizes - extent[:2]), axis=1) <= 0.004)
        )
        if not len(selected):
            continue
        union = _rasterize(
            center[None],
            extent[None],
            levels[i : i + 1],
            np.zeros(len(points), dtype=int),
            world,
            frame.colors[points],
        )
        targets = vectors[candidates[selected]]
        fine = np.einsum("ij,j->i", targets, union[0])
        broad = np.einsum("ij,j->i", _quadrants(targets), _quadrants(union)[0])
        rivals[selected] = np.maximum(fine, broad) >= 0.94
    return rivals


def unambiguous(vectors, profiles, candidates):
    """Reject indistinguishable copies even if just one reappears later."""
    centers, spans, _, _ = profiles
    possible = np.abs(centers[candidates, None, 2] - centers[None, :, 2]) <= 0.0025
    for axis in (0, 1):
        possible &= (
            np.abs(spans[candidates, None, axis] - spans[None, :, axis]) <= 0.004
        )
    possible[np.arange(len(candidates)), candidates] = False
    src, dst = np.nonzero(possible)
    if not len(src):
        return np.ones(len(candidates), bool)
    # A different camera can move fine detail between cells. If two copies
    # become indistinguishable at quadrant scale, do not let that sampling
    # difference establish identity. Coarse features can only veto.
    coarse = _quadrants(vectors)
    # Bound gathering even in a room filled with identical stock.
    valid = np.ones(len(candidates), bool)
    for start in range(0, len(src), 256):
        i, j = src[start : start + 256], dst[start : start + 256]
        similarity = np.einsum("ij,ij->i", vectors[candidates[i]], vectors[j])
        broad = np.einsum("ij,ij->i", coarse[candidates[i]], coarse[j])
        valid[i[np.maximum(similarity, broad) >= 0.94]] = False
    return valid


def _pool(vectors):
    """Sum adjacent samples without combining different objects or channels."""
    return _summarize(vectors, 2)


def _metric_pairs(similarity, heights, reference, current):
    """Propose further reciprocal pairs using measured size and colour.

    Every rival competes before any occupied slots are excluded. The
    shortlist only buys a ray check. It cannot establish an identity.
    """
    _, spans, _, rgb = reference
    _, sizes, _, other = current
    if rgb is None or other is None:
        return np.empty(0, int), np.empty(0, int)
    # Use the lower bound on cost before gathering colour and width. A
    # patch just outside the height gate can still defeat the margin.
    left, right = np.nonzero(1.0 - similarity + heights * 20 < 0.265)
    rgb, other = np.asarray(rgb, float), np.asarray(other, float)
    width = np.abs(spans[left, :2] - sizes[right, :2]).max(axis=1)
    colour = np.abs(rgb[left] - other[right]).max(axis=1)
    # A full 8 mm lateral or 2.5 mm vertical error costs about one
    # ordinary shortlist margin. A 25-level RGB error costs two.
    cost = (
        1
        - similarity[left, right]
        + heights[left, right] * 20
        + width * 5
        + colour * 0.004
    )
    # Score marginal competitors too, even if they could not be promoted.
    valid = np.isfinite(cost) & (cost < 0.265)
    left, right, cost = left[valid], right[valid], cost[valid]
    first, second = np.full(len(spans), np.inf), np.full(len(sizes), np.inf)
    np.minimum.at(first, left, cost)
    np.minimum.at(second, right, cost)
    near_left = cost <= first[left] + 0.045
    near_right = cost <= second[right] + 0.045
    good = (
        (cost < 0.22)
        & (heights[left, right] <= 0.0025)
        & (width[valid] <= 0.008)
        & (colour[valid] < 25)
        & (cost == first[left])
        & (cost == second[right])
        & (np.bincount(left[near_left], minlength=len(spans))[left] == 1)
        & (np.bincount(right[near_right], minlength=len(sizes))[right] == 1)
    )
    return left[good], right[good]


def _shortlist(a, b, heights, widths, *, similarity=None):
    scores = a @ b.T if similarity is None else similarity.copy()
    # Similar shapes at a different physical scale should still compete.
    scores -= np.minimum(0.5, heights * 12) + widths * 3
    scores[~np.isfinite(scores)] = -1
    first = scores.argmax(1)
    reverse = scores.argmax(0)
    # Only reciprocal maxima can win. Removing all such entries together
    # leaves every other rival in each of their distinct rows and columns.
    rows = np.arange(len(a))
    best = scores[rows, first]
    selected = (reverse[first] == rows) & (best >= 0.95)
    scores[rows[selected], first[selected]] = -np.inf
    other = scores.max(1)
    alternate = scores.max(0)
    good = (
        (reverse[first] == rows)
        & (best >= 0.95)
        & (best - np.maximum(other, alternate[first]) >= 0.045)
        & (heights[rows, first] <= 0.0025)
        & (widths[rows, first] <= 0.008)
    )
    ids = np.flatnonzero(good)
    return ids, first[ids]


def distinctive_pairs(a, b, reference, current):
    """Keep all measured rivals, even ineligible IDs and stationary copies."""
    heights = np.abs(reference[0][:, None, 2] - current[0][None, :, 2])
    widths = np.abs(
        reference[1][:, :2].max(1)[:, None] - current[1][:, :2].max(1)[None, :]
    )
    similarity = a @ b.T
    ids, targets = _shortlist(a, b, heights, widths, similarity=similarity)
    # At a distance, a small pose change can move most of the surface
    # samples into adjacent cells. Offer a second scale for open slots.
    # Both scales compare the complete gallery and share one alignment
    # budget. Neither scale is sufficient to verify an identity.
    if len(ids) < min(len(a), len(b)):
        left, right = _shortlist(_pool(a), _pool(b), heights, widths)
        free = ~np.isin(left, ids) & ~np.isin(right, targets)
        ids = np.concatenate((ids, left[free]))
        targets = np.concatenate((targets, right[free]))
    if len(ids) < min(len(a), len(b)):
        left, right = _metric_pairs(similarity, heights, reference, current)
        free = ~np.isin(left, ids) & ~np.isin(right, targets)
        ids = np.concatenate((ids, left[free]))
        targets = np.concatenate((targets, right[free]))
    safe = unambiguous(a, reference, ids) & unambiguous(b, current, targets)
    return [(int(i), int(j)) for i, j in zip(ids[safe], targets[safe], strict=True)]
