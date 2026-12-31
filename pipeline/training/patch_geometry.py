"""Do two grey crops show the same unfamiliar item? Asked of the pixels alone.

Items here have no name and no model: what can be recognised is their own picture. SIFT finds
distinctive points in each crop and matches them; if enough matches agree on one similarity
transform (turn, scale, shift) between the crops, they are two views of the same surface. That
agreement is what `geometric_match` reports. It holds when the item is seen at another scale,
with different crop margins, or partly hidden, because the visible part still agrees with
itself. It fails for a look-alike, for a surface of repeated figures (whose points all match
each other, so nothing agrees on one transform), for a different item in the same place, and
when there is too little texture to say.

Deterministic on the CPU and bounded: at most MAX_FEATURES points per crop, each crop reduced
to at most MAX_SIDE pixels before the RANSAC search.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE = 256  # pixels of the longer side a crop is reduced to before matching
MAX_FEATURES = 300  # distinctive points kept per crop
RATIO = 0.78  # nearest neighbour must beat the next by this much to count
AMBIGUOUS_ABOVE = 0.68  # ...but a match this close to its runner-up is uncertain
MAX_AMBIGUOUS_SHARE = (
    0.35  # of matches uncertain before the surface reads as a repeated pattern
)
PIXEL_TOLERANCE = 3.0  # how far a match may miss the agreed transform
MIN_INLIERS = 10  # matches that must agree on one transform
MIN_INLIER_SHARE = 0.3  # of the matches that must agree
MIN_SPAN = 0.25  # of each crop side the agreeing points must spread over
MIN_CELLS = 4  # of a 3 x 3 grid over the reference that agreeing points must reach
MIN_SCALE, MAX_SCALE = 0.5, 2.0  # relative size of the two views
MIN_SIDE = 24  # pixels a crop needs for anything to be found


def _crop(image):
    """The crop as 8-bit grey no larger than MAX_SIDE, and by how much it was reduced."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 2:
        return None, 1.0
    if min(image.shape) < MIN_SIDE:
        return None, 1.0
    image = np.ascontiguousarray(image)
    factor = max(image.shape) / MAX_SIDE
    if factor <= 1.0:
        return image, 1.0
    size = (
        max(MIN_SIDE, round(image.shape[1] / factor)),
        max(MIN_SIDE, round(image.shape[0] / factor)),
    )
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), factor


def _points(sift, image):
    """Distinctive points and their descriptors, or None where there are too few."""
    found, descriptors = sift.detectAndCompute(image, None)
    if found is None or descriptors is None or len(found) < MIN_INLIERS:
        return None
    return cv2.KeyPoint_convert(found).reshape(-1, 2), descriptors


def _correspond(reference, candidate):
    """Matches from reference points to candidate points, each with how clear it is."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    nearest = matcher.knnMatch(reference[1], candidate[1], k=2)
    found = []
    for source, (best, next_best) in enumerate(nearest):
        if best.distance < RATIO * next_best.distance:
            found.append((source, best.trainIdx, best.distance / next_best.distance))
    return found


def _agreement(points, moved, tolerance):
    """The similarity transform most matches share, and which matches those are."""
    if len(points) < MIN_INLIERS:
        return None, None
    try:
        matrix, inliers = cv2.estimateAffinePartial2D(
            np.ascontiguousarray(points, np.float32),
            np.ascontiguousarray(moved, np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=tolerance,
            maxIters=2000,
            confidence=0.995,
            refineIters=10,
        )
    except cv2.error:
        return None, None
    if matrix is None or inliers is None:
        return None, None
    return matrix, inliers.reshape(-1) == 1


def _spread(points, shape):
    """Do the agreeing points cover enough of the item: its extent, and separate regions of it?"""
    height, width = shape
    low, high = points.min(axis=0), points.max(axis=0)
    if (high[0] - low[0]) < MIN_SPAN * width or (high[1] - low[1]) < MIN_SPAN * height:
        return False
    cells = {
        (int(3 * x / width), int(3 * y / height))
        for x, y in np.clip(points, 0, [width - 1e-9, height - 1e-9])
    }
    return len(cells) >= MIN_CELLS


def geometric_match(reference, candidate):
    """True when enough points of the two grey crops agree on one transform between them.

    Both must be uint8 HxW crops of at least MIN_SIDE pixels a side. Anything else, a crop
    too plain to find points in, or too little agreement, gives False.
    """
    first, second = _crop(reference), _crop(candidate)
    if first[0] is None or second[0] is None:
        return False
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)
    here, there = _points(sift, first[0]), _points(sift, second[0])
    if here is None or there is None:
        return False
    matches = _correspond(here, there)
    if len(matches) < MIN_INLIERS:
        return False
    uncertain = sum(clarity > AMBIGUOUS_ABOVE for _, _, clarity in matches)
    if uncertain > MAX_AMBIGUOUS_SHARE * len(matches):
        return False  # a repeated figure: its points match one another as well as themselves
    source = np.array([here[0][s] for s, _, _ in matches], np.float64)
    moved = np.array([there[0][t] for _, t, _ in matches], np.float64)
    matrix, agree = _agreement(source, moved, PIXEL_TOLERANCE * second[1])
    if matrix is None or agree.sum() < MIN_INLIERS or agree.mean() < MIN_INLIER_SHARE:
        return False
    # One point of the candidate cannot stand for several of the reference.
    if len({t for (_, t, _), ok in zip(matches, agree) if ok}) < MIN_INLIERS:
        return False
    scale = np.hypot(matrix[0, 0], matrix[0, 1]) * second[1] / first[1]
    if not MIN_SCALE <= scale <= MAX_SCALE:
        return False
    # Enough of the item must be corroborated, whichever crop it sits in. The reference is
    # the item; the candidate may show it small inside wide margins, so its whole crop is no
    # measure of cover.
    return bool(_spread(source[agree], first[0].shape))


def _support(first, second):
    """Count distinct spatially consistent matches after a crop change."""
    matches = cv2.BFMatcher().knnMatch(first[1], second[1], k=2)
    pairs = [
        (a.queryIdx, a.trainIdx) for a, b in matches if a.distance < 0.9 * b.distance
    ]
    if len(pairs) < 5:
        return 0
    source = np.array([first[0][i] for i, j in pairs], np.float32)
    target = np.array([second[0][j] for i, j in pairs], np.float32)
    matrix, mask = cv2.estimateAffinePartial2D(
        source, target, ransacReprojThreshold=4.0
    )
    if matrix is None or not 0.45 < np.hypot(*matrix[0, :2]) < 2.3:
        return 0
    return len({tuple((p / 5).astype(int)) for p in target[mask[:, 0] > 0]})


def correspondences(a, b):
    if a is None or b is None or min(len(a[1]), len(b[1])) < 5:
        return 0
    left, right = _support(a, b), _support(b, a)
    return left + right if min(left, right) >= 3 else 0
