"""Uncapped geometric proposals for crowded, separable objects.

A single metric depth image can expose objects in front of a dominant support
plane. Otherwise use foreground colour or closed local boundaries. These masks
are proposals for verification. Touching silhouettes can merge, textured
backgrounds can fragment and no semantics or physical identity is inferred.
"""

import cv2
import numpy as np

FEATURE_DIM = 256
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_LEVELS = np.linspace(0, 1, 16, dtype=np.float32)


def _check_rgb(rgb):
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 1
    ):
        raise ValueError("Expected a nonempty H x W x 3 uint8 RGB image")


def _describe_many(crops):
    # Pool the full crop at a common scale. Computing the normalisations in
    # one batch keeps hundreds of tiny regions affordable on the CPU.
    grid = (
        np.stack(
            [cv2.resize(x, (8, 8), interpolation=cv2.INTER_AREA) for x in crops]
        ).astype(np.float32)
        / 255
    )
    mean = grid.mean(axis=(1, 2))
    texture = (grid - mean[:, None, None]).reshape(len(crops), -1)
    texture /= np.maximum(0.65, np.linalg.norm(texture, axis=1, keepdims=True))
    aspect = np.array([x.shape[1] / sum(x.shape[:2]) for x in crops], dtype=np.float32)
    # Gaussian bins preserve colour and aspect on flat, nearly textureless
    # objects. Spatial detail gets most of the weight for textured crops.
    centers = np.column_stack((mean, aspect))
    bins = np.exp(-0.5 * ((centers[..., None] - _LEVELS) / 0.067) ** 2)
    bins /= np.linalg.norm(bins, axis=2, keepdims=True)
    bins *= np.array([0.36, 0.36, 0.36, 0.2], np.float32)[None, :, None]
    features = np.concatenate((texture, bins.reshape(len(crops), -1)), axis=1)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    return features


def describe(rgb_crop):
    """Return the same 256-D float32 unit vector used for a proposed crop."""
    _check_rgb(rgb_crop)
    return _describe_many([rgb_crop])[0]


def _depth_foreground(z):
    # In a pinhole camera, inverse optical-axis depth is affine on a plane.
    # Estimate on a sparse grid at pixel centres. No pose or known height
    # is needed, even when the camera tilts between observations.
    h, w = z.shape
    sy, sx = max(1, h // 48), max(1, w // 64)
    sample = z[sy // 2 :: sy, sx // 2 :: sx]
    y, x = np.nonzero(np.isfinite(sample) & (sample > 0))
    if len(x) < max(32, sample.size * 0.3):
        return None
    depths = sample[y, x].astype(np.float64)
    points = np.column_stack((x * sx + sx // 2, y * sy + sy // 2, np.ones(len(x))))
    # Skip a full fit for a nearly fronto-parallel wall.
    level = np.median(depths)
    constant = np.abs(depths / level - 1) < 0.004
    if constant.mean() >= 0.65:
        mask = (z > 0) & (z < level * 0.993)
    else:
        # Fixed seed for deterministic proposals. Reject collinear triples.
        picks = np.random.default_rng(0).integers(len(x), size=(96, 3))
        triples = points[picks]
        keep = np.abs(np.linalg.det(triples)) > 1e-5
        if not keep.any():
            return None
        models = np.linalg.solve(triples[keep], (1 / depths[picks[keep]])[..., None])[
            ..., 0
        ]
        inliers = np.abs((models @ points.T) * depths - 1) < 0.005
        best = inliers[inliers.sum(1).argmax()]
        if best.mean() < 0.30:
            return None
        a, b, c = np.linalg.lstsq(points[best], 1 / depths[best], rcond=None)[0]
        reference = (np.arange(h, dtype=np.float32) * np.float32(b) + np.float32(c))[
            :, None
        ]
        inverse = reference + np.arange(w, dtype=np.float32) * np.float32(a)
        with np.errstate(invalid="ignore"):
            mask = (z > 0) & (inverse > 0) & (inverse * z < 0.993)
    # A textured but empty wall is positive evidence for no protrusions.
    # Do not fall back to treating its texture as hundreds of objects.
    return mask.astype(np.uint8)


def _rgb_foreground(rgb):
    # Use a frequent colour only if it really accounts for a large part of
    # the frame. An absolute brightness cutoff would fail on dark surfaces.
    h, w = rgb.shape[:2]
    sample = rgb[:: max(1, h // 100), :: max(1, w // 120)].reshape(-1, 3)
    codes = (sample.astype(np.int32) >> 4) @ np.array([256, 16, 1], np.int32)
    counts = np.bincount(codes, minlength=4096)
    if counts.max() >= 0.28 * len(codes):
        cluster = sample[codes == counts.argmax()]
        center = np.median(cluster, axis=0)
        tolerance = max(3, 1 + np.percentile(np.abs(cluster - center), 98) * 1.5)
        mask = cv2.bitwise_not(cv2.inRange(rgb, center - tolerance, center + tolerance))
        if cv2.countNonZero(mask) < 0.78 * h * w:
            return mask, False
    # Spatially varying background. Threshold the local contrast in all
    # channels, including equal-luminance colour boundaries.
    gradient = cv2.morphologyEx(cv2.medianBlur(rgb, 3), cv2.MORPH_GRADIENT, _KERNEL)
    contrast = gradient[:: max(1, h // 100), :: max(1, w // 120)].max(axis=2)
    threshold = max(6, 2.8 * np.percentile(contrast, 40))
    edges = cv2.bitwise_not(cv2.inRange(gradient, (0, 0, 0), (threshold,) * 3))
    return edges, True


def detect_dense(rgb, *, depth=None, require_plane=False):
    """Find separable instances with no label list, scene metadata or count.

    RGB must be uint8. Optional depth is a registered H x W optical-axis
    depth in metres. Nonfinite values and nonpositive samples are missing.
    Boxes are half-open pixel bounds. Masks use the box's local coordinates.
    A partial view touches a frame edge or a nearer depth occluder.
    """
    _check_rgb(rgb)
    foreground = None
    if depth is not None:
        z = np.asarray(depth)
        if z.shape != rgb.shape[:2] or z.dtype.kind not in "fiu":
            raise ValueError("Expected numeric depth aligned to RGB")
        z = z.astype(np.float32, copy=False)
        foreground = _depth_foreground(z)
    geometry = foreground is not None
    if require_plane and not geometry:
        # A full-frame supplement to live boxes must not invent objects
        # from wall texture when the supporting surface is unobservable.
        return []
    boundary = False
    if foreground is None:
        foreground, boundary = _rgb_foreground(rgb)
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, _KERNEL)
    behind = None
    if geometry:
        if not cv2.countNonZero(closed):
            return []
        # Cut along the far side of a large local depth step. Otherwise a
        # nearer occluder would fuse all the objects it touches into one.
        kernel = np.ones((3, 3), np.uint8)
        nearest = cv2.erode(np.where(foreground, z, np.float32(np.inf)), kernel)
        far = z * 0.95
        cut = far > nearest
        if np.any(cut & foreground):
            closed[cut] = 0
            behind = far > cv2.erode(nearest, kernel)
    contours, hierarchy = cv2.findContours(
        closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    proposals = []
    crops = []
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if (
            min(w, h) < 5
            or w * h > 0.45 * foreground.size
            or cv2.contourArea(contour) < 18
        ):
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
        if geometry:
            mask &= foreground[y : y + h, x : x + w]
            if cv2.countNonZero(mask) < 18:
                continue
        if boundary:
            # The morphological gradient runs one pixel outside the object.
            mask = mask[1:-1, 1:-1]
            x, y, w, h = x + 1, y + 1, w - 2, h - 2
        box = (x, y, x + w, y + h)
        partial = x == 0 or y == 0 or x + w == rgb.shape[1] or y + h == rgb.shape[0]
        if behind is not None and not partial:
            partial = bool(np.any(mask & behind[y : y + h, x : x + w]))
        proposals.append({"box": box, "mask": mask.astype(bool), "partial": partial})
        crops.append(rgb[y : y + h, x : x + w])
    if proposals:
        for proposal, feature in zip(proposals, _describe_many(crops), strict=True):
            proposal["feature"] = feature.copy()
    return sorted(proposals, key=lambda p: (p["box"][1], p["box"][0]))
