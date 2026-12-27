"""Conservative clearance for a sampled collision-model trajectory."""

import numpy as np


_AXES = np.indices((3, 3, 3)).reshape(3, -1).T-1
_AXES = _AXES[np.any(_AXES, axis=1)]
SWEEP_DIRECTIONS = _AXES/np.linalg.norm(_AXES, axis=1, keepdims=True)


def directional_cells(centers, cell_width, projections, padding):
    """Keep cells not separated from the padded hull of consecutive shapes.

    Each projection is a maximum along one unit sweep direction, for one
    geometry and pose. Padding remains necessary for unsampled motion.
    """
    xyz, samples = np.asarray(centers, dtype=float), np.asarray(projections, dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or samples.ndim != 3 or min(samples.shape[:2]) < 1
            or samples.shape[2] != len(SWEEP_DIRECTIONS) or not np.isfinite(xyz).all()
            or not np.isfinite(samples).all() or not np.isfinite(padding) or padding < 0.
            or not np.isfinite(cell_width) or cell_width <= 0.):
        raise ValueError("Expected finite cell centers, shape projections and sweep padding.")
    edge = xyz@SWEEP_DIRECTIONS.T-(cell_width/2.)*np.abs(SWEEP_DIRECTIONS).sum(axis=1)
    bounds = (np.maximum(samples[:-1], samples[1:]) if len(samples)>1 else samples)+padding
    potential = np.zeros(len(xyz), dtype=bool)
    for part in bounds.transpose(1, 0, 2):
        indices = np.flatnonzero(~potential & (edge <= part.max(axis=0)+1e-9).all(axis=1))
        if len(indices):
            intersects = (edge[indices,None,:] <= part+1e-9).all(axis=2).any(axis=1)
            potential[indices[intersects]] = True
    return potential


def swept_clearance(trajectory, obstacles, padding=0., *, upright_cylinders=()):
    """Return a lower bound for axis-aligned swept boxes against fixed boxes.

    Trajectory shape is (sample, geometry, lower/upper, xyz). Consecutive
    boxes are enclosed together before comparing them to the obstacles.
    Padding accounts for an additional caller-specified sampling allowance.
    Known upright cylinders are (x, y, radius, bottom, top) in the same frame.
    """
    body = np.asarray(trajectory, dtype=float)
    fixed = np.asarray(obstacles, dtype=float)
    cylinders = np.asarray(upright_cylinders, dtype=float)
    if cylinders.shape == (0,):
        cylinders = cylinders.reshape(0, 5)
    if (body.ndim != 4 or body.shape[2:] != (2, 3) or min(body.shape[:2]) < 1
            or fixed.ndim != 3 or fixed.shape[1:] != (2, 3)
            or cylinders.ndim != 2 or cylinders.shape[1] != 5):
        raise ValueError("Expected sampled robot and stationary obstacle bounds.")
    if (not np.isfinite(padding) or padding < 0 or not np.isfinite(body).all() or not np.isfinite(fixed).all()
            or not np.isfinite(cylinders).all() or (cylinders[:, 2] <= 0).any()
            or (cylinders[:, 3] > cylinders[:, 4]).any()
            or (body[:, :, 0] > body[:, :, 1]).any() or (fixed[:, 0] > fixed[:, 1]).any()):
        raise ValueError("Clearance needs finite, ordered bounds and nonnegative padding.")
    if len(fixed) == 0 and len(cylinders) == 0:
        return float("inf")

    lower = body[:, :, 0] - padding
    upper = body[:, :, 1] + padding
    if len(body) > 1:
        lower = np.minimum(lower[:-1], lower[1:])
        upper = np.maximum(upper[:-1], upper[1:])
    nearest = np.inf
    for first in range(0, len(lower), 32):
        chunk = slice(first, first+32)
        lo, hi = lower[chunk, :, None], upper[chunk, :, None]
        if len(fixed):
            gaps = np.maximum(fixed[:, 0]-hi, lo-fixed[:, 1])
            nearest = min(nearest, np.sum(np.maximum(gaps, 0.)**2, axis=-1).min())
        if len(cylinders):
            center = cylinders[:, :2]
            gaps = np.maximum(center-hi[..., :2], lo[..., :2]-center)
            radial = np.maximum(np.linalg.norm(np.maximum(gaps, 0.), axis=-1)-cylinders[:, 2], 0.)
            vertical = np.maximum(np.maximum(cylinders[:, 3]-hi[..., 2], lo[..., 2]-cylinders[:, 4]), 0.)
            nearest = min(nearest, (radial**2+vertical**2).min())
        if nearest == 0.:
            break
    return float(np.sqrt(nearest))
