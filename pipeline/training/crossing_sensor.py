"""Calibrated 192 × 192 RGB-D sensor for a forward travel lane."""

from functools import lru_cache

import numpy as np


_SIZE = 192
_CENTER = (_SIZE - 1) / 2
_TAN_FOV = np.tan(np.deg2rad(48))
_FOCAL = (_SIZE / 2) / _TAN_FOV
_SIN, _COS = np.sin(np.deg2rad(24)), np.cos(np.deg2rad(24))
_LANE = 0.43
_STRIP = 0.15
_LANE_CELLS = 5
_FLOOR_LIMIT = 3.0
_RAISED = 0.07
_OBSTACLE_BIN = 0.12
_PIXEL = (np.arange(_SIZE, dtype=np.float32) - _CENTER) / _FOCAL
_LEFT_RAY = -_PIXEL[None, :]
_FORWARD_RAY = _COS - _SIN * _PIXEL[:, None]
_DOWN_RAY = _SIN + _COS * _PIXEL[:, None]
_NEIGHBORS = (
    ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
    ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
    ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None))),
    ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))),
)


@lru_cache(maxsize=4)
def _floor_grid(height):
    near = max(
        0.0,
        height * (_COS - _TAN_FOV * _SIN) / (_SIN + _TAN_FOV * _COS),
        (_LANE / _TAN_FOV - height * _SIN) / _COS,
    )
    strips = max(0, int((_FLOOR_LIMIT - near) / _STRIP))
    floor_depth = np.divide(
        height, _DOWN_RAY, out=np.zeros_like(_DOWN_RAY), where=_DOWN_RAY > 0
    )
    forward = floor_depth * _FORWARD_RAY
    left = floor_depth * _LEFT_RAY
    idx = np.flatnonzero(
        (forward >= near) & (forward < near + strips * _STRIP) & (abs(left) <= _LANE)
    )
    strip = np.minimum(((forward.ravel()[idx // _SIZE] - near) / _STRIP).astype(int), strips - 1)
    lane_cell = np.minimum(
        ((left.ravel()[idx] + _LANE) * (_LANE_CELLS / (2 * _LANE))).astype(int),
        _LANE_CELLS - 1,
    )
    cell = strip * _LANE_CELLS + lane_cell
    expected = np.bincount(cell, minlength=strips * _LANE_CELLS)
    tol = 0.035 + 0.006 * floor_depth.ravel()[idx // _SIZE]
    return float(near), idx, cell, expected, tol


def _floor_support(height, valid, up):
    near, idx, cell, expected, tol = _floor_grid(height)
    residual = np.abs(up.ravel()[idx])
    inlier = valid.ravel()[idx] & (residual <= tol)
    covered = np.bincount(cell[inlier], minlength=expected.size)
    quality = np.bincount(
        cell[inlier], weights=1 - 0.5 * residual[inlier] / tol[inlier], minlength=expected.size
    )
    supported = (expected >= 5) & (covered >= 0.60 * expected)
    strips = supported.reshape(-1, _LANE_CELLS).all(axis=1)
    unsupported = np.flatnonzero(~strips)
    prefix = int(unsupported[0]) if unsupported.size else strips.size
    if not prefix:
        return None, 0.0, 0.0
    end = prefix * _LANE_CELLS
    confidence = np.min(quality[:end] / expected[:end])
    return near, prefix * _STRIP, float(confidence)


def _matched_neighbors(mask, z):
    for a, b in _NEIGHBORS:
        za, zb = z[a], z[b]
        close = abs(za - zb) <= 0.045 + 0.020 * np.minimum(za, zb)
        yield a, b, mask[a] & mask[b] & close


def _obstacle(z, forward, left, raised, goal):
    # The gait oscillates around the travel direction. Measure the lane
    # perpendicular to the visually estimated path, not the optical axis.
    across = left
    if goal:
        x, y = goal
        across = (left*x - forward*y) / np.hypot(x,y)
    mask = raised & (abs(across) <= .39)
    if np.count_nonzero(mask) < 6:
        return None
    neighbors = np.zeros_like(z, dtype=np.uint8)
    for a, b, match in _matched_neighbors(mask, z):
        neighbors[a] += match
        neighbors[b] += match
    core = mask & (neighbors >= 2)
    distances, laterals = forward[core], left[core]
    bins = (distances / _OBSTACLE_BIN).astype(int)
    counts = np.bincount(bins, minlength=2)
    # Try one bin first, then also admit coherent support split by a bin edge.
    pair_counts = counts + np.r_[counts[1:], 0]
    occupied = np.flatnonzero((counts != 0) & (pair_counts >= 6))
    if not occupied.size:
        return None
    start = occupied[0]
    last = start + (counts[start] < 6)
    use = (bins >= start) & (bins <= last)
    samples = distances[use]
    rank = (samples.size - 1) // 5
    near = np.partition(samples, rank)[rank]
    front = abs(samples - near) <= 0.04
    front_f, front_l = samples[front], laterals[use][front]
    # Return a measured location, not a midpoint between separate objects.
    middle = np.median(front_l)
    which = np.argmin(abs(front_l - middle) + abs(front_f - near))
    return float(front_f[which]), float(front_l[which])


def _components(mask, z):
    ids = np.full(mask.shape, -1, dtype=np.int32)
    size = np.count_nonzero(mask)
    ids[mask] = np.arange(size, dtype=np.int32)
    edges = [(ids[a][match], ids[b][match]) for a, b, match in _matched_neighbors(mask, z)]
    a, b = (np.concatenate(parts) for parts in zip(*edges))
    parent = np.arange(size, dtype=np.int32)
    while True:
        u, v = parent[a], parent[b]
        join = u != v
        if not join.any():
            return parent
        np.minimum.at(parent, np.maximum(u[join], v[join]), np.minimum(u[join], v[join]))
        while True:
            roots = parent[parent]
            if np.array_equal(roots, parent):
                break
            parent = roots


def _side_gaps(forward, left, up, goal):
    """Measure both edges perpendicular to the visible path, in metres."""
    if goal is None:
        return None
    x,y = goal
    lateral = (left*x - forward*y) / np.hypot(x,y)
    near = (up>.14) & (forward>.08) & (forward<min(1.4,x-.12)) & (abs(lateral)<.95)
    margins = []
    for sign in (1,-1):
        values = sign*lateral[near & (sign*lateral>.16)]
        if len(values)<24:
            return None
        margins.append(float(np.percentile(values,2)))
    return tuple(margins)


def _goal(rgb, z, forward, left, up, raised):
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    mask = raised & (np.minimum(red, blue) >= 120) & (green <= 125)
    mask &= np.minimum(red, blue) - green >= 65
    mask &= abs(red - blue) <= 95
    if np.count_nonzero(mask) < 12:
        return None
    labels = _components(mask, z)
    y = up[mask]
    counts = np.bincount(labels, minlength=y.size)
    low = np.full(y.size, np.inf, dtype=y.dtype)
    high = np.full(y.size, -np.inf, dtype=y.dtype)
    np.minimum.at(low, labels, y)
    np.maximum.at(high, labels, y)
    lower = np.bincount(labels[y <= low[labels] + 0.05], minlength=y.size)
    upper = np.bincount(labels[y >= high[labels] - 0.05], minlength=y.size)
    upright = (counts >= 12) & (high - low >= 0.14) & (lower >= 3) & (upper >= 3)
    if np.count_nonzero(upright)!=1:
        return None
    best = np.argmax(np.where(upright, counts, 0))
    selected = labels == best
    return float(np.median(forward[mask][selected])), float(np.median(left[mask][selected]))


def observe(rgb, depth, height):
    """Return a single calibrated observation, in metres.

    Inputs: RGB uint8 (192, 192, 3), aligned axial depth uint16 (192, 192)
    in millimetres (0 = missing), and positive camera height above a flat
    reference floor (nominally 1.25 m or 0.54 m). The camera is level in roll
    and pitched 24 degrees down; horizontal and vertical FOV are both 96 degrees.

    goal: (forward, left) of a unique depth-coherent upright magenta
        component, or None. Forward and left are positive ahead and to the left.
    obstacle: (forward, left) near the front of the nearest supported raised
        return in the ±0.39 m marker-aligned lane, or None. A goal in the
        lane is also an obstacle. None does not mean that the lane is clear.
    floor_start: forward distance to the first supported strip, or None
        when the near edge of the observable lane is unsupported.
    floor_support: length of consecutive supported full-width strips starting
        at floor_start, or 0.0. The first unsupported strip ends the run,
        even if floor is visible beyond it. The lookahead is capped at 3 m.
    floor_confidence: 0 to 1, the weakest cell's floor return coverage
        discounted by plane residual, across the supported run. It is 0
        without a run and is not a probability or a guarantee of safe travel.

    Floor nearer than floor_start is unobserved or only partially observed.
    Stopping decisions must account for that blind region, the obstacle
    result, stopping dynamics, and any hazards below the spatial resolution.
    """
    if not isinstance(rgb, np.ndarray) or rgb.shape != (_SIZE, _SIZE, 3) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 NumPy array of shape (192, 192, 3)")
    if not isinstance(depth, np.ndarray) or depth.shape != (_SIZE, _SIZE) or depth.dtype != np.uint16:
        raise ValueError("depth must be a uint16 NumPy array of shape (192, 192)")
    height = float(height)
    if not np.isfinite(height) or height <= 0:
        raise ValueError("height must be a finite, positive value in metres")

    valid = depth != 0
    z = depth.astype(np.float32) * np.float32(0.001)
    forward, left, up = z * _FORWARD_RAY, z * _LEFT_RAY, height - z * _DOWN_RAY
    raised = valid & (forward > 0) & (up >= _RAISED)
    floor_start, floor_support, floor_confidence = _floor_support(height, valid, up)
    goal = _goal(rgb, z, forward, left, up, raised)
    return {
        "goal": goal,
        "margins": _side_gaps(forward,left,up,goal),
        "obstacle": _obstacle(z, forward, left, raised, goal),
        "floor_start": floor_start,
        "floor_support": floor_support,
        "floor_confidence": floor_confidence,
    }
