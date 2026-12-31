"""Reproject measured RGB-D samples to test shared translations.

A motion proposal shortlists candidate locations. Both directions must explain
the measured surface. An empty patch, tied match or competing copy abstains.
"""

import numpy as np


def _observations(frame):
    pose = np.asarray(frame["world_from_camera"], dtype=float)
    intrinsics = np.asarray(frame["intrinsics"], dtype=float)
    depth, rgb = frame["depth"], frame["rgb"]
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
        or abs(np.linalg.det(intrinsics)) < 1e-12
        or depth.ndim != 2
        or rgb.shape != (*depth.shape, 3)
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected a registered camera exposure")
    return depth, rgb, pose[:3, 3], pose[:3, :3], intrinsics


def _votes(a, b, source, dest, shifts):
    z, rgb, origin, rotation, k = a
    x, y, u, v = np.array([r["box"] for r in source]).T
    grid = (np.arange(14) + 0.5) / 14
    # Sample pixel centres in the same order in both directions. Small
    # regions cannot manufacture extra evidence by repeating one ray.
    xx = np.floor(x[:, None] + (u - x)[:, None] * grid).astype(int)
    yy = np.floor(y[:, None] + (v - y)[:, None] * grid).astype(int)
    width = np.concatenate([np.ones((len(xx), 1), bool), np.diff(xx) > 0], axis=1)
    height = np.concatenate([np.ones((len(yy), 1), bool), np.diff(yy) > 0], axis=1)
    valid = np.repeat(width, 14, axis=1) & np.tile(height, (1, 14))
    xx, yy = np.repeat(xx, 14, axis=1), np.tile(yy, (1, 14))
    pixels = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    depth = z[yy, xx]
    world = (pixels @ np.linalg.inv(k).T @ rotation.T) * np.where(
        np.isfinite(depth), depth, 0
    )[:, :, None] + origin
    anchors = np.asarray([r["position"] for r in source])
    valid &= (
        (depth > 0)
        & np.isfinite(depth)
        & (np.abs(world[:, :, 2] - anchors[:, None, 2]) < 0.012)
    )
    other, colors, eye, axes, sensor = b
    projected = (world + shifts[:, None, :] - eye) @ axes @ sensor.T
    distance = projected[:, :, 2]
    cols, rows = (
        np.rint(projected[:, :, :2] / np.maximum(distance[:, :, None], 0.01))
        .astype(int)
        .transpose(2, 0, 1)
    )
    left, top, right, bottom = np.array([r["box"] for r in dest]).T[:, :, None]
    inside = (
        valid
        & (distance > 0.01)
        & (cols >= left)
        & (cols < right)
        & (rows >= top)
        & (rows < bottom)
    )
    cols[~inside] = rows[~inside] = 0
    delta = np.abs(rgb[yy, xx].astype(np.int16) - colors[rows, cols])
    good = (
        inside & (np.abs(other[rows, cols] - distance) < 0.003) & (delta.max(2) <= 18)
    )
    return good.sum(1) / np.maximum(24, valid.sum(1))


def _measured(row, shape):
    point, box = row.get("position"), row.get("box")
    if point is None or box is None or len(box) != 4 or len(point) != 3:
        return False
    x, y, u, v = box
    return (
        all(isinstance(a, (int, np.integer)) and not isinstance(a, bool) for a in box)
        and 0 <= x < u <= shape[1]
        and 0 <= y < v <= shape[0]
        and np.isfinite(point).all()
    )


def shared_matches(base, current, reference, report, shifts, available):
    if not len(shifts) or not available:
        return {}
    a, b = _observations(base), _observations(current)
    origins = [r for r in reference["regions"] if _measured(r, a[0].shape)]
    targets = [r for r in report["regions"] if _measured(r, b[0].shape)]
    if not origins or not targets:
        return {}
    start = np.array([r["position"] for r in origins])
    end = np.array([r["position"] for r in targets])
    dist = np.full((len(origins), len(targets)), np.inf)
    index = np.zeros(dist.shape, dtype=int)
    for n, shift in enumerate(shifts[:16]):
        delta = start[:, None, :] + shift - end[None, :, :]
        norm = np.einsum("ijk,ijk->ij", delta, delta)
        index[norm < dist] = n
        np.minimum(dist, norm, out=dist)
    # All close alternatives compete, even if currently assigned.
    near = dist <= 0.04**2
    # Only score a pair if it could be proposed or compete in the same
    # row/column. Retain occupied rivals. This skips unrelated background.
    possible = (
        near & np.asarray([r.get("preview_id") in available for r in origins])[:, None]
    )
    possible &= np.asarray([r.get("supplemental_id") is not None for r in targets])[
        None, :
    ]
    left, right = np.nonzero(
        near & (possible.any(1)[:, None] | possible.any(0)[None, :])
    )
    if not len(left) or len(left) > 4096:
        return {}
    scores = np.zeros(dist.shape)
    for offset in range(0, len(left), 128):
        i, j = left[offset : offset + 128], right[offset : offset + 128]
        old, new = [origins[k] for k in i], [targets[k] for k in j]
        delta = shifts[index[i, j]]
        scores[i, j] = np.minimum(
            _votes(a, b, old, new, delta), _votes(b, a, new, old, -delta)
        )
    winners = {}
    for i, j in zip(*np.nonzero(scores >= 0.60), strict=True):
        key = targets[j].get("supplemental_id")
        old = origins[i].get("preview_id")
        if not key or old not in available:
            continue
        if (
            np.count_nonzero(scores[i] >= scores[i, j] - 0.15) != 1
            or np.count_nonzero(scores[:, j] >= scores[i, j] - 0.15) != 1
        ):
            continue
        winners[key] = (old, shifts[index[i, j]])
    return winners
