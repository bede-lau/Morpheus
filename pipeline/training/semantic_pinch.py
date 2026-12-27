"""Pinch proposals from opposing surfaces in the head camera depth cloud."""
import math

import numpy as np


def _slender_pinch(points, support, axes):
    """Center the pads on a narrow silhouette when no single depth slice spans it."""
    projected = points[:, :2] @ axes
    low, middle, high = np.quantile(projected, (.04, .50, .96), axis=0)
    width, length = high - low
    # A thin side view may be wide enough for an antipodal grasp (14 mm)
    # without a single 18 mm slice. Require a well-determined long axis.
    if not .014 <= width < .018 or length < 4 * width:
        return None
    across, along = (projected - middle).T
    # The central contact region needs both edges in projection and actual
    # depth returns within reach of the lower pads. Do not bridge a gap.
    central = np.abs(along) <= .011
    z = support + .017
    if (np.count_nonzero(central & (np.abs(points[:, 2] - z) <= .014)) < 5
            or min(np.count_nonzero(central & (sign * across >= width / 4))
                   for sign in (-1, 1)) < 5):
        return None
    yaw = math.remainder(math.atan2(axes[1, 1], axes[0, 1]), math.pi)
    # The pad center is 11 mm forward of the wrist pivot.
    pivot = axes @ middle - .011 * np.array((math.cos(yaw), math.sin(yaw)))
    return (*map(float, pivot), float(z), float(yaw))


def depth_pinch(points, support):
    points = np.asarray(points)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 24
            or not np.isfinite(points).all() or not np.isfinite(support)):
        return None
    points = points[::max(1, (len(points) + 4095) // 4096)]
    top = float(np.quantile(points[:, 2], .97))
    if top <= support + .017:
        return None
    center = np.median(points[:, :2], axis=0)
    xy = points[:, :2] - center
    _, axes = np.linalg.eigh(np.cov(xy.T))
    short = axes[:, 0]
    yaw0 = math.atan2(-short[0], short[1])
    sites = []
    for offset in range(-3, 3):
        yaw = math.remainder(yaw0 + offset * math.pi / 6, math.pi)
        along = np.array((math.cos(yaw), math.sin(yaw)))
        across = np.array((-along[1], along[0]))
        x, y = xy @ along, xy @ across
        for rise in (.30, .48, .66):
            z = max(support + .017, support + rise * (top - support))
            band = np.abs(points[:, 2] - z) <= .013
            if band.sum() < 24:
                continue
            for depth in np.quantile(x[band], (.30, .50, .70)):
                patch = band & (np.abs(x - depth) <= .034)
                if patch.sum() < 24:
                    continue
                lo, hi = np.quantile(y[patch], (.08, .92))
                width = hi - lo
                if not .018 <= width <= .100:
                    continue
                sides = [patch & (np.abs(y - edge) <= .005) for edge in (lo, hi)]
                if min(side.sum() for side in sides) < 5:
                    continue
                # Pad surfaces need overlap along the tool approach axis; a
                # broad edge on just one side cannot stabilize the pinch.
                near = max(np.quantile(x[side], .15) for side in sides)
                far = min(np.quantile(x[side], .85) for side in sides)
                if far - near < .006:
                    continue
                contact = (near + far) / 2
                lateral = (lo + hi) / 2
                pivot = contact - .011
                palm = (x >= pivot + .048) & (np.abs(y - lateral) < .092) & band
                midpoint = center + pivot * along + lateral * across
                score = ((far - near) - .4 * abs(contact - depth) - .4 * abs(lateral)
                         - .05 * palm.sum() / band.sum() - .004 * abs(math.sin(yaw)))
                sites.append((score, (*map(float, midpoint), float(z), float(yaw))))
    return max(sites)[1] if sites else _slender_pinch(points, support, axes)
