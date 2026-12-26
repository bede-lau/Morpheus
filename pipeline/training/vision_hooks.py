"""Pixel-only substitutions for deterministic policy tests."""
from dataclasses import replace
import math

import numpy as np


def blackout(*, after_s=0.):
    if not math.isfinite(after_s) or after_s < 0:
        raise ValueError("after_s must be finite and nonnegative")
    return lambda frame: None if frame.t >= after_s else frame


def shift(dx_px, dy_px):
    if type(dx_px) is not int or type(dy_px) is not int:
        raise ValueError("Pixel offsets must be integers")

    def apply(frame):
        h, w = frame.depth.shape
        rgb, depth = np.zeros_like(frame.rgb), np.zeros_like(frame.depth)
        x0, x1 = max(0, dx_px), min(w, w+dx_px)
        y0, y1 = max(0, dy_px), min(h, h+dy_px)
        if x0 < x1 and y0 < y1:
            source = np.s_[y0-dy_px:y1-dy_px, x0-dx_px:x1-dx_px]
            rgb[y0:y1, x0:x1], depth[y0:y1, x0:x1] = frame.rgb[source], frame.depth[source]
        return replace(frame, rgb=rgb, depth=depth)

    return apply


def occlude(rect):
    x0, y0, x1, y1 = rect

    def apply(frame):
        rgb, depth = frame.rgb.copy(), frame.depth.copy()
        h, w = depth.shape
        ys, xs = slice(max(0, y0), max(0, min(h, y1))), slice(max(0, x0), max(0, min(w, x1)))
        rgb[ys, xs], depth[ys, xs] = 0, 0
        return replace(frame, rgb=rgb, depth=depth)

    return apply
