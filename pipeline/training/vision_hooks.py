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


def _part(value, *, rgb=False, rows=.5):
    def apply(frame, last):
        name = "rgb" if rgb else "depth"
        pixels = getattr(frame, name).copy()
        pixels[:round(rows*len(pixels))] = value
        return replace(frame, **{name:pixels})
    return apply


def _retime(change):
    return lambda frame, last: replace(frame, t=change(frame.t, last.t))


# Each takes the source frame and the last good frame of the same stream.
FAULTS = {
    "black_rgb":lambda frame, last: replace(frame, rgb=np.zeros_like(frame.rgb)),
    "white_rgb":lambda frame, last: replace(frame, rgb=np.full_like(frame.rgb, 255)),
    "half_black_rgb":_part(0, rgb=True),
    "no_depth":lambda frame, last: replace(frame, depth=np.zeros_like(frame.depth)),
    "no_frame":lambda frame, last: None,
    "half_missing_depth":_part(0.),
    "half_nan_depth":_part(np.nan),
    "inf_depth":_part(np.inf, rows=.02),
    "negative_depth":_part(-1., rows=.02),
    "near_depth":_part(.01, rows=.02),
    "far_depth":_part(9., rows=.02),
    "zero_time":_retime(lambda t, last: 0.),
    "repeated_time":_retime(lambda t, last: last),
    "backwards_time":_retime(lambda t, last: last-.05),
    "late_time":_retime(lambda t, last: t-.04),
    "future_time":_retime(lambda t, last: t+5.),
    "nan_time":_retime(lambda t, last: math.nan),
    "frozen_pixels":lambda frame, last: replace(last, t=frame.t),
    "frozen_frame":lambda frame, last: last,
    "shifted_rgb":lambda frame, last: replace(frame, rgb=shift(round(.08*frame.depth.shape[1]), 0)(frame).rgb),
    "wrong_shape":lambda frame, last: replace(frame, rgb=frame.rgb[::2], depth=frame.depth[::2]),
    "wrong_dtype":lambda frame, last: replace(frame, depth=frame.depth.astype(np.float64)),
    "black_and_frozen_time":lambda frame, last: replace(frame, rgb=np.zeros_like(frame.rgb), t=last.t),
}


class CameraFault:
    """Frame hook that breaks one or both streams from the moment ``begins`` first holds.

    ``at`` is ``steps()`` when the first broken frame was delivered. ``once`` breaks a single frame.
    """
    def __init__(self, fault, begins, steps, *, stream="both", once=False):
        self.fault, self.begins, self.steps, self.stream, self.once = FAULTS[fault], begins, steps, stream, once
        self.at = None
        self.last = {}

    def __call__(self, frame):
        size = frame.depth.shape
        stream = "detail" if size[1] > 160 else "tracking"
        last = self.last.get(size)
        if (self.stream not in (stream, "both") or last is None or self.once and self.at is not None
                or self.at is None and not self.begins()):
            self.last[size] = frame
            return frame
        if self.at is None:
            self.at = self.steps()
        return self.fault(frame, last)
