"""Lazy, causal detail readout for an offline RGB stream replay."""

import math
from collections import Counter
from hashlib import sha256
from numbers import Real
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .active_view import ActiveView, _consistent, reconstruct


def read_registered_detail(folder, frame, rgb, box, object_box):
    """Read a single exact exposure for offline comparison; never fall back."""
    x, y, u, v = box
    a, b, c, d = object_box
    if not (type(frame) is int and 0 <= frame and x <= a < c <= u and y <= b < d <= v):
        raise ValueError("Expected an object box within the requested exposure")
    reader = _DetailReader(folder, 0, 1, rgb.shape[:2])
    evidence = reader._read(frame, box, full_digest=True)
    if evidence is None:
        reason = "absent" if reader.stats["missing"] else "invalid_resolution_or_file"
        return None, reason, None
    detail, digest = evidence
    native = rgb[y:v, x:u]
    reduced = cv2.resize(detail, (u - x, v - y), interpolation=cv2.INTER_AREA)
    residual = np.abs(reduced.astype(np.int16) - native)
    core = residual[b - y : d - y, a - x : c - x]
    if (
        not _consistent(detail, native)
        or (residual.max(axis=2) > 27).mean() > 0.10
        or core.mean() > 12
        or (core.max(axis=2) > 27).mean() > 0.10
    ):
        return None, "misregistered", None
    scale = detail.shape[1] // (u - x)
    ys, xs = (
        slice((b - y) * scale, (d - y) * scale),
        slice((a - x) * scale, (c - x) * scale),
    )
    candidates = [
        cv2.resize(native, detail.shape[1::-1], interpolation=kernel)
        for kernel in (
            cv2.INTER_NEAREST,
            cv2.INTER_LINEAR,
            cv2.INTER_CUBIC,
            cv2.INTER_LANCZOS4,
        )
    ]
    candidates.extend(
        np.asarray(Image.fromarray(native).resize(detail.shape[1::-1], kernel))
        for kernel in (Image.Resampling.BICUBIC, Image.Resampling.LANCZOS)
    )
    for scaled in candidates:
        delta = np.abs(scaled[ys, xs].astype(np.int16) - detail[ys, xs])
        if not delta.size or delta.mean() <= 1:
            return None, "no_independent_detail", None
    return detail, "fulfilled", digest


class _DetailReader:
    def __init__(self, folder, start_frame, fps, shape):
        self.folder = Path(folder)
        self.start = start_frame
        self.fps = fps
        self.shape = shape
        self.stats = Counter()

    def _read(self, stamp, box, *, full_digest=False):
        # Timestamps are clip-relative seconds, even when replay starts halfway.
        # Do not substitute a nearby capture: it can belong to a replacement.
        index = round(stamp * self.fps)
        if index < 0 or index / self.fps != stamp:
            return None
        path = self.folder / f"detail-{self.start + index}.png"
        h, w = self.shape
        x, y, u, v = box
        if not 0 <= x < u <= w or not 0 <= y < v <= h:
            return None
        try:
            with Image.open(path, formats=("PNG",)) as image:
                scale = image.width // w
                if (
                    image.mode != "RGB"
                    or scale not in (2, 3, 4)
                    or image.size != (w * scale, h * scale)
                    or image.width * image.height > 12_000_000
                    or max(u - x, v - y) * scale > 1024
                ):
                    return None
                cropped = np.asarray(image.crop(tuple(n * scale for n in box)))
                return (
                    (cropped, sha256(image.tobytes()).hexdigest())
                    if full_digest
                    else cropped
                )
        except FileNotFoundError:
            self.stats["missing"] += 1
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            self.stats["unreadable"] += 1
        return None

    def image(self, exposures, views, fused):
        # Called only by the admitted caption job. Native and detailed crops
        # refer to the same padded box, which may move between exposures.
        details = []
        for (stamp, box), native in zip(exposures, views, strict=True):
            self.stats["requested"] += 1
            extra = self._read(stamp, box)
            if extra is None or not _consistent(extra, native):
                self.stats["rejected"] += 1
                continue
            self.stats["accepted"] += 1
            details.append(extra)
            newest = stamp
        if details:
            candidate = reconstruct(details)
            h, w = candidate.shape[:2]
            nh, nw = views[-1].shape[:2]
            if (
                h > nh
                and w > nw
                and abs(w * nh / (h * nw) - 1) <= 0.15
                and _consistent(candidate, views[-1])
                and _consistent(candidate, fused)
            ):
                self.stats["used"] += 1
                self.stats["multiframe"] += int(
                    len(details) > 1 and not np.array_equal(candidate, details[-1])
                )
                self.stats["past_only"] += int(newest < exposures[-1][0])
                return candidate
        self.stats["fallback"] += 1
        return fused


def make_replay_view(folder, *, start_frame=0, fps=30, shape):
    """Use exact detail-N.png crops, if available, for asynchronous names only.

    shape is the native (height, width). No files are opened until an inspection
    is scored. detail_stats counts requested/accepted crops and used/fallback
    inspections, with multiframe counting blends with real pixel contributions.
    """
    if (
        type(start_frame) is not int
        or start_frame < 0
        or not isinstance(fps, Real)
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or not 0 < fps <= 120
        or not isinstance(shape, (tuple, list))
        or len(shape) != 2
        or any(type(n) is not int or n <= 0 for n in shape)
    ):
        raise ValueError("Expected a valid replay start frame, rate and native shape")
    return ActiveView(replay=_DetailReader(folder, start_frame, fps, tuple(shape)))
