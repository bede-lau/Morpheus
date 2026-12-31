"""Blind offline collection of visual nominations from tracked RGB crops.

One collector per camera clip. Only pixels, timestamps, candidate boxes and
local IDs enter. Neither a caption nor this gallery can confirm a name.
"""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .active_view import _centre, _crop, reconstruct


@dataclass(frozen=True)
class Reading:
    box: tuple
    stamp: float
    image: np.ndarray
    detail: bool
    companion: np.ndarray | None = None


def _close(a, b):
    x, y, u, v = a
    p, q, r, s = b
    area = max(0, min(u, r) - max(x, p)) * max(0, min(v, s) - max(y, q))
    return area >= 0.60 * max((u - x) * (v - y), (r - p) * (s - q))


def _read(rgb, box, detail, factor, stamp):
    x, y, u, v = box
    pad = max(2, round(0.08 * max(v - y, u - x)))
    bounds = (
        max(0, x - pad),
        max(0, y - pad),
        min(rgb.shape[1], u + pad),
        min(rgb.shape[0], v + pad),
    )
    original = _crop(rgb, bounds)
    if detail is not None:
        a, b, c, d = (n * factor for n in bounds)
        high = detail[b:d, a:c]
        if min(high.shape[:2]) > min(original.shape[:2]):
            sample = cv2.resize(
                high, original.shape[1::-1], interpolation=cv2.INTER_AREA
            )
            delta = cv2.absdiff(sample, original)
            if delta.mean() < 12 and _centre(delta).mean() < 18:
                return Reading(box, stamp, _crop(detail, (a, b, c, d)), True), original
    return Reading(box, stamp, original, False), original


class InspectionGallery:
    """Keep the best uninterrupted window per track for one later naming pass."""

    def __init__(self, *, limit=512, paired=False):
        if type(limit) is not int or not 1 <= limit <= 512:
            raise ValueError("Expected 1 to 512 objects")
        self.limit = limit
        self.paired = paired
        self.latest = {}
        self.stamp = None
        self.windows = {}
        self.best = {}
        self.stats = Counter()

    def observe(self, stamp, rgb, tracks, *, detail=None):
        if not np.isfinite(stamp) or (self.stamp is not None and stamp <= self.stamp):
            raise ValueError("Inspection timestamps must increase")
        if rgb.ndim != 3 or rgb.dtype != np.uint8 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Expected a nonempty RGB frame")
        h, w = rgb.shape[:2]
        factor = 1
        if detail is not None:
            factor = detail.shape[0] // h if detail.ndim == 3 else 0
            if (
                factor not in (2, 3, 4)
                or detail.shape != (factor * h, factor * w, 3)
                or detail.dtype != np.uint8
            ):
                raise ValueError("Expected a same-pose integer-scale RGB readout")
        counts = Counter(track["id"] for track in tracks)
        previous = (
            self.windows
            if self.stamp is not None and stamp - self.stamp <= 0.15
            else {}
        )
        fresh = {}
        latest = {}
        for row in tracks:
            key = row["id"]
            if (
                key is None
                or counts[key] != 1
                or row.get("partial")
                or row.get("identity_disputed")
                or row.get("vocabulary_conflict")
                or row.get("recognition") != "unknown"
            ):
                continue
            box = tuple(map(int, row["box"]))
            x, y, u, v = box
            if not (0 < x < u < w and 0 < y < v < h and min(u - x, v - y) >= 8):
                continue
            if len(fresh) >= self.limit:
                self.stats["over_capacity"] += 1
                continue
            shot, native = _read(rgb, box, detail, factor, stamp)
            self.stats["detail" if shot.detail else "native"] += 1
            if detail is not None and not shot.detail:
                self.stats["detail_rejected"] += 1
            prior = previous.get(key, ())
            if prior and not _close(box, prior[-1][0]):
                prior = ()
            if prior and key in self.latest:
                latest[key] = self.latest[key]
            fresh[key] = (*prior[-2:], (box, native))
            if len(fresh[key]) < 3:
                continue
            # A high-resolution crop needs independent temporal support
            # from two native frames. Repeated bytes alone never qualify.
            shots = fresh[key]
            if any(not _close(old, box) for old, _ in shots[:-1]):
                continue
            images = [
                cv2.resize(image, native.shape[1::-1], interpolation=cv2.INTER_AREA)
                for _, image in shots
            ]
            if any(
                np.array_equal(images[i], images[j])
                for i, j in ((0, 1), (0, 2), (1, 2))
            ):
                continue
            if any(cv2.absdiff(a, images[-1]).mean() > 26 for a in images[:-1]):
                continue
            companion = None
            if self.paired:
                if not shot.detail:
                    continue
                earlier = latest.get(key)
                latest[key] = shot
                if (
                    earlier is None
                    or stamp - earlier.stamp > 0.15
                    or not _close(earlier.box, box)
                ):
                    continue
                companion = earlier.image
                check = cv2.resize(
                    companion, shot.image.shape[1::-1], interpolation=cv2.INTER_AREA
                )
                if (
                    np.array_equal(check, shot.image)
                    or cv2.absdiff(check, shot.image).mean() > 26
                ):
                    continue
            quality = (shot.detail, min(shot.image.shape[:2]), shot.image.size)
            if key in self.best and self.best[key][0] >= quality:
                continue
            if key not in self.best and len(self.best) >= self.limit:
                self.stats["over_capacity"] += 1
                continue
            # Keep sensor detail intact. Earlier, lower-resolution views
            # supply continuity evidence but cannot invent high frequencies.
            image = shot.image if shot.detail else reconstruct(images)
            self.best[key] = (
                quality,
                Reading(box, stamp, image, shot.detail, companion),
            )
        self.windows = fresh
        self.latest = latest
        self.stamp = stamp

    def take(self):
        result = {k: r for k, (_, r) in self.best.items()}
        self.best.clear()
        self.windows.clear()
        self.latest.clear()
        return result


def nominate(readings, source, encoder, batch):
    """Re-embed the actual inspection sent for captioning in bounded groups."""
    items = list(readings.values())
    for i in range(0, len(items), 24):
        group = items[i : i + 24]
        images = [r.image for r in group]
        paired = [r.companion for r in group if r.companion is not None]
        earlier = iter(encoder.embed(paired)) if paired else None
        for reading, feature in zip(group, encoder.embed(images), strict=True):
            image = reading.image
            h, w = image.shape[:2]
            if reading.companion is None:
                batch.capture(source, feature, image, (0, 0, w, h))
                continue
            # One source gets one vote. The second view checks continuity
            # but cannot count as another independent visual nomination.
            if float(next(earlier) @ feature) >= 0.90:
                batch.capture(
                    source, feature, image, (0, 0, w, h), companion=reading.companion
                )
