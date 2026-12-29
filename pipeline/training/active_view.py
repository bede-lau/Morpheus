"""Active, bounded RGB re-inspection. Never changes track or identity scores."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np


def inspect_intrinsics(intrinsics, box, shape, *, max_zoom=4.0):
    """A new virtual lens centred on the requested region with room for context."""
    h, w = shape
    x, y, u, v = box
    if not 0 <= x < u <= w or not 0 <= y < v <= h:
        raise ValueError("Inspection box outside sensor")
    if not 1 <= max_zoom <= 4:
        raise ValueError("Expected 1x to 4x optical zoom")
    scale = min(max_zoom, max(1.0, 0.55 * min(w / (u - x), h / (v - y))))
    transform = np.array(
        [
            [scale, 0, (w - 1) / 2 - scale * (x + u - 1) / 2],
            [0, scale, (h - 1) / 2 - scale * (y + v - 1) / 2],
            [0, 0, 1.0],
        ]
    )
    return transform @ intrinsics


def _centre(array):
    h, w = array.shape[:2]
    return array[h // 3 : h - h // 3, w // 3 : w - w // 3]


def compare_zoom(rgb, depth, zoom, zoom_depth, k, zoom_k, request):
    """Check a same-pose optical revisit without forcing a match or filling depth holes."""
    x, y, u, v = request["box"]
    h, w = zoom.shape[:2]
    warp = zoom_k @ np.linalg.inv(k)
    a, b, _ = warp @ [x, y, 1]
    c, d, _ = warp @ [u, v, 1]
    a, b, c, d = map(int, np.clip(np.rint([a, b, c, d]), 0, [w, h, w, h]))
    if a >= c or b >= d:
        raise ValueError("Zoom missed requested region")
    # Project pixel centres. Invalid splat rays do not provide black colour evidence.
    ys, xs = np.mgrid[y:v, x:u]
    coords = np.stack((xs, ys, np.ones_like(xs)), axis=-1) @ warp.T
    px, py = np.rint(coords[..., :2]).astype(int).transpose(2, 0, 1)
    if (px < 0).any() or (py < 0).any() or (px >= w).any() or (py >= h).any():
        raise ValueError("Inspection extends beyond the sensor")
    before = depth[y:v, x:u]
    after = zoom_depth[py, px]
    valid = np.isfinite(before) & np.isfinite(after) & (before > 0) & (after > 0)
    delta = cv2.absdiff(zoom[py, px], rgb[y:v, x:u])
    error = float(delta[valid].mean()) if valid.any() else None
    centre_valid = _centre(valid)
    centre_error = (
        float(_centre(delta)[centre_valid].mean()) if centre_valid.any() else None
    )
    overlap = float(
        np.count_nonzero(np.abs(before[valid] - after[valid]) < 0.04) / before.size
    )
    return {
        "requested_id": request["id"],
        "box": (a, b, c, d),
        "rgb_mae": error,
        "depth_agreement": overlap,
        "centre_mae": centre_error,
        "consistent_region": error is not None
        and error < 18
        and overlap > 0.70
        and centre_error is not None
        and centre_error < 25
        and float(centre_valid.mean()) > 0.6,
    }


def _crop(image, box):
    x, y, u, v = box
    region = image[y:v, x:u]
    if max(region.shape[:2]) > 192:
        scale = 192 / max(region.shape[:2])
        return cv2.resize(
            region,
            tuple(max(1, round(n * scale)) for n in region.shape[1::-1]),
            interpolation=cv2.INTER_AREA,
        )
    return region.copy()


def reconstruct(views):
    """Align up to four earlier crops to the latest. Never synthesize unseen pixels."""
    ref = views[-1]
    h, w = ref.shape[:2]
    if min(h, w) < 8 or len(views) == 1:
        return ref.copy()
    gray = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    total = ref.astype(np.float32)
    count = np.ones((h, w, 1), np.float32)
    for old in views[-5:-1]:
        oh, ow = old.shape[:2]
        if abs(ow * h / (oh * w) - 1) > 0.15:
            continue
        image = cv2.resize(old, (w, h), interpolation=cv2.INTER_LINEAR)
        source = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # Reject shifts with weak support or an implausibly large displacement.
        shift, strength = cv2.phaseCorrelate(source, gray)
        if not (
            strength > 0.20 and abs(shift[0]) <= w * 0.12 and abs(shift[1]) <= h * 0.12
        ):
            continue
        dx, dy = (0 if abs(s) < 0.25 else s for s in shift)
        warp = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned = cv2.warpAffine(image, warp, (w, h), borderMode=cv2.BORDER_REPLICATE)
        error = np.max(np.abs(aligned.astype(np.int16) - ref), axis=-1)
        if np.median(error) > 22:
            continue
        # At disocclusions or changing boundaries keep only the current pixel.
        weight = (error < 38)[..., None]
        total += aligned * weight
        count += weight
    return np.rint(total / count).astype(np.uint8)


def _consistent(extra, native):
    check = cv2.resize(extra, native.shape[1::-1], interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(check, native)
    return delta.mean() < 12 and _centre(delta).mean() < 18


@dataclass(frozen=True)
class Inspection:
    stamp: float
    box: tuple
    views: tuple
    read_region: object
    replay: object = None
    exposures: tuple = ()

    def image(self):
        # Optional same-exposure readout from a higher resolution RGB sensor.
        # Executed by the caption worker. Never move a simulated or physical joint.
        fused = reconstruct(self.views)
        if self.replay is not None:
            return self.replay.image(self.exposures, self.views, fused)
        if self.read_region is not None:
            extra = self.read_region(self.stamp, self.box)
            if (
                extra is not None
                and extra.dtype == np.uint8
                and extra.ndim == 3
                and extra.shape[2] == 3
                and min(extra.shape[:2]) > min(fused.shape[:2])
                and max(extra.shape[:2]) <= 1024
                and _consistent(extra, fused)
            ):
                return extra
        return fused


class ActiveView:
    """Request a closer look at a stable unknown. Persist no pixels across gaps."""

    def __init__(self, read_region=None, *, replay=None):
        if read_region is not None and replay is not None:
            raise ValueError("Choose a live sensor or replay detail")
        self.read_region = read_region
        self.replay = replay
        self.detail_stats = replay.stats if replay is not None else None
        self.clear()

    def clear(self):
        self.history = {}
        self.stamp = None

    def update(self, rgb, stamp, tracks, temporal):
        old = (
            self.history
            if self.stamp is not None and 0 < stamp - self.stamp <= 0.15
            else {}
        )
        self.history = {}
        self.stamp = stamp
        if self.replay is not None and self.replay.shape != rgb.shape[:2]:
            return
        counts = Counter(t["id"] for t in tracks)
        for track in tracks:
            key = track["id"]
            evidence = temporal.confirmable.get(key)
            if (
                not evidence
                or track.get("recognition") != "unknown"
                or track.get("vocabulary_conflict")
                or counts[key] != 1
                or track.get("partial")
                or track.get("identity_disputed")
                or not temporal._stable(*evidence)
            ):
                continue
            x, y, u, v = map(int, track["box"])
            if min(u - x, v - y) < 8:
                continue
            pad = max(2, int(0.08 * max(u - x, v - y)))
            box = (
                max(0, x - pad),
                max(0, y - pad),
                min(u + pad, rgb.shape[1]),
                min(v + pad, rgb.shape[0]),
            )
            state, prior = old.get(key, (None, None))
            same = prior is not None and state is evidence[0]
            previous = prior.views[-4:] if same else ()
            exposures = ()
            if self.replay is not None:
                # Metadata only. The caption worker reads pixels after admission.
                exposures = (prior.exposures[-4:] if same else ()) + ((stamp, box),)
            self.history[key] = (
                evidence[0],
                Inspection(
                    stamp,
                    box,
                    previous + (_crop(rgb, box),),
                    self.read_region,
                    self.replay,
                    exposures,
                ),
            )

    def request(self, key):
        return self.history[key][1] if key in self.history else None
