"""Real-time, per-camera object identity without simulator or class inputs.

The first frame discovers objects synchronously. Subsequent frames use local
image templates while a single worker refreshes proposals. Delayed boxes have
no authority until independently located in the current image. All outputs
are observations and must never authorize physical action.
"""

import math
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from numbers import Real

import cv2
import numpy as np

from .detector_worker import DetectorWorker
from .identity_bank import IdentityBank
from .mono_rgb import _valid_frame
from .object_proposals import propose
from .small_regions import (
    background_lock,
    change_window,
    elongated_texture_gone,
    foreground_stats,
    separate_returns,
    small_regions,
    texture_gone,
    trim_shadow,
)
from .temporal_rgb import MAX_GAP, _box_in_frame, _iou

MAX_OBJECTS = 10
MAX_AGE = 1.0
MAX_DELAY = 1.8


def _gray(rgb):
    h, w = rgb.shape[:2]
    scale = min(1.0, 768 / max(w, h))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def _pixels(box, scale, shape):
    return [max(0, min(shape[i % 2], round(x * scale))) for i, x in enumerate(box)]


def _overlap(a, b):
    inner = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return _iou(a, b) > 0.32 or inner > 0.68 * min(
        (r[2] - r[0]) * (r[3] - r[1]) for r in (a, b)
    )


@dataclass
class _Patch:
    box: list
    template: np.ndarray
    seen: float
    missed: int = 0
    inset: tuple | None = None


def _textured_inset(current, core, shade):
    # A dark, textured object can lack a bright specular highlight. A thin
    # shadow may also trail far beyond the object over unchanged background.
    # Require a broad range of tones outside a dominant dark plateau and
    # a contiguous body spanning most of the perpendicular axis.
    tones = np.bincount(current[core])
    if np.count_nonzero(tones >= 2) < 12 or np.ptp(current[core]) < 32:
        return None
    for axis, body, shadow in ((0, core.T, shade.T), (1, core, shade)):
        size, span = body.shape
        rows, cols = np.nonzero(body)
        first, end = int(rows.min()), int(rows.max()) + 1
        if end - first < 8 or np.ptp(cols) + 1 < 0.8 * span:
            continue
        if not body[first:end].any(axis=1).all() or body[first:end].mean() < 0.35:
            continue
        margin = max(first, size - end)
        if margin < max(4, 0.2 * size) or min(first, size - end) > margin / 2:
            continue
        trail = shadow[:first] if first > size - end else shadow[end:]
        if trail.mean() < 0.08 or not trail.any(axis=1).all():
            continue
        inset = [0, 0, 0, 0]
        inset[axis] = max(first - 1, 0)
        inset[axis + 2] = min(end + 1 - size, 0)
        return tuple(inset)
    return None


def _entry_inset(before, current):
    """Find one flat shadow beside a textured arrival on a quiet surface."""
    h, w = current.shape
    if min(h, w) < 8 or max(h, w) > 52 or before.std() > 4:
        return None
    drop = before.astype(np.int16) - current
    dark = drop[drop >= 12]
    if dark.size < 32:
        return None
    level = int(np.bincount(dark).argmax())
    shade = np.abs(drop - level) <= 4
    # The ordinary case needs a highlight independent of the dark plateau.
    core = (np.abs(drop) > 10) & ~shade
    if core.sum() < 32:
        return None
    if shade.sum() < 0.2 * drop.size or drop.min() > -24:
        return _textured_inset(current, core, shade) if shade.sum() >= 32 else None
    y, x = np.nonzero(core)
    for axis, coords, across, size, span in ((0, x, y, w, h), (1, y, x, h, w)):
        if np.ptp(across) + 1 < 0.8 * span:
            continue
        lo, hi = int(coords.min()), size - 1 - int(coords.max())
        margin = max(lo, hi)
        if not max(4, 0.2 * size) <= margin <= 0.55 * size or min(lo, hi) > 2:
            continue
        bands = shade if axis == 1 else shade.T
        wing = bands[:lo] if lo > hi else bands[-hi:]
        if wing.mean() >= 0.4:
            # Keep one boundary pixel for antialiasing and weak edges.
            inset = [0, 0, 0, 0]
            inset[axis if lo > hi else axis + 2] = margin - 1 if lo > hi else 1 - margin
            return tuple(inset)
    return None


def _proposals(gray, scale, regions, stamp, *, continuous=False):
    h, w = gray.shape
    patches = []
    clipped = []
    for r in regions:
        if not _box_in_frame(
            r.get("box"), (round(h / scale) + 1, round(w / scale) + 1)
        ):
            continue
        box = _pixels(r["box"], scale, (w, h))
        x, y, u, v = box
        area = (u - x) * (v - y)
        if continuous and min(x, y, w - u, h - v) < 3:
            # An incomplete region can also generate convincing detections of
            # its parts. Ignore those children, but not an entire work surface.
            if 0.04 * gray.size < area < 0.25 * gray.size:
                clipped.append(box)
            continue
        if (
            min(u - x, v - y) < 8
            or (u - x) * (v - y) > 0.12 * h * w
            or max((u - x) / w, (v - y) / h) > 0.48
        ):
            continue
        template = gray[y:v, x:u]
        if continuous:
            # A large, nearly piecewise-constant region is often a projected
            # shadow. Require internal detail for detector-only proposals.
            detail = cv2.absdiff(template, cv2.GaussianBlur(template, (5, 5), 0))
            if area > 0.04 * gray.size and np.mean(detail < 2) > 0.75:
                continue
            # A flat silhouette on a uniform surface can be detector-sized
            # yet contain only two levels. Motion can still introduce it.
            if area > 0.01 * gray.size and np.mean(detail < 2) > 0.85:
                counts = np.bincount(template.ravel(), minlength=256)
                if np.partition(counts, -2)[-2:].sum() > 0.98 * area:
                    continue
            score = r.get("score")
            if isinstance(score, Real) and score < 0.08 and template.std() < 16:
                continue
        if template.std() >= 4:
            patches.append(_Patch(box, template.copy(), stamp))

    if clipped:
        patches = [
            p
            for p in patches
            if not any(
                p.template.size < (u - x) * (v - y) * 0.5
                and _overlap(p.box, [x, y, u, v])
                for x, y, u, v in clipped
            )
        ]

    def composite(p):
        # The detector may score individual parts above the whole item.
        area = p.template.size
        parts = [
            q.template.size
            for q in patches
            if q.template.size < 0.6 * area and _overlap(p.box, q.box)
        ]
        return len(parts) >= 2 and sum(parts) >= 0.4 * area

    yield from sorted(patches, key=composite, reverse=True)


def _locate(gray, patch, *, wide=False, narrow=False):
    x, y, u, v = patch.box
    h, w = gray.shape
    dh, dw = patch.template.shape
    pad = max(42, int(max(dw, dh) * 0.65))
    left, top, right, bottom = (
        (0, 0, w, h)
        if wide
        else (max(x - pad, 0), max(y - pad, 0), min(u + pad, w), min(v + pad, h))
    )
    search = gray[top:bottom, left:right]
    response = cv2.matchTemplate(search, patch.template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (px, py) = cv2.minMaxLoc(response)
    if score < (0.72 if wide else 0.62):
        # A one-pixel shift of fine print can reverse high-frequency edges.
        # Retry only on a narrow current patch, never on a return or partial
        # view. Keep the full local window to detect duplicate blurred peaks.
        short, long = sorted((dh, dw))
        if (
            not narrow
            or wide
            or patch.missed
            or score < 0.35
            or not (8 <= short <= 20 and 2 * short <= long <= 48)
        ):
            return None
        raw = response
        response = cv2.matchTemplate(
            cv2.GaussianBlur(search, (5, 5), 0),
            cv2.GaussianBlur(patch.template, (5, 5), 0),
            cv2.TM_CCOEFF_NORMED,
        )
        _, score, _, (px, py) = cv2.minMaxLoc(response)
        if (
            score < 0.82
            or raw[py, px] < 0.35
            or max(abs(left + px - x), abs(top + py - y)) > 4
        ):
            return None
    # Do not follow a duplicate just because it has the same peak response.
    response[
        max(0, py - dh // 2) : py + dh // 2 + 1, max(0, px - dw // 2) : px + dw // 2 + 1
    ] = -1
    if score - cv2.minMaxLoc(response)[1] < 0.06:
        return None
    x, y = left + px, top + py
    observed = gray[y : y + dh, x : x + dw]
    if abs(float(observed.mean()) - float(patch.template.mean())) > 42:
        return None
    return [x, y, x + dw, y + dh], score


def _locate_textured(gray, patch, *, wide=False, narrow=False):
    peak = _locate(gray, patch, wide=wide, narrow=narrow)
    if peak and texture_gone(patch.template, gray, peak[0]):
        return None
    return peak


def _active_locations(gray, patches):
    """Search only present patches. Lost patches need the main thread's gap policy."""
    return {i: _locate_textured(gray, patch, narrow=True) for i, patch in patches}


def _arrivals(before, gray, *, rediscover, local_changes=False):
    """Find newly visible textured regions unexplained by small camera translations."""
    # Compare against the range in a small neighbourhood, ignoring ordinary
    # edge shifts. A disappearing object also changes intensity. Require
    # structure to have appeared in the new image.
    kernel = np.ones((15, 15), np.uint8)
    changed = cv2.max(
        cv2.subtract(gray, cv2.dilate(before, kernel)),
        cv2.subtract(cv2.erode(before, kernel), gray),
    )
    mask = cv2.morphologyEx(
        (changed > 24).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    stats = foreground_stats(mask)
    if cv2.countNonZero(mask) > 0.18 * mask.size:
        if not local_changes:
            return
        # A large foreground occluder can move along the edge independently
        # of the rest of the room. Do not discard the entire interior.
        interior = sum(
            n
            for x, y, w, h, n in stats
            if min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) > 2
        )
        if interior > 0.12 * gray.size:
            return
    for x, y, w, h, count in sorted(stats, key=lambda r: -r[4])[:12]:
        if min(w, h) < 8 or w * h > 0.12 * gray.size or count < max(64, w * h * 0.2):
            continue
        roi = np.s_[y : y + h, x : x + w]
        edges = cv2.Canny(gray[roi], 35, 90)
        prior = cv2.Canny(before[roi], 35, 90)
        if not rediscover and (
            count < 0.001 * gray.size
            or min(w, h) < 12
            or x == 0
            or y == 0
            or x + w >= gray.shape[1]
            or y + h >= gray.shape[0]
        ):
            continue
        growth = 1.12 if rediscover else 1.6
        if cv2.countNonZero(edges) < max(10, cv2.countNonZero(prior) * growth):
            continue
        # A moving shadow often remains connected to the object. Trim weak
        # margins only when there is still evidence spanning most of each axis.
        delta = changed[roi]
        dy, dx = np.where(delta > max(36, np.percentile(delta, 95) * 0.4))
        if dx.size and np.ptp(dx) >= 0.6 * w and np.ptp(dy) >= 0.6 * h:
            yield [
                x + int(dx.min()),
                y + int(dy.min()),
                x + int(dx.max()) + 1,
                y + int(dy.max()) + 1,
            ]
        else:
            yield [x, y, x + w, y + h]


def _extent(before, gray, box):
    """Recover low-contrast edges around a small, strongly changed core."""
    x, y, u, v = box
    area = (u - x) * (v - y)
    if area > 0.002 * gray.size:
        return box
    pad = max(u - x, v - y)
    left, top = max(0, x - pad), max(0, y - pad)
    roi = np.s_[top : v + pad, left : u + pad]
    kernel = np.ones((5, 5), np.uint8)
    delta = cv2.max(
        cv2.subtract(gray[roi], cv2.dilate(before[roi], kernel)),
        cv2.subtract(cv2.erode(before[roi], kernel), gray[roi]),
    )
    mask = cv2.morphologyEx(np.uint8(delta > 10), cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    votes = np.bincount(labels[y - top : v - top, x - left : u - left].ravel())[1:]
    if not len(votes) or votes.max() < area * 0.15:
        return box
    a, b, w, h, count = map(int, stats[1 + votes.argmax()])
    outer = [left + a, top + b, left + a + w, top + b + h]
    if 1.3 * area < w * h < 6 * area and count > 0.25 * w * h and _overlap(outer, box):
        return outer
    return box


def _novelty(before, gray):
    """Intensity changes unexplained by a nearby pixel in the prior frame."""
    kernel = np.ones((21, 21), np.uint8)
    return cv2.max(
        cv2.subtract(gray, cv2.dilate(before, kernel)),
        cv2.subtract(cv2.erode(before, kernel), gray),
    )


def _entry_regions(before, gray, *, window=None):
    """Rank overlapping candidates by new visual evidence, discounting soft shadows."""
    from .entry_proposals import entry_boxes

    x, y, u, v = window or (0, 0, gray.shape[1], gray.shape[0])
    if not u:
        return []
    delta = _novelty(before[y:v, x:u], gray[y:v, x:u])
    # Avoid a full phase-correlation pass if no proposal can have enough support.
    if cv2.countNonZero((delta > 35).astype(np.uint8)) < 48:
        return []
    if delta.shape != gray.shape:
        full = np.zeros_like(gray)
        full[y:v, x:u] = delta
        delta = full
    regions = list(_arrivals(before, gray, rediscover=True))
    regions.extend(entry_boxes(before, gray))
    ranked = []
    for x, y, u, v in regions:
        area = (u - x) * (v - y)
        if min(u - x, v - y) < 9 or area > 0.12 * gray.size:
            continue
        change = delta[y:v, x:u]
        support = np.count_nonzero(change > 35)
        strong = np.count_nonzero(change > 70)
        flat_background = before[y:v, x:u].std() < 6 and support > 0.30 * area
        if support < max(48, area * 0.065) or (
            not flat_background and strong < max(12, area * 0.018)
        ):
            continue
        if gray[y:v, x:u].std() < 4:
            continue
        # Reward coverage, but penalize empty margins on shadow-inflated boxes.
        ranked.append(((support + strong) / area**0.35, [x, y, u, v]))

    # A textured fragment can outscore its whole object. Do not let a small
    # contained proposal exclude the surrounding region from the tracker.
    def fragment(box):
        x, y, u, v = box
        return any(
            a <= x
            and b <= y
            and c >= u
            and d >= v
            and (u - x) * (v - y) < 0.48 * (c - a) * (d - b)
            for _, (a, b, c, d) in ranked
        )

    return [box for _, box in sorted(ranked, reverse=True) if not fragment(box)]


class PersistentPerception:
    """Open one stream per camera, with monotonically increasing timestamps in seconds.

    Call close() or use a context manager. A nonpositive refresh is invalid.
    Passing refresh=None runs an initial detector only, for offline comparisons.
    With continuous=True, confirm new IDs over multiple observations and remember
    their appearance for up to a minute within this stream. Reset clears this memory.
    In continuous mode pass swap_encoder=semantic_model.load().embed to
    compare simultaneous returns with local SigLIP 2. The optional callback
    receives RGB crops when a group reappears. The small_objects option
    also primes the encoder during gaps and requires stricter group matching.
    """

    @classmethod
    def realtime(
        cls,
        *,
        refresh=1.0,
        labels=None,
        phrases=None,
        calibrate=True,
        visual_memory=None,
        discovery=None,
        namer=None,
        active_view=None,
        temporal_pairs=False,
        split_returns=False,
        localize_entries=False,
    ):
        """Use phrases for open queries. Set calibrate=False for raw phrase scores."""
        from .fast_embedding import FastEmbedding
        from .object_proposals import compact_detector

        if phrases is not None and labels is not None:
            raise ValueError("Choose phrases or fixed labels")
        detector = compact_detector()
        encoder = FastEmbedding()
        encoder.warmup()
        if phrases is not None:
            from .open_vocabulary import OpenVocabulary

            labels = OpenVocabulary(encoder, phrases, calibrate=calibrate)
        return cls(
            detector,
            refresh=refresh,
            continuous=True,
            swap_encoder=encoder,
            small_objects=True,
            labels=labels,
            visual_memory=visual_memory,
            discovery=discovery,
            namer=namer,
            active_view=active_view,
            temporal_pairs=temporal_pairs,
            split_returns=split_returns,
            localize_entries=localize_entries,
        )

    def __init__(
        self,
        detector=propose,
        *,
        refresh=1.0,
        continuous=False,
        swap_encoder=None,
        small_objects=False,
        labels=None,
        visual_memory=None,
        discovery=None,
        namer=None,
        active_view=None,
        temporal_pairs=False,
        split_returns=False,
        localize_entries=False,
    ):
        if refresh is not None and (not math.isfinite(refresh) or refresh <= 0):
            raise ValueError("Expected a positive refresh interval")
        self.detector = detector
        if swap_encoder is not None and (not continuous or not callable(swap_encoder)):
            raise ValueError(
                "Swap recovery requires continuous mode and a callable encoder"
            )
        if small_objects and swap_encoder is None:
            raise ValueError("Fast small-object recovery requires a swap encoder")
        if temporal_pairs and not small_objects:
            raise ValueError("Temporal pairs require small-object recovery")
        self.temporal_pairs = temporal_pairs
        self.small_objects = small_objects
        if localize_entries and not small_objects:
            raise ValueError("Entry localization requires small-object recovery")
        self.localize_entries = localize_entries
        if split_returns and not small_objects:
            raise ValueError("Splitting joined returns requires small-object recovery")
        self.split_returns = split_returns
        self.ranking = None
        if labels is not None:
            if not small_objects:
                raise ValueError("Label ranking requires the realtime encoder")
            from .fast_embedding import CropRanking

            self.ranking = CropRanking(
                swap_encoder, labels, visual_memory=visual_memory, discovery=discovery
            )
        self.temporal_names = None
        self.discovery = discovery
        if visual_memory is not None or discovery is not None:
            from .temporal_names import TemporalNames

            if self.ranking is None or self.ranking.vocabulary is None:
                raise ValueError("Visual memory requires open phrases")
            self.temporal_names = TemporalNames(visual_memory, discovery)
        self.live_names = None
        self.active_view = active_view
        if active_view is not None and namer is None:
            raise ValueError("Active inspection requires asynchronous naming")
        if namer is not None:
            from .async_naming import LiveNames

            if self.temporal_names is None:
                raise ValueError("Async naming requires vocabulary discovery")
            self.live_names = LiveNames(namer, discovery, self.ranking.vocabulary)
        self.swap_encoder = swap_encoder
        self.bank = IdentityBank()
        self.memory = None
        if continuous:
            from .instance_memory import InstanceMemory

            self.memory = InstanceMemory()
        self.worker = DetectorWorker(detector) if refresh is not None else None
        self.refresh = refresh
        self.closed = False
        self._pending_group = None
        self._pool = (
            # Let CPU tracking proceed during a tentative gallery lookup.
            # FastEmbedding serializes GPU work through its own lock.
            ThreadPoolExecutor(
                max_workers=2 if self.temporal_names is not None else 1,
                thread_name_prefix="crop-prefetch",
            )
            if self.ranking is not None
            else None
        )
        self.reset()

    def confirm_name(self, identity, timestamp, label):
        """Save a user-verified name for a current, stable observation only."""
        if self.closed or self.temporal_names is None:
            raise RuntimeError("Requires a camera with visual memory")
        return self.temporal_names.confirm(identity, timestamp, label)

    def extend_vocabulary(self, phrases):
        """Encode new queries between frames. Existing IDs and features stay live."""
        if self.closed or self.ranking is None or self.ranking.vocabulary is None:
            raise RuntimeError("Requires an open camera initialized with phrases")
        self.ranking.vocabulary.extend(phrases)

    def reset(self, *, discard=False):
        if self._pending_group is not None:
            wait([self._pending_group])
            self._pending_group = None
        if self.worker:
            self.worker.reset()
        self.bank.reset()
        if self.memory is not None:
            self.memory.reset()
            from .background_filter import BackgroundFilter
            from .partial_views import PartialViews
            from .swap_recovery import SwapRecovery

            self.views = PartialViews()
            self.background = BackgroundFilter()
            self.reservations = None
            if self.temporal_pairs:
                from .earlier_views import EarlierViews
                from .return_reservations import ReturnReservations
                from .temporal_pairs import TemporalPairs

                self.reservations = ReturnReservations(earlier=EarlierViews())
                self.swaps = TemporalPairs(self.swap_encoder)
            else:
                self.swaps = SwapRecovery(self.swap_encoder, strict=self.small_objects)
        self.matches = []
        self.arrived = []
        self.visible_parts = []
        self.unclaimed = []
        self.scale = None
        self.patches = []
        self.previous = None
        self.last = self.submitted = self.shape = None
        # A failed speculative batch may raise. Clear prior identities first.
        if self.temporal_names is not None:
            self.temporal_names.clear()
        if self.live_names is not None:
            self.live_names.clear()
        if self.active_view is not None:
            self.active_view.clear()
        if self.ranking is not None:
            self.ranking.clear(discard=discard)

    def close(self):
        if self.worker:
            self.worker.close()
        if self._pool:
            self._pool.shutdown(wait=True)
        self.closed = True
        self.reset(discard=True)
        if self.discovery is not None:
            self.discovery.flush()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _collect_group(self):
        if self._pending_group is not None and self._pending_group.done():
            self._pending_group.result()
            self._pending_group = None

    def update(self, rgb, timestamp):
        if self.closed:
            raise RuntimeError("Closed camera")
        if (
            not _valid_frame(rgb)
            or isinstance(timestamp, bool)
            or not isinstance(timestamp, Real)
            or not math.isfinite(timestamp)
            or timestamp < 0
            or (self.last is not None and timestamp <= self.last)
        ):
            self.reset()
            return {"status": "invalid", "tracks": [], "refresh": "reset"}
        if self.last is not None and (
            rgb.shape != self.shape or timestamp - self.last > MAX_GAP
        ):
            self.reset()
        try:
            before = self.previous
            self._collect_group()
            had_group = self.ranking is not None and bool(self.swaps.missing)
            if self.temporal_pairs and self.memory is not None:
                self.arrival_group = frozenset()
                earlier_veto = {
                    key
                    for key, until in self.swaps.rejected.items()
                    if until >= timestamp
                }
            result = self._update(rgb, float(timestamp))
            if self.memory is not None:
                matches = self.matches
                if self.small_objects and len(self.arrived) >= 2:
                    # Staggered losses can leave an unrelated orphan outside
                    # the last co-visible group. Require matching evidence for
                    # any absent track before it can claim a different object.
                    linked = {i: b for i, b in matches}
                    if self.temporal_pairs:
                        linked.update(
                            self.reservations.earlier.prepare(
                                rgb,
                                timestamp,
                                self.memory.instances,
                                result["tracks"],
                                self.arrived,
                                matches,
                                self.swaps.rejected,
                                earlier_veto,
                                {v.identity for v in self.visible_parts if v.partial},
                                lambda identity, box: self.views.accepts(
                                    identity,
                                    self.previous,
                                    _pixels(box, self.scale, self.previous.shape[::-1]),
                                ),
                                group=self.arrival_group,
                            )
                        )
                    for item in self.memory.instances:
                        if item.seen < self.memory.last and item.identity not in linked:
                            # A plausible return near the previous box only
                            # supports that location, never a rival elsewhere.
                            linked[item.identity] = item.box
                else:
                    linked = {}
                self.visible_parts = [
                    v
                    for v in self.visible_parts
                    if v.identity not in self.swaps.rejected
                    and not any(
                        v.identity == i
                        or _iou(_pixels(v.box, 1 / self.scale, rgb.shape[1::-1]), b)
                        > 0.32
                        for i, b in matches
                    )
                ]
                # A recovered display track can persist while a different
                # local patch crosses its old position. Current visibility
                # must veto writing that other patch under the same ID.
                visible_claims = {
                    v.identity: v.box
                    for v in self.visible_parts
                    if self.temporal_pairs and v.recovered
                }
                result["tracks"] = self.memory.update(
                    rgb,
                    float(timestamp),
                    result["tracks"],
                    verified_local=True,
                    fast_confirmation=self.small_objects,
                    unclaimed=self.unclaimed,
                    returns=(self.reservations, matches, self.swaps.rejected)
                    if self.reservations is not None
                    else None,
                    accepts=lambda identity, box: (
                        identity not in self.swaps.rejected
                        and (
                            identity not in linked or _iou(linked[identity], box) > 0.5
                        )
                        and (
                            identity not in visible_claims
                            or _overlap(
                                visible_claims[identity],
                                _pixels(box, self.scale, self.previous.shape[::-1]),
                            )
                        )
                        and self.views.accepts(
                            identity,
                            self.previous,
                            _pixels(box, self.scale, self.previous.shape[::-1]),
                        )
                    ),
                )
                recovered = self.swaps.restore(matches, result["tracks"])
                result["tracks"] = self.views.finish(
                    self.previous,
                    timestamp,
                    self.scale,
                    rgb.shape[1::-1],
                    result["tracks"],
                    self.visible_parts,
                    _pixels,
                    _overlap,
                    MAX_OBJECTS,
                    before,
                    self.unclaimed + recovered,
                )
                if self.temporal_pairs:
                    self.reservations.earlier.costs.clear()
                    self.reservations.earlier.finish(
                        timestamp,
                        self.memory.instances,
                        result["tracks"],
                        {v.identity for v in self.visible_parts if v.partial},
                    )
                self.swaps.remember(
                    rgb,
                    timestamp,
                    result["tracks"],
                    {v.identity for v in self.visible_parts if v.partial},
                )
                if self.ranking is not None:
                    # An earlier batch may have finished during tracking. Check
                    # before submitting this frame's work, never wait on it.
                    self._collect_group()
                    # Lost crops are private copies. The worker only warms
                    # the thread-safe embedding cache and never touches IDs.
                    # Overlap its GPU work with the next frame's CPU search.
                    if (
                        self.swaps.since == timestamp
                        and self._pending_group is None
                        and 2 <= len(self.swaps.missing) <= 6
                    ):
                        self._pending_group = self._pool.submit(
                            self.swap_encoder,
                            self.swaps.prefetch_crops()
                            if self.temporal_pairs
                            else list(self.swaps.missing.values()),
                        )
                        self.swaps.prefetched = True
                    # Rank while the local identity is being confirmed. Never
                    # publish an unconfirmed ID or feed names into the tracker.
                    tentative = (
                        x
                        for x in self.memory.instances
                        if x.seen == timestamp
                        and x.observations == 1
                        and self.swaps.since != timestamp
                        and not (
                            x.identity in self.views.views
                            and self.views.views[x.identity].partial
                        )
                    )
                    # Don't queue another GPU pass on the same frame as
                    # encoding the lost group. Pending IDs remain visible.
                    self.ranking.annotate(
                        rgb,
                        result["tracks"],
                        tentative,
                        defer=self._pending_group is not None and not self.arrived,
                        group=had_group and len(self.arrived) >= 2,
                        pool=self._pool,
                        observations={
                            item.identity: item
                            for item in self.memory.instances
                            if item.seen == timestamp and item.views
                        },
                    )
                    if self.temporal_names is not None:
                        self.temporal_names.update(
                            self.ranking,
                            self.memory.instances,
                            result["tracks"],
                            timestamp,
                            rgb,
                        )
                        if self.live_names is not None:
                            if self.active_view is not None:
                                self.active_view.update(
                                    rgb,
                                    timestamp,
                                    result["tracks"],
                                    self.temporal_names,
                                )
                            self.live_names.update(
                                rgb,
                                timestamp,
                                result["tracks"],
                                self.temporal_names,
                                self.ranking.vocabulary,
                                self.active_view,
                            )
                    if self.worker and timestamp - self.submitted >= self.refresh:
                        self.worker.submit(rgb, timestamp)
                        self.submitted = timestamp
            if self.localize_entries:
                # Crop only the published observation. Tracking, ID matching
                # and naming keep the exact same pixels as the control.
                # A shadow margin can change between poses. Preserve the
                # original matching windows for the registered room writer.
                result["mapping_boxes"] = [tuple(t["box"]) for t in result["tracks"]]
                bounds = rgb.shape[1::-1]
                localized = {}
                for patch in self.patches:
                    if patch.inset and not patch.missed:
                        box = _pixels(patch.box, 1 / self.scale, bounds)
                        core = [
                            v + d for v, d in zip(patch.box, patch.inset, strict=True)
                        ]
                        localized[tuple(box)] = _pixels(core, 1 / self.scale, bounds)
                if localized:
                    result["tracks"] = [
                        {**t, "box": localized.get(tuple(t["box"]), t["box"])}
                        for t in result["tracks"]
                    ]
            return result
        except Exception:
            self.reset(discard=True)
            raise

    def _update(self, rgb, stamp):
        gray, scale = _gray(rgb)
        locate = _locate_textured if self.small_objects else _locate
        window = (
            change_window(self.previous, gray)
            if self.small_objects and self.previous is not None
            else None
        )
        active_search = entry_search = None
        available = self._pool is not None and self._pending_group is None
        # A large camera motion can trigger full-frame phase correlation. When
        # no track was missing, no patch can be a recovery or have >1 misses
        # this frame. The arrival test is therefore independent of tracking.
        if (
            available
            and window is not None
            and (window[2] - window[0]) * (window[3] - window[1]) > gray.size // 4
            and not any(p.missed for p in self.patches)
        ):
            entry_search = self._pool.submit(
                _entry_regions, self.previous, gray, window=window
            )
        if available and (self.views.views or self.temporal_names) and self.patches:
            present = [
                (i, p)
                for i, p in enumerate(self.patches)
                if not p.missed and stamp - p.seen <= MAX_AGE
            ]
            if present:
                active_search = self._pool.submit(_active_locations, gray, present)
        if self.memory is not None:
            self.scale = scale
            self.visible_parts = self.views.recover(
                gray, stamp, locate, _Patch, _overlap
            )
            if self.small_objects:
                self.visible_parts = [
                    v
                    for v in self.visible_parts
                    if not texture_gone(v.patch, gray, v.box)
                ]
        # Search for small arrivals while the worker looks for current patches.
        # The same worker may still be estimating camera motion. If it has not
        # started on the patches yet, take them back and search them inline.
        small = (
            small_regions(self.previous, gray, window=window)
            if window is not None
            else []
        )
        locations = {}
        if active_search is not None and (
            entry_search is None or not active_search.cancel()
        ):
            locations = active_search.result()
        fresh = []
        refresh = "none"
        if self.last is None:
            refresh = "initial"
            fresh = list(
                _proposals(
                    gray,
                    scale,
                    self.detector(rgb),
                    stamp,
                    continuous=self.memory is not None,
                )
            )
            self.submitted = stamp
        elif self.worker:
            result = self.worker.poll()
            if result is not None:
                when, source, regions = result
                refresh = "stale"
                if source.shape == rgb.shape and 0 <= stamp - when <= MAX_DELAY:
                    refresh = "checked"
                    old, _ = _gray(source)
                    for p in _proposals(
                        old, scale, regions, when, continuous=self.memory is not None
                    ):
                        if self.memory is not None and any(
                            not q.missed and _iou(q.box, p.box) > 0.65
                            for q in self.patches
                        ):
                            continue
                        peak = _locate(gray, p, wide=True)
                        # A delayed detector crop may contain a shadow or
                        # backdrop that outlives the item. Require a strong
                        # match before letting it create an independent track.
                        if peak and (self.memory is None or peak[1] >= 0.88):
                            fresh.append(_Patch(peak[0], p.template, stamp))
            if self.ranking is None and stamp - self.submitted >= self.refresh:
                self.worker.submit(rgb, stamp)
                self.submitted = stamp
        candidates = []
        slow = []
        recovered = []
        lost = []
        changed = None
        for index, p in enumerate(self.patches):
            # Keep a template for the same short gap that the local bank
            # can bridge. Longer absences are handled by appearance alone.
            if stamp - p.seen > MAX_AGE or p.missed > 8:
                continue
            wide = p.missed > 0
            if self.memory is not None and (
                p.missed >= 2
                or (p.missed and self.small_objects and self.swaps.missing)
            ):
                # Share one cheap change check across missing objects. Keep
                # their templates ready for a return instead of scanning every
                # location repeatedly on an unchanged background.
                if changed is None:
                    delta = _novelty(self.previous, gray)
                    changed = cv2.countNonZero((delta > 20).astype(np.uint8)) >= 24
                # A gradual reveal may not change enough pixels for a broad
                # search. Still check nearby with the same recovery threshold.
                wide = changed and not (self.small_objects and self.swaps.missing)
            if index in locations:
                peak = locations[index]
            elif self.small_objects:
                peak = _locate_textured(gray, p, wide=wide, narrow=True)
            else:
                peak = _locate(gray, p, wide=wide)
            if (
                self.temporal_pairs
                and peak
                and (
                    elongated_texture_gone(p.template, gray, peak[0])
                    or background_lock(p.template, gray, peak[0])
                )
            ):
                peak = None
            if peak is None or (p.missed and peak[1] < 0.72):
                p.missed += 1
                lost.append(p)
            else:
                target = recovered if p.missed else candidates
                template = p.template
                if not p.missed and peak[1] > 0.83:
                    # Absorb gradual perspective changes only on confident matches.
                    x, y, u, v = peak[0]
                    template = cv2.addWeighted(
                        template, 0.55, gray[y:v, x:u], 0.45, 0.0
                    )
                tracked = _Patch(peak[0], template, stamp)
                if not p.missed and peak[1] > 0.83:
                    tracked.inset = p.inset
                target.append((peak[1], tracked))
                if not p.missed and math.dist(p.box[:2], peak[0][:2]) < 10:
                    slow.append(tracked)
        arrivals = []
        if self.previous is not None:
            # A completely new object can enter even with every track healthy.
            rediscover = bool(recovered) or any(p.missed > 1 for p in lost)
            # The wider change detector can split a returning object into
            # fragments. While reacquiring, preserve whole local candidates.
            if entry_search is not None:
                regions = entry_search.result()
            elif self.memory is not None and not rediscover:
                regions = _entry_regions(self.previous, gray, window=window)
            else:
                regions = _arrivals(
                    self.previous,
                    gray,
                    rediscover=rediscover,
                    local_changes=self.small_objects,
                )
            if self.small_objects:
                regions = list(regions)
                for b in small:
                    # Keep existing boxes unless the original is only a fragment.
                    if any(
                        (b[2] - b[0]) * (b[3] - b[1]) < 0.2 * (u - x) * (v - y)
                        and _overlap(b, [x - 6, y - 6, u + 6, v + 6])
                        for x, y, u, v in regions
                    ):
                        continue
                    first = next((a for a in regions if _overlap(b, a)), None)
                    if first is None or (first[2] - first[0]) * (
                        first[3] - first[1]
                    ) < 0.6 * (b[2] - b[0]) * (b[3] - b[1]):
                        regions.insert(0, b)
            for box in regions:
                if self.swap_encoder is not None and box not in small:
                    box = _extent(self.previous, gray, box)
                if self.small_objects:
                    box = trim_shadow(self.previous, gray, box)
                x, y, u, v = box
                # A departure can uncover a small piece of the backdrop. Do
                # not start a new template on a fragment of a just-lost item.
                if self.memory is not None and any(
                    p.missed == 1
                    and (u - x) * (v - y) < 0.08 * p.template.size
                    and _overlap(box, p.box)
                    for p in lost
                ):
                    continue
                if (
                    self.memory is not None
                    and min(x, y, gray.shape[1] - u, gray.shape[0] - v) < 3
                ):
                    # Camera motion uncovers strips at the frame boundary.
                    # Wait for a complete crop before starting another track.
                    continue
                entry = _Patch(box, gray[y:v, x:u].copy(), stamp)
                if self.localize_entries:
                    entry.inset = _entry_inset(self.previous[y:v, x:u], entry.template)
                arrivals.append(entry)
        # When a template reappears at a different scale, its peak can be
        # just one fragment of the newly visible object. Prefer the full region.
        continuing = [p for _, p in sorted(candidates, key=lambda item: -item[0])]
        returning = [p for _, p in sorted(recovered, key=lambda item: -item[0])]
        if self.small_objects and self.swaps.missing and arrivals:
            # An old template can match the background line running through
            # a new arrival. Do not submit overlapping evidence twice.
            returning = [
                p
                for p in returning
                if max(p.template.shape) > 48
                or not any(_iou(p.box, a.box) > 0.2 for a in arrivals)
            ]
        if self.memory is not None:
            # A static, larger detector box (e.g. the arm) must not hide an
            # independently arriving foreground item inside its footprint.
            foreground = [
                p
                for p in arrivals
                if any(
                    p.template.size < 0.55 * q.template.size and _overlap(p.box, q.box)
                    for q in slow + fresh
                )
            ]
            continuing = foreground + continuing
        active = []
        for patch in continuing + fresh + arrivals + returning:
            if len(active) < MAX_OBJECTS and not any(
                _overlap(patch.box, a.box) for a in active
            ):
                active.append(patch)
        if self.memory is not None:
            keep = self.background.update(gray, [p.box for p in active])
            active = [p for p, ok in zip(active, keep, strict=True) if ok]
            if (
                self.split_returns
                and self.previous is not None
                and 2 <= len(self.swaps.missing) <= 6
                and len(active) + 1 == len(self.swaps.missing)
                and self.swaps.since is not None
                and stamp - self.swaps.since <= 30
            ):
                # A group with one missing region can contain a joined pair.
                # Do not choose arbitrarily between competing splits.
                split = None
                for i, patch in enumerate(active):
                    if not any(patch is p for p in arrivals):
                        continue
                    pair = separate_returns(
                        self.previous,
                        gray,
                        patch.box,
                        self.swaps.missing.values(),
                        scale,
                    )
                    if pair is None:
                        continue
                    if split is not None:
                        split = None
                        break
                    split = i, pair
                if split is not None:
                    i, pair = split
                    parts = [
                        _Patch(b, gray[b[1] : b[3], b[0] : b[2]].copy(), stamp)
                        for b in pair
                    ]
                    active[i : i + 1] = parts
                    arrivals.extend(parts)
        self.patches = (active + lost)[:MAX_OBJECTS]
        if self.memory is not None and self.visible_parts:
            active = [
                p
                for p in active
                if not any(
                    v.partial and _overlap(p.box, v.box) for v in self.visible_parts
                )
            ]
        boxes = [_pixels(p.box, 1 / scale, rgb.shape[1::-1]) for p in active]
        if self.memory is not None:
            new_patches = {id(p) for p in arrivals + returning + fresh}
            self.arrived = [
                box
                for box, p in zip(boxes, active, strict=True)
                if id(p) in new_patches
            ]
            if self.temporal_pairs and self.swaps.pair and len(self.arrived) >= 2:
                self.swaps.check_witness(
                    [
                        box
                        for box, p in zip(boxes, active, strict=True)
                        if id(p) not in new_patches
                    ],
                    self.visible_parts,
                    self.memory.instances,
                    self.last,
                )
            group = set(self.swaps.missing)
            if self.temporal_pairs and self.swaps.pair:
                self.arrival_group = frozenset(group)
            self.matches = self.swaps.match(
                rgb, stamp, self.arrived, {i.identity for i in self.memory.instances}
            )
            if (
                self.small_objects
                and len(group) >= 2
                and len(self.arrived) >= 2
                and not self.matches
                and group.issubset(self.swaps.rejected)
            ):
                # Once every departed ID is vetoed, its short-term motion
                # hypotheses should not keep new objects ambiguous for 8
                # frames. Gallery vetoes and the monotonic ID counters stay.
                if len(boxes) == len(self.arrived) and not self.visible_parts:
                    self.bank.reset()
                    self.patches = active
                else:
                    self.bank.retire_missing(
                        {i.local for i in self.memory.instances if i.identity in group}
                    )
        identities = self.bank.update(
            rgb, stamp, boxes, separated=self.memory is not None
        )
        self.unclaimed = [
            b for b, i in zip(boxes, identities, strict=True) if i is None
        ]
        self.last, self.shape = stamp, rgb.shape
        self.previous = gray
        return {
            "status": "ok",
            "refresh": refresh,
            "tracks": [
                {"id": i, "box": b}
                for i, b in zip(identities, boxes, strict=True)
                if i is not None
            ],
        }
