"""Additional RGB evidence for a pair that disappears while other tracks remain."""

from collections import deque
from numbers import Real

import cv2
import numpy as np

from .instance_memory import REID_COST, appearance, distance
from .return_reservations import VerifiedReturns
from .swap_match import contrast_conflict
from .swap_recovery import SwapRecovery, _crop
from .temporal_rgb import _iou


def _score(refs, targets, encoder):
    result = encoder([*refs, *targets])
    try:
        raw = np.asarray(result, dtype=np.float32)
    except (ValueError, TypeError, OverflowError):
        return None
    if raw.ndim != 2 or len(raw) != 4 or not np.isfinite(raw).all():
        return None
    norm = np.linalg.norm(raw, axis=1)
    if not np.isfinite(norm).all() or np.min(norm) < 1e-6:
        return None
    unit = raw / norm[:, None]
    return unit[:2] @ unit[2:].T


def _looks_like_prior(target, references):
    """A weaker pair member needs its own pre-gap texture or colour match."""

    def describe(tile):
        h, w = tile.shape[:2]
        return appearance(tile, (0, 0, w, h))

    seen = describe(target)
    return seen is not None and any(
        (look := describe(old)) is not None and distance(look, seen) <= REID_COST
        for old in references
    )


def _profile_pair_vote(reference, history, target, other, other_history, rival):
    """Additional pixel corroboration only for a complete two-link strict base match."""
    if (
        min(
            min(x.shape[:2])
            for x in (reference, history, target, other, other_history, rival)
        )
        < 16
    ):
        return False

    def desc(tile):
        return appearance(tile, (0, 0, tile.shape[1], tile.shape[0]))

    def core(tile, ratio):
        h, w = tile.shape[:2]
        trim = max(0, (w - round(ratio * h)) // 2)
        return tile[:, trim : w - trim]

    def hist(tile):
        small = cv2.resize(tile, (40, 40), interpolation=cv2.INTER_AREA)
        return np.sqrt(
            cv2.calcHist([small], [0, 1, 2], None, [8] * 3, [0, 256] * 3).ravel() / 1600
        )

    def ratio(x):
        return x.shape[1] / x.shape[0]

    orientation = None
    for old, alt in ((reference, other), (history, other_history)):
        if contrast_conflict(old, target) or max(ratio(old), ratio(target)) > 1.6 * min(
            ratio(old), ratio(target)
        ):
            return False
        r = min(ratio(old), ratio(target))
        left, right = core(old, r), core(target, r)
        one, two, flip = desc(left), desc(right), desc(left[:, ::-1].copy())
        if any(k is None or k["contrast"] < 6 for k in (one, two, flip)):
            return False
        costs = distance(one, two), distance(flip, two)
        mirrored = costs[1] < costs[0]
        if min(costs) > REID_COST or (
            orientation is not None and mirrored != orientation
        ):
            return False
        orientation = mirrored
        h1, h2 = hist(left), hist(right)
        vote = h1 @ h2
        if vote < 0.90 or vote < max(hist(alt) @ h2, h1 @ hist(rival)) + 0.08:
            return False
    return True


def _support(current, earlier, targets, encoder, *, profile_links=None):
    """Keep mutually unique visual links. A strong partner never decides the other ID."""
    a = _score(current, targets, encoder)
    b = _score(earlier, targets, encoder)
    if a is None or b is None:
        return {}
    reliable = {}
    complete = {}
    for i, j in enumerate(a.argmax(axis=1)):
        # The last and earlier view must independently favour the same crop
        # in both directions, even if a rival has a different aspect.
        if any(s[i, j] - max(s[1 - i, j], s[i, 1 - j]) < 0.08 for s in (a, b)):
            continue
        dest = targets[j]
        if any(contrast_conflict(x[i], dest) for x in (current, earlier)):
            continue
        ratio = dest.shape[1] / dest.shape[0]

        def aspect(x, ratio=ratio):
            return x.shape[1] / x.shape[0] / ratio

        if any(
            not 1 / 3 <= aspect(x[i]) <= 3
            or (
                not 1 / 1.6 <= aspect(x[i]) <= 1.6
                and 1 / 1.15 <= aspect(x[1 - i]) <= 1.15
            )
            for x in (current, earlier)
        ):
            continue
        # Reject malformed or conflicting temporal evidence even when the
        # two-view pixel profile could corroborate a strict nomination.
        if profile_links is not None:
            profile_links.add((i, int(j)))
        if min(a[i, j], b[i, j]) >= 0.91:
            reliable[i] = int(j)
        if (
            b[i, j] >= 0.88
            and a[i, j] >= 0.86
            and (i in reliable or _looks_like_prior(dest, (current[i], earlier[i])))
        ):
            complete[i] = int(j)
    if len(complete) == 2 and reliable:
        return complete
    return reliable


def _safe(box, shape):
    if (
        not isinstance(box, (tuple, list))
        or len(box) != 4
        or not all(
            isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v)
            for v in box
        )
    ):
        return False
    x, y, u, v = box
    return (
        0 <= x < u <= shape[1]
        and 0 <= y < v <= shape[0]
        and int(x) < int(u)
        and int(y) < int(v)
    )


class TemporalPairs(SwapRecovery):
    """Keep recent co-visible views, bounded per camera and cleared with the tracker."""

    def __init__(self, encoder):
        super().__init__(encoder, strict=True)
        self.history = deque(maxlen=8)
        self.pair = None

        self.staggered = False

    def prefetch_crops(self):
        """Let the stream's existing background worker warm both reference views."""
        crops = list(self.missing.values())
        if self.pair:
            crops.extend(self.pair[1].values())
        return crops

    def _discard(self):
        if self.staggered:
            self.missing.clear()
            self.staggered = False
        self.pair = None

    def _prior(self, stamp, current, keys):
        # A witness must be present continuously. An unrelated new appearance
        # cannot replace it midway through a gap. Bound the age of both views.
        witnesses = current.copy()
        last = None
        eligible = []
        for t, old in reversed(self.history):
            witnesses.intersection_update(old)
            if not witnesses:
                break
            if last is None:
                if stamp - t > 0.15:
                    break
                if keys <= old.keys():
                    last = t
                continue
            if last - t > 0.20:
                break
            if keys <= old.keys() and last - t >= 0.06:
                eligible.append((abs(last - t - 0.10), old, witnesses.copy()))
        if eligible:
            _, past, witnesses = min(eligible, key=lambda item: item[0])
            return stamp, {k: past[k] for k in keys}, witnesses
        return None

    def remember(self, rgb, stamp, tracks, covered):
        current = {row["id"] for row in tracks}
        if len(current) != len(tracks) or any(
            not _safe(row["box"], rgb.shape) for row in tracks
        ):
            self.history.clear()
            self.previous.clear()
            self.missing.clear()
            self._discard()
            return
        lost = self.previous.keys() - current - covered
        super().remember(rgb, stamp, tracks, covered)
        if self.since == stamp:
            self.staggered = False
            self.pair = None
            if len(self.missing) == 2 and current and not covered:
                self.pair = self._prior(stamp, current, set(self.missing))
        elif len(lost) == 1 and not self.missing and current and not covered:
            # The local tracker sometimes loses the two members several frames
            # apart. Recover only from an actual recent co-visible pair.
            for when, old in reversed(self.history):
                if stamp - when > 0.15:
                    break
                absent = old.keys() - current
                if len(absent) > 2:
                    break
                if len(absent) == 2 and lost <= absent:
                    self.pair = self._prior(stamp, current, absent)
                    if self.pair:
                        self.missing = {k: old[k] for k in sorted(absent)}
                        self.prefetched = False
                        self.since = stamp
                        self.staggered = True
                    break
        if self.pair:
            self.pair[2].intersection_update(current)
            if (
                self.missing.keys() != self.pair[1].keys()
                or covered
                or not self.pair[2]
                or stamp - self.pair[0] > 0.6
            ):
                self._discard()
        self.history.append(
            (stamp, self.previous if len(self.previous) <= 6 and not covered else {})
        )

    def check_witness(self, continuing, visible, instances, last):
        """Require current pixels for the control, even on the return frame."""
        if not self.pair:
            return
        partial = {v.identity for v in visible if v.partial}
        present = {v.identity for v in visible if not v.partial}
        prior = [i for i in instances if i.seen == last]
        owners = [
            [i.identity for i in prior if _iou(i.box, b) >= 0.5] for b in continuing
        ]
        for key in self.pair[2]:
            if sum(key in group for group in owners) == 1 and [key] in owners:
                present.add(key)
        self.pair[2].intersection_update(present - partial)
        if not self.pair[2]:
            self._discard()

    def match(self, rgb, stamp, boxes, alive):
        if not self.missing:
            return super().match(rgb, stamp, boxes, alive)
        if self.pair and (
            stamp - self.pair[0] > 0.6 or not self.pair[2].intersection(alive)
        ):
            self._discard()
        # A rejected ID cannot be reinstated by the base matcher or a
        # subsequent restore while its earlier veto is still active.
        if any(self.rejected.get(i, -1) >= stamp for i in self.missing):
            self.missing.clear()
            self._discard()
            return []
        if any(not _safe(b, rgb.shape) for b in boxes) or len(
            {tuple(int(x) for x in b) for b in boxes}
        ) != len(boxes):
            self.rejected.update({i: stamp + 1 for i in self.missing})
            self.missing.clear()
            self._discard()
            return []
        pair = self.pair
        recent = self.missing.copy()
        matches = super().match(rgb, stamp, boxes, alive)
        if len(boxes) < 2:
            return matches
        self._discard()
        if (
            pair is None
            or len(boxes) != 2
            or recent.keys() != pair[1].keys()
            or not recent.keys() <= alive
            or not recent.keys() <= (self.rejected.keys() | {k for k, _ in matches})
        ):
            return matches
        keys = sorted(recent)
        targets = [_crop(rgb, b) for b in boxes]
        # A single-view link can pass the ordinary swap matcher even when
        # the appearance of one member has changed substantially.
        corroborated = set()
        for k, box in matches:
            j = boxes.index(box)
            if _looks_like_prior(targets[j], (recent[k], pair[1][k])):
                corroborated.add(k)
        if matches and len(corroborated) == len(matches):
            return VerifiedReturns(matches)
        profile_links = set()
        votes = _support(
            [recent[k] for k in keys],
            [pair[1][k] for k in keys],
            targets,
            self.encoder,
            profile_links=profile_links,
        )
        if matches:
            accepted = []
            supported = corroborated | {
                k for k, box in matches if votes.get(keys.index(k)) == boxes.index(box)
            }
            # A complete strict group nomination may contain an asymmetric crop.
            # Only the previously withheld member can receive additional evidence.
            if len(matches) == 2 and len(supported) == 1:
                k, box = next(item for item in matches if item[0] not in supported)
                other = next(iter(supported))
                i, j = keys.index(k), boxes.index(box)
                if (
                    (i, j) in profile_links
                    and i not in votes
                    and j not in votes.values()
                    and _profile_pair_vote(
                        recent[k],
                        pair[1][k],
                        targets[j],
                        recent[other],
                        pair[1][other],
                        targets[1 - j],
                    )
                ):
                    supported.add(k)
            for k, box in matches:
                if k in supported:
                    accepted.append((k, box))
                else:
                    self.rejected[k] = stamp + 1.0
            return VerifiedReturns(accepted)
        for i in votes:
            del self.rejected[keys[i]]
        return VerifiedReturns((keys[i], boxes[j]) for i, j in votes.items())
