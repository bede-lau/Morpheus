"""One-to-one recovery after several objects disappear together. RGB only."""

import cv2

from .swap_match import contrast_conflict, mutual_links
from .temporal_rgb import _iou


def _crop(rgb, box):
    x, y, u, v = map(int, box)
    tile = rgb[y:v, x:u]
    if max(tile.shape[:2]) > 224:
        ratio = 224 / max(tile.shape[:2])
        return cv2.resize(tile, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return tile.copy()


def _texture_score(reference, target):
    """Independent texture check for a surviving member of a partial group."""
    h, w = target.shape[:2]
    if min(h, w, *reference.shape[:2]) < 8:
        return 0.0
    patch = cv2.resize(reference, (w, h))
    if cv2.meanStdDev(patch)[1].mean() < 10 or cv2.meanStdDev(target)[1].mean() < 10:
        return 0.0
    pad = min(5, min(w, h) // 4)
    area = cv2.copyMakeBorder(target, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return float(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).max())


def _screen_partial(refs, candidates, links):
    """Only remove existing group links. Never fill in a missing member."""

    def aspect(image):
        return image.shape[1] / image.shape[0]

    kept = {}
    for key, j in links.items():
        ratio = aspect(refs[key]) / aspect(candidates[j])
        if 1 / 3 <= ratio <= 3:
            kept[key] = j
    if len(kept) == 1:
        # A single survivor needs both the original group evidence and a
        # distinctive direct pixel match against every alternative.
        key, j = next(iter(kept.items()))
        score = _texture_score(refs[key], candidates[j])
        if (
            score < 0.8
            or any(
                _texture_score(image, candidates[j]) >= score - 0.15
                for k, image in refs.items()
                if k != key
            )
            or any(
                _texture_score(refs[key], image) >= score - 0.15
                for k, image in enumerate(candidates)
                if k != j
            )
        ):
            return {}
    return kept


class SwapRecovery:
    """Save a single group of co-visible items and consume it at most once."""

    def __init__(self, encoder, *, strict=False):
        self.strict = strict
        self.prefetched = False
        self.encoder = encoder
        self.previous = {}
        self.missing = {}
        self.since = None
        self.rejected = {}

    def remember(self, rgb, stamp, tracks, covered):
        if self.encoder is None:
            return
        current = {t["id"]: t["box"] for t in tracks}
        gone = self.previous.keys() - current.keys() - covered
        if len(gone) >= 2:
            self.missing = {i: self.previous[i] for i in gone}
            self.since = stamp
            self.prefetched = False
        for key in current:
            self.missing.pop(key, None)
        self.previous = {
            i: _crop(rgb, box) for i, box in current.items() if i not in covered
        }

    def match(self, rgb, stamp, boxes, alive):
        """A wholly different group vetoes short-term links from the old group."""
        self.rejected = {i: end for i, end in self.rejected.items() if stamp <= end}
        if not self.missing:
            return []
        if stamp - self.since > 30:
            self.missing.clear()
            return []
        if len(boxes) < 2:
            # Spread work across the gap. Only cache a bounded group of old
            # observations, never predictions of where an object will be.
            if self.strict and not self.prefetched and len(self.missing) <= 6:
                self.encoder(list(self.missing.values()))
                self.prefetched = True
            return []
        refs = {i: im for i, im in self.missing.items() if i in alive}
        self.missing.clear()
        if len(refs) < 2:
            return []
        # Crowded scene changes are expensive and ambiguous. Do not
        # cherry-pick from an incomplete set of possible correspondences.
        if self.strict and max(len(refs), len(boxes)) > 6:
            self.rejected.update({i: stamp + 1.0 for i in refs})
            return []
        candidates = [_crop(rgb, b) for b in boxes]
        links, changed = mutual_links(
            refs, candidates, self.encoder, complete=self.strict
        )
        if self.strict:
            # A narrow item and a broad box can have almost identical
            # embeddings. Reject a large change of aspect when another
            # co-visible reference closely fits. Shape cannot award an ID.
            aspects = {k: im.shape[1] / im.shape[0] for k, im in refs.items()}
            for key, j in list(links.items()):
                if contrast_conflict(refs[key], candidates[j]):
                    del links[key]
                    continue
                h, w = candidates[j].shape[:2]
                ratio = w / h
                if max(aspects[key] / ratio, ratio / aspects[key]) > 1.6 and any(
                    1 / 1.15 <= a / ratio <= 1.15 for a in aspects.values()
                ):
                    del links[key]
            # The group requires two independent links. A lone tentative
            # match must not escape the veto via the local motion tracker.
            if len(links) < 2:
                links = {}
            elif len(candidates) < len(refs):
                # Missing crops can force an upright item onto a horizontal
                # reference even when no rival has exactly the same aspect.
                links = _screen_partial(refs, candidates, links)
            # A verified match and an incompatible local-number guess must
            # never compete for the same ID after a group disappears.
            for identity in refs.keys() - links.keys():
                self.rejected[identity] = stamp + 1.0
        if changed:
            self.rejected.update({i: stamp + 1.0 for i in refs})
        if changed or (not self.strict and len(links) < 2):
            return []
        return [(i, boxes[j]) for i, j in links.items()]

    def restore(self, matches, tracks):
        """Respect local observations unless they contradict a verified strict group."""
        tracks[:] = [t for t in tracks if t["id"] not in self.rejected]
        if self.strict and matches:
            # Local motion may follow a background edge through the gap.
            # A verified group correspondence owns both its ID and location.
            tracks[:] = [
                t
                for t in tracks
                if not any(
                    (t["id"] == i) != (_iou(t["box"], b) > 0.32) for i, b in matches
                )
            ]
        recovered = []
        for identity, box in matches:
            if any(t["id"] == identity or _iou(t["box"], box) > 0.32 for t in tracks):
                continue
            tracks.append({"id": identity, "box": box})
            recovered.append(box)
        return recovered
