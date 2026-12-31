"""Associate detections across frames with identities, from appearance and position only.

An `IdentityBank` keeps a short appearance history for each object it has seen. On each frame
every detection is compared with every live or recently missed track: it may only match a
track near enough to be the same object, the comparison is one-to-one, and a detection that
fits two tracks almost equally well is left unclaimed rather than guessed.

The appearance is a small spatial grid of mean colours over the box, with the box's shape.
That separates grey props, which carry no colour to speak of, by their shading pattern, their
level of grey and their proportions. A track missing for a short while can be claimed again
under a stricter test; once it has been missing for a few frames it may reappear anywhere in
the frame, again only on a close appearance match. After that it is retired. Identity numbers
only ever increase, across `reset()` too, so a number is never given to two objects.

No labels, learned model or state outside the frames is used. The same inputs give the same
answer every time.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

MEMORY_FRAMES = 8  # updates a track may be missed before it is retired
MEMORY_SECONDS = 1.0  # or this long, whichever comes first
JUMP_FRAMES = (
    4  # updates after which a missing track may reappear anywhere in the frame
)
HISTORY = 5  # appearances kept per track
MAX_TRACKS = 64  # tracks remembered at once; the longest-missing go first
GRID = 4  # cells per side of the spatial appearance
CELLS_KEPT = 6  # best-matching cells counted, so a partly hidden object still matches
GATE_FRACTION = 0.25  # of the frame diagonal an object may move between updates
MATCH_COST = 0.25  # appearance distance accepted for a track seen last update
REID_COST = 0.18  # for a track missing up to JUMP_FRAMES, within the gate
JUMP_COST = (
    0.14  # allow perspective changes but require stronger evidence than nearby matches
)
AMBIGUITY_MARGIN = (
    0.035  # a detection this close to fitting two tracks is left unclaimed
)
MOTION = (
    0.3  # weight of distance from where the track was heading, as a share of the gate
)
TRIM = 0.1  # of each box edge left out, as detector boxes stray over the background
ASPECT_RANGE = 4.0  # aspect ratios further apart than this count as fully different
SIZE_RANGE = 2.0  # as do areas


def _valid(box, height, width):
    """A box as floats [x1, y1, x2, y2] inside the frame, or None."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box):
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or not (
        0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    ):
        return None
    return [x1, y1, x2, y2]


def appearance(rgb, box):
    """A GRID x GRID of mean colours for the inside of the box, with its proportions."""
    x1, y1, x2, y2 = box
    dx, dy = max(0, int((x2 - x1) * TRIM)), max(0, int((y2 - y1) * TRIM))
    left, top, right, bottom = (
        math.ceil(x1) + dx,
        math.ceil(y1) + dy,
        int(x2) - dx,
        int(y2) - dy,
    )
    if right - left < GRID or bottom - top < GRID:
        return None
    crop = rgb[top:bottom, left:right].astype(np.float64)
    height, width = crop.shape[:2]
    # Cell boundaries as fractions, so cells need not divide the crop exactly.
    rows = [round(n * height / GRID) for n in range(GRID + 1)]
    cols = [round(n * width / GRID) for n in range(GRID + 1)]
    # The integer-valued RGB sums are exact in float64. Dividing once keeps
    # the original rounded cell boundaries, including odd-sized crops.
    sums = np.add.reduceat(np.add.reduceat(crop, rows[:-1], axis=0), cols[:-1], axis=1)
    areas = np.outer(np.diff(rows), np.diff(cols))
    cells = (sums / areas[:, :, None]).reshape(GRID * GRID, 3)
    return {
        "cells": cells,
        "aspect": math.log((x2 - x1) / (y2 - y1)),
        "size": math.log((x2 - x1) * (y2 - y1)),
    }


def distance(remembered, seen):
    """Appearance distance, 0 for the same look and shape and towards 1 for different ones.

    Only the best-matching cells count, so an object partly behind another still matches.
    """
    per_cell = np.linalg.norm(remembered["cells"] - seen["cells"], axis=1) / (
        255.0 * math.sqrt(3)
    )
    order = np.argsort(per_cell, kind="stable")[:CELLS_KEPT]
    pattern = float(per_cell[order].mean())
    # A shaded surface and a flat one of the same mean grey differ in how much they vary.
    contrast = (
        abs(
            float(remembered["cells"][order].mean(axis=1).std())
            - float(seen["cells"][order].mean(axis=1).std())
        )
        / 128.0
    )
    shape = min(
        1.0, abs(remembered["aspect"] - seen["aspect"]) / math.log(ASPECT_RANGE)
    )
    size = min(1.0, abs(remembered["size"] - seen["size"]) / math.log(SIZE_RANGE))
    return 0.7 * pattern + 0.2 * min(1.0, contrast) + 0.05 * shape + 0.05 * size


class _Track:
    __slots__ = ("centre", "history", "identity", "missing", "seen", "velocity")

    def __init__(self, identity, box, look, timestamp):
        self.identity = identity
        self.centre = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        self.velocity = [0.0, 0.0]
        self.history = deque([look], maxlen=HISTORY)
        self.seen = timestamp
        self.missing = 0

    def cost(self, look):
        """Distance to the closest of the appearances remembered for this track."""
        # Sparse changes elsewhere in the frame can have similar colours.
        # Reject implausible changes of projected area over a short gap.
        return min(
            (
                distance(seen, look)
                + min(0.045, 0.10 * abs(seen["aspect"] - look["aspect"]))
                for seen in self.history
                if abs(seen["size"] - look["size"]) <= math.log(2.5)
                and abs(seen["aspect"] - look["aspect"]) <= math.log(2.5)
            ),
            default=math.inf,
        )


def _batch_costs(candidates):
    """One RGB comparison per eligible view, with the original stable cell ties."""
    if len(candidates) < 2:
        return [track.cost(look) for track, look in candidates]
    owners, left, right, aspects, sizes = [], [], [], [], []
    cutoff = math.log(2.5)
    for i, (track, look) in enumerate(candidates):
        for seen in track.history:
            aspect = abs(seen["aspect"] - look["aspect"])
            size = abs(seen["size"] - look["size"])
            if aspect <= cutoff and size <= cutoff:
                owners.append(i)
                left.append(seen["cells"])
                right.append(look["cells"])
                aspects.append(aspect)
                sizes.append(size)
    if not owners:
        return [math.inf] * len(candidates)
    a, b = np.asarray(left), np.asarray(right)
    delta = np.linalg.norm(a - b, axis=2) / (255.0 * math.sqrt(3))
    order = np.argsort(delta, axis=1, kind="stable")[:, :CELLS_KEPT]
    index = (np.arange(len(owners))[:, None], order)
    pattern = delta[index].mean(axis=1)
    contrast = (
        np.abs(a[index].mean(axis=2).std(axis=1) - b[index].mean(axis=2).std(axis=1))
        / 128.0
    )
    aspects = np.asarray(aspects)
    costs = (
        0.7 * pattern
        + 0.2 * np.minimum(1.0, contrast)
        + 0.05 * np.minimum(1.0, aspects / math.log(ASPECT_RANGE))
        + 0.05 * np.minimum(1.0, np.asarray(sizes) / math.log(SIZE_RANGE))
        + np.minimum(0.045, 0.10 * aspects)
    )
    best = np.full(len(candidates), np.inf)
    np.minimum.at(best, owners, costs)
    return best.tolist()


class IdentityBank:
    """One identity per object across successive frames of one stream."""

    def __init__(self, gate_fraction=GATE_FRACTION):
        self.gate_fraction = float(gate_fraction)
        if not 0 < self.gate_fraction <= 1:
            raise ValueError("gate_fraction must be in (0, 1]")
        self.tracks, self.timestamp = [], None
        self.next_identity = 1  # never reset: an identity is given to one object only

    def reset(self):
        """Forget every track. Identity numbers continue, so none is ever reused."""
        self.tracks, self.timestamp = [], None

    def retire_missing(self, identities):
        """Forget vetoed motion hypotheses without disturbing visible tracks."""
        self.tracks = [
            t for t in self.tracks if not t.missing or t.identity not in identities
        ]

    def _prune(self, timestamp):
        """Drop retired tracks and keep only the most recent MAX_TRACKS."""
        kept = [
            t
            for t in self.tracks
            if t.missing <= MEMORY_FRAMES and timestamp - t.seen <= MEMORY_SECONDS
        ]
        newest = sorted(kept, key=lambda t: (-t.seen, t.identity))[:MAX_TRACKS]
        self.tracks = sorted(newest, key=lambda t: t.identity)

    def update(self, rgb, timestamp, boxes, *, separated=False):
        """Identity of each box in this frame, or None where none is claimed.

        A frame whose timestamp does not advance on the last one is stale: nothing is claimed
        and nothing is remembered. A box that is not four numbers inside the frame gets None,
        as does one that could be more than one known object.
        """
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or timestamp < 0
        ):
            return [None] * len(boxes)
        if self.timestamp is not None and timestamp <= self.timestamp:
            return [None] * len(boxes)
        height, width = rgb.shape[:2]
        gate = self.gate_fraction * math.hypot(height, width)
        valid = [_valid(box, height, width) for box in boxes]
        looks = [appearance(rgb, box) if box else None for box in valid]
        self._prune(timestamp)
        candidates, locations = [], []
        for d, (box, look) in enumerate(zip(valid, looks)):
            if look is None:
                continue
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            for t, track in enumerate(self.tracks):
                far = track.missing >= JUMP_FRAMES
                if (
                    not far
                    and math.hypot(cx - track.centre[0], cy - track.centre[1]) > gate
                ):
                    continue
                candidates.append((track, look))
                locations.append((d, t, cx, cy, far))
        pairs = []
        for (d, t, cx, cy, far), cost in zip(
            locations, _batch_costs(candidates), strict=True
        ):
            track = self.tracks[t]
            limit = JUMP_COST if far else REID_COST if track.missing else MATCH_COST
            if cost > limit:
                continue
            if not far:
                expected = [
                    track.centre[i] + track.velocity[i] * (track.missing + 1)
                    for i in (0, 1)
                ]
                cost += MOTION * math.hypot(cx - expected[0], cy - expected[1]) / gate
            pairs.append((cost, track.identity, d, t))
        claimed, taken = {}, set()
        # Cheapest pairs first; ties break on identity number, so the result is deterministic.
        for cost, identity, d, t in sorted(pairs):
            # Contested: this detection fits another track nearly as well, or this track fits
            # another detection nearly as well. Twins passing give no identity on either side.
            contested = any(
                (p[2] == d and p[3] != t or p[3] == t and p[2] != d)
                and p[2] not in claimed
                and p[3] not in taken
                and p[0] <= cost + AMBIGUITY_MARGIN
                for p in pairs
            )
            if d in claimed or t in taken or contested:
                continue
            claimed[d] = t
            taken.add(t)
        result = []
        for d, (box, look) in enumerate(zip(valid, looks)):
            # With duplicate boxes already suppressed, a different entrant can
            # resemble an object that is still clearly visible elsewhere.
            if (
                look is None
                or d in claimed
                or any(
                    p[2] == d and (not separated or p[3] not in taken) for p in pairs
                )
            ):
                # Hidden behind another, or unclaimed for being ambiguous: neither is new.
                if d in claimed:
                    track = self.tracks[claimed[d]]
                    centre = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
                    steps = track.missing + 1
                    track.velocity = [
                        (centre[i] - track.centre[i]) / steps for i in (0, 1)
                    ]
                    track.centre = centre
                    track.history.append(look)
                    track.seen, track.missing = timestamp, 0
                    result.append(track.identity)
                else:
                    result.append(None)
            else:
                track = _Track(self.next_identity, box, look, timestamp)
                self.next_identity += 1
                self.tracks.append(track)
                result.append(track.identity)
        for track in self.tracks:
            if track.seen != timestamp:
                track.missing += 1
        self.timestamp = timestamp
        self._prune(timestamp)
        return result
