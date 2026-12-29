"""Find a textured target in a gray frame when a third to two thirds of it is hidden.

`locate_partial(gray, template, box)` splits the template as last seen into a grid
of small patches and lets each textured patch vote, independently, for where it
moved to. Patches that fell under an occluder simply fail to match; the surviving
ones agree on one translation. The target is reported only when enough
textured patches agree, the patch matches are strong and unambiguous,
and no second translation has comparable support. Nothing here knows any scene.
"""

import numpy as np

try:
    import cv2
except ImportError:  # Without OpenCV nothing can be located.
    cv2 = None


GRID = 8  # patches per axis at most
MIN_TILE = 5  # pixels per patch side at least
SEARCH = 12  # search margin around the previous position
SEARCH_FRACTION = 0.5
PEAK_MIN = 0.8  # a patch match must be this good to count
PEAK_MARGIN = 0.1  # and this far ahead of any rival peak
MIN_AGREE = 6  # patches that must agree on one translation
MIN_VISIBLE = 0.15  # and cover at least this share of the template
RIVAL_RATIO = (
    0.8  # a second translation this strong relative to the best is a duplicate
)
FLAT_STD = 3.0
BIN = 2  # translations are pooled to two pixels


def _peak(match, tile_shape):
    """Best match value and position, and the strongest response outside its neighbourhood."""
    row, col = np.unravel_index(int(np.argmax(match)), match.shape)
    radius = max(2, min(tile_shape) // 4)
    masked = match.copy()
    masked[
        max(0, row - radius) : row + radius + 1, max(0, col - radius) : col + radius + 1
    ] = -np.inf
    runner = float(np.max(masked)) if np.isfinite(masked).any() else -1.0
    return float(match[row, col]), (int(col), int(row)), max(runner, -1.0)


def _tiles(shape):
    height, width = shape
    rows, cols = (
        min(GRID, max(1, height // MIN_TILE)),
        min(GRID, max(1, width // MIN_TILE)),
    )
    return [
        (
            int(y * height / rows),
            int((y + 1) * height / rows),
            int(x * width / cols),
            int((x + 1) * width / cols),
        )
        for y in range(rows)
        for x in range(cols)
    ]


def locate_partial(gray, template, box):
    """Return ([x1, y1, x2, y2], score) for the target's new place, or None.

    `score` is the share of textured template patches that agreed on that translation.
    """
    usable = (
        cv2 is not None
        and isinstance(gray, np.ndarray)
        and isinstance(template, np.ndarray)
        and gray.dtype == np.uint8
        and template.dtype == np.uint8
        and gray.ndim == 2
        and template.ndim == 2
        and template.size
        and gray.size
        and isinstance(box, (list, tuple, np.ndarray))
    )
    if not usable:
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in box)
    except (TypeError, ValueError, OverflowError):
        return None
    height, width = gray.shape
    th, tw = template.shape
    if not (
        0 <= x1 < x2 <= width
        and 0 <= y1 < y2 <= height
        and (y2 - y1, x2 - x1) == (th, tw)
        and float(template.std()) > FLAT_STD
    ):
        return None
    margin = max(SEARCH, int(SEARCH_FRACTION * max(th, tw)))
    votes, usable_tiles = [], 0
    for ty1, ty2, tx1, tx2 in _tiles(template.shape):
        tile = template[ty1:ty2, tx1:tx2]
        if min(tile.shape) < 2 or float(tile.std()) <= FLAT_STD:
            continue  # a flat patch cannot say anything either way
        rx1, ry1 = max(0, x1 + tx1 - margin), max(0, y1 + ty1 - margin)
        rx2, ry2 = min(width, x1 + tx2 + margin), min(height, y1 + ty2 + margin)
        if rx2 - rx1 < tile.shape[1] or ry2 - ry1 < tile.shape[0]:
            continue
        usable_tiles += 1
        region = gray[ry1:ry2, rx1:rx2].astype(np.float32)
        match = cv2.matchTemplate(region, tile.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        if not np.isfinite(match).all() or match.size == 0:
            continue
        value, (col, row), runner = _peak(match, tile.shape)
        if value - runner < PEAK_MARGIN:
            continue  # ambiguous: neither confirms nor counts as agreement
        if value < PEAK_MIN:
            continue
        votes.append(
            (
                (rx1 + col) - (x1 + tx1),
                (ry1 + row) - (y1 + ty1),
                value,
                (ty2 - ty1) * (tx2 - tx1),
            )
        )
    if len(votes) < MIN_AGREE:
        return None
    bins = {}
    for dx, dy, value, area in votes:
        bins.setdefault((round(dx / BIN), round(dy / BIN)), []).append(
            (dx, dy, value, area)
        )

    def around(key):
        return [
            vote
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            for vote in bins.get((key[0] + i, key[1] + j), ())
        ]

    # A bin's support includes its neighbours so a rounding boundary cannot split one motion.
    ranked = sorted(
        ((key, len(around(key))) for key in bins), key=lambda item: (-item[1], item[0])
    )
    best_key, best = ranked[0]
    neighbours = around(best_key)
    # A patch under an occluder matches nowhere with confidence: it is unexplained, not contrary.
    # Agreement is therefore judged by the patches that do agree and what they cover.
    covered = sum(vote[3] for vote in neighbours)
    if best < MIN_AGREE or covered < MIN_VISIBLE * th * tw:
        return None
    # A second copy of the texture moving differently draws comparable support of its own.
    rivals = [
        count
        for key, count in ranked[1:]
        if abs(key[0] - best_key[0]) > 1 or abs(key[1] - best_key[1]) > 1
    ]
    if rivals and rivals[0] >= RIVAL_RATIO * best:
        return None
    dx = float(np.median([vote[0] for vote in neighbours]))
    dy = float(np.median([vote[1] for vote in neighbours]))
    moved = [x1 + round(dx), y1 + round(dy), x2 + round(dx), y2 + round(dy)]
    visible = (min(width, moved[2]) - max(0, moved[0])) * (
        min(height, moved[3]) - max(0, moved[1])
    )
    if visible < 0.5 * th * tw:
        return None  # mostly out of frame
    return moved, min(1.0, best / usable_tiles)
