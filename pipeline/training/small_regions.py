"""Recover small changes over locally quiet surfaces, even with a moving camera."""

import cv2
import numpy as np

JOIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
NEAR = np.ones((9, 9), np.uint8)
_EDGE_WINDOW = np.ones((5, 5), np.uint8)


def foreground_stats(mask):
    """Label only the active rectangle. Keep OpenCV's 2x2 block alignment."""
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        return []
    left, top = x - x % 2, y - y % 2
    region = mask[top : y + h, left : x + w]
    stats = cv2.connectedComponentsWithStats(region)[2][1:]
    stats[:, 0] += left
    stats[:, 1] += top
    return stats.tolist()


def _has_texture(patch):
    # Compare median absolute deviation to 3 using the intensity histogram.
    if patch.dtype != np.uint8:
        return np.median(np.abs(patch - np.median(patch))) > 3
    n = patch.size
    cumulative = np.bincount(patch.ravel(), minlength=256).cumsum()
    lo = int(cumulative.searchsorted((n + 1) // 2))
    hi = int(cumulative.searchsorted(n // 2 + 1)) if n % 2 == 0 else lo
    left = (lo + hi + 1) // 2 - 3
    right = min(255, (lo + hi) // 2 + 3)
    count = cumulative[right] - (cumulative[left - 1] if left > 0 else 0)
    if 2 * count != n:
        return 2 * count < n
    # Exactly half inside. The two central deviations straddle the threshold.
    return np.median(np.abs(patch - (lo + hi) / 2)) > 3


def texture_gone(template, gray, box):
    """Do not keep following a fixed high-contrast line after a prop leaves."""
    x, y, u, v = box
    if max(template.shape) > 48 or min(template.shape) < 8:
        return False
    current = gray[y:v, x:u]
    if current.shape != template.shape:
        return False
    if _has_texture(current):
        return False
    old = cv2.countNonZero(cv2.Canny(template, 35, 90))
    return old >= 32 and 2 * cv2.countNonZero(cv2.Canny(current, 35, 90)) <= old


def elongated_texture_gone(template, gray, box):
    """Reject a long, narrow object locking onto a nearly bare background edge."""
    short, long = sorted(template.shape)
    if not (48 < long <= 192 and short >= 8 and long >= 3 * short):
        return False
    x, y, u, v = box
    current = gray[y:v, x:u]
    if current.shape != template.shape or _has_texture(current):
        return False
    old = cv2.countNonZero(cv2.Canny(template, 35, 90))
    return old >= 32 and 4 * cv2.countNonZero(cv2.Canny(current, 35, 90)) <= old


def background_lock(template, gray, box):
    """Reject a strong background line left behind a vanished textured patch."""
    short, long = sorted(template.shape)
    if not (48 < long <= 192 and 3 * short > long):
        return False
    x, y, u, v = box
    current = gray[y:v, x:u]
    # A moving pattern or global brightness shift can change much of the
    # crop. Also require the pattern's internal edges to have disappeared.
    if current.shape != template.shape:
        return False
    change = cv2.norm(template, current, cv2.NORM_L1)
    if change < 16 * template.size:
        return False
    previous_edges = cv2.Canny(template, 35, 90)
    old = cv2.countNonZero(previous_edges)
    if old < 0.06 * template.size:
        return False
    edges = cv2.Canny(current, 35, 90)
    remaining = cv2.countNonZero(edges)
    if change >= 30 * template.size and 4 * remaining <= old:
        return True
    # A stationary shadow can dominate the correlation even when all
    # internal texture disappears. Reject only if the remaining edges
    # largely coincide with the old ones, allowing two pixels of drift.
    if old < 0.10 * template.size or 3 * remaining > old:
        return False
    # Diffuse low-contrast changes (noise or exposure) are inconclusive.
    # Require a coherent local change as well as loss of detail.
    delta = cv2.absdiff(template, current)
    if cv2.minMaxLoc(cv2.blur(delta, (9, 9)))[1] < 64:
        return False
    novel = cv2.subtract(edges, cv2.dilate(previous_edges, _EDGE_WINDOW))
    return 5 * cv2.countNonZero(novel) <= remaining


def change_window(before, gray):
    """Keep every pixel that can affect an entry test, plus its 10px context.

    The prior region includes the corresponding pixel. Its min/max deviation
    is bounded by the absolute frame difference. All tests require >5.
    """
    x, y, w, h = cv2.boundingRect(cv2.compare(cv2.absdiff(before, gray), 5, cv2.CMP_GT))
    if not w:
        return (0, 0, 0, 0)
    return (
        max(0, x - 10) & ~1,
        max(0, y - 10) & ~1,
        min(gray.shape[1], x + w + 10),
        min(gray.shape[0], y + h + 10),
    )


def _crossing_edges(before, gray, change, seed, frame_area):
    """Join the visible parts of a small object crossing a thin background edge."""
    mask = (change > 7).astype(np.uint8)
    sparse = cv2.countNonZero(mask) <= 0.01 * frame_area
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, JOIN)
    for x, y, w, h, count in sorted(foreground_stats(joined), key=lambda r: -r[4])[:16]:
        if min(w, h) < 4 or max(w, h) > 40 or count < max(24, 0.25 * w * h):
            continue
        roi = np.s_[y : y + h, x : x + w]
        if cv2.countNonZero(seed[roi]) < 24 or np.count_nonzero(change[roi] > 28) < 16:
            continue
        old = before[roi]
        # A mostly flat surface split by a narrow line can have a high
        # standard deviation. Require new texture, not just a shifted line.
        spread = old.std()
        if spread <= 6 or _has_texture(old):
            continue
        # A narrow edge can split an object into more than two pieces.
        # Recover these only with substantial new internal contours.
        textured = min(w, h) >= 8 and cv2.countNonZero(
            cv2.Canny(gray[roi], 35, 90)
        ) >= max(32, 3 * cv2.countNonZero(cv2.Canny(old, 35, 90)))
        if textured or (sparse and gray[roi].std() >= 1.5 * spread):
            yield [x, y, x + w, y + h], textured


def separate_returns(before, gray, box, references, scale):
    """Try to separate a pair joined by a weak shadow during a group return.

    Only use old crop sizes to reject implausible splits. The identity matcher
    still needs independent, reciprocal visual evidence for each assignment.
    """
    x, y, u, v = box
    if min(u - x, v - y) < 16 or not 2 <= len(references) <= 6:
        return None
    # Larger references were resized for embedding and lost their true scale.
    sizes = [im.shape[:2] for im in references]
    if any(max(size) >= 224 for size in sizes):
        return None
    axes = [
        axis
        for axis, span in enumerate((v - y, u - x))
        if span > 1.4 * scale * max(s[axis] for s in sizes)
    ]
    if len(axes) != 1:
        return None
    axis = axes[0]
    old, new = before[y:v, x:u], gray[y:v, x:u]
    # The empty view supplies a brightness envelope for small camera shifts.
    delta = cv2.max(
        cv2.subtract(new, cv2.dilate(old, NEAR)),
        cv2.subtract(cv2.erode(old, NEAR), new),
    )
    mask = delta > 48
    occupied = mask.any(axis=1 - axis)
    indices = np.flatnonzero(occupied)
    gaps = np.flatnonzero(np.diff(indices) >= 4)
    if len(gaps) != 1:
        return None
    a, b = indices[gaps[0] : gaps[0] + 2]
    # Reject implausibly wide gaps and require stronger cores on both sides.
    if b - a - 1 > 0.20 * len(occupied):
        return None
    parts = []
    fits = []
    for start, end in ((0, int(a) + 1), (int(b), len(occupied))):
        patch = mask[start:end] if axis == 0 else mask[:, start:end]
        left, top, w, h = cv2.boundingRect(patch.astype(np.uint8))
        if min(w, h) < 12 or np.count_nonzero(patch) < 0.15 * w * h:
            return None
        if axis == 0:
            top += start
        else:
            left += start
        core = delta[top : top + h, left : left + w] > 64
        if np.count_nonzero(core) < 0.05 * w * h:
            return None
        fits.append(
            {
                i
                for i, (rh, rw) in enumerate(sizes)
                if 0.7 <= h / (rh * scale) <= 1.4 and 0.7 <= w / (rw * scale) <= 1.4
            }
        )
        parts.append([x + left, y + top, x + left + w, y + top + h])
    if not all(fits) or len(fits[0] | fits[1]) < 2:
        return None
    return parts


def trim_shadow(before, gray, box):
    """Trim a weak one-sided extension on an otherwise uniform surface."""
    x, y, u, v = box
    w, h = u - x, v - y
    if min(w, h) < 8 or max(w, h) > 52:
        return box
    prior = before[y:v, x:u]
    if prior.std() >= 6:
        return box
    delta = cv2.absdiff(prior, gray[y:v, x:u])
    if delta.max() < 80:
        return box
    rows, cols = np.nonzero(delta > 40)
    if len(cols) < 32:
        return box
    a, b = int(cols.min()), int(rows.min())
    c, d = int(cols.max()) + 1, int(rows.max()) + 1
    if max(a, b, w - c, h - d) >= 5 and (
        (c - a < 0.8 * w and d - b >= 0.9 * h) or (d - b < 0.8 * h and c - a >= 0.9 * w)
    ):
        return [x + a, y + b, x + c, y + d]
    return box


def small_regions(before, gray, *, window=None):
    """Tight integer boxes [x1, y1, x2, y2] of small regions newly changed in `gray` against `before`.

    Both are uint8 grey frames of one size, `before` the earlier. Anything
    else, including broad changes, gives an empty list.
    """
    if (
        not isinstance(before, np.ndarray)
        or not isinstance(gray, np.ndarray)
        or before.dtype != np.uint8
        or gray.dtype != np.uint8
        or before.ndim != 2
        or before.shape != gray.shape
        or min(gray.shape) < 32
    ):
        return []
    if window is None:
        return _small_regions(before, gray, gray.size)
    x, y, u, v = window
    if not u:
        return []
    regions = _small_regions(before[y:v, x:u], gray[y:v, x:u], gray.size)
    return [[a + x, b + y, c + x, d + y] for a, b, c, d in regions]


def _small_regions(before, gray, frame_area):
    # Reject background edges and their small displacements, including a
    # camera panning across a textured wall. Only grow from a changed core.
    high, low = cv2.dilate(before, NEAR), cv2.erode(before, NEAR)
    change = cv2.max(cv2.subtract(gray, high), cv2.subtract(low, gray))
    seed = ((high - low < 12) & (change > 12)).astype(np.uint8)
    if not 24 <= cv2.countNonZero(seed) <= frame_area * 0.08:
        return []
    # Extend the core over weakly contrasting tips on the same quiet surface.
    adjacent = (high - low < 12) & (change > 5)
    joined = cv2.morphologyEx(adjacent.astype(np.uint8), cv2.MORPH_CLOSE, JOIN)
    boxes = []
    for x, y, w, h, count in sorted(foreground_stats(joined), key=lambda r: -r[4])[:16]:
        if (
            count < 24
            or min(w, h) < 4
            or w * h > 0.012 * frame_area
            or count < 0.12 * w * h
        ):
            continue
        roi = np.s_[y : y + h, x : x + w]
        if gray[roi].std() < 6 or np.count_nonzero(change[roi] > 28) < 16:
            continue
        if before[roi].std() > 6:
            continue
        boxes.append([x, y, x + w, y + h])
    for bounds, textured in _crossing_edges(before, gray, change, seed, frame_area):
        left, top, right, bottom = bounds
        parts = [
            b
            for b in boxes
            if left <= b[0] and top <= b[1] and b[2] <= right and b[3] <= bottom
        ]
        if textured or len(parts) == 2:
            boxes = [b for b in boxes if b not in parts]
            boxes.insert(0, bounds)
    # Neighbourhood suppression can remove a whole band around a bright
    # line. Only join two aligned pieces if the band itself changed too.
    if len(boxes) == 2:
        first, second = boxes
        for axis in (0, 1):
            a, b = sorted((first, second), key=lambda r: r[axis])
            other = 1 - axis
            if a[other::2] != b[other::2] or not 0 < b[axis] - a[axis + 2] <= 12:
                continue
            x, y, u, v = a[:2] + b[2:]
            if max(u - x, v - y) > 40:
                continue
            inside = np.s_[y:v, x:u]
            old, new = before[inside], gray[inside]
            if (
                old.std() > 6
                and np.mean(cv2.absdiff(old, new) > 24) > 0.85
                and cv2.countNonZero(cv2.Canny(new, 35, 90))
                >= 3 * cv2.countNonZero(cv2.Canny(old, 35, 90))
            ):
                return [[x, y, u, v]]
    return boxes
