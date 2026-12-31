"""Boxes for unfamiliar objects that newly entered the view between two gray frames.

`entry_boxes(before, gray)` aligns the earlier frame to the later one for a small
camera translation, then keeps only regions that became clearly darker and contain
a genuinely dark core. That is what a dark object arriving on a lighter surface
looks like; a pan alone cancels after alignment, a departure brightens pixels, a
cast shadow is darker but not dark, and a cut changes the whole frame. Nothing here
knows any object, scene or camera: only two gray images and generic thresholds.
"""

import math

import numpy as np

try:
    import cv2
except ImportError:  # Entry proposals need OpenCV; without it there are simply none.
    cv2 = None


MAX_WIDTH = 768
MAX_BOXES = 8
CUT_DIFF = 45.0  # mean change above this is a different scene, not an arrival
STATIC_DIFF = 1.0  # mean change below this is the same view
ARRIVAL_DROP = 35.0  # how much darker a pixel must become to be part of an arrival
DARK_MAX = 110.0  # the core of a newly arrived dark object
MIN_COMPONENT = 12
MIN_CORE = 6
LINK = 3  # lighter arrival pixels within this far of a core belong to it
MAX_SHARE = 0.35  # an arrival this large is a lighting or scene change
BLUR = 3


def _shifted(image, dx, dy):
    """Translate an image by (dx, dy) and report which pixels carry real content."""
    rows, cols = image.shape
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(
        image, matrix, (cols, rows), flags=cv2.INTER_LINEAR, borderValue=0
    )
    valid = cv2.warpAffine(
        np.full(image.shape, 255, np.uint8),
        matrix,
        (cols, rows),
        flags=cv2.INTER_NEAREST,
    )
    return moved, valid > 0


def _align(before, gray):
    """Return the earlier frame moved onto the later one, and where that is trustworthy."""
    (dx, dy), response = cv2.phaseCorrelate(
        before.astype(np.float32), gray.astype(np.float32)
    )
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(response)):
        return before, np.ones(before.shape, bool)
    dx, dy = float(dx), float(dy)
    # Phase correlation often reports a one-pixel pan as 0.98 pixels.
    # Ignore only motion that rounds to zero on both axes.
    if abs(dx) < 0.5 and abs(dy) < 0.5:
        return before, np.ones(before.shape, bool)
    moved, valid = _shifted(before, dx, dy)
    return moved, valid


def _merge(boxes):
    """Group boxes that overlap or nearly touch; returns one box per group."""
    groups = []
    for box in boxes:
        x1, y1, x2, y2 = box
        for group in groups:
            a1, b1, a2, b2 = group[-1]
            if x1 <= a2 + 2 and a1 <= x2 + 2 and y1 <= b2 + 2 and b1 <= y2 + 2:
                group.append(box)
                break
        else:
            groups.append([box])
    merged = []
    for group in groups:
        array = np.array(group)
        merged.append(
            [
                int(array[:, 0].min()),
                int(array[:, 1].min()),
                int(array[:, 2].max()),
                int(array[:, 3].max()),
            ]
        )
    return merged


def entry_boxes(before, gray):
    """Integer [x1, y1, x2, y2] boxes of dark objects newly visible in `gray` but not `before`.

    Returns at most MAX_BOXES boxes, largest first. Any unusable input yields [].
    """
    valid_input = (
        cv2 is not None
        and isinstance(before, np.ndarray)
        and isinstance(gray, np.ndarray)
        and before.dtype == np.uint8
        and gray.dtype == np.uint8
        and before.ndim == 2
        and gray.shape == before.shape
        and 1 <= gray.shape[1] <= MAX_WIDTH
        and min(gray.shape) >= BLUR * 3
    )
    if not valid_input:
        return []
    height, width = gray.shape
    if gray.size < 400:
        return []
    smooth = lambda image: cv2.GaussianBlur(image, (BLUR, BLUR), 0)
    earlier, later = smooth(before), smooth(gray)
    change = float(cv2.absdiff(earlier, later).mean())
    if change >= CUT_DIFF or change <= STATIC_DIFF:
        return []  # a cut, or the same view
    aligned, valid = _align(earlier, later)
    drop = aligned.astype(np.int16) - later.astype(
        np.int16
    )  # positive: the pixel got darker
    candidate = (drop >= ARRIVAL_DROP) & valid
    core = candidate & (later <= DARK_MAX)
    if not core.any():
        return []
    _count, labels, stats, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8
    )
    total = gray.size
    boxes = []
    for index in np.argsort(-stats[1:, cv2.CC_STAT_AREA], kind="stable")[:64] + 1:
        x, y, w, h, area = (int(v) for v in stats[index])
        if area < MIN_COMPONENT or w * h > MAX_SHARE * total:
            continue
        inside = labels[y : y + h, x : x + w] == index
        strong = core[y : y + h, x : x + w] & inside
        if strong.sum() < MIN_CORE:
            continue  # darker but never dark: a shadow or a shading change
        # Keep the arrival's lighter parts only when they sit next to its dark core.
        near = (
            cv2.dilate(strong.astype(np.uint8), np.ones((2 * LINK + 1,) * 2, np.uint8))
            > 0
        )
        keep = strong | (inside & near)
        ys, xs = np.nonzero(keep)
        boxes.append(
            [
                x + int(xs.min()),
                y + int(ys.min()),
                x + int(xs.max()) + 1,
                y + int(ys.max()) + 1,
            ]
        )
    merged = []
    for box in _merge(boxes):
        x1, y1, x2, y2 = box
        if min(x2 - x1, y2 - y1) >= 2:
            merged.append([max(0, x1), max(0, y1), min(width, x2), min(height, y2)])
    merged.sort(key=lambda box: (-(box[2] - box[0]) * (box[3] - box[1]), box))
    return merged[:MAX_BOXES]
