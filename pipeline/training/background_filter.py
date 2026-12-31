"""RGB-only rejection of detections that keep landing on unchanged fixed scenery.

A region of the frame is "fixed scenery" when its pixels have not changed since the
filter started (or last re-baselined after camera motion) and it is not an object
known at startup. A detector box over such a region is dropped once it has recurred.
Anything else is kept: pixels that changed (a newly arrived item, even one that then
sits still), objects known at startup, any frame where the camera moved, and every
box while the filter is still learning. Invalid input keeps every box.

Pixels alone cannot tell an object present at startup from a fixed structure that
was also present: both never change. Objects known at startup are therefore those
reported in the filter's very first update or registered with `trust`. That suits a
perception whose first frame discovers objects synchronously and whose detector
boxes arrive later. A later re-baseline after camera motion trusts nothing new.
"""

import numpy as np

try:
    import cv2
except ImportError:  # Without OpenCV nothing can be judged, so nothing is rejected.
    cv2 = None


MIN_SEEN = 8  # recurrences over unchanged pixels before a box is scenery
PAN_SHARE = (
    0.5  # share of a quarter-size view that must change for it to be camera motion
)
CHANGE = 24  # a pixel changed if it differs this much from the baseline
CHANGED_SHARE = 0.08  # changed part of a box that makes it foreground
SAME_IOU = 0.5
SCALE = 4
MIN_TEMPLATE = 8  # remembered arrivals are at least this wide and tall
MAX_TEMPLATE = 128  # and at most this, so only object-like regions are remembered
MAX_ARRIVED = 16
ARRIVED_MATCH = (
    0.9  # correlation with a remembered arrival that recognises it after a pan
)


def _box(box, shape):
    try:
        if (
            (isinstance(box, np.ndarray) and box.ndim != 1)
            or isinstance(box, (str, bytes))
            or len(box) != 4
        ):
            return None
        x1, y1, x2, y2 = (int(v) for v in box)
    except (TypeError, ValueError, OverflowError):
        return None
    height, width = shape
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    return x1, y1, x2, y2


def _overlap(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0 else 0.0


def _small(gray):
    return cv2.resize(
        gray,
        (max(1, gray.shape[1] // SCALE), max(1, gray.shape[0] // SCALE)),
        interpolation=cv2.INTER_AREA,
    )


class BackgroundFilter:
    def __init__(self):
        self.trusted = []  # boxes registered as objects present at the start
        self._baseline = None  # the frame everything is compared against
        self._previous = None  # quarter-size, to notice camera motion cheaply
        self._changed = None  # pixels that have differed from the baseline so far
        self._frames = 0  # updates since the baseline
        self._begun = False  # the filter has taken its first baseline
        self._known = []  # trusted boxes plus those reported in the first update
        self._seen = []  # [box, recurrences] over unchanged pixels
        self._arrived = []  # looks of regions that changed, kept across camera moves

    def trust(self, *boxes):
        """Register objects known to be present at startup; boxes over them are always kept."""
        for box in boxes:
            valid = _box(box, (1 << 30, 1 << 30))
            if valid is not None:
                self.trusted.append(valid)
                self._known.append(valid)

    def reset(self):
        """Forget the baseline and everything learned; the next update starts over."""
        self._baseline = self._previous = self._changed = None
        self._begun = False
        self._frames = 0
        self._known = list(self.trusted)
        self._seen.clear()
        self._arrived.clear()

    def _remember(self, gray, box):
        """Keep the look of a region that changed, so it is known after a camera move."""
        x1, y1, x2, y2 = box
        if (
            MIN_TEMPLATE <= min(x2 - x1, y2 - y1)
            and max(x2 - x1, y2 - y1) <= MAX_TEMPLATE
        ):
            self._arrived.append(
                ((x2 - x1, y2 - y1), np.array(gray[y1:y2, x1:x2], copy=True))
            )
            del self._arrived[:-MAX_ARRIVED]

    def _is_arrived(self, gray, box):
        x1, y1, x2, y2 = box
        crop = gray[y1:y2, x1:x2].astype(np.float32)
        for size, template in self._arrived:
            if (
                size == (x2 - x1, y2 - y1)
                and float(
                    cv2.matchTemplate(
                        crop, template.astype(np.float32), cv2.TM_CCOEFF_NORMED
                    )[0, 0]
                )
                >= ARRIVED_MATCH
            ):
                return True
        return False

    def _start(self, gray, small):
        self._baseline, self._previous = gray.copy(), small
        self._changed = np.zeros(gray.shape, bool)
        self._frames, self._seen = 0, []
        self._known = list(self.trusted)
        # Only the filter's first ever update may vouch for boxes on its own.
        self._first_ever = not self._begun
        self._begun = True

    def update(self, gray, boxes):
        """One keep flag per box, in order. Never rejects unless it can see the frame."""
        if boxes is None or isinstance(boxes, (str, bytes)):
            boxes = []
        else:
            boxes = list(boxes)
        if (
            cv2 is None
            or not isinstance(gray, np.ndarray)
            or gray.dtype != np.uint8
            or gray.ndim != 2
            or min(gray.shape) < SCALE * 2
        ):
            return [True] * len(boxes)
        # The baseline is taken on the very first update, whether or not any box arrived with it.
        small = _small(gray)
        if self._baseline is None or self._baseline.shape != gray.shape:
            self._start(gray, small)
        elif (
            self._frames > 0
            and float((cv2.absdiff(small, self._previous) > CHANGE).mean()) > PAN_SHARE
        ):
            self._start(
                gray, small
            )  # the camera moved or the scene changed: earlier learning is void
        self._previous = small
        self._changed |= cv2.absdiff(gray, self._baseline) > CHANGE
        self._frames += 1
        first = self._frames == 1 and self._first_ever
        if not boxes:
            return []
        keep, seen = [], []
        for raw in boxes:
            box = _box(raw, gray.shape)
            if box is None:
                keep.append(True)
                continue
            if first:
                self._known.append(box)
            x1, y1, x2, y2 = box
            if float(self._changed[y1:y2, x1:x2].mean()) >= CHANGED_SHARE or any(
                _overlap(box, old) >= SAME_IOU for old in self._known
            ):
                keep.append(True)  # arrived, moved, or known at startup
                self._remember(gray, box)
                continue
            if self._is_arrived(gray, box):
                self._known.append(box)
                del self._known[: -4 * MAX_ARRIVED]
                keep.append(
                    True
                )  # the same look as something that arrived earlier, e.g. after a pan
                continue
            count = (
                next(
                    (old[1] for old in self._seen if _overlap(box, old[0]) >= SAME_IOU),
                    0,
                )
                + 1
            )
            seen.append([box, count])
            keep.append(count < MIN_SEEN)
        self._seen = seen
        return keep
