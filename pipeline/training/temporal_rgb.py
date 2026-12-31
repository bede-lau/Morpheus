"""Track one object phrase across a single RGB stream, re-detecting on a fixed interval.

`TemporalTracker.update(rgb, timestamp)` alternates full detector calls (by default
`mono_rgb.locate`) with cheap OpenCV checks that carry the last detected box
forward. Between detections the box is translated by the peak of a local template
match against the previous frame, then the shifted patch must be re-localised
against the crop saved at detection to limit drift. Predictions never create a
track or change its identity. An uncertain match triggers loss or re-detection.
No depth, identifiers, colour rules, simulator state or actions are used.
"""

import math
from numbers import Real

import numpy as np

from . import mono_rgb

STATUSES = ("selected", "tracked", "absent", "ambiguous", "invalid", "lost")
DEFAULT_INTERVAL = 4
MAX_GAP = 0.6
BLACKOUT_MEAN = 6.0
BLANK_STD = 1.0
SCENE_CUT_DIFF = 40.0
SEARCH_MIN = 16
SEARCH_FRACTION = 0.5
REFERENCE_PAD = 6
REFERENCE_TOLERANCE = 3
PEAK_MIN = 0.7
PEAK_MARGIN = 0.1
PEAK_EXCLUSION = 3
PEAK_EXCLUSION_FRACTION = 0.25
APPEARANCE_MIN = 0.8
HISTOGRAM_MIN = 0.9
SAME_TRACK_IOU = 0.3
FLAT_RATIO = 0.3


try:
    import cv2
except ImportError:  # Without OpenCV every frame needs the detector.
    cv2 = None


def _histogram(rgb_crop):
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb_crop), cv2.COLOR_RGB2HSV)
    return cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])


def _peak(match, template):
    """Best template peak, the strongest response outside its neighbourhood, and its position.

    The excluded neighbourhood grows with the template, so the wide shoulder of one
    peak is never mistaken for a rival. No rival at all reads as -1.
    """
    exclusion = max(
        PEAK_EXCLUSION, math.ceil(PEAK_EXCLUSION_FRACTION * min(template.shape))
    )
    row, col = np.unravel_index(int(np.argmax(match)), match.shape)
    masked = match.copy()
    masked[
        max(0, row - exclusion) : row + exclusion + 1,
        max(0, col - exclusion) : col + exclusion + 1,
    ] = -np.inf
    runner = float(masked.max()) if np.isfinite(masked).any() else -1.0
    return float(match[row, col]), max(runner, -1.0), (int(col), int(row))


def _unambiguous(value, runner):
    return value >= PEAK_MIN and (runner < 0.0 or value - runner >= PEAK_MARGIN)


def _region(box, pad, shape):
    height, width = shape
    x1, y1, x2, y2 = box
    return (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(width, x2 + pad),
        min(height, y2 + pad),
    )


def _iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0.0 else 0.0


def _box_in_frame(box, shape):
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(
            isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in box
        )
        and 0 <= box[0] < box[2] <= shape[1]
        and 0 <= box[1] < box[3] <= shape[0]
    )


def translate(rgb, gray, previous, previous_box, reference, reference_histogram):
    """Move one box with the image motion and test the moved patch against the reference.

    Returns (box, checks, reason); `box` is None when the track cannot be carried.
    """
    width, height = previous_box[2] - previous_box[0], previous_box[3] - previous_box[1]
    checks = {}
    x1, y1, x2, y2 = previous_box
    if reference.shape != (height, width) or previous.shape != gray.shape:
        return None, checks, "invalid_evidence"

    def search(template, box, pad):
        rx1, ry1, rx2, ry2 = _region(box, pad, gray.shape)
        if rx2 - rx1 < template.shape[1] or ry2 - ry1 < template.shape[0]:
            return None
        # 8-bit normalised correlation loses precision on large templates.
        value, runner, at = _peak(
            cv2.matchTemplate(
                gray[ry1:ry2, rx1:rx2].astype(np.float32),
                template.astype(np.float32),
                cv2.TM_CCOEFF_NORMED,
            ),
            template,
        )
        return value, runner, (rx1 + at[0], ry1 + at[1])

    pad = max(SEARCH_MIN, int(SEARCH_FRACTION * max(width, height)))
    motion = search(np.ascontiguousarray(previous[y1:y2, x1:x2]), previous_box, pad)
    if motion is None or not np.isfinite(motion[:2]).all():
        return None, checks, "invalid_evidence"
    checks["motion_peak"], checks["motion_runner_up"] = motion[0], motion[1]
    if not _unambiguous(motion[0], motion[1]):
        return None, checks, "ambiguous_motion_peak"
    moved = (motion[2][0], motion[2][1], motion[2][0] + width, motion[2][1] + height)
    found = search(reference, moved, REFERENCE_PAD)
    if found is None or not np.isfinite(found[:2]).all():
        return None, checks, "invalid_evidence"
    checks["reference_peak"], checks["reference_runner_up"] = found[0], found[1]
    checks["motion"] = float(
        math.hypot(motion[2][0] - previous_box[0], motion[2][1] - previous_box[1])
    )
    checks["reference_offset"] = float(
        math.hypot(found[2][0] - moved[0], found[2][1] - moved[1])
    )
    if not _unambiguous(found[0], found[1]):
        return None, checks, "ambiguous_reference_peak"
    if checks["reference_offset"] > REFERENCE_TOLERANCE:
        return None, checks, "disagreement"
    box = [found[2][0], found[2][1], found[2][0] + width, found[2][1] + height]
    crop = np.ascontiguousarray(rgb[box[1] : box[3], box[0] : box[2]])
    checks["histogram"] = float(
        cv2.compareHist(reference_histogram, _histogram(crop), cv2.HISTCMP_CORREL)
    )
    checks["flat"] = float(
        gray[box[1] : box[3], box[0] : box[2]].std() / max(1e-6, reference.std())
    )
    if not np.isfinite(list(checks.values())).all():
        return None, checks, "invalid_evidence"
    if checks["flat"] < FLAT_RATIO:
        return None, checks, "occlusion"
    if checks["reference_peak"] < APPEARANCE_MIN:
        return None, checks, "identity_swap"
    if checks["histogram"] < HISTOGRAM_MIN:
        return None, checks, "disagreement"
    return [int(v) for v in box], checks, "held"


class TemporalTracker:
    def __init__(
        self,
        query,
        detector=mono_rgb.locate,
        interval=DEFAULT_INTERVAL,
        *,
        recheck=False,
    ):
        if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
            raise ValueError("interval must be a positive number of frames.")
        if not callable(detector):
            raise TypeError("detector must be callable.")
        self.recheck = recheck
        self._refresh = False
        self.query, self.detector, self.interval = query, detector, interval
        self._track_id, self._box, self._reference, self._histogram = (
            None,
            None,
            None,
            None,
        )
        self._previous, self._shape = None, None
        self._high_water, self._age, self._created = None, 0, 0

    def _report(self, status, reason, timestamp, **details):
        box = details.pop("box", self._box)
        return dict(
            status=status,
            reason=reason,
            box=None if box is None else [int(v) for v in box],
            track_id=None if self._track_id is None else int(self._track_id),
            detector_called=details.pop("detector_called", False),
            timestamp=None if timestamp is None else float(timestamp),
            age=int(self._age),
            query=self.query,
            **details,
        )

    def _end(self):
        """End the current track; a detection is required before anything is tracked again."""
        self._track_id, self._box, self._reference, self._histogram = (
            None,
            None,
            None,
            None,
        )
        self._previous, self._age = None, 0

    def update(self, rgb, timestamp):
        """Advance the tracker by one RGB frame and return a JSON-safe report."""
        try:
            malformed = (
                isinstance(timestamp, bool)
                or not isinstance(timestamp, Real)
                or not math.isfinite(timestamp)
                or timestamp < 0
            )
        except (TypeError, OverflowError):
            malformed = True
        if not malformed:
            # The high-water mark survives stale calls, so an old frame can never revive a track.
            stale = self._high_water is not None and timestamp <= self._high_water
            gap = (
                self._high_water is not None and timestamp - self._high_water > MAX_GAP
            )
            if not stale:
                self._high_water = float(timestamp)
        if malformed or stale:
            had_track = self._track_id is not None
            self._end()
            self._previous = None
            return self._report(
                "lost" if had_track else "invalid",
                "invalid_timestamp" if malformed else "duplicate_or_stale_timestamp",
                None if malformed else timestamp,
            )
        if not mono_rgb._valid_frame(rgb):
            had_track = self._track_id is not None
            self._end()
            self._previous = None
            return self._report(
                "lost" if had_track else "invalid", "invalid_frame", timestamp
            )
        gray = (
            cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
            if cv2 is not None
            else None
        )
        changed = self._shape is not None and rgb.shape != self._shape
        self._shape = rgb.shape
        if gray is not None and (gray.mean() < BLACKOUT_MEAN or gray.std() < BLANK_STD):
            had_track = self._track_id is not None
            self._end()
            self._previous = None
            return self._report(
                "lost" if had_track else "invalid", "blackout", timestamp
            )
        events = []
        if changed:
            events.append("resolution_change")
        elif gap:
            events.append("gap")
        elif (
            gray is not None
            and self._previous is not None
            and cv2.absdiff(gray, self._previous).mean() > SCENE_CUT_DIFF
        ):
            events.append("scene_cut")
        if events:
            # The old track is void, but this frame is valid: only a fresh detection can recover.
            self._end()
        # `_age` counts tracked frames since the last detection: interval-1 fit between two detections.
        if (
            self._box is None
            or self._age >= self.interval - 1
            or gray is None
            or self._refresh
        ):
            return self._detect(rgb, gray, timestamp, events)
        box, checks, reason = translate(
            rgb, gray, self._previous, self._box, self._reference, self._histogram
        )
        if box is None:
            # A changed view can defeat template matching even with the object
            # still visible. Only a fresh grounding may supply coordinates.
            if self.recheck:
                return self._detect(rgb, gray, timestamp, ("recheck", reason))
            return self._lose(reason, timestamp, checks)
        self._box = box
        self._previous = gray
        self._age += 1
        return self._report("tracked", reason, timestamp, checks=checks)

    def request_refresh(self):
        """Ask for new semantic evidence on the next valid observation."""
        self._refresh = True

    def _lose(self, reason, timestamp, checks):
        had_track = self._track_id is not None
        self._end()
        self._previous = None
        return self._report(
            "lost" if had_track else "invalid", reason, timestamp, checks=checks
        )

    def _detect(self, rgb, gray, timestamp, events=()):
        self._age = 0
        self._refresh = False
        try:
            result = self.detector(rgb, self.query)
            status, box = result["status"], result.get("box")
            if status not in mono_rgb.STATUSES:
                raise ValueError("Unexpected detector status.")
        except (
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OSError,
            IndexError,
        ) as exc:
            self._end()
            self._previous = gray
            return self._report(
                "invalid",
                "detector_failed",
                timestamp,
                detector_called=True,
                error=type(exc).__name__,
            )
        if status != "selected" or not _box_in_frame(box, rgb.shape):
            self._end()
            self._previous = gray
            rejected = status != "selected"
            return self._report(
                status if rejected else "invalid",
                "detector_" + status if rejected else "detector_box_out_of_frame",
                timestamp,
                detector_called=True,
                detection=result if rejected else None,
            )
        x1, y1, x2, y2 = (int(v) for v in box)
        # A periodic detection continues the track when it lands on the predicted box, allowing
        # for one frame of motion; elsewhere it is a different object and a new identity.
        predicted = self._box
        fresh = self._track_id is None
        if not fresh:
            cx, cy, px, py = (
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                (predicted[0] + predicted[2]) / 2,
                (predicted[1] + predicted[3]) / 2,
            )
            reach = (
                max(predicted[2] - predicted[0], predicted[3] - predicted[1]) / 2
                + SEARCH_MIN
            )
            fresh = (
                _iou(predicted, [x1, y1, x2, y2]) < SAME_TRACK_IOU
                and math.hypot(cx - px, cy - py) > reach
            )
        if not fresh and gray is not None:
            # Proximity alone would silently join a replacement in the same spot.
            old = self._previous[
                predicted[1] : predicted[3], predicted[0] : predicted[2]
            ]
            current = cv2.resize(gray[y1:y2, x1:x2], (old.shape[1], old.shape[0]))
            similarity = float(
                cv2.matchTemplate(old, current, cv2.TM_CCOEFF_NORMED)[0, 0]
            )
            agreement = cv2.compareHist(
                self._histogram, _histogram(rgb[y1:y2, x1:x2]), cv2.HISTCMP_CORREL
            )
            fresh = (
                old.std() < BLANK_STD
                or current.std() < BLANK_STD
                or not math.isfinite(similarity)
                or similarity < 0.45
                or agreement < 0.8
            )
        if fresh:
            self._created += 1
            self._track_id = self._created
        self._box = [x1, y1, x2, y2]
        self._reference = (
            None if gray is None else np.ascontiguousarray(gray[y1:y2, x1:x2])
        )
        self._histogram = (
            None if cv2 is None else _histogram(np.ascontiguousarray(rgb[y1:y2, x1:x2]))
        )
        self._previous = gray
        return self._report(
            "selected",
            "_".join([*events, "acquired" if fresh else "redetected"]),
            timestamp,
            detector_called=True,
            detection=result,
        )
