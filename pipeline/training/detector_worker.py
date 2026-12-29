"""Run a frame detector on one background thread so tracking never waits on inference.

`submit` only copies the frame and replaces whatever was pending, so the newest
frame always wins. `poll` never blocks: it hands back each completed result once
and re-raises a detector exception until `reset`. Memory is bounded by one pending
frame copy and a short result queue. Nothing here touches a simulator.
"""

import math
import threading
from collections import deque
from numbers import Real

import numpy as np

MAX_RESULTS = 4
CLOSED = "DetectorWorker is closed."


class DetectorWorker:
    def __init__(self, detector):
        if not callable(detector):
            raise TypeError("detector must be callable.")
        self._detector = detector
        # One lock and its condition guard every field below; the detector itself runs unlocked.
        self._condition = threading.Condition()
        self._pending = (
            None  # (timestamp, frame copy, generation): the latest frame wins
        )
        self._results = deque(
            maxlen=MAX_RESULTS
        )  # (timestamp, frame copy, detector result)
        self._generation, self._failure, self._closed = 0, None, False
        self._busy = False  # a frame is being run right now
        self._thread = threading.Thread(
            target=self._serve, name="detector-worker", daemon=True
        )
        self._thread.start()

    def submit(self, rgb, timestamp):
        """Offer one frame; replaces any frame still waiting. Returns False when it replaced one."""
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or not rgb.size
        ):
            raise TypeError("rgb must be a uint8 image array.")
        if (
            isinstance(timestamp, bool)
            or not isinstance(timestamp, Real)
            or not math.isfinite(timestamp)
        ):
            raise ValueError("timestamp must be a finite number.")
        frame = np.array(
            rgb, copy=True
        )  # the caller may reuse its buffer straight away
        with self._condition:
            if self._closed:
                raise RuntimeError(CLOSED)
            replaced = self._pending is not None
            self._pending = (float(timestamp), frame, self._generation)
            self._condition.notify()
            return replaced

    def poll(self):
        """Return (timestamp, rgb, detector result) for one completed frame, or None.

        Never blocks. Raises the detector's exception, on every call, until `reset`.
        """
        with self._condition:
            if self._failure is not None:
                raise self._failure
            return self._results.popleft() if self._results else None

    def reset(self):
        """Forget every outstanding result, including a detection already in flight."""
        with self._condition:
            self._generation += 1
            self._pending, self._failure = None, None
            self._results.clear()

    def close(self):
        """Stop the thread after the current inference and refuse further frames."""
        with self._condition:
            self._closed, self._pending = True, None
            self._condition.notify_all()
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def _serve(self):
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._pending is None:
                    return  # closed with nothing in flight
                timestamp, frame, generation = self._pending
                self._pending, self._busy = None, True
            try:
                result = self._detector(frame)
            except Exception as exc:  # noqa: BLE001 - re-raised by poll in the tracking thread
                with self._condition:
                    self._busy = False
                    if generation == self._generation:
                        self._failure = exc
                continue
            with self._condition:
                self._busy = False
                if generation == self._generation and not self._closed:
                    self._results.append((timestamp, frame, result))

    @property
    def busy(self):
        """True while a frame is being run; a False value with nothing pending means idle."""
        with self._condition:
            return self._busy
