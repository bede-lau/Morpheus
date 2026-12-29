"""One CPU-only geometry process per registered preview stream."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from threading import Lock


def _start(checkpoint=None, room_id=None, revisit=False, history=False):
    import cv2

    from .angle_survey import GeometryPreview
    from .survey_votes import kernel

    global _preview
    cv2.setNumThreads(1)
    kernel()  # Optional native path. Compile outside the first camera update.
    if checkpoint is None:
        _preview = GeometryPreview()
    else:
        from .preview_memory import PersistentPreview

        _preview = PersistentPreview(
            checkpoint, room_id, revisit=revisit, history=history
        )


def _observe(sequence, frame):
    return _preview(sequence, frame)


def _history():
    return _preview.history()


def _inventory():
    return _preview.inventory()


def _check_writer():
    return _preview.check_writer()


class PreviewProcess:
    """Single preview dispatcher with optional concurrent snapshot readers."""

    def __init__(self, *, checkpoint=None, room_id=None, revisit=False, history=False):
        if type(history) is not bool or (history and checkpoint is None):
            raise ValueError(
                "Preview history requires a preview checkpoint and a boolean flag"
            )
        self._keep_history = history
        self._lock = Lock()
        self._closed = False
        self._generation = 0
        if revisit and checkpoint is None:
            raise ValueError("A revisit requires a preview checkpoint")
        # Never fork an active accelerator runtime. The child has no database,
        # model handles or mutable track collection from the parent.
        self._pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )
        try:
            args = () if checkpoint is None else (checkpoint, room_id, revisit, history)
            self._pool.submit(_start, *args).result()
        except BaseException:
            self.close()
            raise

    def __call__(self, sequence, frame):
        # One request in flight. Newer offers replace the waiting frame in
        # the parent before it pays any serialization cost.
        with self._lock:
            self._check_open()
            self._generation += 1
            request = self._pool.submit(_observe, sequence, frame)
        return request.result()

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Preview process closed")

    def history(self):
        """Read the child's committed sightings without sending another exposure."""
        with self._lock:
            self._check_open()
            if not self._keep_history:
                return []
            request = self._pool.submit(_history)
        return request.result()

    def check_writer(self):
        """Use the child's loaded token, including before the first observation."""
        with self._lock:
            self._check_open()
            if not self._keep_history:
                raise RuntimeError("Preview inventory requires history=True")
            request = self._pool.submit(_check_writer)
        request.result()

    def inventory(self):
        """Read a committed snapshot from the same worker as observations."""
        with self._lock:
            self._check_open()
            if not self._keep_history:
                raise RuntimeError("Preview inventory requires history=True")
            generation = self._generation
            request = self._pool.submit(_inventory)
        result = request.result()
        with self._lock:
            self._check_open()
            superseded = self._generation != generation
        # A new frame may have overtaken the response in transit. The
        # child serialized an independent copy, safe to demote locally.
        if superseded:
            result["live"] = False
            for row in result["records"]:
                row["current"] = False
        return result

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown()
