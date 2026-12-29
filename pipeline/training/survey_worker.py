"""Ordered, bounded, read-only survey work outside the SQLite writer."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore


class SurveyResult(Future):
    """The mapped future is available before the combined replay result."""

    def attach(self, mapped):
        self.mapped = mapped
        mapped.add_done_callback(self._mapped)
        return self

    def cancel(self):
        # A completed write cannot be cancelled while its survey drains.
        return self.mapped.cancel()

    def _mapped(self, mapped):
        if mapped.cancelled():
            super().cancel()
            # No executor will pick up this proxy to notify wait()/as_completed().
            self.set_running_or_notify_cancel()
        elif mapped.exception() is not None:
            self.set_exception(mapped.exception())
        else:
            self._survey.add_done_callback(self._finish)

    def _finish(self, survey):
        if survey.exception() is not None:
            self.set_exception(survey.exception())
        else:
            # Do not add keys to a dictionary already published to a reader.
            self.set_result({**self.mapped.result(), **survey.result()})


class SurveyWorker:
    """One running frame and one waiting frame. Never wait for capacity."""

    def __init__(self, *, regions=False):
        self._regions = regions
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="room-survey"
        )
        self._slots = BoundedSemaphore(2)
        self._survey = None
        self._last = None

    def close(self):
        self._executor.shutdown()

    def offer(self, sequence, frame, patches, rows, records):
        if not self._slots.acquire(blocking=False):
            skipped = Future()
            skipped.set_result({"survey_skipped": "busy"})
            return skipped
        try:
            # Only copy the reference fields needed by the survey. The caller
            # can edit a published object without changing the worker's trust.
            snapshot = {
                "stamp": frame["stamp"],
                "objects": [
                    {
                        "id": r["id"],
                        "name": r.get("name"),
                        "dimensions": r.get("dimensions"),
                    }
                    for r in (() if self._regions else records)
                ],
                "detections": rows,
            }
            return self._executor.submit(self._run, sequence, frame, patches, snapshot)
        except BaseException:
            self._slots.release()
            raise

    def _run(self, sequence, frame, patches, snapshot):
        try:
            if self._survey is None:
                if self._regions:
                    from .region_survey import RegionSurvey

                    survey = RegionSurvey(snapshot, frame)
                else:
                    if not patches:
                        return {"survey_skipped": "no_reference"}
                    from .angle_survey import AngleSurvey

                    survey = AngleSurvey(
                        snapshot, frame, follow_moves=True, _patches=patches
                    )
                if not survey.keys:
                    return {"survey_skipped": "no_reference"}
                self._survey = survey
                self._reference_stamp = frame["stamp"]
                self._last = sequence
                return {}
            if self._regions:
                witness = self._survey.observe(snapshot, frame)
            else:
                if sequence != self._last + 1:
                    # Gaps break two-view confirmation, not the frozen reference.
                    self._survey.interrupt()
                witness = self._survey.observe(frame, _patches=patches)
            self._last = sequence
            return {
                "survey_observation": {
                    **witness,
                    "reference_stamp": self._reference_stamp,
                }
            }
        finally:
            self._slots.release()
