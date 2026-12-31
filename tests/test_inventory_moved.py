"""Moved-object inspection is provisional and cannot advance either inventory."""

import sys
from types import ModuleType

import numpy as np
import pytest
from test_angle_survey import exposure, live_mapper, shifted
from test_mapper_inventory import _options, _seed, _unexpected
from test_mapper_return import observe_jobs, pair
from test_preview_revisit import _displaced

from pipeline.training.preview_memory import PersistentPreview, _Revisit


def _inspector(monkeypatch, inspect):
    module = ModuleType("pipeline.training.moved_inspection")
    module.inspect_moved = inspect
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _pose(frame, offset):
    pose = frame["world_from_camera"].copy()
    pose[1, 3] += offset
    return pose


def test_budget_rejected_before_dispatch_and_no_default_inspection(
    tmp_path, monkeypatch
):
    _inspector(monkeypatch, _unexpected)
    with live_mapper(**_options(tmp_path)) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        for value in (-1, 5, False, True, 1.5, "1", None):
            with pytest.raises(ValueError, match="moved_views"):
                mapper.inspect_inventory(
                    *pair(exposure()), capture_pair=_unexpected, moved_views=value
                )
        assert not jobs
        for stamp, kwargs in enumerate(({}, {"moved_views": 0})):
            result = mapper.inspect_inventory(
                *pair(exposure(stamp)), capture_pair=_unexpected, **kwargs
            )
            assert set(result) == {"mapped", "previews", "inventory"}


@pytest.mark.parametrize("isolated", [False, True])
def test_only_registered_primary_detail_and_preview_reach_inspector(
    tmp_path, monkeypatch, isolated
):
    options = _options(tmp_path)
    _seed(options)
    with live_mapper(**options, isolated_preview=isolated) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        captured = []
        primary = pair(shifted(2))

        def capture(pose):
            captured.append(pair(_displaced(3 + len(captured), pose)))
            return captured[-1]

        def inspect(frames, previews, *, capture_side, max_views):
            assert max_views == 4
            assert [f["stamp"] for f in frames] == [2, 3]
            assert [p["stamp"] for p in previews] == [2, 3]
            assert previews[-1]["regions"][0]["preview_id"] == 1
            for frame, (_, high) in zip(frames, [primary, *captured], strict=True):
                np.testing.assert_array_equal(frame["depth"], high["depth"])
                assert not np.shares_memory(frame["depth"], high["depth"])
            before = mapper.preview_inventory()
            reports = []
            for i in range(max_views):
                pose = _pose(frames[0], 0.015 * (i + 1))
                side = capture_side(pose)
                np.testing.assert_array_equal(side["world_from_camera"], pose)
                high = captured[-1][1]
                np.testing.assert_array_equal(side["rgb"], high["rgb"])
                assert not np.shares_memory(side["rgb"], high["rgb"])
                assert mapper.preview_inventory() == before
                reports.append({"stamp": side["stamp"]})
            return reports

        _inspector(monkeypatch, inspect)
        result = mapper.inspect_inventory(*primary, capture_pair=capture, moved_views=4)
        assert len(captured) == 5
        assert result["moved_inspections"] == [{"stamp": t} for t in range(4, 8)]
        assert len(jobs) == 2
        assert result["mapped"] == [j.mapped.result() for j in jobs]
        assert result["previews"] == [j.preview.result() for j in jobs]
        assert result["inventory"] == mapper.preview_inventory()
        assert mapper._pool.submit(mapper._room._memory._frame).result()[1] == 3
    with live_mapper(**options) as reopened:
        saved = reopened.preview_inventory()
        assert saved["stamp"] == saved["records"][0]["last_seen"] == 3


@pytest.mark.parametrize(
    "fault",
    ["pose", "registration", "stamp", "duplicate", "budget", "changed", "closed"],
)
def test_invalid_side_cannot_be_measured_or_written(tmp_path, monkeypatch, fault):
    with live_mapper(**_options(tmp_path)) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        calls = []
        received = []

        def inspect(frames, previews, *, capture_side, max_views):
            for offset in (0.02, 0.02 if fault == "duplicate" else 0.04):
                received.append(capture_side(_pose(frames[0], offset)))
            pytest.fail("Invalid second capture accepted")

        def capture(pose):
            calls.append(pose)
            if len(calls) == 1:
                return pair(exposure(1, pose))
            if fault == "pose":
                pose[0, 3] += 0.02
            elif fault == "changed":
                low, high = pair(exposure(2))
                mapper.submit(**low, preview_detail=high).result()
            elif fault == "closed":
                mapper.close()
            low, high = pair(exposure(1 if fault == "stamp" else 3, pose))
            if fault == "registration":
                high["stamp"] += 1
            return low, high

        _inspector(monkeypatch, inspect)
        with pytest.raises(RuntimeError if fault == "closed" else ValueError):
            mapper.inspect_inventory(
                *pair(exposure()),
                capture_pair=capture,
                moved_views=1 if fault == "budget" else 2,
            )
        assert len(received) == 1 and len(calls) == 2 - (fault == "budget")
        assert len(jobs) == 1 + (fault == "changed")
        if fault not in ("changed", "closed"):
            assert mapper.preview_inventory()["stamp"] == 0


def test_empty_then_initial_reference_has_no_moved_candidates(tmp_path):
    with live_mapper(**_options(tmp_path)) as mapper:
        for stamp, gap in enumerate((True, False)):
            result = mapper.inspect_inventory(
                *pair(exposure(stamp, gap=gap)), capture_pair=_unexpected, moved_views=2
            )
            assert result["moved_inspections"] == []
            assert (result["inventory"]["reference_digest"] is None) is gap


def test_remeasured_span_stays_out_of_primary_and_history(tmp_path, monkeypatch):
    options = _options(tmp_path)
    _seed(options)

    # Simulate the extra primary pose normally requested when another candidate
    # is unresolved. All frame processing, identity and measurement are real.
    def advance(self, sequence, frame, regions):
        return _pose(frame, 0.02).tolist() if frame["stamp"] == 3 else None

    monkeypatch.setattr(_Revisit, "advance", advance)
    stamps = iter((3, 4, 5))

    def capture(pose):
        return pair(_displaced(next(stamps), pose))

    with live_mapper(**options) as mapper:
        result = mapper.inspect_inventory(
            *pair(shifted(2)), capture_pair=capture, moved_views=2
        )
        (measurement,) = result["moved_inspections"]
        (row,) = measurement["regions"]
        assert row["preview_id"] == 1 and row["relocated_side_stamp"] == 5
        assert row["relocated_previous_stamp"] == 3
        assert row["relocated_surface"]["span_m"] == pytest.approx(
            [0.32, 0.28, 0], abs=0.012
        )
        assert [r["stamp"] for r in result["mapped"]] == [2, 3, 4]
        assert "relocated_surface" not in result["previews"][-1]["regions"][0]
    with live_mapper(**options) as reopened:
        saved = reopened.preview_inventory()
        assert saved["stamp"] == saved["records"][0]["last_seen"] == 4
        assert "relocated_surface" not in saved["records"][0]


def test_checkpoint_replaced_during_extra_capture(tmp_path, monkeypatch):
    options = _options(tmp_path)
    with live_mapper(**options) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)

        def inspect(frames, previews, *, capture_side, max_views):
            capture_side(_pose(frames[0], 0.02))
            pytest.fail("Superseded writer accepted an extra capture")

        def capture(pose):
            other = PersistentPreview(
                options["preview_checkpoint"], "live", history=True
            )
            other(0, pair(exposure(1, gap=True))[1])
            return pair(exposure(2, pose, gap=True))

        _inspector(monkeypatch, inspect)
        with pytest.raises(ValueError, match="Room changed"):
            mapper.inspect_inventory(
                *pair(exposure()), capture_pair=capture, moved_views=1
            )
        assert len(jobs) == 1


class _LazyFrame(dict):
    """Simulate another write while materializing a camera's returned mapping."""

    def __init__(self, frame, on_read):
        super().__init__(frame)
        self.on_read = on_read

    def __getitem__(self, key):
        if self.on_read is not None:
            once, self.on_read = self.on_read, None
            once()
        return super().__getitem__(key)


def test_recheck_after_materializing_primary_before_dispatch(tmp_path, monkeypatch):
    options = _options(tmp_path)
    _seed(options)
    with live_mapper(**options) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)

        def write():
            native, high = pair(shifted(3))
            job = mapper.submit(**native, preview_detail=high)
            job.mapped.result()
            job.preview.result()

        def capture(pose):
            native, high = pair(_displaced(4, pose))
            return native, _LazyFrame(high, write)

        with pytest.raises(ValueError, match="Room changed"):
            mapper.inspect_inventory(*pair(shifted(2)), capture_pair=capture)
        assert [job.mapped.result()["stamp"] for job in jobs] == [2, 3]
        assert mapper.preview_inventory()["stamp"] == 3


@pytest.mark.parametrize("during", ["snapshot", "measurement"])
@pytest.mark.parametrize("writer", ["reentry", "checkpoint"])
def test_superseded_side_cannot_be_consumed_or_published(
    tmp_path, monkeypatch, during, writer
):
    options = _options(tmp_path)
    with live_mapper(**options) as mapper:
        observed = []

        def write():
            if writer == "reentry":
                mapper.inspect_inventory(*pair(exposure(2)), capture_pair=_unexpected)
            else:
                other = PersistentPreview(
                    options["preview_checkpoint"], "live", history=True
                )
                other(0, pair(exposure(2))[1])

        def capture(pose):
            native, high = pair(exposure(1, pose))
            if during == "snapshot":
                native = _LazyFrame(native, write)
            return native, high

        def inspect(frames, previews, *, capture_side, max_views):
            observed.append(capture_side(_pose(frames[0], 0.02))["stamp"])
            if during == "measurement":
                write()
            return []

        _inspector(monkeypatch, inspect)
        with pytest.raises(ValueError, match="Room changed"):
            mapper.inspect_inventory(
                *pair(exposure()), capture_pair=capture, moved_views=1
            )
        assert observed == ([] if during == "snapshot" else [1])
