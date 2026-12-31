"""Registered inventory revisits are bounded and never transfer preview IDs."""

import numpy as np
import pytest
from test_angle_survey import exposure, live_mapper, shifted
from test_mapper_return import observe_jobs, pair
from test_preview_revisit import _displaced, _pending

from pipeline.training.preview_memory import PersistentPreview


def _options(tmp_path):
    return {
        "latest_keyframe": True,
        "geometry_preview": True,
        "preview_checkpoint": tmp_path / "preview.sqlite",
        "preview_revisit": True,
        "preview_history": True,
    }


def _unexpected(_pose):
    pytest.fail("No camera request expected")


def _seed(options):
    with live_mapper(**options) as mapper:
        for frame in (exposure(), exposure(1, gap=True)):
            result = mapper.inspect_inventory(*pair(frame), capture_pair=_unexpected)
            assert len(result["previews"]) == len(result["mapped"]) == 1
        return result["inventory"]


@pytest.mark.parametrize("isolated", [False, True])
def test_moved_object_recovered_only_after_fresh_requested_pair(
    tmp_path, monkeypatch, isolated
):
    options = _options(tmp_path)
    before = _seed(options)
    with live_mapper(**options, isolated_preview=isolated) as mapper:
        assert not mapper.preview_inventory()["live"]
        jobs = observe_jobs(mapper, monkeypatch)

        def capture(pose):
            assert len(jobs) == 1 and jobs[0].done() and jobs[0].preview.done()
            assert not mapper.preview_inventory()["records"][0]["current"]
            assert isinstance(pose, np.ndarray) and pose.shape == (4, 4)
            return pair(_displaced(3, pose))

        result = mapper.inspect_inventory(*pair(shifted(2)), capture_pair=capture)
        assert result["mapped"] == [job.mapped.result() for job in jobs]
        assert result["previews"] == [job.preview.result() for job in jobs]
        assert [p["stamp"] for p in result["mapped"]] == [2, 3]
        first, last = result["previews"]
        assert first["regions"][0]["preview_id"] is None
        assert last["regions"][0]["preview_id"] == 1
        assert all(
            "preview_id" not in row and not row.get("registered_return")
            for report in result["mapped"]
            for row in report["detections"]
        )
        snapshot = result["inventory"]
        assert snapshot["reference_digest"] == before["reference_digest"]
        (row,) = snapshot["records"]
        assert row["current"] and row["reference_cleared"] and row["last_seen"] == 3
        assert row["position"][0] == pytest.approx(0.31, abs=0.01)
        assert {"id", "name", "dimensions"}.isdisjoint(row)
        row["position"].clear()
        assert len(mapper.preview_inventory()["records"][0]["position"]) == 3


def test_unresolved_hypothesis_stops_after_three_revisits(tmp_path, monkeypatch):
    options = _options(tmp_path)
    _seed(options)
    _pending(monkeypatch, {0})
    poses = []

    def capture(pose):
        poses.append(pose)
        return pair(_displaced(2 + len(poses), pose))

    with live_mapper(**options) as mapper:
        result = mapper.inspect_inventory(*pair(shifted(2)), capture_pair=capture)
        assert len(poses) == 3
        assert [p["stamp"] for p in result["previews"]] == [2, 3, 4, 5]
        assert not result["inventory"]["records"][0]["current"]


@pytest.mark.parametrize(
    "fault", ["stamp", "pose", "detail", "calibration", "newer", "writer", "closed"]
)
def test_invalid_or_superseded_callback_never_reaches_mapper(
    tmp_path, monkeypatch, fault
):
    options = _options(tmp_path)
    _seed(options)
    with live_mapper(**options) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)

        def capture(pose):
            if fault == "closed":
                mapper.close()
            elif fault == "pose":
                pose[1, 3] += 0.02
            elif fault == "newer":
                low, high = pair(shifted(3))
                mapper.submit(**low, preview_detail=high).result(timeout=5)
            elif fault == "writer":
                other = PersistentPreview(
                    options["preview_checkpoint"], "live", history=True
                )
                other(0, pair(shifted(3))[1])
            low = _displaced(2 if fault == "stamp" else 4, pose)
            if fault == "calibration":
                low["intrinsics"][0, 0] += 3
            low, high = pair(low)
            if fault == "detail":
                high["stamp"] += 1
            return low, high

        error = RuntimeError if fault == "closed" else ValueError
        with pytest.raises(error):
            mapper.inspect_inventory(*pair(shifted(2)), capture_pair=capture)
        assert len(jobs) == 1 + (fault == "newer")
        assert (
            jobs[0].preview.result()["stamp"] == jobs[0].mapped.result()["stamp"] == 2
        )


def test_invalid_primary_rejected_before_any_advance(tmp_path, monkeypatch):
    options = _options(tmp_path)
    _seed(options)
    with live_mapper(**options) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        with pytest.raises(ValueError, match="increasing"):
            mapper.inspect_inventory(*pair(shifted(1)), capture_pair=_unexpected)
        with pytest.raises(ValueError, match="same camera"):
            mapper.inspect_inventory(
                shifted(2), pair(shifted(3))[1], capture_pair=_unexpected
            )
        with pytest.raises(TypeError, match="callback"):
            mapper.inspect_inventory(*pair(shifted(2)), capture_pair=None)
        assert not jobs and mapper.preview_inventory()["stamp"] == 1
    with pytest.raises(RuntimeError, match="closed"):
        mapper.inspect_inventory(*pair(shifted(2)), capture_pair=_unexpected)


@pytest.mark.parametrize("disabled", ["preview_history", "preview_revisit"])
def test_persistent_history_and_revisit_required(tmp_path, disabled):
    options = _options(tmp_path)
    options[disabled] = False
    with live_mapper(**options) as mapper, pytest.raises(ValueError, match="revisit"):
        mapper.inspect_inventory(*pair(exposure()), capture_pair=_unexpected)


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("state", ["new", "waiting", "reopened", "live"])
def test_superseded_checkpoint_blocks_before_native_dispatch(
    tmp_path, monkeypatch, isolated, state
):
    options = _options(tmp_path)
    checkpoint = options["preview_checkpoint"]
    if state == "reopened":
        _seed(options)

    with live_mapper(**options, isolated_preview=isolated) as mapper:
        if state in ("live", "waiting"):
            mapper.inspect_inventory(
                *pair(exposure(0, gap=state == "waiting")), capture_pair=_unexpected
            )
        jobs = observe_jobs(mapper, monkeypatch)
        before = mapper._pool.submit(mapper._room._memory._frame).result()
        other = PersistentPreview(checkpoint, "live", history=True, revisit=True)
        other(0, pair(exposure(2, gap=state in ("new", "waiting")))[1])
        prior = mapper.preview_inventory()
        assert not prior["live"]
        with pytest.raises(RuntimeError, match="Stale preview writer"):
            mapper.inspect_inventory(*pair(exposure(3)), capture_pair=_unexpected)
        assert not jobs
        assert mapper._pool.submit(mapper._room._memory._frame).result() == before
        assert mapper.preview_inventory() == prior
        assert other.inventory()["stamp"] == 2


@pytest.mark.parametrize("isolated", [False, True])
def test_waiting_preflight_allows_fresh_reference_in_same_room(tmp_path, isolated):
    options = _options(tmp_path)
    with live_mapper(**options, isolated_preview=isolated) as mapper:
        first = mapper.inspect_inventory(
            *pair(exposure(0, gap=True)), capture_pair=_unexpected
        )
        assert first["inventory"]["reference_digest"] is None
        other = PersistentPreview(
            options["preview_checkpoint"], "elsewhere", history=True
        )
        other(0, pair(exposure(4))[1])
        result = mapper.inspect_inventory(*pair(exposure(1)), capture_pair=_unexpected)
        assert result["inventory"]["live"]
        assert result["inventory"]["records"][0]["current"]
