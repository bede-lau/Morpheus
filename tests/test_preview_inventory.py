"""Preview identity and historical evidence must survive a restart without liveness."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from threading import Event

import pytest
from test_angle_survey import exposure, live_mapper, shifted
from test_geometry_fast import ramp

from pipeline.training import preview_process
from pipeline.training.preview_memory import PersistentPreview


def test_waiting_and_room_reference_scope(tmp_path):
    path = tmp_path / "room.sqlite"
    with pytest.raises(RuntimeError, match="history"):
        PersistentPreview(path, "desk").inventory()
    preview = PersistentPreview(path, "desk", history=True)
    empty = {
        "room_id": "desk",
        "reference_digest": None,
        "stamp": None,
        "live": False,
        "records": [],
    }
    assert preview.inventory() == empty
    preview(0, exposure(0, gap=True))
    assert preview.inventory() == dict(empty, stamp=0)
    preview(1, exposure(1))
    result = preview.inventory()
    assert result["live"] and result["records"][0]["current"]
    assert len(bytes.fromhex(result["reference_digest"])) == 32
    for database, room, frame in (
        (path, "other", exposure(1)),
        (tmp_path / "revision.sqlite", "desk", shifted(1)),
    ):
        other = PersistentPreview(database, room, history=True)
        other(0, frame)
        snapshot = other.inventory()
        assert snapshot["records"][0]["preview_id"] == 1
        assert snapshot["reference_digest"] != result["reference_digest"]


def test_detached_measurements_and_last_seen_are_not_fresh_after_reopen(tmp_path):
    path = tmp_path / "room.sqlite"
    preview = PersistentPreview(path, "desk", history=True)
    preview(0, ramp())
    preview(1, ramp(0.35))
    preview(2, dict(ramp(), stamp=2, name="ignored", dimensions=[1, 2, 3]))
    snapshot = preview.inventory()
    expected = json.loads(json.dumps(snapshot, allow_nan=False))
    (row,) = snapshot["records"]
    assert set(row) == {
        "preview_id",
        "last_seen",
        "position",
        "current",
        "reference_cleared",
        "measurement",
    }
    assert row["current"] and row["last_seen"] == 2
    assert row["measurement"]["stamp"] == 1
    row["position"][0] = row["measurement"]["span_m"][1] = 777
    snapshot["records"].clear()
    assert preview.inventory() == expected
    resumed = PersistentPreview(path, "desk", history=True)
    expected["live"] = expected["records"][0]["current"] = False
    assert resumed.inventory() == expected
    resumed(0, dict(ramp(), stamp=3))
    assert resumed.inventory()["records"][0]["current"]


def test_cleared_reference_can_coexist_with_fresh_moved_sighting(tmp_path):
    path = tmp_path / "room.sqlite"
    preview = PersistentPreview(path, "desk", history=True)
    preview(0, exposure())
    first = preview.inventory()
    (original,) = first["records"]
    assert original["current"] and not original["reference_cleared"]
    preview(1, exposure(1, gap=True))
    (vacated,) = preview.inventory()["records"]
    assert vacated == dict(original, current=False, reference_cleared=True)
    preview(2, shifted(2))
    assert preview.inventory()["records"] == [vacated]
    preview(3, shifted(3, camera=0.004))
    moved = preview.inventory()
    (current,) = moved["records"]
    assert moved["reference_digest"] == first["reference_digest"]
    assert current["current"] and current["reference_cleared"]
    assert current["last_seen"] == 3 and current["position"] != original["position"]
    reopened = PersistentPreview(path, "desk", history=True)
    assert reopened.inventory()["records"] == [dict(current, current=False)]


def test_other_writer_and_failed_checkpoint_cannot_publish_live_state(tmp_path):
    path = tmp_path / "room.sqlite"
    first = PersistentPreview(path, "desk", history=True)
    first(0, exposure())
    last = deepcopy(first.inventory())
    assert last["live"]
    second = PersistentPreview(path, "desk", history=True)
    second(0, exposure(1))
    last["live"] = last["records"][0]["current"] = False
    assert first.inventory() == last
    # Reading inventory cannot refresh the stale writer's concurrency token.
    with pytest.raises(RuntimeError, match="Stale"):
        first(1, exposure(2, gap=True))
    assert first.inventory() == last
    assert second.inventory()["records"][0]["current"]


def test_save_failure_preserves_prior_clearance_and_demotes_latest(
    tmp_path, monkeypatch
):
    preview = PersistentPreview(tmp_path / "room.sqlite", "desk", history=True)
    preview(0, exposure())
    before = preview.inventory()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(preview._store, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        preview(1, exposure(1, gap=True))
    before["live"] = before["records"][0]["current"] = False
    assert preview.inventory() == before


@pytest.mark.parametrize("stage", ["inference", "committed"])
@pytest.mark.parametrize("first_frame", [True, False])
def test_readers_never_wait_for_or_mix_in_flight_commits(
    tmp_path, monkeypatch, stage, first_frame
):
    preview = PersistentPreview(tmp_path / "room.sqlite", "desk", history=True)
    if not first_frame:
        preview(0, exposure())
    previous, history = preview.inventory(), preview.history()
    previous["live"] = False
    for row in previous["records"]:
        row["current"] = False
    entered, resume = Event(), Event()
    owner, method = (
        (type(preview._preview), "__call__")
        if stage == "inference"
        else (preview._store, "save")
    )
    original = getattr(owner, method)

    def pause(*args, **kwargs):
        result = original(*args, **kwargs)
        entered.set()
        assert resume.wait(5)
        return result

    monkeypatch.setattr(owner, method, pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        write = pool.submit(preview, 1, exposure(1, gap=not first_frame))
        try:
            assert entered.wait(5)
            assert pool.submit(preview.inventory).result(timeout=2) == previous
            assert pool.submit(preview.history).result(timeout=2) == history
        finally:
            resume.set()
        write.result()
    result = preview.inventory()
    assert result["live"] and result["stamp"] == 1
    assert result["records"][0]["current"] is first_frame


def test_isolated_mapper_reads_child_inventory_and_reopens_history(tmp_path):
    options = {
        "latest_keyframe": True,
        "geometry_preview": True,
        "isolated_preview": True,
        "preview_history": True,
        "preview_checkpoint": tmp_path / "room.sqlite",
    }
    with live_mapper(**options) as mapper:
        assert mapper.preview_inventory()["records"] == []
        for frame in (ramp(), ramp(0.35)):
            job = mapper.submit(**frame, boxes=[])
            job.preview.result(timeout=10)
            job.result(timeout=10)
        current = mapper.preview_inventory()
        assert current["live"] and current["records"][0]["current"]
        mapper.preview_inventory()["records"][0]["measurement"]["span_m"][0] = -1
        assert mapper.preview_inventory() == current
    with pytest.raises(RuntimeError, match="closed"):
        mapper.preview_inventory()
    with live_mapper(**options) as reopened:
        current["live"] = current["records"][0]["current"] = False
        assert reopened.preview_inventory() == current


@pytest.mark.parametrize("race", ["disabled", "close", "newer"])
def test_isolated_inventory_fences_in_flight_child_response(
    tmp_path, monkeypatch, race
):
    entered, reply = Event(), Future()

    class Pool:
        def __init__(self, **kwargs):
            pass

        def submit(self, operation, *args):
            if operation is preview_process._inventory:
                assert race != "disabled"
                entered.set()
                return reply
            done = Future()
            done.set_result(None)
            return done

        def shutdown(self):
            pass

    monkeypatch.setattr(preview_process, "ProcessPoolExecutor", Pool)
    worker = preview_process.PreviewProcess(
        checkpoint=tmp_path / "room.sqlite", room_id="desk", history=race != "disabled"
    )
    if race == "disabled":
        assert worker.history() == []
        with pytest.raises(RuntimeError, match="history"):
            worker.inventory()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            reader = pool.submit(worker.inventory)
            try:
                assert entered.wait(5)
                if race == "close":
                    pool.submit(worker.close).result(timeout=2)
                else:
                    pool.submit(worker, 2, exposure(2)).result(timeout=2)
            finally:
                reply.set_result({"live": True, "records": [{"current": True}]})
            if race == "close":
                with pytest.raises(RuntimeError, match="closed"):
                    reader.result(timeout=2)
            else:
                assert reader.result(timeout=2) == {
                    "live": False,
                    "records": [{"current": False}],
                }
    worker.close()
    with pytest.raises(RuntimeError, match="closed"):
        worker.inventory()
