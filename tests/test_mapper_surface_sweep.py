"""End-to-end camera callback contracts on real synthetic RGB-D frames."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from survey_fixture import exposure
from test_surface_provenance import _Bank, _room, _submit

from pipeline.training.room_mapper import RoomMapper


def test_complete_first_view_avoids_redundant_exposure():
    with _room() as room:
        job = _submit(room, exposure())
        poses = []

        def capture(pose):
            poses.append(pose)
            return exposure(len(poses), pose)

        measurements = room.inspect_surface_sweep(job, capture_side=capture)
        assert len(poses) == 1
        assert measurements["first"] == measurements["combined"]
        assert len(measurements["first"]) == 1 and not measurements["second"]


@pytest.mark.parametrize(
    "fault", ["none", "new_job", "repeat", "pose", "calibration", "different"]
)
def test_failed_first_measurement_retargets_once(fault):
    with _room(latest=True) as room:
        job = _submit(room, exposure())
        poses = []

        def capture(pose):
            poses.append(pose.copy())
            if len(poses) == 1:
                return exposure(1, pose, gap=True)
            assert len(poses) == 2
            if fault == "new_job":
                _submit(room, exposure(1))
            if fault == "pose":
                pose[0, 3] += 0.008
            side = exposure(
                1 if fault == "repeat" else 2,
                pose,
                colour=60 if fault == "different" else 0,
            )
            if fault == "calibration":
                side["intrinsics"][0, 0] += 3
            return side

        if fault in ("none", "different"):
            result = room.inspect_surface_sweep(job, capture_side=capture)
            assert not result["first"]
            assert result["combined"] == result["second"]
            assert len(result["combined"]) == int(fault == "none")
            if result["combined"]:
                claim = result["combined"][0]
                assert (
                    claim["stamp"],
                    claim["side_stamp"],
                    claim["room"],
                    claim["revision"],
                ) == (0, 2, "test", 1)
        else:
            with pytest.raises(ValueError):
                room.inspect_surface_sweep(job, capture_side=capture)
        assert len(poses) == 2 and not np.allclose(*poses)


def _mapper(tmp_path, enabled=True):
    return RoomMapper(
        tmp_path / "room.db",
        "lab",
        vocabulary=_Bank(),
        visual_memory=True,
        reproject=True,
        support_levels=True,
        relocate=True,
        follow_moves=True,
        latest_keyframe=True,
        geometry_preview=True,
        preview_checkpoint=tmp_path / "preview.db",
        cell_landmarks=True,
        stationary_revisit=enabled,
    )


def _detail(frame):
    k = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]) @ frame["intrinsics"]
    detail = {**frame, "intrinsics": k}
    for key in ("rgb", "depth"):
        detail[key] = frame[key].repeat(2, axis=0).repeat(2, axis=1)
    detail["rgb"][::2, ::2, 0] += 1
    return detail


def _write(room, frame, *, side=False):
    job = room.submit(
        **frame,
        preview_detail=_detail(frame),
        check_detail_splits=True,
        measurement_only=side,
    )
    job.result(timeout=5)
    job.preview.result(timeout=5)
    return job.mapped.result(timeout=5)


def test_side_observations_cannot_create_a_new_identity(tmp_path):
    with _mapper(tmp_path) as room:
        fresh = _write(room, exposure(0), side=True)
        assert fresh["objects"] == [] and fresh["detections"][0]["id"] is None
        primary = _write(room, exposure(1))
        (record,) = primary["objects"]
        assert record["last_seen"] == 1
        _write(room, exposure(2), side=True)
    with closing(sqlite3.connect(tmp_path / "room.db")) as db:
        assert db.execute("SELECT id,stamp FROM room_stationary_v1").fetchall() == [
            (record["id"], 1)
        ]


@pytest.mark.parametrize("enabled", [True, False])
def test_restarted_clock_invalidates_prior_samples_even_when_disabled(
    tmp_path, enabled
):
    with _mapper(tmp_path) as room:
        _write(room, exposure(5))
    with _mapper(tmp_path, enabled) as room:
        job = room.submit(**exposure(0, gap=True))
        job.result(timeout=5)
    with closing(sqlite3.connect(tmp_path / "room.db")) as db:
        assert db.execute("SELECT count(*) FROM room_stationary_v1").fetchone() == (0,)


def test_standard_mapper_rejects_measurement_only(tmp_path):
    with (
        _mapper(tmp_path, False) as room,
        pytest.raises(ValueError, match="Measurement-only"),
    ):
        _write(room, exposure(), side=True)
