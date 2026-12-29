"""Only the mapper that committed a native exposure can survey its surface."""

import numpy as np
import pytest
from survey_fixture import exposure

from pipeline.training.room_mapper import RoomMapper


class _Bank:
    labels = ("cup", "lamp")

    def encoder(self, images):
        return np.tile(np.eye(1, 768, dtype=np.float32), (len(images), 1))

    def assess(self, vector):
        return {"name": None}


def _room(*, latest=False, path=":memory:"):
    return RoomMapper(
        path,
        "test",
        vocabulary=_Bank(),
        visual_memory=True,
        reproject=True,
        support_levels=True,
        relocate=True,
        follow_moves=True,
        latest_keyframe=latest,
    )


def _submit(room, frame, *, retain=True):
    job = room.submit(**frame, retain_surface=retain)
    assert job is not None
    job.result(timeout=5)
    return job


def _unexpected(pose):
    pytest.fail("Invalid job reached the camera callback")


@pytest.mark.parametrize("latest", [False, True])
def test_matching_stamp_and_depth_cannot_substitute_different_rgb(latest):
    with _room(latest=latest) as room:
        original = exposure(0)
        job = _submit(room, original)
        replacement = exposure(0, colour=85)
        assert np.array_equal(original["depth"], replacement["depth"])
        assert not np.array_equal(original["rgb"], replacement["rgb"])
        # The old API allowed this second object's image as a new primary,
        # then verified its matching side view against the first object's ID.
        with pytest.raises(TypeError):
            room.inspect_surfaces(
                job.mapped.result(), replacement, capture_side=_unexpected
            )
        original["rgb"][:] = replacement["rgb"]
        assert (
            room.inspect_surfaces(
                job, capture_side=lambda pose: exposure(1, pose, colour=85)
            )
            == []
        )


@pytest.mark.parametrize("latest", [False, True])
def test_published_reports_and_sensor_buffers_are_independent(latest):
    with _room(latest=latest) as room:
        frame = exposure(0)
        job = room.submit(**frame, retain_surface=True)
        assert job is not None
        for field in ("rgb", "depth", "world_from_camera", "intrinsics"):
            frame[field].fill(0)
        public = job.result(timeout=5)
        mapped = job.mapped.result()
        key = mapped["detections"][0]["id"]
        for result in (mapped, public):
            result["detections"][0]["id"] = key + 100
            result["objects"][0]["id"] = key + 100
            result["objects"][0]["dimensions"] = (8, 8, 8)
            result["stamp"] = 90
        (claim,) = room.inspect_surfaces(
            job, capture_side=lambda pose: exposure(1, pose)
        )
        assert claim["room"] == "test" and claim["revision"] == 1
        assert (claim["native_id"], claim["stamp"], claim["side_stamp"]) == (key, 0, 1)
        np.testing.assert_allclose(
            claim["surface"]["span_m"], [0.32, 0.28, 0], atol=0.010
        )


def test_same_stamp_same_room_name_other_handle_cannot_supply_job():
    with _room() as first, _room() as second:
        foreign = _submit(first, exposure(0))
        _submit(second, exposure(0))
        with pytest.raises(ValueError):
            second.inspect_surfaces(foreign, capture_side=_unexpected)
    with pytest.raises(RuntimeError):
        first.inspect_surfaces(foreign, capture_side=_unexpected)
    with _room() as reopened:
        _submit(reopened, exposure(0))
        with pytest.raises(ValueError):
            reopened.inspect_surfaces(foreign, capture_side=_unexpected)


def test_optional_retention_is_required():
    with _room() as room:
        job = _submit(room, exposure(0), retain=False)
        with pytest.raises(ValueError):
            room.inspect_surfaces(job, capture_side=_unexpected)


@pytest.mark.parametrize("retain", [True, False])
def test_new_commit_invalidates_previous_snapshot(retain):
    with _room() as room:
        previous = _submit(room, exposure(0))
        _submit(room, exposure(1), retain=retain)
        with pytest.raises(ValueError):
            room.inspect_surfaces(previous, capture_side=_unexpected)


@pytest.mark.parametrize("retain", [True, False])
def test_capture_cannot_publish_after_a_new_commit(retain):
    with _room() as room:
        previous = _submit(room, exposure(0))
        called = []

        def interrupt(pose):
            called.append(True)
            _submit(room, exposure(1), retain=retain)
            return exposure(2, pose)

        with pytest.raises(ValueError):
            room.inspect_surfaces(previous, capture_side=interrupt)
        assert called == [True]


@pytest.mark.parametrize("fault", ["pose", "stamp", "intrinsics"])
def test_side_must_be_a_new_registered_exposure(fault):
    with _room() as room:
        job = _submit(room, exposure(0))

        def capture(pose):
            side = exposure(1, pose.copy())
            if fault == "pose":
                # Mutate the callback argument too. The mapper must keep an
                # independent record of the requested pose.
                pose[0, 3] += 0.02
                side["world_from_camera"] = pose
            elif fault == "stamp":
                side["stamp"] = 0
            else:
                side["intrinsics"][0, 0] += 1
            return side

        with pytest.raises(ValueError):
            room.inspect_surfaces(job, capture_side=capture)


def test_external_commit_during_side_view_invalidates_room_revision(tmp_path):
    db = tmp_path / "native.sqlite"
    with _room(path=db) as room:
        previous = _submit(room, exposure(0))

        def interrupt(pose):
            with _room(path=db) as other:
                _submit(other, exposure(1), retain=False)
            return exposure(2, pose)

        with pytest.raises(ValueError):
            room.inspect_surfaces(previous, capture_side=interrupt)
        with pytest.raises(ValueError):
            room.inspect_surfaces(previous, capture_side=_unexpected)
