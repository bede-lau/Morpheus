"""A return inspection keeps live native keyframes and provisional detail separate."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_angle_survey import exposure, live_mapper, shifted
from test_detail_endpoints import detail


def pair(native):
    return native, detail(native)


def route(*, gap=False):
    return [
        pair(shifted(i, 0, camera=x, gap=gap))
        for i, x in enumerate((0.0, 0.012, 0.027))
    ]


def observe_jobs(mapper, monkeypatch):
    jobs = []
    submit = mapper.submit

    def record(*args, **kwargs):
        if jobs:
            assert jobs[-1].mapped.done() and jobs[-1].preview.done()
        job = submit(*args, **kwargs)
        jobs.append(job)
        return job

    monkeypatch.setattr(mapper, "submit", record)
    return jobs


@pytest.mark.parametrize("isolated", [False, True])
def test_registered_return_remeasures_moved_object_without_relabelling_map(
    monkeypatch, isolated
):
    # Seed a reference and a vacancy before moving the same textured patch.
    offset = 0.27
    with live_mapper(
        latest_keyframe=True, geometry_preview=True, isolated_preview=isolated
    ) as mapper:
        for frame in (exposure(), exposure(1, gap=True), shifted(2, offset)):
            job = mapper.submit(**frame, preview_detail=detail(frame), boxes=[])
            job.mapped.result(timeout=8)
            job.preview.result(timeout=8)
        jobs = observe_jobs(mapper, monkeypatch)
        captures = (
            pair(shifted(t, offset, camera=x))
            for t, x in enumerate((0.003, 0.016, 0.035), 3)
        )

        def side(pose):
            assert len(jobs) == 3 and jobs[-1].mapped.done() and jobs[-1].preview.done()
            # Render in the object's new coordinates, return the requested world pose.
            relative = pose.copy()
            relative[0, 3] -= offset
            return pair({**exposure(6, relative), "world_from_camera": pose})

        result = mapper.inspect_return(captures, capture_side=side)
        assert len(jobs) == 4
        assert result["mapped"] == [j.mapped.result() for j in jobs]
        assert all(j.mapped.done() and j.preview.done() for j in jobs)
        previews = result["previews"]
        assert [p["stamp"] for p in previews] == [3, 4, 5]
        assert result["side"]["stamp"] == 6
        assert [*previews, result["side"]] == [j.preview.result() for j in jobs]
        for job in jobs:
            native = job.mapped.result()
            assert all(
                row["box"][2] <= 160 and "relocated_surface" not in row
                for row in native["detections"]
            )
        (primary,) = previews[-1]["regions"]
        assert primary["box"][2] > 160 and "relocated_surface" not in primary
        (measured,) = result["measurement"]["regions"]
        assert measured["preview_id"] == primary["preview_id"] == 1
        assert (
            measured["relocated_previous_stamp"] == 4
            and measured["relocated_side_stamp"] == 6
        )
        np.testing.assert_allclose(
            measured["relocated_surface"]["span_m"][:2], [0.32, 0.28], atol=0.012
        )


@pytest.mark.parametrize("empty", [False, True])
def test_no_side_without_callback_or_foreground(empty):
    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        callback = (
            (lambda _: pytest.fail("An empty scene has no inspection target"))
            if empty
            else None
        )
        result = mapper.inspect_return(route(gap=empty), capture_side=callback)
        assert len(result["previews"]) == 3
        assert result["side"] is None and result["measurement"] is None


@pytest.mark.parametrize(
    "fault", ["short", "extra", "stamp", "depth", "calibration", "registration"]
)
def test_reject_entire_primary_sequence_before_submission(monkeypatch, fault):
    captures = route()
    last, high = captures[-1]
    if fault == "short":
        captures.pop()
    elif fault == "extra":
        captures.append(pair(shifted(3, 0, camera=0.04)))
    elif fault == "stamp":
        last["stamp"] = high["stamp"] = 1
    elif fault == "depth":
        high["depth"].fill(0)
    elif fault == "calibration":
        last["intrinsics"][0, 0] += 3
        captures[-1] = pair(last)
    else:
        high["stamp"] += 1
    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        with pytest.raises(ValueError):
            mapper.inspect_return(iter(captures))
        assert not jobs


@settings(max_examples=6, deadline=None)
@given(st.floats(min_value=-0.00099, max_value=0.00099))
def test_final_origin_must_be_distinct_from_first_even_with_a_valid_middle_pose(offset):
    captures = route()
    captures[-1] = pair(shifted(2, 0, camera=offset))
    with (
        live_mapper(latest_keyframe=True, geometry_preview=True) as mapper,
        pytest.raises(ValueError),
    ):
        mapper.inspect_return(captures)


@pytest.mark.parametrize(
    "fault", ["wrong_pose", "stale_stamp", "registration", "calibration"]
)
def test_invalid_side_never_committed_but_primaries_remain(monkeypatch, fault):
    def side(pose):
        actual = pose.copy()
        if fault == "wrong_pose":
            actual[0, 3] += 0.02
        frame = exposure(2 if fault == "stale_stamp" else 3, actual)
        if fault == "calibration":
            frame["intrinsics"][1, 1] += 2
        high = detail(frame)
        if fault == "registration":
            high["depth"].fill(0)
        return frame, high

    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        with pytest.raises(ValueError):
            mapper.inspect_return(route(), capture_side=side)
        assert len(jobs) == 3
        assert [job.preview.result()["stamp"] for job in jobs] == [0, 1, 2]
        assert all(job.mapped.done() and not job.mapped.cancelled() for job in jobs)


def test_snapshot_pair_before_requesting_next_capture(monkeypatch):
    # A camera driver may release and overwrite every buffer as soon as
    # the caller requests the next capture, even at end of stream.
    def stream():
        for native, high in route():
            yield native, high
            for frame in (native, high):
                for field in ("rgb", "depth", "intrinsics", "world_from_camera"):
                    frame[field].fill(0)

    expected = route()
    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        submit = mapper.submit

        def check(rgb, *, stamp, preview_detail, **kwargs):
            native, high = expected[stamp]
            np.testing.assert_array_equal(rgb, native["rgb"])
            for field in ("depth", "intrinsics", "world_from_camera"):
                np.testing.assert_array_equal(kwargs[field], native[field])
            for field in ("rgb", "depth", "intrinsics", "world_from_camera"):
                np.testing.assert_array_equal(preview_detail[field], high[field])
            return submit(rgb, stamp=stamp, preview_detail=preview_detail, **kwargs)

        monkeypatch.setattr(mapper, "submit", check)
        result = mapper.inspect_return(stream())
        assert [r["regions"][0]["preview_id"] for r in result["previews"]] == [1, 1, 1]


@pytest.mark.parametrize("count", [-1, True, 4, 2.0, None])
def test_invalid_angle_budget_does_not_write(count, monkeypatch):
    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        with pytest.raises(ValueError):
            mapper.inspect_return(
                route(), capture_side=lambda pose: None, additional_angles=count
            )
        assert not jobs


def test_unresolved_return_uses_fresh_poses_and_validates_side_order(monkeypatch):
    import pipeline.training.relocated_surfaces as active

    requested = []

    def plan(frame, readings):
        assert len(requested) == len(readings)
        assert all(r["stamp"] == 2 for r in readings)
        pose = frame["world_from_camera"].copy()
        pose[1, 3] += 0.03 * len(readings)
        return pose

    monkeypatch.setattr(active, "next_pose", plan)

    def capture(pose):
        requested.append(pose)
        return pair(exposure(2 + len(requested), pose))

    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        got = mapper.inspect_return(route(), capture_side=capture, additional_angles=3)
        assert len(requested) == 4
        assert [a["side"]["stamp"] for a in got["additional_views"]] == [4, 5, 6]
        assert len(got["mapped"]) == 7

    requested.clear()

    def stale(pose):
        requested.append(pose)
        return pair(exposure(4, pose))

    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        with pytest.raises(ValueError, match="increasing"):
            mapper.inspect_return(
                route(),
                capture_side=stale,
                additional_angles=1,
            )
        assert len(jobs) == 4


@pytest.mark.parametrize("mode", ["fresh", "stale", "none", "successful"])
def test_bounded_close_pass_uses_only_new_camera_pairs(mode, monkeypatch):
    import pipeline.training.relocated_surfaces as active
    import pipeline.training.revisit_geometry as geometry

    poses = []

    def aim(frame, *, angle=23):
        pose = frame["world_from_camera"].copy()
        pose[1, 3] += 0.04 * np.sign(angle)
        return pose

    def closer(frame, report):
        assert mode != "successful"
        if mode == "none":
            return None
        pose = frame["world_from_camera"].copy()
        pose[2, 3] -= 0.1
        return pose

    def shot(pose):
        poses.append(pose.copy())
        stamp = 2 + len(poses)
        if mode == "stale" and stamp == 4:
            stamp -= 1
        return pair(exposure(stamp, pose))

    reads = []

    def measure(previous, old, primary, current, extra, side):
        reads.append((old["stamp"], current["stamp"], side["stamp"]))
        return dict(
            current, regions=[{"relocated_surface": {}}] if mode == "successful" else []
        )

    monkeypatch.setattr(active, "measure", measure)
    monkeypatch.setattr(active, "close_pose", closer)
    monkeypatch.setattr(geometry, "propose_pose", aim)

    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        jobs = observe_jobs(mapper, monkeypatch)
        if mode == "stale":
            with pytest.raises(ValueError, match="increasing"):
                mapper.inspect_return(route(), capture_side=shot, close_if_empty=True)
            assert len(jobs) == 4
            return
        got = mapper.inspect_return(route(), capture_side=shot, close_if_empty=True)
        if mode == "fresh":
            assert len(jobs) == 7 and len(poses) == 4
            assert reads == [(1, 2, 3), (2, 4, 5), (2, 4, 6)]
            assert len(got["close"]["views"]) == 2
        else:
            assert got["close"] is None
            assert len(jobs) == 4 and len(poses) == 1
