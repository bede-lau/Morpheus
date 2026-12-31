"""The virtual inspection path can abstain but must never relabel a replacement."""

import copy

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from survey_fixture import exposure, source

from pipeline.training.angle_survey import AngleInspection, AngleSurvey, _Capture


class Bank:
    labels = ("cup", "toy")
    text = np.eye(3)[:2]

    def _camera_prompts(self, n):
        return True

    def _embed(self, words, *, camera):
        return np.tile([0.0, 0.0, 1.0], (len(words), 1))

    def encoder(self, images):
        return np.tile([0.0, 0.0, 1.0], (len(images), 1))


def test_two_angle_votes_and_consumption():
    survey = AngleInspection(*source())
    poses = survey.requests()
    assert len(poses) == 6
    for t, pose in enumerate(poses, 1):
        obs = survey.observe(exposure(t, pose))
        (d,) = obs["detections"]
        assert d["id"] == 12
        estimate = d["observed_surface"]
        assert 40 < estimate["separation_deg"] < 44
        np.testing.assert_allclose(estimate["span_m"], [0.32, 0.28, 0], atol=0.012)
    review = survey.review(Bank(), lambda png: "clamp")
    assert review["complete"]
    (item,) = review["suggestions"]
    assert item["id"] == 12 and item["stamps"] == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        survey.review(Bank(), lambda _: "clamp")


@pytest.mark.parametrize(
    "reason", ["pose", "disagreement", "gap", "error", "failed_frame"]
)
def test_no_extrapolation_across_unverified_angles(reason):
    survey = AngleInspection(*source())
    poses = survey.requests()
    for t, pose in enumerate(poses, 1):
        if reason == "pose":
            pose = poses[(t - 1) % 3]
        if reason == "failed_frame" and t == 5:
            with pytest.raises(ValueError):
                survey.observe(exposure(4, pose))
            with pytest.raises(ValueError):
                survey.review(Bank(), lambda _: "clamp")
            return
        survey.observe(exposure(t, pose, gap=reason == "gap" and t == 4))
    captions = iter(
        ["clamp"] * 3
        + (
            []
            if reason == "error"
            else ["drill" if reason == "disagreement" else "clamp"] * 3
        )
    )
    review = survey.review(Bank(), lambda _: next(captions))
    assert review["complete"] is (reason != "error")
    assert review["suggestions"] == []


@settings(max_examples=25, deadline=None)
@given(st.floats(min_value=15, max_value=55), st.floats(min_value=-360, max_value=360))
def test_changed_appearance_or_surface_is_not_the_reference(tilt, yaw):
    survey = AngleSurvey(*source())
    pose = survey.poses(azimuth=yaw, tilt=tilt)[1]
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-7)
    for t, values in enumerate(({"gap": True}, {"colour": 95}, {"height": 0.05}), 1):
        assert not survey.observe(exposure(t, pose, **values))["objects"]


def test_same_view_and_released_buffers():
    report, frame = source()
    saved = copy.deepcopy(frame)
    survey = AngleSurvey(report, frame)
    for key in ("world_from_camera", "depth", "rgb", "intrinsics"):
        frame[key].fill(0)
    result = survey.observe({**saved, "stamp": 1})
    assert result["detections"][0]["id"] == 12
    assert result["detections"][0]["observed_surface"] is None
    with pytest.raises(ValueError, match="increasing"):
        survey.observe({**saved, "stamp": 1})


def test_reference_gates():
    report, frame = source()
    with pytest.raises(ValueError):
        AngleSurvey({**report, "stamp": 1}, frame)
    with pytest.raises(ValueError):
        AngleSurvey({**report, "detections": report["detections"] * 2}, frame)
    old = AngleSurvey({**report, "objects": [{"id": 12, "name": "saved"}]}, frame)
    assert old.poses() == []
    report["detections"][0]["position"] = [3, 4, 5]
    assert AngleSurvey(report, frame).poses() == []
    for tilt in (2, 65, np.nan):
        with pytest.raises(ValueError):
            old.poses(tilt=tilt)


def shifted(t, offset=0.31, *, camera=0.0, **kwargs):
    # Generate the image in object coordinates, then report the measured
    # camera pose in the room. No offset is passed to the matcher.
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [camera, 0, 1.0]
    relative = pose.copy()
    relative[0, 3] -= offset
    return {**exposure(t, relative, **kwargs), "world_from_camera": pose}


@settings(max_examples=24, deadline=None)
@given(st.floats(0.21, 0.32), st.sampled_from([-1, 1]))
def test_recover_after_gap_only_after_a_second_camera_read(offset, sign):
    survey = AngleSurvey(*source(), follow_moves=True)
    assert not survey.observe(exposure(1, gap=True))["objects"]
    for t in (2, 3):
        assert not survey.observe(shifted(t, sign * offset))["objects"]
    result = survey.observe(shifted(4, sign * offset, camera=0.004))
    (row,) = result["detections"]
    assert row["id"] == 12
    assert row["translation_m"] == pytest.approx([sign * offset, 0, 0], abs=0.012)
    assert "observed_surface" not in row


@pytest.mark.parametrize(
    "case",
    [
        "changed_height",
        "colour",
        "missing",
        "trusted",
        "dimension",
        "lookalike",
        "inconsistent",
    ],
)
def test_displaced_candidate_vetoes(case):
    report, frame = source()
    report["objects"] = [
        {
            "id": 12,
            "name": "saved" if case == "trusted" else None,
            "dimensions": [0.31, 0.29, 0.08] if case == "dimension" else None,
        }
    ]
    survey = AngleSurvey(report, frame, follow_moves=True)
    survey.observe(exposure(1, gap=True))
    for t in (2, 3):
        f = shifted(
            t,
            -0.31 if case == "inconsistent" and t == 3 else 0.31,
            camera=0.004 * t,
            height=0.05 if case == "changed_height" else 0.08,
            colour=90 if case == "colour" else 0,
        )
        if case == "lookalike":
            other = shifted(t, -0.31, camera=0.004 * t)
            f["depth"][:, :80] = other["depth"][:, :80]
            f["rgb"][:, :80] = other["rgb"][:, :80]
        if case == "missing" and t == 2:
            f["depth"][:] = np.nan
        assert not survey.observe(f)["objects"]


@pytest.mark.parametrize("invalid", ["backwards", "bad_rgb"])
def test_failed_read_breaks_confirmation(invalid):
    survey = AngleSurvey(*source(), follow_moves=True)
    survey.observe(exposure(1, gap=True))
    assert not survey.observe(shifted(2))["objects"]
    bad = shifted(3)
    if invalid == "backwards":
        bad["stamp"] = 1
    else:
        bad["rgb"] = bad["rgb"][:-1]
    with pytest.raises(ValueError):
        survey.observe(bad)
    assert not survey.observe(shifted(4, camera=0.004))["objects"]
    assert survey.observe(shifted(5, camera=0.008))["objects"][0]["id"] == 12


@given(st.floats(0.72, 1.0), st.floats(0.49, 1.0))
def test_dense_rival_can_veto_even_with_a_large_margin(best, alternate):
    from pipeline.training.survey_translation import _contested

    assert _contested(best, alternate, True)
    assert not _contested(best, 0.2, True)


def test_dense_anchor_jump_cannot_be_recovered_as_a_translation():
    frame = exposure(0)
    frame["intrinsics"] = np.array([[400, 0, 300], [0, 400, 300], [0, 0, 1.0]])
    y, x = np.indices((600, 600))
    mask = (np.abs(x % 60 - 30) < 20) & (np.abs(y % 60 - 30) < 20)
    frame["depth"] = np.where(mask, 0.92, 1.0).astype(np.float32)
    frame["rgb"] = np.full((600, 600, 3), 60, dtype=np.uint8)
    frame["rgb"][mask] = 140
    regions = _Capture(frame).rows
    assert len(regions) == 100
    ref = {"stamp": 0, "detections": [{**regions[0], "id": 7, "depth_proposal": True}]}
    survey = AngleSurvey(ref, frame, follow_moves=True)
    assert survey.observe({**frame, "stamp": 1})["objects"][0]["id"] == 7
    # A different anchor still lies inside the same merged silhouette.
    old = survey.base.rows[0]
    old["position"] = (np.asarray(old["position"]) + [0.032, 0, 0]).tolist()
    assert not survey.observe({**frame, "stamp": 2})["objects"]


def touching(stamp, *, gap=5, bridge=False, missing=False, shift=0):
    frame = exposure(stamp)
    y, x = np.indices((160, 160))
    left = (x >= 42 + shift) & (x < 80 - gap + shift)
    right = (x >= 80 + gap + shift) & (x < 118 + shift)
    objects = (left | right) & (y >= 62) & (y < 98)
    depth = np.where(objects, 0.92, 1.0).astype(np.float32)
    if bridge:
        depth[77:83, 74 + shift : 86 + shift] = 0.91
    if missing:
        depth[right & objects] = 0.0
    rgb = np.full((160, 160, 3), 50, np.uint8)
    rgb[objects] = 150
    return {**frame, "depth": depth, "rgb": rgb}


def touch_reference(**kw):
    frame = touching(0, **kw)
    regions = _Capture(frame).rows
    assert len(regions) == 2
    return {
        "stamp": 0,
        "detections": [
            {**r, "id": i, "depth_proposal": True} for i, r in enumerate(regions, 1)
        ],
    }, frame


@settings(max_examples=20, deadline=None)
@given(st.integers(1, 6), st.integers(-10, 10))
def test_occluding_strip_retains_two_anonymous_parts(gap, shift):
    from pipeline.training.room_inspection import RoomInspection

    report, frame = touch_reference(gap=gap, shift=shift)
    observation = touching(1, gap=gap, shift=shift, bridge=True)
    assert len(_Capture(observation).rows) == 1
    survey = AngleSurvey(report, frame, follow_moves=True)
    result = survey.observe(observation)
    assert {r["id"] for r in result["objects"]} == {1, 2}
    assert len(result["detections"]) == 2
    for row in result["detections"]:
        assert row["partial"] and row["shared_samples"] >= 24
        assert "observed_surface" not in row
        assert row["position"][2] == pytest.approx(0.08)
    reader = RoomInspection()
    reader.observe(result, observation)
    assert not reader.history
    back = survey.observe(touching(2, gap=gap, shift=shift))
    assert [d["id"] for d in back["detections"]] == [1, 2]
    assert not any(d["partial"] for d in back["detections"])


@pytest.mark.parametrize(
    "case", ["missing", "changed", "disputed", "thin_gap", "disabled"]
)
def test_overlap_requires_two_independent_refs_and_visible_surfaces(case):
    report, frame = touch_reference(gap=1)
    current = touching(1, gap=1, bridge=True, missing=case == "missing")
    if case == "changed":
        current["rgb"][:, 81:] = 0
    if case == "disputed":
        report["detections"][1]["identity_disputed"] = True
    if case == "thin_gap":
        frame["intrinsics"][0, 0] = current["intrinsics"][0, 0] = 400
    result = AngleSurvey(report, frame, follow_moves=case != "disabled").observe(
        current
    )
    assert not any("shared_samples" in d for d in result["detections"])


def test_translated_regions_cannot_supply_names():
    from pipeline.training.room_inspection import RoomInspection

    reader = RoomInspection()
    report, frame = source()
    report["objects"] = [{"id": 12, "name": None, "status": "visible"}]
    report["detections"][0]["translation_m"] = [0.32, 0, 0]
    reader.observe(report, frame)
    assert not reader.history


def live_mapper(**kwargs):
    from pipeline.training.room_mapper import RoomMapper

    class Vocabulary:
        labels = ("mug", "toy")

        def encoder(self, crops):
            return np.tile(np.eye(1, 768, dtype=np.float32), (len(crops), 1))

        def assess(self, vector):
            return {"name": None}

    return RoomMapper(
        ":memory:",
        "live",
        vocabulary=Vocabulary(),
        visual_memory=True,
        reproject=True,
        support_levels=True,
        relocate=True,
        follow_moves=True,
        **kwargs,
    )


def test_blocked_survey_does_not_block_or_relabel_committed_frames(monkeypatch):
    from threading import Event, current_thread

    started, release = Event(), Event()
    original = AngleSurvey.observe
    observed = []

    def slow(self, frame, **kwargs):
        assert current_thread().name.startswith("room-survey")
        observed.append(frame["stamp"])
        if frame["stamp"] == 1:
            started.set()
            assert release.wait(15)
        return original(self, frame, **kwargs)

    monkeypatch.setattr(AngleSurvey, "observe", slow)
    with live_mapper() as mapper:
        ref = mapper.submit(**exposure(), boxes=[]).result(timeout=10)
        key = ref["detections"][0]["id"]
        try:
            held = mapper.submit(**exposure(1, gap=True), boxes=[])
            committed = held.mapped.result(timeout=10)
            assert started.wait(10) and held.running() and not held.cancel()
            following = shifted(2)
            queued = mapper.submit(**following, boxes=[])
            following["depth"][:] = np.nan
            assert queued.mapped.result(timeout=10)["stamp"] == 2
            assert not queued.done()
            for stamp in (3, 4, 5):
                job = mapper.submit(**shifted(stamp), boxes=[])
                assert job.result(timeout=10)["survey_skipped"] == "busy"
                assert "survey_skipped" not in job.mapped.result()
                assert job.mapped.result()["stamp"] == stamp
        finally:
            release.set()
        assert held.result(timeout=10)["survey_observation"]["reference_stamp"] == 0
        assert "survey_observation" not in committed
        assert queued.result(timeout=10)["survey_observation"]["detections"]
        assert observed == [1, 2]
        # The skipped frames invalidate confirmation but retain the empty-space evidence.
        retry = mapper.submit(**shifted(6, camera=0.004), boxes=[]).result(timeout=10)
        assert not retry["survey_observation"]["objects"]
        ok = mapper.submit(**shifted(7, camera=0.008), boxes=[])
    final = ok.result(timeout=1)["survey_observation"]
    assert final["reference_stamp"] == 0
    assert final["objects"][0]["id"] == key


def test_error_in_advisory_does_not_poison_next_map(monkeypatch):
    original = AngleSurvey.observe

    def failing(self, frame, **kwargs):
        if frame["stamp"] == 2:
            raise ValueError("broken read")
        return original(self, frame, **kwargs)

    monkeypatch.setattr(AngleSurvey, "observe", failing)
    with live_mapper() as mapper:
        empty = mapper.submit(**exposure(0, gap=True), boxes=[]).result(timeout=10)
        assert empty["survey_skipped"] == "no_reference"
        mapper.submit(**exposure(1), boxes=[]).result(timeout=10)
        job = mapper.submit(**exposure(2), boxes=[])
        assert job.mapped.result(timeout=10)["stamp"] == 2
        with pytest.raises(ValueError, match="broken read"):
            job.result(timeout=10)
        assert (
            mapper.submit(**exposure(3), boxes=[]).result(timeout=10)[
                "survey_observation"
            ]["reference_stamp"]
            == 1
        )


@settings(max_examples=10, deadline=None)
@given(cancel_count=st.integers(min_value=0, max_value=10))
def test_buffer_is_bounded_ordered_and_owns_registered_frames(cancel_count):
    from threading import Event

    started, release = Event(), Event()
    with live_mapper(buffer_keyframe=True) as mapper:
        original = mapper._map
        seen = []

        def hold(stamp, rgb, depth, k, pose, boxes, *args):
            seen.append(stamp)
            if stamp == 0:
                started.set()
                assert release.wait(5)
            else:
                expected = exposure(stamp)
                for image, name in zip(
                    (rgb, depth, k, pose),
                    ("rgb", "depth", "intrinsics", "world_from_camera"),
                    strict=True,
                ):
                    np.testing.assert_array_equal(image, expected[name])
                assert boxes == ()
            return original(stamp, rgb, depth, k, pose, boxes, *args)

        mapper._map = hold
        try:
            first = mapper.submit(**exposure(0), boxes=[])
            assert started.wait(5)
            for stamp in range(1, cancel_count + 1):
                queued = mapper.submit(**exposure(stamp), boxes=[])
                assert queued.cancel() and queued.mapped.cancelled()
            stamp = cancel_count + 1
            frame = exposure(stamp)
            boxes = []
            waiting = mapper.submit(**frame, boxes=boxes)
            assert waiting is not None and not waiting.done()
            boxes.append((1, 2, 3, 4))
            for image in frame.values():
                if isinstance(image, np.ndarray):
                    image.fill(0)
            assert mapper.submit(**exposure(stamp + 1), boxes=[]) is None
        finally:
            release.set()
        assert first.result(timeout=5)["stamp"] == 0
        assert waiting.result(timeout=5)["stamp"] == stamp
        assert seen == [0, stamp]


@settings(max_examples=8, deadline=None)
@given(last=st.integers(min_value=2, max_value=15))
def test_latest_supersedes_only_waiting_keyframes(last):
    from concurrent.futures import wait
    from threading import Event

    started, release = Event(), Event()
    with live_mapper(latest_keyframe=True) as mapper:
        original = mapper._map
        seen = []

        def hold(stamp, *args):
            seen.append(stamp)
            if stamp == 0:
                started.set()
                assert release.wait(5)
            return original(stamp, *args)

        mapper._map = hold
        try:
            first = mapper.submit(**exposure(0), boxes=[])
            assert started.wait(5)
            jobs = [mapper.submit(**exposure(t), boxes=[]) for t in range(1, last + 1)]
            assert all(j.cancelled() and j.mapped.cancelled() for j in jobs[:-1])
            assert not wait([j.mapped for j in jobs[:-1]], timeout=0).not_done
            # hold() pauses the writer before _map starts the survey proxy.
            assert first.mapped.running() and not first.cancel()
            assert not jobs[-1].cancelled()
        finally:
            release.set()
        assert first.result(timeout=5)["stamp"] == 0
        assert jobs[-1].result(timeout=5)["stamp"] == last
        assert seen == [0, last]


def test_geometry_preview_keeps_observing_while_database_is_blocked():
    from threading import Event

    started, release = Event(), Event()
    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        original = mapper._map

        def hold(*args):
            started.set()
            assert release.wait(5)
            return original(*args)

        mapper._map = hold
        try:
            first = mapper.submit(**exposure(), boxes=[])
            assert started.wait(5)
            report = first.preview.result(timeout=5)
            assert not first.done()
            (region,) = report["regions"]
            assert region["preview_id"] == 1 and "id" not in region
            assert "objects" not in report
            region["preview_id"] = 42
            second = mapper.submit(**exposure(1), boxes=[])
            follow = second.preview.result(timeout=5)
            assert follow["regions"][0]["preview_id"] == 1
            assert follow["reference_stamp"] == 0
            third = mapper.submit(**exposure(2, gap=True), boxes=[])
            assert second.cancelled() and not second.preview.cancelled()
            assert not third.preview.result(timeout=5)["regions"]
        finally:
            release.set()
        assert first.result(timeout=5)["stamp"] == 0
        assert third.result(timeout=5)["stamp"] == 2


def test_preview_needs_registration_and_resets_its_confirmation_on_gaps(monkeypatch):
    from pipeline.training.angle_survey import GeometryPreview

    with pytest.raises(ValueError, match="latest_keyframe"):
        live_mapper(geometry_preview=True)
    with (
        live_mapper(latest_keyframe=True, geometry_preview=True) as mapper,
        pytest.raises(ValueError, match="registered"),
    ):
        mapper.submit(exposure()["rgb"], stamp=0)
    preview = GeometryPreview()
    assert preview(0, exposure(0, gap=True))["reference_stamp"] is None
    assert preview(1, exposure(1))["reference_stamp"] == 1
    events = []
    monkeypatch.setattr(preview._survey, "interrupt", lambda: events.append("gap"))
    preview(2, exposure(2))
    assert not events
    preview(4, exposure(4))
    assert events == ["gap"]


def test_live_replay_grades_dropped_writes_separately_from_previews(tmp_path):
    import json
    import runpy
    from pathlib import Path
    from threading import Event

    from PIL import Image

    evaluate = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/benchmark-identity.py")
    )["evaluate"]
    evaluate.__globals__["propose"] = lambda image: []
    for stamp in range(3):
        frame = exposure(stamp)
        Image.fromarray(frame["rgb"]).save(tmp_path / f"{stamp}.png")
        np.savez(tmp_path / f"{stamp}.npz", **frame)
    (tmp_path / "truth.json").write_text(
        json.dumps({"camera": "fixture", "frames": [[], [], []]})
    )
    release = Event()
    with live_mapper(latest_keyframe=True, geometry_preview=True) as mapper:
        original, submit = mapper._map, mapper.submit

        def hold(*args):
            assert release.wait(5)
            return original(*args)

        def controlled(*args, **kwargs):
            job = submit(*args, **kwargs)
            job.preview.result(timeout=5)
            if kwargs["stamp"] == 2:
                release.set()
            return job

        mapper._map, mapper.submit = hold, controlled
        try:
            result = evaluate(
                tmp_path, "live", fps=30, room_mapper=mapper, room_rgbd=True
            )
        finally:
            release.set()
    assert [r["stamp"] for r in result["keyframes"]] == [0, 2]
    assert result["room_superseded"] == result["room_dropped"] == 1
    assert [r["stamp"] for r in result["geometry_previews"]] == [0, 1, 2]
    assert result["preview_dropped"] == 0
    json.dumps(result, allow_nan=False)


def test_latest_drains_after_failed_write_and_on_close():
    with live_mapper(latest_keyframe=True) as mapper:
        error = mapper.submit(**{**exposure(), "depth": np.ones((2, 2))}, boxes=[])
        next_job = mapper.submit(**exposure(1), boxes=[])
        with pytest.raises(ValueError, match="registered depth"):
            error.result(timeout=5)
        assert next_job.result(timeout=5)["stamp"] == 1
        last = mapper.submit(**exposure(2), boxes=[])
    assert last.result(timeout=0)["stamp"] == 2


def test_cancel_queued_write_releases_capacity():
    from concurrent.futures import wait
    from threading import Event

    release = Event()
    with live_mapper() as mapper:
        try:
            busy = mapper._pool.submit(release.wait, 15)
            queued = mapper.submit(**exposure(), boxes=[])
            assert queued.cancel() and queued.cancelled() and queued.mapped.cancelled()
            assert not wait([queued], timeout=0).not_done
            next_job = mapper.submit(**exposure(1), boxes=[])
            assert next_job is not None
        finally:
            release.set()
        assert busy.result(timeout=10)
        assert next_job.result(timeout=10)["stamp"] == 1
        bad = mapper.submit(**{**exposure(2), "depth": np.ones((2, 2))}, boxes=[])
        for job in [bad, bad.mapped]:
            with pytest.raises(ValueError, match="registered depth"):
                job.result(timeout=10)


def test_live_witness_does_not_write_inventory(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing

    from pipeline.training.room_mapper import RoomMapper

    def unexpected_second_pass(*args, **kwargs):
        pytest.fail("Live survey repeated support segmentation")

    monkeypatch.setattr(
        "pipeline.training.angle_survey.regions", unexpected_second_pass
    )

    class Vocabulary:
        labels = ("mug", "toy")

        def encoder(self, crops):
            return np.tile(np.eye(1, 768, dtype=np.float32), (len(crops), 1))

        def assess(self, vector):
            return {"name": None}

    outputs = []
    tables = []
    for enabled in (False, True):
        path = tmp_path / f"{enabled}.sqlite"
        with RoomMapper(
            path,
            "test",
            vocabulary=Vocabulary(),
            visual_memory=True,
            reproject=True,
            support_levels=True,
            relocate=True,
            follow_moves=enabled,
        ) as mapper:
            seq = []
            for t, frame in enumerate(
                (
                    exposure(),
                    exposure(1, gap=True),
                    shifted(2),
                    shifted(3, camera=0.004),
                )
            ):
                # A live detector may produce a box a few pixels off the mask.
                boxes = [(55, 57, 105, 103)] if not t else []
                seq.append(mapper.submit(**frame, boxes=boxes).result())
            outputs.append(seq)
        with closing(sqlite3.connect(path)) as db:
            tables.append(list(db.iterdump()))
    assert (
        outputs[1][-1]["survey_observation"]["objects"][0]["id"]
        == outputs[0][0]["detections"][0]["id"]
    )
    for report in outputs[1]:
        report.pop("survey_observation", None)
    assert outputs[0] == outputs[1]
    assert tables[0] == tables[1]
