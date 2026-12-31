"""Exercise native measurement with synthetic registered RGB-D and no ML."""

import json
from copy import deepcopy

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from survey_fixture import exposure, source

from pipeline.training.angle_survey import _Capture
from pipeline.training.return_survey import combine, inconsistent, measure, next_pose
from pipeline.training.revisit_geometry import propose_pose
from pipeline.training.room_mapper import RoomMapper
from pipeline.training.room_memory import RoomMemory


def _pair(angle=23):
    write, base = source()
    row = write["detections"][0]
    write["objects"] = [
        {
            "id": row["id"],
            "last_seen": 0,
            "status": "visible",
            "position": row["position"],
        }
    ]
    return write, base, exposure(1, propose_pose(base, angle=angle))


def test_mapper_restarts_keep_user_metadata_and_real_anchors(tmp_path):
    class Stub:
        labels = ("lamp", "cup")

        def encoder(self, images):
            return np.tile(np.eye(1, 768, dtype=np.float32), (len(images), 1))

        def assess(self, vector):
            return {"name": None}

    db = tmp_path / "native.sqlite"

    def visit(frame):
        with RoomMapper(
            db,
            "room",
            vocabulary=Stub(),
            visual_memory=True,
            reproject=True,
            support_levels=True,
            relocate=True,
            follow_moves=True,
        ) as room:
            job = room.submit(**frame)
            job.result()
            return job.mapped.result()

    first = visit(exposure())
    key = first["detections"][0]["id"]
    size = (0.33, 0.29, 0.08)
    with RoomMemory(db, "room") as memory:
        memory.edit(key, name="trusted", dimensions=size)
    frame = exposure(3)
    write = visit(frame)
    before = deepcopy(write)
    side = exposure(4, propose_pose(frame))
    (claim,) = measure(write, frame, side)
    assert write == before
    assert json.loads(json.dumps(claim, allow_nan=False)) == claim
    assert (claim["native_id"], claim["stamp"], claim["side_stamp"]) == (key, 3, 4)
    assert claim["box"] == list(write["detections"][0]["box"])
    assert claim["side_box"] != claim["box"]
    for label in ("position", "side_position"):
        assert claim[label][2] == pytest.approx(0.08, abs=1e-6)
    assert 22 < claim["surface"]["separation_deg"] < 24
    assert 0 < claim["surface"]["samples"] <= 1024
    np.testing.assert_allclose(claim["surface"]["span_m"], [0.32, 0.28, 0], atol=0.008)
    with RoomMemory(db, "room") as memory:
        (row,) = memory.snapshot()
    assert row["id"] == key and row["name"] == "trusted" and row["dimensions"] == size


@settings(max_examples=12, deadline=None)
@given(
    st.integers(1, 2**31 - 1),
    st.floats(min_value=18, max_value=29),
    st.sampled_from([-1, 1]),
)
def test_only_current_ids_and_geometry(native, angle, sign):
    write, base, side = _pair(angle * sign)
    det = write["detections"][0]
    obj = write["objects"][0]
    det["id"] = obj["id"] = native
    # Some projected silhouettes have too little continuous foreground.
    # Whenever the sensor supports a claim, changing the ID only rekeys it.
    result = measure(write, base, side)
    assert len(result) <= 1
    assert all(claim["native_id"] == native for claim in result)
    # A stale preview or a name guess must neither bypass nor bias a measurement.
    det.update(
        preview_id=native + 1,
        suggested_name="bottle",
        observed_surface={"span_m": [5, 3, 1]},
    )
    obj.update(dimensions=(4, 5, 6), name="ignored")
    assert measure(write, base, side) == result
    assert measure(write, base, exposure(1, side["world_from_camera"], gap=True)) == []


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "box_collision",
        "stale",
        "unconfirmed",
        "moved",
        "mismatch",
        "anchor",
        "span",
        "partial",
        "identity_disputed",
        "unknown",
        "proposal",
        "uncertain",
        "translation",
        "recently_moved",
        "rim",
        "depth",
        "colour",
        "angle",
        "same_view",
    ],
)
def test_no_claim_when_evidence_disagrees(problem):
    write, base, side = _pair()
    det = write["detections"][0]
    obj = write["objects"][0]
    if problem == "duplicate":
        write["detections"].append(dict(det, partial=True, box=(1, 1, 12, 12)))
    elif problem == "box_collision":
        write["detections"].append(dict(det, id=None))
    elif problem == "stale":
        obj["last_seen"] = -1
    elif problem == "unconfirmed":
        obj["status"] = "unconfirmed"
    elif problem == "moved":
        obj["position"] = (0, 0, 1)
    elif problem == "mismatch":
        det["id"] = 7
    elif problem == "anchor":
        obj["position"] = det["position"] = np.add(det["position"], 1e-8)
    elif problem == "span":
        det["visible_span"] = (0.1, 0.1, 0.1)
    elif problem == "proposal":
        det["depth_proposal"] = False
    elif problem == "unknown":
        det["id"] = None
    elif problem == "translation":
        det["translation_m"] = [0.05, 0, 0]
    elif problem == "rim":
        x, y, _, _ = det["box"]
        base["depth"][y - 1, x] = 0
    elif problem == "depth":
        side = exposure(1, side["world_from_camera"], height=0.123)
    elif problem == "colour":
        side = exposure(1, side["world_from_camera"], colour=50)
    elif problem == "angle":
        pose = propose_pose(base)
        pose[:3, 3] = 0.9 * base["world_from_camera"][:3, 3] + 0.1 * pose[:3, 3]
        side = exposure(1, pose)
    elif problem == "same_view":
        side = exposure(1)
    else:
        det[problem] = True
    assert measure(write, base, side) == []


@pytest.mark.parametrize(
    "fault", ["stamp", "order", "calibration", "duplicate_records", "depth", "pose"]
)
def test_malformed_pair_rejected(fault):
    write, base, side = _pair()
    if fault == "stamp":
        write["stamp"] = 1
    elif fault == "order":
        side["stamp"] = 0
    elif fault == "calibration":
        side["intrinsics"][0, 0] += 1
    elif fault == "duplicate_records":
        write["objects"] *= 2
    elif fault == "depth":
        side["depth"] = side["depth"].astype(np.uint16)
    elif fault == "pose":
        side["world_from_camera"][0, 0] += 2
    with pytest.raises(ValueError):
        measure(write, base, side)


def _split(t, pose=None):
    frame = exposure(t, pose)
    y, x = np.indices(frame["depth"].shape)
    pose = frame["world_from_camera"]
    rays = (
        np.stack([x, y, np.ones_like(x)], axis=-1)
        @ np.linalg.inv(frame["intrinsics"]).T
        @ pose[:3, :3].T
    )
    eye = pose[:3, 3]
    # Two strips split by a measured plane, with sufficient support for each.
    world = eye + rays * frame["depth"][:, :, None]
    gap = np.abs(world[:, :, 0]) < 0.07
    frame["depth"][gap] = -eye[2] / rays[:, :, 2][gap]
    frame["rgb"][gap] = 35
    return frame


def _two():
    base = _split(0)
    write = {"stamp": 0, "objects": [], "detections": []}
    for k, r in enumerate(_Capture(base).rows, 1):
        write["objects"].append(
            {"id": k, "status": "visible", "last_seen": 0, "position": r["position"]}
        )
        write["detections"].append(dict(r, id=k, depth_proposal=True))
    return write, base


@pytest.mark.parametrize("angle", [23, -23])
@pytest.mark.parametrize("index", [0, 1])
def test_target_a_second_view_at_the_missed_surface(angle, index):
    write, base = _two()
    side = _split(1, propose_pose(base, angle=angle))
    # One missing support ray must affect only the first survey.
    x, y, _, _ = _Capture(side).rows[index]["box"]
    side["depth"][y - 1, x] = 0
    first = measure(write, base, side)
    assert len(first) == 1
    missed = next(r for r in write["detections"] if r["id"] != first[0]["native_id"])
    target = np.asarray(missed["position"])
    pose = next_pose(write, base, side, first)
    assert pose is not None
    distance = np.linalg.norm(target - base["world_from_camera"][:3, 3])
    np.testing.assert_allclose(pose[:3, 3] + distance * pose[:3, 2], target, atol=1e-12)
    second = measure(write, base, _split(2, pose))
    original = deepcopy((first, second))
    combined = combine(first, second)
    assert len(combined) == 2 and {c["native_id"] for c in combined} == {1, 2}
    assert first[0] in combined
    assert (
        next(c["side_stamp"] for c in combined if c["native_id"] == missed["id"]) == 2
    )
    combined[0]["surface"]["span_m"][0] = 99
    assert (first, second) == original


@settings(max_examples=12, deadline=None)
@given(st.floats(min_value=15, max_value=54), st.sampled_from([-1, 1]))
def test_second_pose_is_complementary_without_a_first_claim(angle, sign):
    write, frame, side = _pair(angle * sign)
    pose = next_pose(write, frame, side, [])
    assert pose is not None
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-10)
    assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    eye = frame["world_from_camera"][:3, 3]
    forward = np.subtract(write["detections"][0]["position"], eye)
    forward /= np.linalg.norm(forward)

    def tangent(origin):
        v = origin - eye
        return v - (v @ forward) * forward

    assert tangent(pose[:3, 3]) @ tangent(side["world_from_camera"][:3, 3]) <= 1e-10


def test_no_change_of_pose_without_a_new_measurement_opportunity():
    write, base, side = _pair()
    first = measure(write, base, side)
    assert first and next_pose(write, base, side, first) is None
    assert combine(first, []) == first and combine([], first) == first
    assert next_pose(write, base, exposure(1), []) is None
    write["detections"][0]["identity_disputed"] = True
    assert next_pose(write, base, side, []) is None


@pytest.mark.parametrize("problem", ["box", "position", "span", "height"])
def test_conflicts_withhold_both_sources(problem):
    first = measure(*_pair())
    second = deepcopy(first)
    a, b = first[0], second[0]
    b["side_stamp"] = 2
    assert not inconsistent(a, b)
    if problem == "box":
        b["box"][0] += 1
    elif problem == "position":
        b["position"][1] += 1e-8
    elif problem == "span":
        b["surface"]["span_m"][0] += 0.009
    else:
        a["surface"]["height_above_support_m"] = 0.080
        b["surface"]["height_above_support_m"] = 0.085
    assert inconsistent(a, b)
    assert combine(first, second) == []


def test_shared_primary_patch_cannot_authorize_two_ids():
    first = measure(*_pair())
    second = deepcopy(first)
    second[0].update(side_stamp=2, native_id=103)
    assert combine(first, second) == []


@pytest.mark.parametrize(
    "field", ["stamp", "side_stamp", "position", "box", "native_id"]
)
def test_plan_rejects_claims_from_other_frames(field):
    write, base, side = _pair()
    claims = measure(write, base, side)
    if field in {"position", "box"}:
        claims[0][field][0] += 1
    else:
        claims[0][field] += 2
    with pytest.raises(ValueError):
        next_pose(write, base, side, claims)


@pytest.mark.parametrize(
    "problem", ["stale", "primary", "duplicate", "nan", "bad_anchor"]
)
def test_reject_malformed_repeated_observations(problem):
    first = measure(*_pair())
    second = deepcopy(first)
    b = second[0]
    b["side_stamp"] = 2
    if problem == "stale":
        b["side_stamp"] = 1
    elif problem == "primary":
        b["stamp"] = 1
    elif problem == "duplicate":
        second.append(deepcopy(b))
    elif problem == "nan":
        b["surface"]["span_m"][2] = float("nan")
    else:
        b["side_position"].pop()
    with pytest.raises(ValueError):
        combine(first, second)


@pytest.mark.parametrize(
    "other", [{"room": "other", "revision": 3}, {"room": "room", "revision": 4}, {}]
)
def test_serialized_claims_cannot_cross_room_or_revision(other):
    (row,) = measure(*_pair())
    left = dict(row, room="room", revision=3)
    right = dict(row, side_stamp=2, **other)
    assert inconsistent(left, right)
    with pytest.raises(ValueError):
        combine([left], [right])
    right.update(room="room", revision=3)
    assert combine([left], [right]) == [left]
