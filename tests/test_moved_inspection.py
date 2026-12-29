"""Only fresh, calibrated simulation exposures can support post-move spans."""

from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from survey_fixture import exposure
from test_relocated_surfaces import scene, unchanged

from pipeline.training import moved_inspection as inspection
from pipeline.training.moved_inspection import inspect_moved


def _capture(pose, stamp=6, offset=0.31, **kwargs):
    relative = pose.copy()
    relative[0, 3] -= offset
    return {**exposure(stamp, relative, **kwargs), "world_from_camera": pose}


def _never(_pose):
    pytest.fail("Unexpected camera call")


def _pair():
    args = scene()
    return args[:4:2], args[1:4:2]


@settings(max_examples=8, deadline=None)
@given(
    offset=st.sampled_from([0.215, 0.245, 0.285, 0.31]), sign=st.sampled_from([-1, 1])
)
def test_measures_one_new_location_without_changing_inputs_or_assigning_ids(
    offset, sign
):
    args = scene(offset * sign)
    expected = deepcopy(args)
    calls = []

    def capture(pose):
        calls.append(pose)
        return _capture(pose, offset=sign * offset)

    (result,) = inspect_moved(
        args[:4:2], args[1:4:2], capture_side=capture, max_views=4
    )
    assert len(calls) == 1
    (row,) = result["regions"]
    assert row["preview_id"] == 1
    assert row["relocated_previous_stamp"] == 4
    assert row["relocated_side_stamp"] == 6
    assert row["relocated_surface"]["separation_deg"] >= 15
    assert row["relocated_surface"]["span_m"] == pytest.approx(
        [0.32, 0.28, 0], abs=0.012
    )
    assert not {"dimensions", "observed_surface", "remembered_surface"}.intersection(
        row
    )
    row["translation_m"][0] = 111
    unchanged(args, expected)


def test_inspection_creates_only_anonymous_geometric_witnesses(monkeypatch):
    frames, reports = _pair()
    real = inspection.geometry._measure
    called = []

    def measure(*args, **kwargs):
        side = args[-1]
        (witness,) = side["regions"]
        assert witness["preview_id"] is None and witness["depth_proposal"] is True
        assert "translation_m" not in witness and "id" not in witness
        assert "truth" not in args[-2]
        called.append(side["stamp"])
        return real(*args, **kwargs)

    monkeypatch.setattr(inspection.geometry, "_measure", measure)
    inspect_moved(
        frames, reports, capture_side=lambda pose: {**_capture(pose), "truth": object()}
    )
    assert called == [6]


def test_irrelevant_unconfirmed_mover_cannot_steer_or_extend_survey():
    frames, reports = _pair()
    poses = []

    def capture(pose):
        poses.append(pose)
        return _capture(pose)

    inspect_moved(frames, reports, capture_side=capture)
    row = deepcopy(reports[1]["regions"][0])
    row.update(preview_id=789, box=[0, 0, 2, 2], position=(5.0, 2.0, 1.0))
    reports[1]["regions"].append(row)
    (measured,) = inspect_moved(frames, reports, capture_side=capture, max_views=4)
    assert len(poses) == 2
    np.testing.assert_array_equal(*poses)
    assert "relocated_surface" not in measured["regions"][1]


def test_caller_buffer_recycling_does_not_change_checked_primary():
    frames, reports = _pair()

    def capture(pose):
        for frame, report in zip(frames, reports, strict=True):
            frame["depth"].fill(0)
            frame["rgb"].fill(0)
            frame["world_from_camera"].fill(0)
            report["regions"].clear()
        return _capture(pose)

    (observed,) = inspect_moved(frames, reports, capture_side=capture)
    assert observed["regions"][0]["relocated_surface"]["samples"] > 0


@pytest.mark.parametrize("limit", range(5))
def test_missed_views_never_restore_an_old_size_or_exceed_budget(limit):
    frames, reports = _pair()
    reports[1]["regions"][0].update(
        relocated_surface={"span_m": [10, 10, 10]}, relocated_side_stamp=1
    )
    poses = []

    def capture(pose):
        poses.append(pose)
        return _capture(pose, stamp=5 + len(poses), gap=True)

    result = inspect_moved(frames, reports, capture_side=capture, max_views=limit)
    assert len(result) == len(poses) == limit
    assert all(not np.allclose(a, b) for a, b in combinations(poses, 2))
    assert all(
        not any(key.startswith("relocated_") for key in r["regions"][0]) for r in result
    )


def test_retry_is_independent_and_stops_at_first_valid_exposure():
    frames, reports = _pair()
    stamps = iter([6, 7])

    def capture(pose):
        t = next(stamps)
        return _capture(pose, t, gap=t == 6)

    first, second = inspect_moved(frames, reports, capture_side=capture, max_views=4)
    assert "relocated_surface" not in first["regions"][0]
    assert second["regions"][0]["relocated_side_stamp"] == 7


@pytest.mark.parametrize(
    "kind",
    [
        "single",
        "partial",
        "disputed",
        "recheck",
        "prior_gap",
        "duplicate",
        "same_pose",
        "no_shift",
        "conflict",
        "stationary",
        "remembered",
        "stale_reference",
    ],
)
def test_ineligible_pair_does_not_request_a_view(kind):
    frames, reports = _pair()
    prior, now = (report["regions"][0] for report in reports)
    if kind == "single":
        frames, reports = frames[1:], reports[1:]
    elif kind == "partial":
        prior["partial"] = True
    elif kind == "disputed":
        now["identity_disputed"] = True
    elif kind == "recheck":
        prior["rechecked_translation"] = now["rechecked_translation"] = True
    elif kind == "prior_gap":
        reports[0]["regions"].clear()
    elif kind == "duplicate":
        reports[1]["regions"].append(deepcopy(now))
    elif kind == "same_pose":
        frames[1]["world_from_camera"] = frames[0]["world_from_camera"]
    elif kind == "no_shift":
        del now["translation_m"]
    elif kind == "conflict":
        prior["translation_m"][1] += 0.02
    elif kind == "stationary":
        now["translation_m"] = [0, 0, 0]
    elif kind == "remembered":
        prior["remembered_surface"] = {"span_m": [1, 2, 3]}
    else:
        for r in reports:
            r["reference_stamp"] = frames[0]["stamp"]
    assert inspect_moved(frames, reports, capture_side=_never) == []


@pytest.mark.parametrize("limit", [True, 1.5, 5, -1, None])
def test_invalid_budget(limit):
    with pytest.raises(ValueError):
        inspect_moved(*_pair(), capture_side=_never, max_views=limit)


@pytest.mark.parametrize(
    "kind",
    [
        "length",
        "empty",
        "excess",
        "mismatch",
        "reference",
        "reversed",
        "calibration",
        "nonfinite",
    ],
)
def test_bad_history_is_rejected_before_any_camera_call(kind):
    frames, reports = _pair()
    if kind == "length":
        reports.pop()
    elif kind == "empty":
        frames, reports = [], []
    elif kind == "excess":
        frames, reports = frames * 3, reports * 3
    elif kind == "mismatch":
        reports[0]["stamp"] += 1
    elif kind == "reference":
        reports[1]["reference_stamp"] += 1
    elif kind == "reversed":
        frames.reverse()
        reports.reverse()
    elif kind == "calibration":
        frames[0]["intrinsics"][0, 0] += 1
    elif kind == "nonfinite":
        reports[1]["stamp"] = float("nan")
    with pytest.raises(ValueError):
        inspect_moved(frames, reports, capture_side=_never)


@pytest.mark.parametrize(
    "kind", ["stamp", "stale_retry", "pose", "calibration", "resolution", "invalid"]
)
def test_untrusted_side_cannot_steer_retries_or_publish_stale_results(kind):
    def capture(pose):
        seen = _capture(pose, gap=True)
        if kind == "stamp":
            seen["stamp"] = 5
        elif kind == "pose":
            pose[0, 3] += 0.004
        elif kind == "calibration":
            seen["intrinsics"][1, 1] *= 1.2
        elif kind == "resolution":
            seen["depth"] = seen["depth"][:-1]
            seen["rgb"] = seen["rgb"][:-1]
        elif kind == "invalid":
            return {}
        return seen

    with pytest.raises(ValueError):
        inspect_moved(*_pair(), capture_side=capture)


def test_four_frame_history_validates_all_stamps_and_uses_only_final_pair():
    frames, reports = _pair()
    prefix = [exposure(2, gap=True), exposure(3, gap=True)]
    unknown = [{"stamp": i, "reference_stamp": 0, "regions": []} for i in (2, 3)]
    stream, previews = prefix + frames, unknown + reports
    (reading,) = inspect_moved(stream, previews, capture_side=_capture)
    assert reading["regions"][0]["relocated_previous_stamp"] == 4
    prefix[0]["intrinsics"][1, 1] += 2
    with pytest.raises(ValueError):
        inspect_moved(stream, previews, capture_side=_never)


def test_earlier_confirmations_cannot_bridge_a_missing_final_exposure():
    frames, reports = _pair()
    frames.append(exposure(6, gap=True))
    reports.append({"stamp": 6, "reference_stamp": 0, "regions": []})
    assert inspect_moved(frames, reports, capture_side=_never) == []


@pytest.mark.parametrize("damage", ["appearance", "displaced", "prior_depth", "anchor"])
def test_incompatible_rgbd_cannot_validate_identity(damage):
    frames, reports = _pair()
    if damage == "prior_depth":
        frames[0]["depth"].fill(0)
    if damage == "anchor":
        reports[-1]["regions"][0]["position"] = (0.16, 0.06, 0.08)

    def capture(pose):
        return _capture(
            pose,
            offset=0.52 if damage == "displaced" else 0.31,
            colour=65 if damage == "appearance" else 0,
        )

    result = inspect_moved(frames, reports, capture_side=capture, max_views=1)
    assert all("relocated_surface" not in r["regions"][0] for r in result)


def test_static_reuse_keeps_reference_gap_veto(monkeypatch):
    from pipeline.training import angle_survey

    frames, reports = _pair()
    seen = []

    def gap(capture, index):
        seen.append(index)
        return True

    monkeypatch.setattr(angle_survey, "_reference_gap", gap)
    poses = []

    def capture(pose):
        poses.append(pose)
        return _capture(pose, stamp=5 + len(poses))

    results = inspect_moved(frames, reports, capture_side=capture, max_views=4)
    assert seen == [0]
    assert len(results) == 4
    assert all("relocated_surface" not in r["regions"][0] for r in results)
