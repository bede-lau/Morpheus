"""Provisional sizes after a move need fresh camera evidence at the new location."""

from copy import deepcopy
from functools import lru_cache

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_angle_survey import exposure, shifted

from pipeline.training.angle_survey import GeometryPreview, _Capture
from pipeline.training.relocated_surfaces import measure


@lru_cache(maxsize=24)
def _sequence(offset):
    sign = np.sign(offset)
    frames = (
        exposure(),
        exposure(1, gap=True),
        shifted(2, offset),
        shifted(3, offset),
        shifted(4, offset, camera=0.004 * sign),
        shifted(5, offset, camera=0.075 * sign),
        shifted(6, offset, camera=0.42 * sign),
    )
    preview = GeometryPreview()
    reports = [preview(i, frame) for i, frame in enumerate(frames)]
    assert all(r["regions"][0]["preview_id"] == 1 for r in reports[-3:])
    return [
        item for pair in zip(frames[-3:], reports[-3:], strict=True) for item in pair
    ]


def scene(offset=0.31, *, assigned=True):
    args = deepcopy(_sequence(offset))
    if not assigned:
        row = args[5]["regions"][0]
        row["preview_id"] = None
        row.pop("translation_m")
        row.pop("alignment_score")
    return args


def unchanged(args, before):
    for frame, original in zip(args[::2], before[::2], strict=True):
        assert frame.keys() == original.keys()
        for field, value in frame.items():
            np.testing.assert_array_equal(value, original[field])
    assert args[1::2] == before[1::2]


@settings(max_examples=16, deadline=None)
@given(
    st.sampled_from((0.215, 0.23, 0.245, 0.265, 0.285, 0.31, 0.32)),
    st.sampled_from((-1, 1)),
    st.booleans(),
)
def test_translated_preview_measures_only_the_new_location(offset, sign, assigned):
    args = scene(offset * sign, assigned=assigned)
    saved = deepcopy(args)
    result = measure(*args)
    (row,) = result["regions"]
    surface = row["relocated_surface"]
    assert row["preview_id"] == 1
    assert row["relocated_previous_stamp"] == 4
    assert row["relocated_side_stamp"] == 6
    assert tuple(row["relocated_side_box"]) == args[5]["regions"][0]["box"]
    assert surface["separation_deg"] >= 15
    assert surface["samples"] > 0
    np.testing.assert_allclose(surface["span_m"], [0.32, 0.28, 0], atol=0.012)
    assert not {"dimensions", "observed_surface", "remembered_surface"}.intersection(
        row
    )
    # The new measurement must not change its source row or any input buffer.
    row["translation_m"][0] = 90
    unchanged(args, saved)


def assert_abstains(args):
    before = deepcopy(args)
    result = measure(*args)
    assert result == before[3]
    unchanged(args, before)


@pytest.mark.parametrize("shift", [[0, 0, 0], [0.01, 0, 0], [0.31, 0], ["0.31", 0, 0]])
def test_matching_translation_metadata_still_needs_a_measured_move(shift):
    args = scene()
    for report in args[1::2]:
        report["regions"][0]["translation_m"] = list(shift)
    assert_abstains(args)


def test_translation_agreement_is_euclidean_not_per_coordinate():
    args = scene()
    for report, dy in zip(args[1::2], [0.008, 0, 0], strict=True):
        report["regions"][0]["translation_m"] = [0.31 + dy, dy, 0]
    assert_abstains(args)


def test_independent_evidence_does_not_need_an_alignment_score():
    args = scene()
    for report in args[1::2]:
        report["regions"][0].pop("alignment_score")
    assert measure(*args)["regions"][0]["relocated_surface"]["samples"] > 0


@pytest.mark.parametrize("index", [1, 3, 5])
def test_missing_identity_field_is_not_an_explicit_unassigned_region(index):
    args = scene(assigned=False)
    del args[index]["regions"][0]["preview_id"]
    assert_abstains(args)


def test_side_owner_elsewhere_prevents_borrowing_an_unassigned_region():
    args = scene(assigned=False)
    other = deepcopy(args[5]["regions"][0])
    other.update(preview_id=1, box=[0, 0, 15, 20], partial=True)
    args[5]["regions"].append(other)
    assert_abstains(args)


def test_an_old_estimate_is_cleared_when_a_fresh_side_read_fails():
    args = scene()
    original = deepcopy(args[3])
    args[3] = measure(*args)
    assert "relocated_surface" in args[3]["regions"][0]
    args[4]["depth"].fill(0)
    before = deepcopy(args)
    assert measure(*args) == original
    unchanged(args, before)


def test_two_rechecked_links_cannot_replace_independent_translation_evidence():
    args = scene()
    for index in (1, 3):
        args[index]["regions"][0]["rechecked_translation"] = True
    assert_abstains(args)


@pytest.mark.parametrize("depth", [0, -1, np.nan, np.inf, 0.4, 1.4])
def test_missing_or_inconsistent_rays_inside_the_side_surface(depth):
    args = scene(assigned=False)
    x, y, u, v = args[5]["regions"][0]["box"]
    cx, cy = (x + u) // 2, (y + v) // 2
    args[4]["depth"][cy - 4 : cy + 4, cx - 4 : cx + 4] = depth
    assert_abstains(args)


@pytest.mark.parametrize("index", [1, 3, 5])
@pytest.mark.parametrize(
    "damage",
    [
        "disputed",
        "partial",
        "missing_depth_proposal",
        "duplicate",
        "stale_anchor",
        "stale_span",
        "wrong_id",
        "bad_translation",
        "stationary",
        "observed",
        "remembered",
    ],
)
def test_conflicting_or_ambiguous_evidence_never_authorizes_a_size(index, damage):
    args = scene()
    rows = args[index]["regions"]
    row = rows[0]
    if damage == "disputed":
        row["identity_disputed"] = True
    elif damage == "partial":
        row["partial"] = True
    elif damage == "missing_depth_proposal":
        row["depth_proposal"] = False
    elif damage == "duplicate":
        rows.append(deepcopy(row))
    elif damage == "stale_anchor":
        row["position"] = (0, 0, 1)
    elif damage == "stale_span":
        row["visible_span"] = (2.0, 3.0, 4.0)
    elif damage == "wrong_id":
        row["preview_id"] = 2
    elif damage == "bad_translation":
        row["translation_m"] = [0.31, 0.02, 0]
    elif damage == "stationary":
        row.pop("translation_m")
    elif damage == "observed":
        row["observed_surface"] = {"span_m": [3, 4, 5]}
    elif damage == "remembered":
        row["remembered_surface"] = {"span_m": [3, 4, 5], "stamp": 1}
    assert_abstains(args)


@pytest.mark.parametrize("index", [0, 2, 4])
@pytest.mark.parametrize("bad", ["no_depth", "different_colour", "changed_position"])
def test_identical_reports_cannot_substitute_for_registered_pixels(index, bad):
    args = scene()
    if bad == "no_depth":
        args[index]["depth"].fill(0)
    elif bad == "different_colour":
        args[index]["rgb"][:, :, 0] = 0
    else:
        args[index]["world_from_camera"][0, 3] += 0.08
    assert_abstains(args)


@pytest.mark.parametrize("index", [0, 2, 4])
@pytest.mark.parametrize("field", ["stamp", "intrinsics", "rgb"])
def test_mismatched_exposure_or_calibration_rejected(index, field):
    args = scene()
    if field == "stamp":
        args[index]["stamp"] += 0.1
    elif field == "intrinsics":
        args[index]["intrinsics"][0, 0] *= 1.1
    else:
        args[index]["rgb"] = args[index]["rgb"][:-1]
    with pytest.raises(ValueError):
        measure(*args)


@pytest.mark.parametrize("index", [0, 2])
def test_replaying_an_exposure_under_a_new_stamp_is_not_a_second_pose(index):
    args = scene()
    args[index + 2] = deepcopy(args[index])
    args[index + 3] = deepcopy(args[index + 1])
    args[index + 2]["stamp"] = args[index + 3]["stamp"] = 5 + index // 2
    assert_abstains(args)


def test_unassigned_side_must_agree_with_current_measured_surface():
    args = scene(assigned=False)
    # Keep the new side's own measured metadata perfectly valid, but place
    # the patch at another height so cross-view reprojection must fail.
    args[4] = shifted(6, 0.31, camera=0.42, height=0.14)
    (patch,) = _Capture(args[4]).rows
    args[5]["regions"][0].update(
        {k: patch[k] for k in ("position", "box", "visible_span")}
    )
    assert_abstains(args)


def _detail(stamp, camera):
    # Render fresh pixel-centre rays at twice the resolution of shifted().
    y, x = np.indices((320, 320))
    world_x = camera + (x - 159.5) * 0.92 / 280
    world_y = (159.5 - y) * 0.92 / 280
    mask = (abs(world_x - 0.31) < 0.16) & (abs(world_y) < 0.14)
    rgb = np.full((320, 320, 3), 35, np.uint8)
    rgb[mask, 0] = (120 + (world_x[mask] - 0.31) * 150).astype(np.uint8)
    rgb[mask, 1] = 120 + stamp
    frame = shifted(stamp, 0.31, camera=camera)
    frame.update(
        rgb=rgb,
        depth=np.where(mask, 0.92, 1.0).astype(np.float32),
        intrinsics=np.array([[280.0, 0, 159.5], [0, 280.0, 159.5], [0, 0, 1]]),
    )
    return frame


def test_native_translation_can_continue_at_registered_detail_resolution():
    args = scene()
    for index, camera in ((2, 0.075), (4, 0.42)):
        frame = _detail(args[index]["stamp"], camera)
        args[index] = frame
        (patch,) = _Capture(frame).rows
        args[index + 1]["regions"][0].update(
            {k: patch[k] for k in ("box", "position", "visible_span")}
        )
    (row,) = measure(*args)["regions"]
    np.testing.assert_allclose(
        row["relocated_surface"]["span_m"], [0.32, 0.28, 0], atol=0.008
    )


@pytest.mark.parametrize("bad", ["reference", "previous", "side", "mismatch"])
def test_translation_must_follow_the_same_reference_in_order(bad):
    args = scene()
    if bad == "reference":
        for row in args[1::2]:
            row["reference_stamp"] = 4
    elif bad == "mismatch":
        args[5]["reference_stamp"] = 1
    elif bad == "previous":
        args[0]["stamp"] = args[1]["stamp"] = 5
    elif bad == "side":
        args[4]["stamp"] = args[5]["stamp"] = 4
    with pytest.raises(ValueError):
        measure(*args)
