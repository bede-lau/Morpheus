"""The survey and the persistent mapper must choose the same measured ray."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.angle_survey import _Capture, _measure, _separated
from pipeline.training.room_inventory import _View
from pipeline.training.room_supports import regions


def scene(yaw=0, shift=0.0, width=8, height=8):
    c, s = np.cos(yaw), np.sin(yaw)
    pose = np.array([[c, s, 0, shift], [s, -c, 0, -shift], [0, 0, -1, 2], [0, 0, 0, 1]])
    depth = np.ones((100, 180), np.float32)
    depth[10 : 10 + height, 10 : 10 + width] = 0.95
    depth[14:30, 60:92] = 0.96  # Exactly 512 samples.
    depth[20:57, 110:148] = 0.94  # Different strides for voting and the anchor.
    depth[28:33, 132:135] = np.nan
    return {
        "rgb": np.full((*depth.shape, 3), 100, np.uint8),
        "depth": depth,
        "world_from_camera": pose,
        "intrinsics": np.array([[165.0, 1, 90], [0, 170, 50], [0, 0, 1]]),
    }


@settings(max_examples=32, deadline=None)
@given(
    yaw=st.floats(-3.14, 3.14),
    shift=st.floats(-10, 10),
    width=st.integers(7, 25),
    height=st.integers(7, 25),
)
def test_mixed_patch_anchors_and_spans_match_scalar_projection(
    yaw, shift, width, height
):
    frame = scene(yaw, shift, width, height)
    view = _View(frame["depth"], frame["intrinsics"], frame["world_from_camera"])
    masks = regions(frame["rgb"], view, separate_surfaces=True)
    assert len(masks) == 3
    batch, scalar = _Capture(frame), _Capture(frame, patches=masks)
    for a, b in zip(batch.rows, scalar.rows, strict=True):
        assert a["box"] == b["box"]
        assert a["position"] == b["position"]
        assert a["visible_span"] == b["visible_span"]
    np.testing.assert_array_equal(batch.world, scalar.world)


def test_external_mask_with_missing_depth_remains_unmeasured():
    frame = scene()
    frame["depth"][10:18, 10:18] = 0
    patch = {"box": (10, 10, 18, 18), "mask": np.ones((8, 8), bool), "partial": False}
    (row,) = _Capture(frame, patches=[patch]).rows
    assert row["position"] is None and row["visible_span"] is None


@pytest.mark.parametrize("channel", range(3))
@pytest.mark.parametrize("delta", [-19, -18, 18, 19])
def test_colour_limit_is_inclusive_for_every_channel(channel, delta):
    frame = scene()
    first = _Capture(frame)
    frame["rgb"][:, :, channel] = 100 + delta
    assert bool(first.matches(_Capture(frame))) == (abs(delta) <= 18)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("side", [0, 1])
def test_sizing_rejects_one_disconnected_sample_in_either_view(axis, side):
    a, b = _Capture(scene()), _Capture(scene(shift=0.5))
    cloud = np.zeros((51, 3))
    cloud[:, axis] = np.linspace(0, 0.05, 51)
    cloud[:, 2] = 1.0
    views = [cloud.copy(), cloud.copy()]
    assert _measure(a, b, *views)["samples"] == 102
    views[side][-1, axis] += 0.02
    assert _measure(a, b, *views) is None


def test_gap_must_clear_both_absolute_and_projected_resolution():
    view = _Capture(scene()).view
    cloud = np.array([[0, 0, 1], [0.011, 0, 1]], float)
    assert not _separated(view, cloud)
    cloud[1, 0] = 0.016
    assert _separated(view, cloud)
    cloud[:, 2] = 0.0
    assert not _separated(view, cloud)


def ramp(offset=0.0, lift=0.0, floor=0.0):
    py, px = np.indices((130, 240))
    rx, ry = (px - 120) / 140, (65 - py) / 140
    # Registered rays intersect z = 25 mm + y / 6 on a finite ramp.
    depth = (1 - 0.025 - lift) / (1 + ry / 6)
    mask = (np.abs(offset + rx * depth) < 0.11) & (np.abs(ry * depth) < 0.12)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = [offset, 0, 1]
    return {
        "rgb": np.full((*depth.shape, 3), 95, np.uint8),
        "depth": np.where(mask, depth, 1 - floor).astype(np.float32),
        "world_from_camera": pose,
        "intrinsics": np.array([[140.0, 0, 120], [0, 140, 65], [0, 0, 1]]),
        "stamp": int(offset != 0),
    }


@pytest.mark.parametrize("shared", [False, True])
def test_support_height_is_separate_from_observed_span(shared):
    from pipeline.training.angle_survey import AngleSurvey

    a, b = ramp(), ramp(0.35)
    first = _Capture(a)
    report = {
        "stamp": 0,
        "detections": [{**first.rows[0], "id": 1, "depth_proposal": True}],
    }

    def patches(frame):
        if not shared:
            return None
        view = _View(frame["depth"], frame["intrinsics"], frame["world_from_camera"])
        return regions(frame["rgb"], view, separate_surfaces=True)

    survey = AngleSurvey(report, a, _patches=patches(a))
    (row,) = survey.observe(b, _patches=patches(b))["detections"]
    surface = row["observed_surface"]
    assert row["id"] == 1 and "dimensions" not in row
    assert surface["height_above_support_m"] == pytest.approx(0.045, abs=0.002)
    assert surface["span_m"][2] < surface["height_above_support_m"] - 0.003


@pytest.mark.parametrize("case", ["lifted", "other_plane", "missing_border"])
def test_ambiguous_support_withholds_height_but_retains_track_and_surface(case):
    from pipeline.training.angle_survey import GeometryPreview

    lift = 0.02 if case == "lifted" else 0
    first = ramp(lift=lift)
    second = ramp(0.35, lift, floor=0.003 if case == "other_plane" else 0)
    if case == "missing_border":
        x, y, u, _ = _Capture(second).rows[0]["box"]
        second["depth"][y - 3 : y, x:u] = 0
    preview = GeometryPreview()
    preview(0, first)
    (row,) = preview(1, second)["regions"]
    assert row["preview_id"] == 1
    assert "span_m" in row["observed_surface"]
    assert "height_above_support_m" not in row["observed_surface"]
