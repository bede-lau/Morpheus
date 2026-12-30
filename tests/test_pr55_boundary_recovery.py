"""A narrow measured tab can fall entirely between the 512 sampled rays."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_mapper_inventory_replay import api

from pipeline.training import inspection_cloud as geometry
from pipeline.training.angle_survey import _Capture
from pipeline.training.room_inventory import _View

SHIFTS = (0, 2, -3, 4)
SCOPE = {"room_id": "tab", "reference_digest": "a" * 64, "stamp": len(SHIFTS)}


def sweep(*, left=False, fault=None, tip_depth=1.0):
    samples, reports, sampled = [], [], []
    for index, shift in enumerate(SHIFTS):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = [shift / 500, 0, 1.1]
        depth = np.full((480, 640), 1.1, np.float32)
        rgb = np.zeros((*depth.shape, 3), np.uint8)
        x = 300 - shift
        start = x + 3 if left else x
        depth[200:246, start : start + 37] = 1
        if fault == "thin":
            depth[210, x : x + 40] = 1
        else:
            depth[216:220, x : x + 40] = 1
        rgb[depth == 1] = [112, 128, 97]
        tip = np.s_[216:220, x if left else x + 39]
        if fault != "thin":
            depth[tip] = tip_depth
        if fault == "unsupported_neighbor":
            # Nearby body rays have matching depth but fail the RGB vote.
            rgb[216:220, x + 38, 0] = 26 * index
        if fault == "single_view" and index:
            depth[tip] = 0
        if fault == "free_space" and index == 3:
            depth[tip] = 1.1
        if fault == "rgb":
            rgb[tip] = [26 * index, 128, 97]
        frame = {
            "stamp": index + 1,
            "rgb": rgb,
            "depth": depth,
            "intrinsics": np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]]),
            "world_from_camera": pose,
        }
        capture = _Capture(frame, geometry_only=True)
        (row,) = capture.rows
        if fault == "thin":
            # A one-pixel-wide spur has an observed tip but lacks 3x3 support.
            assert capture.labels[210, x + 39] == 0
            assert not np.any(capture.pixels[:, 0] == x + 39)
        key = None if fault == "unbound" and index == 3 else 7
        region = dict(row, depth_proposal=True, preview_id=key)
        reports.append({"stamp": index + 1, "reference_stamp": 0, "regions": [region]})
        boxes = [(x, 200, x + 40, 246)]
        samples.append((frame, boxes, np.where(depth == 1, 0, -1)))
        if fault is None:
            # All 512 old samples had an exact match in every other camera.
            assert len(capture.pixels) == 512
            assert not np.any(capture.pixels[:, 0] == (x if left else x + 39))
            rays = np.empty(512, dtype=geometry._POINT)
            rays["preview_id"], rays["view"], rays["pixel"] = 7, index, capture.pixels
            rays["xyz"], rays["rgb"] = capture.world, capture.colors
            rays["witness"] = 3 if index != 3 else 2
            sampled.append(rays)

    records = [{"preview_id": 7, "current": True, "last_seen": SCOPE["stamp"]}]
    inventory = dict(SCOPE, live=True, records=records)
    cloud = geometry.reconstruct([s[0] for s in samples], reports, inventory)
    return cloud, samples, reports, sampled


@pytest.mark.parametrize("left", [False, True])
def test_recover_skipped_extreme_without_replacing_old_rays(tmp_path, left):
    cloud, samples, reports, sampled = sweep(left=left)
    path = tmp_path / "tab.sqlite"
    cloud.save(path)
    restored = geometry.InspectionCloud.load(path, **SCOPE)
    assert restored.points.tobytes() == cloud.points.tobytes()
    original = geometry.InspectionCloud(**SCOPE, points=np.concatenate(sampled))
    previous = {p.tobytes() for p in original.points}
    added = [p for p in restored.points if p.tobytes() not in previous]
    assert previous <= {p.tobytes() for p in restored.points}
    assert len(restored.points) == 4 * 512 + 4
    assert sorted(p["view"] for p in added) == list(range(4))
    for p in added:
        x, y = p["pixel"]
        assert x + SHIFTS[p["view"]] == (300 if left else 339)
        assert 216 <= y < 220

    # Physical edges lie half a pixel beyond the extreme measured rays.
    bounds = [(np.array([-0.041, -0.011, 0.1]), np.array([0.039, 0.081, 0.1]))]
    inputs = [samples[0]] * 3 + samples, [reports[0]] * 3 + reports, bounds, [], ()
    for snapshot, span, center in ((original, 4, 1), (restored, 2, 0)):
        score = api["grade_cloud"](snapshot, *inputs)
        assert score["passed"] and score["verified"] == 1
        assert score["errors_mm"] == pytest.approx([span], abs=1e-5)
        assert score["center_errors_mm"] == pytest.approx([center], abs=1e-5)


@pytest.mark.parametrize("fault", ["single_view", "free_space", "rgb"])
def test_rejected_tips_leave_the_plate_intact(fault):
    cloud, *_ = sweep(fault=fault)
    (surface,) = cloud.surfaces()
    assert surface["preview_id"] == 7
    assert surface["upper_m"][0] == pytest.approx(0.036, abs=1e-7)


def test_corroboration_cannot_override_missing_neighborhood_support():
    cloud, *_ = sweep(fault="thin")
    (surface,) = cloud.surfaces()
    assert surface["upper_m"][0] == pytest.approx(0.032, abs=1e-7)


def test_unbound_view_cannot_contribute_or_witness_a_tip():
    cloud, *_ = sweep(fault="unbound")
    assert set(cloud.points["view"]) == {0, 1, 2}
    assert 3 not in cloud.points["witness"]
    assert cloud.points["xyz"][:, 0].max() == pytest.approx(0.038, abs=1e-7)


@given(st.integers(1, 23), st.booleans())
def test_optional_rays_cannot_enroll_or_displace_existing_edges(short, rejected):
    view = _View(None, np.diag([500.0, 500.0, 1.0]), np.eye(4))
    sampled = np.zeros(25 + short, dtype=geometry._POINT)
    sampled["preview_id"][:25] = 7
    sampled["preview_id"][25:] = 8
    sampled["xyz"][:, 2] = 1
    core = np.ones(len(sampled), dtype=bool)
    core[24] = False
    sampled["xyz"][24, 0] = 0.020 if rejected else 0.002
    tips = sampled[:3].copy()
    tips["preview_id"] = [7, 8, 9]
    # Neither a bridge to a rejected edge nor an isolated new extreme can
    # change ID 7. A 24th ray for ID 8 and a new ID 9 must also be ignored.
    tips["xyz"][0, 0] = 0.010 if rejected else 0.020
    expected = sampled[: 24 if rejected else 25]
    actual = geometry._connected_samples(sampled, view, core=core, supplements=[tips])
    np.testing.assert_array_equal(actual, expected)


def test_full_frame_budget_preserves_original_records(monkeypatch):
    monkeypatch.setattr(geometry, "_LIMIT", 1)
    cloud, _, _, sampled = sweep()
    assert cloud.points.tobytes() == np.concatenate(sampled).tobytes()


def test_neighboring_unbound_proposal_vetoes_supplement(monkeypatch):
    # Another proposal next to the tip has no accepted preview ID. Keep
    # its raw label as a rival even though the ownership map maps it to 0.
    def capture(*args, **kwargs):
        result = _Capture(*args, **kwargs)
        _, _, right, _ = result.rows[0]["box"]
        result.labels[216:220, right] = 1
        result.rows.append({"box": (right, 216, right + 1, 220)})
        return result

    monkeypatch.setattr(geometry, "_Capture", capture)
    cloud, _, _, sampled = sweep()
    assert cloud.points.tobytes() == np.concatenate(sampled).tobytes()


@pytest.mark.parametrize("tip_depth", [0.95, 0.90, 0.995])
def test_depth_separated_sliver_cannot_extend_the_body(tip_depth):
    # The cameras see the same close sliver at the same ID and colour.
    # In XY it overlaps the body. In depth it is a separate surface.
    cloud, _, _, sampled = sweep(tip_depth=tip_depth)
    assert cloud.points.tobytes() == np.concatenate(sampled).tobytes()
    assert cloud.surfaces()[0]["visible_span_m"][2] == 0


def test_tip_needs_an_adjacent_retained_ray_not_just_a_matching_mask():
    cloud, *_ = sweep(fault="unsupported_neighbor")
    assert len(cloud.points) >= 24
    assert cloud.points["xyz"][:, 0].max() < 0.036
