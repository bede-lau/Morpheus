"""The PR #55 archive sweep keeps truth separate from measured proposals."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training.inspection_cloud import reconstruct
from pipeline.training.room_inventory import _View

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
scenes = runpy.run_path(str(SCRIPTS / "qa-pr55-scenes.py"))
mapper = runpy.run_path(str(SCRIPTS / "benchmark-mapper-inventory.py"))


@pytest.mark.parametrize("profile", scenes["PROFILES"])
def test_frozen_dense_sweep_has_independently_verified_rays(profile):
    samples, reports, inventory, bounds = scenes["scene"](profile)
    assert len(samples) == len(reports) == 7
    assert len(bounds) == len(inventory["records"]) == 320
    assert not mapper["grade"](samples, reports, ())["identity_error_ids"]
    frames = [s[0] for s in samples[3:]]
    for frame in frames:
        assert set(frame) == {
            "stamp",
            "intrinsics",
            "world_from_camera",
            "rgb",
            "depth",
        }
        assert not frame["depth"].flags.writeable
    cloud = reconstruct(frames, reports[3:], inventory)
    score = mapper["grade_cloud"](cloud, samples, reports, bounds, [], ())
    assert score["passed"] and not score["unverified_ids"]
    assert score["verified"] == score["physical_owners"] == 320
    assert set(cloud.points["view"]) == set(range(4))


def test_fixed_missing_depth_does_not_crop_world_truth():
    bounds, gaps = scenes["_layout"]()
    np.testing.assert_array_equal(bounds, scenes["_layout"]()[0])
    np.testing.assert_array_equal(gaps, scenes["_layout"]()[1])
    groups = scenes["gap_groups"]()
    assert np.unique(groups, return_counts=True)[1].tolist() == [100, 180, 40]
    np.testing.assert_array_equal(groups == "clean", gaps == 0)
    np.testing.assert_array_equal(
        groups == "moderate", (abs(gaps) >= 0.004) & (abs(gaps) <= 0.009)
    )
    np.testing.assert_array_equal(groups == "severe", abs(gaps) >= 0.017)
    render = scenes["_render"]
    frame, boxes, owners = render("normal", 0, bounds, gaps)
    clean, full_boxes, full_owners = render("normal", 0, bounds, np.zeros_like(gaps))
    assert boxes == full_boxes
    np.testing.assert_array_equal(owners, full_owners)
    np.testing.assert_array_equal(frame["rgb"], clean["rgb"])
    missing = frame["depth"] == 0
    assert np.all(clean["depth"][missing] == 1)
    np.testing.assert_array_equal(np.unique(owners[missing]), np.flatnonzero(gaps))


@given(st.permutations(range(5)))
def test_static_binding_uses_observations_and_rejects_competitors(order):
    view = _View(None, np.diag([500, 500, 1]), np.eye(4))
    anchors = np.array([[i * 0.05, 0, 1] for i in range(5)])
    proposals = anchors[list(order)] + [0.001, 0, 0]
    match = scenes["_match"]
    ids = match(proposals, anchors, view)
    assert ids == {i: j + 1 for i, j in enumerate(order)}
    # Both claims on the same anchor must abstain. So must an observation
    # with two possible anchors, even if the proposal count then looks right.
    del ids[0]
    assert match(np.vstack([proposals, proposals[0]]), anchors, view) == ids
    assert match(proposals, np.vstack([anchors, anchors[order[0]]]), view) == ids
