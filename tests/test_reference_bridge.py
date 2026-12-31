"""A narrow depth contact can join separate objects at first enrollment."""

import numpy as np
import pytest

from pipeline.training.angle_survey import _Capture, _reference_gap, _separated


def _contact(*, vertical=False, join="step", focal=400, offset=174):
    # Two lobes seen off-axis. Their 20 mm step creates an 11 mm world
    # gap at the default calibration despite a connected silhouette.
    mask = np.ones((11, 23), bool)
    mask[:, 11] = False
    mask[5, 11] = True
    depth = np.full(mask.shape, 0.92, np.float32)
    depth[:, 11:] = 0.94
    if join == "continuous":
        depth[:, 11:] = 0.92
    elif join == "diagonal":
        depth[4, 10] = 0.94
    elif join == "wide":
        mask[4, 11] = True
    depth[~mask] = 1.0
    image = np.ones((380, 380), np.float32)
    x, y = 180 + offset - 11, 180
    if vertical:
        x, y, depth, mask = y, x, depth.T, mask.T
    h, w = mask.shape
    image[y : y + h, x : x + w] = depth
    patch = {"box": (x, y, x + w, y + h), "partial": False, "mask": mask}
    frame = {
        "rgb": np.zeros((380, 380, 3), np.uint8),
        "depth": image,
        "intrinsics": np.array([[focal, 0, 180], [0, focal, 180], [0, 0, 1]]),
        "world_from_camera": np.eye(4),
    }
    return _Capture(frame, patches=[patch])


@pytest.mark.parametrize("vertical", [False, True])
def test_one_pixel_depth_step_is_only_an_enrollment_veto(vertical):
    capture = _contact(vertical=vertical)
    cloud = capture.cloud(0)
    assert not _separated(capture.view, cloud, min_side=len(cloud) // 5)
    assert _reference_gap(capture, 0)
    capture.rows[0].pop("mask")
    assert not _reference_gap(capture, 0)


@pytest.mark.parametrize("join", ["diagonal", "continuous", "wide"])
def test_contact_needs_discontinuity_across_every_connection(join):
    assert not _reference_gap(_contact(join=join), 0)


def test_contact_needs_metric_and_projected_separation():
    assert not _reference_gap(_contact(offset=126), 0)  # 8.6 mm
    assert not _reference_gap(_contact(focal=250, offset=90), 0)  # 10.88 mm, under 4 px
