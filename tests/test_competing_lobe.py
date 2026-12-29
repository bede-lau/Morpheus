"""Dense first-view ambiguity requires an independent box and depth conflict."""

import numpy as np
import pytest

from pipeline.training.angle_survey import _Capture, _reference_gap, _separated


def _capture(vertical=False, *, height=32, offset=114, operation=None):
    # At 400 px focal length, two pixels cover ~4.7 mm. The off-axis
    # contact produces an 8 mm lateral gap and a 20 mm depth step.
    patch = np.ones((height, 60), bool)
    patch[: height // 4, 28:32] = False
    patch[-height // 4 :, 28:32] = False
    z = np.full(patch.shape, 0.92, np.float32)
    z[:, 30:] = 0.94
    if operation == "continuous":
        z[:, 30:] = 0.92
    elif operation == "midpoint":
        z[height // 2, 29] = 0.93  # Two 10 mm steps instead of one 20 mm jump.
    x, y = 180 + offset - 30, 180
    if vertical:
        x, y = y, x
        z, patch = z.T, patch.T
    depth = np.ones((380, 380), np.float32)
    h, w = patch.shape
    depth[y : y + h, x : x + w] = np.where(patch, z, 1.0)
    frame = {
        "depth": depth,
        "rgb": np.zeros((*depth.shape, 3), np.uint8),
        "intrinsics": np.array([[400.0, 0, 180], [0, 400, 180], [0, 0, 1]]),
        "world_from_camera": np.eye(4),
    }
    return _Capture(
        frame, patches=[{"box": (x, y, x + w, y + h), "mask": patch, "partial": False}]
    )


@pytest.mark.parametrize("vertical", [False, True])
def test_box_and_anchor_disagree_only_at_enrollment(vertical):
    capture = _capture(vertical)
    assert _reference_gap(capture, 0)
    assert not _separated(capture.view, capture.cloud(0), min_side=100)
    capture.rows[0]["mask"] = None
    assert not _reference_gap(capture, 0)


@pytest.mark.parametrize(
    "args",
    [
        {"height": 14},
        {"offset": 40},
        {"operation": "continuous"},
        {"operation": "midpoint"},
    ],
)
def test_two_independent_dense_lobes_required(args):
    assert not _reference_gap(_capture(**args), 0)


def test_a_minor_off_axis_fragment_is_not_a_competing_box():
    capture = _capture()
    row = capture.rows[0]
    axis = 0
    sample = capture.cloud(0)[:, axis]
    anchor_side = sample.mean() > row["position"][axis]
    # Remove a strip only from the outside of the lobe away from the anchor.
    row["mask"][:, -1 if anchor_side else 0] = False
    assert not _reference_gap(capture, 0)
