import numpy as np
import pytest

from pipeline.training.crossing_sensor import observe

SIZE = 192
FOV_DEG = 96.0
PITCH_DEG = 24.0
EYE_HEIGHT = 1.2  # metres

# Pinhole model shared by the synthetic scenes: focal length in pixels,
# camera pitched down so row v looks below the horizon.
F = (SIZE / 2) / np.tan(np.radians(FOV_DEG / 2))
P = np.radians(PITCH_DEG)


def _frames():
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    depth = np.zeros((SIZE, SIZE), dtype=np.uint16)
    return rgb, depth


def _paint(rgb, depth, rows, cols, colour, depth_mm):
    """Fill an axis-aligned patch with a colour and a constant axial depth."""
    rgb[rows[0]:rows[1], cols[0]:cols[1]] = colour
    depth[rows[0]:rows[1], cols[0]:cols[1]] = int(depth_mm)


def _to_world(depth_mm, row, col):
    """Axial depth + pixel centre -> (forward, left, up) metres in camera frame."""
    z = depth_mm / 1000.0
    x = (col - SIZE / 2) / F * z  # right
    y = (row - SIZE / 2) / F * z  # down
    forward = z * np.cos(P) - y * np.sin(P)
    up = -z * np.sin(P) - y * np.cos(P)
    return forward, -x, up


def test_blank_and_missing_depth_return_nothing():
    rgb, depth = _frames()
    result = observe(rgb, depth, EYE_HEIGHT)
    assert isinstance(result, dict)
    assert result["goal"] is None
    assert result["obstacle"] is None

    # A visible target with no depth behind it cannot be located.
    _paint(rgb, depth, (60, 130), (92, 100), (255, 0, 255), 0)
    result = observe(rgb, depth, EYE_HEIGHT)
    assert result["goal"] is None
    assert result["obstacle"] is None


def test_centered_magenta_goal_is_located():
    rgb, depth = _frames()
    rows, cols, depth_mm = (60, 130), (92, 100), 1500
    _paint(rgb, depth, rows, cols, (255, 0, 255), depth_mm)

    result = observe(rgb, depth, EYE_HEIGHT)

    # A marker is still a raised depth return. Range detection ignores colour.
    assert result["obstacle"] is not None
    goal = result["goal"]
    assert goal is not None
    forward, left = goal
    exp_forward, exp_left, _ = _to_world(
        depth_mm, (rows[0] + rows[1]) / 2, (cols[0] + cols[1]) / 2
    )
    assert abs(left - exp_left) < 0.05
    assert abs(forward - exp_forward) < 0.08


def test_off_axis_box_is_reported_as_obstacle():
    rgb, depth = _frames()
    # Keep the full test patch inside the ±39 cm sensor corridor.
    rows, cols, depth_mm = (108, 122), (68, 77), 1200
    _paint(rgb, depth, rows, cols, (60, 120, 60), depth_mm)

    result = observe(rgb, depth, EYE_HEIGHT)

    assert result["goal"] is None
    obstacle = result["obstacle"]
    assert obstacle is not None
    forward, left = obstacle
    exp_forward, exp_left, exp_up = _to_world(
        depth_mm, (rows[0] + rows[1]) / 2, (cols[0] + cols[1]) / 2
    )
    assert EYE_HEIGHT + exp_up > 0.2  # the scene really is a raised surface
    assert left > 0.3  # box sits to the left of the camera
    assert abs(left - exp_left) < 0.1
    assert abs(forward - exp_forward) < 0.1
