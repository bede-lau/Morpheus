"""Subpixel motion correction must preserve the original support and evidence."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from test_surface_footprints import capture

from pipeline.training import survey_translation as motion


def _target(anchor):
    # Optical axis is (0, .8, -.6), not world Z. Include a nonzero origin.
    view = SimpleNamespace(
        origin=np.array([0.1, 0.2, 0.3]),
        rotation=np.array([[1.0, 0.0, 0.0], [0.0, -0.6, 0.8], [0.0, -0.8, -0.6]]),
        k=np.diag([500.0, 700.0, 1.0]),
    )
    return SimpleNamespace(view=view, rows=[{}, {"position": anchor}])


def _fit(score=0.55, *, clear=0.0, rgb=0.77, overlap=0.90):
    shift = np.array([0.15, -0.26, 0.22])
    low = np.array([0.25, 0.55, 0.8, 0.0, rgb, overlap])
    high = np.array([0.6, 0.7, 0.9, clear, 0.9, 1.0])
    return shift, score, low, high


@settings(max_examples=36, deadline=None)
@given(
    depth=st.floats(0.05, 4.0),
    scale=st.floats(0.018, 0.3),
    reverse=st.booleans(),
)
@example(depth=0.05, scale=0.018, reverse=True)
@example(depth=0.9, scale=0.1, reverse=False)
@example(depth=4.0, scale=0.1, reverse=True)
def test_tilted_pitch_is_in_camera_coordinates_and_bounded(depth, scale, reverse):
    a, b = object(), _target(None)
    if reverse:
        b.view.k = np.diag([700.0, 500.0, 1.0])
    b.rows[1]["position"] = b.view.origin + b.view.rotation @ [0.1, -0.03, depth]
    old, passing = _fit(), _fit(0.75)
    with patch.object(motion, "_align", return_value=passing) as align:
        got = motion._refine_motion(a, 3, b, 1, scale, old)
    assert got is passing
    align.assert_called_once()
    args, kwargs = align.call_args
    assert args[0] is a and args[1] == 3 and args[2] is b and args[3] == 1
    np.testing.assert_array_equal(args[4], old[0])
    assert args[5] == scale and kwargs["prefer_center"]
    pitch = min(0.0035, max(0.0006, depth / 500))
    steps = np.asarray(args[6]) * scale
    np.testing.assert_allclose(steps, [pitch, pitch / 3], atol=1e-12)
    assert 2 * steps.sum() < 0.00934  # maximum correction per axis


@pytest.mark.parametrize("depth", [None, 0.0, -0.002, np.nan, np.inf])
def test_invalid_depth_does_not_search(depth):
    b = _target(None)
    if depth is not None:
        b.rows[1]["position"] = b.view.origin + np.array([0, depth, 0])
    old = _fit()
    with patch.object(motion, "_align", side_effect=AssertionError):
        assert motion._refine_motion(None, 0, b, 1, 0.05, old) is old


@pytest.mark.parametrize(
    "failed",
    [
        _fit(0.599),
        _fit(0.99, clear=0.011),
        _fit(0.99, rgb=0.399),
        _fit(0.99, overlap=0.849),
    ],
)
def test_both_searches_must_pass_every_surface_gate(failed):
    old = _fit()
    b = _target([0.1, 1, -0.3])
    scores = np.full(8, failed[1])
    low = np.tile(failed[2], (8, 1))
    high = np.tile(failed[3], (8, 1))
    with (
        patch.object(motion, "_align", return_value=failed),
        patch.object(motion, "_score", return_value=(scores, low, high)) as score,
    ):
        assert motion._refine_motion(None, 0, b, 1, 0.05, old) is old
    score.assert_called_once()


@pytest.mark.parametrize("scale", [0.05, 0.5])
def test_full_ray_retry_checks_eight_neighbours_and_skips_conflicting_best(scale):
    old = _fit()
    b = _target([0.1, 1, -0.3])
    scores = np.array([0.99, 0.72, 0.84, 0.2, 0.1, 0.1, 0.1, 0.1])
    low, high = np.tile(old[2], (8, 1)), np.tile(old[3], (8, 1))
    high[0, 3] = 0.2
    with (
        patch.object(motion, "_align", return_value=_fit(0.4)),
        patch.object(motion, "_score", return_value=(scores, low, high)) as score,
    ):
        result = motion._refine_motion(None, 0, b, 1, scale, old)
    score.assert_called_once()
    offsets, stride = score.call_args.args[-2:]
    assert stride == 1 and offsets.shape == (8, 3)
    assert len(np.unique(offsets, axis=0)) == 8
    np.testing.assert_array_equal(offsets[:, 2], old[0][2])
    step = min(0.0035, scale * motion._DENSE_STEP / 2)
    np.testing.assert_allclose(np.max(abs(offsets - old[0]), axis=1), step)
    np.testing.assert_array_equal(result[0], offsets[2])
    assert result[1] == 0.84 and motion._surface_fit(result)


def test_real_reprojection_refines_a_two_pixel_error_without_touching_input():
    a, b = capture(0), capture(1, shift=500)
    initial = np.array([1.004, 0.004, 0.0])
    scores, low, high = motion._score(a, 0, b, 0, initial[None], 1)
    old = initial.copy(), scores[0], low[0], high[0]
    assert not motion._surface_fit(old)
    result = motion._refine_motion(a, 0, b, 0, 0.05, old)
    assert motion._surface_fit(result)
    np.testing.assert_allclose(result[0], [1, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(old[0], initial)
