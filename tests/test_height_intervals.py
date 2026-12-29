"""Compact support-plane masks preserve the strict metric cutoffs."""

import cv2
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training import room_supports
from pipeline.training.room_inventory import _View


@settings(max_examples=100, deadline=None)
@given(st.floats(-8, 8), st.floats(0.4, 5))
def test_strict_height_bounds(origin, distance):
    levels = [origin - distance, origin - distance - 0.5]
    bounds = room_supports._height_intervals(levels, np.float64(origin))
    assert bounds is not None
    for level, limits in zip(levels, bounds, strict=True):
        ends = np.asarray(limits, np.float32)
        pixels = np.r_[
            np.nextafter(ends, -np.inf, dtype=np.float32),
            ends,
            np.nextafter(ends, np.inf, dtype=np.float32),
            np.array([np.nan, np.inf, -np.inf, 0], np.float32),
        ][None, :]
        delta = (pixels.astype(float) + origin) - level
        lo, hi, lower, upper = limits
        assert np.array_equal(
            cv2.inRange(pixels, lo, hi) != 0, (delta > 0.003) & (delta < 0.28)
        )
        assert np.array_equal(
            cv2.inRange(pixels, lower, upper) != 0, np.abs(delta) < 0.0025
        )


def test_unbracketed_height_uses_reference():
    # Adding a tiny offset to a very large origin loses all the low bits.
    assert room_supports._height_intervals([1e20], np.float64(1e20)) is None


@pytest.mark.parametrize("hole", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_compact_regions_keep_measured_rings(monkeypatch, hole):
    z = np.full((100, 160), 1.6, "f4")
    z[:, 80:] = 1.0
    for x in (20, 100):
        z[30:36, x : x + 8] -= 0.05
        z[60:74, x : x + 16] -= 0.07
    z[27, 17] = hole
    rgb = np.random.default_rng(7).integers(256, size=(*z.shape, 3), dtype=np.uint8)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 2.0
    view = _View(z, np.diag([240.0, 240.0, 1.0]), pose)

    def patches():
        return [
            (p["box"], p["support_z"], p["mask"].tobytes(), p["feature"].tobytes())
            for p in room_supports.regions(rgb, view, separate_surfaces=True)
        ]

    actual = patches()
    monkeypatch.setattr(room_supports, "_height_intervals", lambda *_: None)
    assert actual == patches()
    assert [p[0] for p in actual] == [
        (100, 30, 108, 36),
        (20, 60, 36, 74),
        (100, 60, 116, 74),
    ]
