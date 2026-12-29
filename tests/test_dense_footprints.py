"""Exactness and rejection tests for optional dense descriptor acceleration."""

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import surface_footprints as sf
from pipeline.training import survey_votes as sv


@pytest.mark.parametrize("seed", [73, 922, 1204])
def test_fast_descriptors_keep_fallback_float_bits(seed, monkeypatch):
    if sv.kernel() is None:
        pytest.skip("Native toolchain unavailable")
    rng = np.random.default_rng(seed)
    n = 98
    src = np.repeat(np.arange(n, dtype=np.int32), 512)
    src[rng.random(len(src)) < 0.08] = -2
    src[0] = -10000
    world = rng.uniform(-0.06, 0.06, (len(src), 3))
    world[::3, 2] = 0.00225
    world[1::5, 2] = 0.0
    rgb = rng.integers(0, 256, world.shape, dtype=np.int16)
    frame = SimpleNamespace(source=src, world=world, colors=rgb)
    centers = np.zeros((n, 3))
    spans = rng.uniform(0.02, 0.12, (n, 3))
    levels = np.zeros(n)
    levels[3::11] = np.nan
    size = np.maximum(0.03, spans[:, :2].max(1)) * 1.2
    prof = centers, spans, levels, None
    assert sv.rasterize(frame, centers, size, levels) is not None
    x = sf.footprints(frame, prof)
    small = sf._pool(x)
    broad = sf._quadrants(x)
    assert sv.pooled(x, 2) is not None
    assert sv.pooled(x[:, :-1], 2) is None
    assert sv.rasterize(frame, centers[:, :2], size, levels) is None
    with monkeypatch.context() as m:
        m.setattr(sv, "kernel", lambda: None)
        y = sf.footprints(frame, prof)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(small, sf._pool(y))
        np.testing.assert_array_equal(broad, sf._quadrants(y))
    src[:513] = 0
    assert sv.rasterize(frame, centers, size, levels) is None
    src[:512] = n - 1
    assert sv.rasterize(frame, centers, size, levels) is None


def test_native_call_keeps_the_checked_arrays(monkeypatch):
    n = 100
    frame = SimpleNamespace(
        source=np.zeros(1, np.int32),
        world=np.zeros((1, 3)),
        colors=np.zeros((1, 3), np.int16),
    )
    expected = frame.source, frame.world, frame.colors

    def capture(*args):
        assert all(a is b for a, b in zip(args[5:8], expected, strict=True))
        return True

    def initialize():
        frame.source, frame.world, frame.colors = (v[:0] for v in expected)
        return SimpleNamespace(library=SimpleNamespace(survey_raster=capture))

    monkeypatch.setattr(sv, "kernel", initialize)
    assert sv.rasterize(frame, np.zeros((n, 3)), np.ones(n), np.zeros(n)) is not None


def test_shortlist_retains_ties_and_one_sided_rivals():
    rng = np.random.default_rng(78)
    for n, m in ((2, 7), (97, 108), (350, 320)):
        scores = rng.choice([0.3, 0.25, 0.5, 0.9], size=(n, m)).astype(np.float32)
        np.fill_diagonal(scores, 1.0)
        scores[0, 1] = scores[1, 0] = 1
        scores[-1, 1] = 0.99
        scores[0, -1] = np.nan
        heights = np.zeros_like(scores)
        actual = sf._shortlist(
            np.zeros(n), np.zeros(m), heights, heights, similarity=scores
        )
        scores[np.isnan(scores)] = -1
        top = scores.argmax(1)
        second = np.partition(scores, -2, axis=1)[:, -2]
        alt = np.partition(scores, -2, axis=0)[-2]
        rows = np.arange(n)
        good = (
            (scores.argmax(0)[top] == rows)
            & (scores[rows, top] >= 0.95)
            & (scores[rows, top] - np.maximum(second, alt[top]) >= 0.045)
        )
        np.testing.assert_array_equal(actual[0], rows[good])
        np.testing.assert_array_equal(actual[1], top[good])
