"""Reuse only same-exposure geometry. A recycled fit must not skip any gate."""

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_surface_footprints import capture, read, start

from pipeline.training import survey_translation as motion


@given(st.integers(1, 12), st.integers(0, 4))
def test_minor_fragments_veto_only_when_both_ends_are_ambiguous(scale, gap):
    def view(offset, size):
        sibling = 14 + offset
        boxes = [(0, 0, 14, 14), (sibling, 0, sibling + size, size)]
        return SimpleNamespace(
            rows=[{"box": tuple(scale * v for v in b)} for b in boxes]
        )

    indices = np.array([0, 1])
    left = motion._possible_fragment(view(gap, 30), indices)
    assert left.tolist() == [True, False]
    for target in (view(20, 30), view(gap, 14)):
        assert not (left & motion._possible_fragment(target, indices)).any()
    assert (left & motion._possible_fragment(view(gap, 35), indices)).tolist() == [
        True,
        False,
    ]


def test_reuse_only_within_one_capture(monkeypatch):
    survey = start()
    read(survey, 1, mode="absent")
    align = motion._align
    surface = motion._align_surface
    calls = []
    reused = []

    def count(a, i, b, j, shift, scale, steps, *, prefer_center=False):
        if i == j == 0 and steps == (motion._DENSE_STEP,):
            calls.append((b, shift.copy(), scale, prefer_center))
        return align(a, i, b, j, shift, scale, steps, prefer_center=prefer_center)

    def check(a, i, b, j, shift, scale, *, fit=None):
        if i == j == 0:
            assert fit is not None
            assert calls[-1][0] is b and calls[-1][3]
            np.testing.assert_array_equal(calls[-1][1], shift)
            assert calls[-1][2] == scale
            reused.append(b)
        return surface(a, i, b, j, shift, scale, fit=fit)

    monkeypatch.setattr(motion, "_align", count)
    monkeypatch.setattr(motion, "_align_surface", check)
    assert read(survey, 2, shift=500)[0]["id"] is None
    assert len(calls) == len(reused) == 1
    assert read(survey, 3, shift=500, camera=2)[0]["id"] == 1
    assert len(calls) == 2 and calls[0][0] is not calls[1][0]


@pytest.mark.parametrize("focal", [75, 490, 1600])
@pytest.mark.parametrize("shift_px", [0, 1, 5, 500])
def test_cached_and_fresh_alignments_identical(focal, shift_px):
    a = capture(0)
    b = capture(1, shift=shift_px)
    b.view.k[0, 0] = b.view.k[1, 1] = focal
    shift = np.array([shift_px / 500, 0.0, 0.0])
    scale = 0.05
    fit = motion._align(
        a, 0, b, 0, shift, scale, (motion._DENSE_STEP,), prefer_center=True
    )
    expected = motion._align_surface(a, 0, b, 0, shift, scale)
    actual = motion._align_surface(a, 0, b, 0, shift, scale, fit=fit)
    for x, y in zip(expected, actual, strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()
