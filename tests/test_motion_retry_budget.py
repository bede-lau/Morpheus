"""Subpixel registration proposes a move and never establishes an ID alone."""

import numpy as np
import pytest
from test_surface_footprints import capture, read, start

from pipeline.training import surface_footprints
from pipeline.training import survey_translation as motion


def _miss(shift, *, score=0.57, free=0.05):
    high = np.ones(6)
    high[3] = free
    return shift, score, np.ones(6), high


def test_retry_budget_is_per_exposure_and_does_not_skip_gates(monkeypatch):
    search = start().translation
    search.cleared.update(search.allowed)
    current = capture(1)
    current.world[:, 0] += 1
    profiles = motion._profiles(current)
    monkeypatch.setattr(
        surface_footprints,
        "distinctive_pairs",
        lambda *args: [(i, i) for i in range(50)],
    )
    retries = []

    def coarse(a, i, b, j, shift, scale, *, fit):
        if i == 0:
            return _miss(shift, score=0.35)
        if i == 1:
            return _miss(shift, free=0.13)
        return _miss(shift)

    def failed(a, i, b, j, scale, fit):
        retries.append(i)
        return fit

    monkeypatch.setattr(motion, "_align_surface", coarse)
    monkeypatch.setattr(motion, "_refine_motion", failed)
    for _ in range(2):
        result = {}
        search._additional(current, profiles, {}, result, None, {})
        assert retries == list(range(2, 14))
        assert not result and not search.confirming
        retries.clear()


@pytest.mark.parametrize(
    "kind", ["new_pose", "same_pose", "gap", "replacement", "copy"]
)
def test_refined_shift_needs_two_views_and_survives_copy_checks(monkeypatch, kind):
    survey = start()
    read(survey, 1, mode="absent")
    monkeypatch.setattr(survey.translation, "_search", lambda *args: {})

    def biased(a, i, b, j, shift, scale, *, fit):
        # Perturb the centre estimate by two pixels. The refinement
        # still uses the real calibrated rays, RGB and depth samples.
        return _miss(shift + np.array([0.004, 0.0, 0.0]))

    monkeypatch.setattr(motion, "_align_surface", biased)
    assert read(survey, 2, shift=500)[0]["id"] is None
    assert 0 in survey.translation.confirming
    if kind == "gap":
        survey.interrupt()
    mode = kind if kind in ("replacement", "copy") else "original"
    row = read(survey, 3, shift=500, camera=0 if kind == "same_pose" else 3, mode=mode)[
        0
    ]
    if kind == "new_pose":
        assert row["id"] == 1
        assert row["translation_m"] == pytest.approx([1, 0, 0], abs=0.001)
    else:
        assert row["id"] is None
