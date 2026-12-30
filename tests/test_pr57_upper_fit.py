"""Support-relative alignment can only confirm a previous displacement."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_surface_footprints import capture, scene

from pipeline.training import surface_footprints
from pipeline.training import survey_translation as motion
from pipeline.training.angle_survey import _Capture


def _patch(offset, support, side, count=24):
    # A common upper rectangle with different exposed lower sides.
    x, y = np.indices((6, 4)).reshape(2, -1)
    upper = np.column_stack((x * 0.003 + offset, y * 0.003, np.full(24, 0.04)))
    lower = upper + [side, 0, -0.03]
    cloud = np.vstack((upper[:count], lower)) + [0, 0, support]
    return SimpleNamespace(rows=[{"support_z": support}], cloud=lambda i: cloud)


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "few_samples",
        "no_support",
        "short",
        "far",
        "prior_xy",
        "prior_z",
        "score",
        "color",
        "coverage",
        "free_space",
    ],
)
def test_upper_envelopes_only_initialize_full_bidirectional_check(monkeypatch, case):
    offset = 0.02 if case == "short" else 0.10
    left = _patch(0, 0.2, -0.03)
    right = _patch(offset, 0.32, 0.01, count=23 if case == "few_samples" else 24)
    if case == "no_support":
        right.rows[0]["support_z"] = None
    shift = np.array([offset + (0.012 if case == "far" else 0.005), 0.0, 0.12])
    fit = shift, 0.5, np.ones(6), np.zeros(6)
    prior = np.array([offset, 0.0, 0.12])
    if case == "prior_xy":
        prior[0] += 0.012
    if case == "prior_z":
        prior[2] += 0.009

    def score(a, i, b, j, shifts, step):
        assert case in ("match", "score", "color", "coverage", "free_space")
        assert step == 1 and len(shifts) == 9
        np.testing.assert_allclose(shifts[0], [offset, 0, 0.12], atol=1e-12)
        assert np.all(shifts[:, 2] == shift[2])
        assert np.all(np.linalg.norm(shifts - shift, axis=1) < 0.008)
        assert np.all(np.linalg.norm(shifts - prior, axis=1) < 0.008)
        scores = np.full(9, 0.599 if case == "score" else 0.60)
        low, high = np.ones((9, 6)), np.zeros((9, 6))
        low[:, 4] = 0.399 if case == "color" else 0.40
        low[:, 5] = 0.849 if case == "coverage" else 0.85
        high[:, 3] = 0.011 if case == "free_space" else 0.01
        return scores, low, high

    monkeypatch.setattr(motion, "_score", score)
    result = motion._upper_fit(left, 0, right, 0, 0.04, fit, (prior, None))
    if case == "match":
        np.testing.assert_allclose(result[0], prior, atol=1e-12)
    else:
        assert result is fit


@pytest.mark.parametrize(
    "case",
    [
        "footprint",
        "shape",
        "disabled",
        "same_pose",
        "gap",
        "no_vacancy",
        "disagreement",
        "weak",
        "free_space",
        "no_budget",
        "occupied",
    ],
)
def test_upper_retry_cannot_seed_motion_or_bypass_prior_checks(monkeypatch, case):
    search = motion.TranslationSearch(
        capture(0, tall_neighbours=True), {0}, recall=case != "disabled"
    )
    with monkeypatch.context() as first:
        first.setattr(search, "_recall", lambda *args, **kwargs: ())
        if case == "shape":
            first.setattr(surface_footprints, "distinctive_pairs", lambda *args: [])
        else:
            first.setattr(search, "_search", lambda *args: {})
        assert not search.recover(capture(1, shift=500, tall_neighbours=True), {}, {0})
        assert 0 in (search._strong_pending if case == "shape" else search.confirming)

    if case == "gap":
        search.interrupt()
    if case == "no_vacancy":
        search.cleared.clear()
    if case == "no_budget":
        monkeypatch.setattr(motion, "_REFINEMENTS", 0)

    # Simulate an exhausted silhouette search. Leave upper-surface extraction,
    # projections and final copy checks on the real synthetic RGB-D frames.
    def failed(a, i, b, j, shift, scale, *, fit):
        high = np.zeros(6)
        high[3] = 0.13 if case == "free_space" else 0.04
        return shift + [0.005, 0, 0], 0.35 if case == "weak" else 0.5, np.ones(6), high

    monkeypatch.setattr(search, "_search", lambda *args: {})
    monkeypatch.setattr(motion, "_align_surface", failed)
    monkeypatch.setattr(motion, "_refine_motion", lambda *args: args[-1])
    second = capture(
        2,
        shift=510 if case == "disagreement" else 500,
        camera=0 if case == "same_pose" else 3,
        tall_neighbours=True,
    )
    result = search.recover(second, {1: 0} if case == "occupied" else {}, set())
    if case in ("footprint", "shape"):
        assert result[0][0] == 0
        assert result[0][1] == pytest.approx([1, 0, 0], abs=0.001)
    else:
        assert not result
        if case != "same_pose":
            assert not search.confirming


def test_upper_retry_cannot_override_a_cropped_reference_rival(monkeypatch):
    image, patches = scene(0, mode="copy", tall_neighbours=True)
    rival = patches[1]
    x, y, u, v = rival["box"]
    rival["box"] = (x, y, u - 3, v)
    rival["mask"] = rival["mask"][:, :-3]
    image["depth"][y:v, u - 3 : u] = 1.0
    base = _Capture(image, patches=patches)
    search = motion.TranslationSearch(base, {0, 1}, recall=True)
    first = capture(1, shift=500, tall_neighbours=True)
    assert not search.recover(first, {}, {0, 1})
    assert 0 in search.confirming

    # Exhaust only the proposed reference's silhouette search. Its cropped
    # competitor still aligns against the very same destination in RGB-D.
    align = motion._align
    rivals = []

    def exhausted(a, i, b, j, shift, *args, **kwargs):
        if i == 0:
            return shift + [0.005, 0, 0], 0.55, np.ones(6), np.zeros(6)
        fit = align(a, i, b, j, shift, *args, **kwargs)
        if (i, j) == (1, 0):
            rivals.append(fit[1])
        return fit

    monkeypatch.setattr(motion, "_align", exhausted)
    monkeypatch.setattr(motion, "_refine_motion", lambda *args: args[-1])
    second = capture(2, shift=500, camera=3, tall_neighbours=True)
    result = search.recover(second, {}, set())
    assert rivals and max(rivals) > 0.90
    assert not result
    assert 0 not in search.verified


def test_real_striped_copy_outscores_upper_retry():
    def view(t):
        image, patches = scene(
            t,
            mode="copy" if t == 0 else "original",
            tall_neighbours=True,
            shift=500 if t else 0,
            camera=3 if t == 2 else 0,
        )
        for i in range(1 if t else 2):
            patch = patches[i]
            x, y, _, v = patch["box"]
            width = 27 if i else 30
            # The second copy has the same depth extent, but a cropped mask.
            image["depth"][y:v, x : x + 30] = 0.98
            tile = image["rgb"][y:v, x : x + 30]
            tile[:] = (0, 20, 18)
            tile[:, :, 0] = (140 if i else 155) + 36 * (np.arange(30) % 3)
            if i or t == 2:
                tile[9:21] = np.roll(tile[9:21], 1, axis=1)
                tile[21:] = np.roll(tile[21:], -1, axis=1)
            mask = np.ones((24, width), bool)
            if t == 2:
                mask = np.pad(mask, ((0, 0), (0, 1)))
                mask[10:14, -1] = True
                image["depth"][y + 10 : y + 14, x + width] = 0.98
                image["rgb"][y + 10 : y + 14, x + width] = (185, 20, 18)
            patch.update(box=(x, y, x + mask.shape[1], v), mask=mask)
        return _Capture(image, patches=patches)

    search = motion.TranslationSearch(view(0), {0, 1}, recall=True)
    assert not search.recover(view(1), {}, {0, 1})
    assert 0 in search.confirming
    assert not search.recover(view(2), {}, set())
    assert not search.verified
