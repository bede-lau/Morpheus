"""Skipping a ray check must never buy another nomination or hide a rival."""

import numpy as np
import pytest
from test_surface_footprints import capture

from pipeline.training import survey_translation as motion
from pipeline.training.surface_footprints import footprints

# Equal heights can win. Adjacent 3 mm levels can only veto a winner.
LEVELS = (0, 0, 1, 2, 3, 4)


@pytest.fixture(scope="module")
def survey():
    base, current = capture(0), capture(1, shift=500)
    search = motion.TranslationSearch(base, set(range(5)), recall=True)
    profiles = motion._profiles(current)
    search.footprints = footprints(base, search.profiles)
    vectors = footprints(current, profiles)
    # Isolate five references and six targets from the dense fixture. Keep
    # every displacement large and vary only the height competition graph.
    for centers, levels in ((search.profiles[0], range(5)), (profiles[0], LEVELS)):
        centers[:, 2] = np.nan
        centers[: len(levels), 2] = 0.04 + np.asarray(levels) * 0.003
    profiles[0][:, 0] += 2
    return search, current, profiles, vectors


def _run(survey, scores, refs, used, budget, *, fits=None, retries=None):
    search, current, profiles, vectors = survey
    calls = []

    def align(a, i, b, j, shift, scale, *, fit):
        calls.append((i, j))
        return shift, scores.get((i, j), 0.0), np.ones(6), np.zeros(6)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(motion, "_align_surface", align)
        patch.setattr(motion, "_RECALL", budget)
        pairs = search._recall(
            current, profiles, refs, used, vectors, fits or {}, retries=retries
        )
        result = [(i, j) for i, j, _ in pairs]
    assert len(calls) == len(set(calls)) <= budget
    return result, calls


def test_failed_row_skips_rays_but_still_consumes_the_entire_budget(survey):
    # Row 0 costs three despite having just one available destination.
    # Row 4 needs another two pairs and one further column competitor.
    scores = {(4, 5): 0.8}
    result, calls = _run(survey, scores, [0, 4], {1}, 5)
    assert result == []
    assert [pair for pair in calls if pair[0] == 0] == [(0, 0)]
    result, _ = _run(survey, scores, [0, 4], {1}, 6)
    assert result == [(4, 5)]


@pytest.mark.parametrize("retry", [False, True])
def test_ambiguous_destination_preserves_both_competition_budgets(survey, retry):
    search, current, profiles, vectors = survey
    vectors = vectors.copy()
    vectors[1] = vectors[0]  # An occupied copy still rules out destination 0.
    scene = search, current, profiles, vectors
    scores = {(0, 0): 0.8}
    retries = {}
    if retry:
        retries[4, 5] = np.array([2.0, 0.0, 0.0]), 0.85, np.ones(6), np.zeros(6)
    else:
        scores[4, 5] = 0.8

    # The first candidate costs four reservations, the second another three.
    # A retry also depends on the number of actual alignments already made.
    result, calls = _run(scene, scores, [0, 4], {1}, 6, retries=retries)
    assert not result
    assert len(calls) == (5 if retry else 2)
    result, _ = _run(scene, scores, [0, 4], {1}, 7, retries=retries)
    assert result == [(4, 5)]


@pytest.mark.parametrize("rival", [(0, 1), (0, 2), (1, 0)])
def test_occupied_off_height_and_unlisted_rivals_still_veto(survey, rival):
    scores = {(0, 0): 0.8, rival: 0.49}
    result, calls = _run(survey, scores, [0], {1}, 4)
    assert not result and rival in calls
    scores[rival] = 0.48
    result, calls = _run(survey, scores, [0], {1}, 4)
    assert result == [(0, 0)]
    assert set(calls) == {(0, 0), (0, 1), (0, 2), (1, 0)}


@pytest.mark.parametrize(
    "pair,score,veto",
    [
        ((0, 5), 0.49, True),
        ((4, 0), 0.49, True),
        ((0, 5), 0.48, False),
        ((4, 0), 0.48, False),
        ((4, 5), 0.90, False),
        ((0, 0), 0.90, False),
    ],
)
def test_ordinary_recall_respects_cached_rivals_outside_size_gate(
    survey, pair, score, veto
):
    # The row and column rivals differ by 12 mm in height. Only the cached
    # shape fits expose them, and the normal four ray checks exhaust the budget.
    cached = np.array([2.0, 0.0, 0.0]), score, np.ones(6), np.zeros(6)
    result, calls = _run(survey, {(0, 0): 0.8}, [0], {1}, 4, fits={pair: cached})
    assert result == ([] if veto else [(0, 0)])
    assert set(calls) <= {(0, 0), (0, 1), (0, 2), (1, 0)}


def _eager(scores, refs, used, budget):
    # Independent specification for this fixture. Pay for every row first,
    # then every unique winner's column, including already-occupied rivals.
    paid, winners = set(), []
    for i in refs:
        available = {j for j, level in enumerate(LEVELS) if level == i} - used
        row = {(i, j) for j, level in enumerate(LEVELS) if abs(level - i) <= 1}
        if not available or len(paid | row) > budget:
            continue
        paid.update(row)
        passing = [j for j in available if scores[i, j] >= 0.60]
        if len(passing) != 1:
            continue
        j = passing[0]
        column = {(k, j) for k in range(5) if abs(k - LEVELS[j]) <= 1}
        if len(paid | column) > budget:
            continue
        paid.update(column)
        if all(scores[pair] < 0.49 for pair in (row | column) - {(i, j)}):
            winners.append((i, j))
    return winners


def test_ordered_winners_match_eager_competition_across_budgets(survey):
    rng = np.random.default_rng(173)
    for budget in range(18):
        for _ in range(8):
            refs = rng.permutation(5).tolist()
            used = set(np.flatnonzero(rng.random(6) < 0.2))
            values = rng.choice([0, 0.48, 0.49, 0.60, 0.9], (5, 6))
            scores = dict(np.ndenumerate(values))
            result, _ = _run(survey, scores, refs, used, budget)
            assert result == _eager(scores, refs, used, budget)


@pytest.mark.parametrize(
    "case",
    ["clear", "budget", "row", "column", "shape", "cache", "ordinary", "conflict"],
)
def test_upper_retry_needs_complete_competition(survey, monkeypatch, case):
    search, current, _, _ = survey
    retry = np.array([2.0, 0.0, 0.0]), 0.85, np.ones(6), np.zeros(6)
    fits, scores, used = {}, {}, {1}
    if case == "row":
        scores[0, 1] = 0.49  # Occupied, but still a rival.
    if case == "column":
        scores[1, 0] = 0.49
    if case == "cache":
        fits[4, 0] = retry  # Outside the size gate, already fitted by shape.
    if case == "shape":
        rivals = np.zeros((len(search.base.rows), len(current.rows)), bool)
        rivals[0, 5] = True
        scores[0, 5] = 0.49
        monkeypatch.setattr(search, "_shape_rivals", rivals)
    if case == "ordinary":
        # Without the retry as a veto, ordinary recall would publish (0, 1).
        used.clear()
        scores[0, 1] = 0.8
    if case == "conflict":
        monkeypatch.setattr(search, "_nominations", {0: {1}})
    result, calls = _run(
        survey,
        scores,
        [0],
        used,
        2 if case == "budget" else 5,
        fits=fits,
        retries={(0, 0): retry},
    )
    assert result == ([(0, 0)] if case == "clear" else [])
    if case == "clear":
        assert set(calls) == {(0, 0), (0, 1), (0, 2), (1, 0)}
