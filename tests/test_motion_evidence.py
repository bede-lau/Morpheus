"""Physical support evidence, reciprocal matching and randomized motion audits."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_surface_footprints import scene

from pipeline.training.angle_survey import _Capture
from pipeline.training.surface_footprints import _metric_pairs
from scripts.room_zoom import raster

audit = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-preview-inventory.py")
)


@settings(max_examples=50, deadline=None)
@given(st.integers(0, 2**32 - 1))
def test_move_order_is_reproducible_and_changes_every_slot(seed):
    order = audit["_permutation"](seed)
    assert order == audit["_permutation"](seed)
    assert sorted(order) == list(range(80))
    assert all(i != j for i, j in enumerate(order))


@pytest.mark.parametrize(
    "order", [(), tuple(range(80)), (80,) * 80, (False,) + tuple(range(79))]
)
def test_renderer_rejects_partial_or_colliding_moves(order):
    with pytest.raises(ValueError, match="permutation"):
        raster(None, [], 7, 1, 1, None, None, motion_order=order)


def test_physical_errors_use_the_verified_track_not_list_position():
    initial = {3: np.array([[0, 0, 0.5], [1, 1, 1]])}
    final = {3: initial[3] + [0.4, -0.3, 0.1]}
    records = [{"id": 2}, {"id": 7, "translation_m": [0.403, -0.304, 0.1]}]
    pairs = [(3, 7), (90, 2)]
    errors = audit["_motion_errors"]
    assert errors(pairs, records, initial, final) == pytest.approx([5.0])
    with pytest.raises(ValueError):
        errors(pairs, records * 2, initial, final)
    with pytest.raises(ValueError):
        errors(pairs, records[:1], initial, final)
    final[3][0, 1] += 0.1
    with pytest.raises(ValueError):
        errors(pairs, records, initial, final)


def test_bare_support_is_evidence_of_vacancy_only():
    a, left = scene(0)
    a["depth"][20:44, 30:54] = 0.994
    b, right = scene(1, mode="absent")
    origin = _Capture(a, patches=left)
    gone = _Capture(b, patches=right)
    cleared = set()
    assert 0 not in origin.matches(gone, cleared=cleared)
    assert cleared == {0}
    assert 0 not in origin.matches(gone)


@pytest.mark.parametrize("issue", ["hole", "plane", "occluder", "original", "unknown"])
def test_missed_or_covered_thin_object_stays_unresolved(issue):
    a, left = scene(0)
    a["depth"][20:44, 30:54] = 0.994
    b, right = scene(1, mode="absent")
    if issue == "unknown":
        left[0].pop("support_z")
    elif issue == "original":
        b, right = a, left
    else:
        b["depth"][20:44, 30:54] = {"plane": 0.998, "hole": 0, "occluder": 0.86}[issue]
    cleared = set()
    _Capture(a, patches=left).matches(_Capture(b, patches=right), cleared=cleared)
    assert 0 not in cleared


def _gallery(colours):
    n = len(colours)
    return (
        np.zeros((n, 3)),
        np.full((n, 3), 0.05),
        np.zeros(n),
        np.asarray(colours, float),
    )


@pytest.mark.parametrize("transpose", [False, True])
def test_metric_proposals_keep_all_competitors_and_require_a_margin(transpose):
    a = _gallery([[50, 50, 50], [150, 150, 150]])
    b = _gallery([[50, 50, 50], [50, 50, 50], [150, 150, 150]])
    matrix = np.array([[0.92, 0.90, 0.95], [0.99, 0.99, 0.93]])
    if transpose:
        a, b, matrix = b, a, matrix.T
    result = _metric_pairs(matrix, np.zeros_like(matrix), a, b)
    assert list(zip(*result, strict=True)) == ([(2, 1)] if transpose else [(1, 2)])


@settings(max_examples=24, deadline=None)
@given(st.permutations([0, 1, 2, 3]))
def test_reciprocal_proposal_does_not_depend_on_row_order(order):
    labels = [[v] * 3 for v in (24, 72, 120, 168)]
    matrix = np.full((4, 4), 0.93)
    left, right = _metric_pairs(
        matrix,
        np.zeros_like(matrix),
        _gallery(labels),
        _gallery([labels[i] for i in order]),
    )
    assert {(int(i), order[j]) for i, j in zip(left, right, strict=True)} == {
        (i, i) for i in range(4)
    }


@pytest.mark.parametrize("fault", ["mixed", "duplicate", "flat", "reversed", "missing"])
def test_malformed_displacements_cannot_receive_credit(fault):
    records = [{"id": 1, "translation_m": [1, 0, 0]}]
    initial = {0: np.array([[0, 0, 0], [1, 1, 1]])}
    final = {0: initial[0] + [1, 0, 0]}
    pairs = [(0, 1)]
    if fault == "mixed":
        records[0]["translation_m"] = ["1", False, False]
    elif fault == "duplicate":
        pairs *= 2
    elif fault == "flat":
        initial[0] = initial[0][0]
    elif fault == "reversed":
        initial[0] = initial[0][::-1]
        final[0] = final[0][::-1]
    else:
        records.clear()
    with pytest.raises(ValueError):
        audit["_motion_errors"](pairs, records, initial, final)


@pytest.mark.parametrize("transpose", [False, True])
def test_competitor_just_outside_promotion_height_blocks_ambiguous_link(transpose):
    a, b = _gallery([[24] * 3]), _gallery([[24] * 3] * 2)
    heights = np.array([[0, 0.00251]])
    similarity = np.array([[0.93, 0.98]])
    if transpose:
        a, b = b, a
        similarity, heights = similarity.T, heights.T
    left, right = _metric_pairs(similarity, heights, a, b)
    assert len(left) == len(right) == 0
