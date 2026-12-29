"""An almost matching top at the old location can belong to a displaced copy."""

import numpy as np
import pytest

from pipeline.training.survey_translation import _inconsistent_stationary


def _profiles(sign=1):
    # Two near copies on different shelves and a third unrelated stationary item.
    # The current proposals are reordered. Base 0 is paired with current 1.
    centers = np.array([[0.0, 0, 0.046], [0.5, 0, 0.046], [0.8, 0, 0.068]])
    spans = np.array([[0.095, 0.083, 0.043], [0.096, 0.084, 0.043], [0.1, 0.04, 0.06]])
    centers[1, 2] += sign * 0.0029
    spans[1, 2] += sign * 0.0029
    reference = centers, spans, np.array([0.62, 0.84, 0.62]), np.full((3, 3), 120.0)
    current = tuple(x[[2, 0, 1]] for x in reference)
    current[0][1, 2] = centers[1, 2]
    current[1][1] = spans[1]
    vectors = np.eye(3)
    vectors[1] = [0.96, 0.28, 0]
    return reference, current, {2: 0, 0: 1}, vectors


@pytest.mark.parametrize("sign", [-1, 1])
def test_copy_in_a_refilled_slot_disputes_the_original_only(sign):
    args = _profiles(sign)
    assert _inconsistent_stationary(*args) == {0}


@pytest.mark.parametrize(
    "change",
    [
        "original",
        "top_only",
        "span_only",
        "opposed",
        "other_height",
        "other_span",
        "wide_reference",
        "wide_current",
        "same_shelf",
        "different_footprint",
        "still_home",
        "missing_depth",
    ],
)
def test_stationary_owner_requires_both_disagreement_and_a_matching_rival(change):
    ref, now, stationary, vectors = _profiles()
    if change == "original":
        now[0][1] = ref[0][0]
        now[1][1] = ref[1][0]
    if change == "top_only":
        now[1][1, 2] = ref[1][0, 2]
    if change == "span_only":
        now[0][1, 2] = ref[0][0, 2]
    if change == "opposed":
        ref[1][1, 2] = now[1][1, 2] = ref[1][0, 2] - 0.0029
    if change == "other_height":
        ref[0][1, 2] += 0.0015
    if change == "other_span":
        ref[1][1, 2] -= 0.0015
    if change == "wide_reference":
        ref[1][0, 0] += 0.012
    if change == "wide_current":
        now[1][1, 1] += 0.012
    if change == "same_shelf":
        ref[2][1] = ref[2][0]
    if change == "different_footprint":
        vectors[1] = [0, 1, 0]
    if change == "still_home":
        stationary[1] = 2
    if change == "missing_depth":
        now[0][1, 2] = np.nan
    assert not _inconsistent_stationary(ref, now, stationary, vectors)
