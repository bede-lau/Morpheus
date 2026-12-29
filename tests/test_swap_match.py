"""Mutual one-to-one links from embedding vectors.

The encoder here returns the vectors themselves, so every rule is exercised on known cosines.
No images and no models: the whole file runs in well under a second.
"""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.swap_match import mutual_links

# Well-separated directions standing in for distinct items.
BASE = np.eye(8)
REFERENCE, OTHER = BASE[0], BASE[1]


def unit(vector):
    vector = np.asarray(vector, np.float64)
    return vector / np.linalg.norm(vector)


def cosine(a, b):
    return float(np.dot(unit(a), unit(b)))


def encoder(*rows):
    return lambda images: rows if rows else images


MUG, PAN = object(), object()  # keys need only be hashable


def test_each_item_is_linked_to_its_own_crop():
    references = {MUG: REFERENCE, PAN: OTHER}
    assert mutual_links(references, [OTHER, REFERENCE], encoder()) == (
        {MUG: 1, PAN: 0},
        False,
    )


def test_fewer_than_two_items_on_either_side_link_nothing():
    both = [REFERENCE, OTHER]
    both_refs = {MUG: REFERENCE, PAN: OTHER}
    one_ref = {MUG: REFERENCE}
    for references, candidates in (
        ({}, both),
        (one_ref, both),
        (both_refs, []),
        (both_refs, [REFERENCE]),
    ):
        assert mutual_links(references, candidates, encoder()) == ({}, False)


def test_a_wholly_changed_scene_is_flagged():
    references = {MUG: REFERENCE, PAN: OTHER}
    far = [
        unit(REFERENCE + 3 * OTHER + 4 * BASE[2]),
        unit(REFERENCE + 3 * OTHER - 4 * BASE[2]),
    ]
    assert cosine(far[0], REFERENCE) < 0.84 and cosine(far[1], OTHER) < 0.84
    assert mutual_links(references, far, encoder()) == ({}, True)
    # One clear match is present: the scene is not wholly changed.
    assert mutual_links(references, [OTHER, far[0]], encoder()) == ({PAN: 0}, False)


def test_a_tie_between_two_crops_links_nothing():
    assert mutual_links(
        {MUG: REFERENCE, PAN: OTHER}, [REFERENCE, REFERENCE.copy()], encoder()
    ) == (
        {},
        False,
    )
    assert mutual_links(
        {MUG: REFERENCE, PAN: OTHER}, [REFERENCE, REFERENCE.copy(), OTHER], encoder()
    ) == ({PAN: 2}, False)


@given(st.permutations((0, 1, 2)))
def test_complete_groups_require_a_clear_alternative_margin(order):
    from pipeline.training.swap_match import _complete_assignment

    scores = np.array([[0.95, 0.93, 0.57], [0.85, 0.96, 0.67], [0.66, 0.54, 0.94]])
    assert _complete_assignment(scores[:, order]) == np.argsort(order).tolist()
    scores[1, 0] = 0.955
    assert _complete_assignment(scores[:, order]) is None
    scores[1, 0] = 0.77
    scores[0, 1] = 0.95
    assert _complete_assignment(scores[:, order]) is None


@given(st.permutations((0, 1, 2)))
def test_failed_complete_group_cannot_fall_back_to_weak_pairs(order):
    refs = dict(enumerate(np.eye(6)[:3]))
    candidates = [
        s * refs[i] + np.sqrt(1 - s * s) * np.eye(6)[i + 3]
        for i, s in enumerate((0.91, 0.92, 0.85))
    ]
    reordered = [candidates[i] for i in order]
    assert len(mutual_links(refs, reordered, np.asarray)[0]) == 2
    assert mutual_links(refs, reordered, np.asarray, complete=True) == ({}, False)
    # A confident anchor should preserve the other independent reciprocal
    # match even when a third candidate cannot be identified.
    candidates[0] = refs[0]
    anchored = [candidates[i] for i in order]
    links, _ = mutual_links(refs, anchored, np.asarray, complete=True)
    assert links == {0: order.index(0), 1: order.index(1)}
    candidates[:2] = [refs[0], refs[1]]
    strong = [candidates[i] for i in order]
    links, _ = mutual_links(refs, strong, np.asarray, complete=True)
    assert links == {0: order.index(0), 1: order.index(1)}


def test_a_tie_between_two_items_links_nothing():
    assert mutual_links(
        {MUG: REFERENCE, PAN: REFERENCE.copy()}, [REFERENCE, OTHER], encoder()
    ) == ({}, False)


def test_a_small_absolute_lead_is_not_enough():
    # Cosines with the item of about 0.9998 and 0.995: a lead of only 0.004.
    nearer, near = unit(REFERENCE + 0.02 * BASE[2]), unit(REFERENCE + 0.1 * BASE[2])
    assert mutual_links({MUG: REFERENCE, PAN: OTHER}, [nearer, near], encoder()) == (
        {},
        False,
    )


def test_a_relative_lead_is_required_as_well():
    # A 0.027 lead passes the absolute check but the distance ratio is 0.803.
    best, runner, far = [
        v * REFERENCE + np.sqrt(1 - v * v) * BASE[2] for v in (0.89, 0.863, 0.3)
    ]
    refs = {MUG: REFERENCE, PAN: OTHER}
    assert 0.025 <= cosine(best, REFERENCE) - cosine(runner, REFERENCE)
    assert mutual_links(refs, [best, runner], encoder()) == ({}, False)
    assert mutual_links(refs, [best, far], encoder()) == ({MUG: 0}, False)


def test_two_items_nearest_the_same_crop():
    # The first crop is nearest to both items. Only the closer item may take it, and only if it
    # leads the other item there; the second crop may go to the other item or to nobody.
    first, second = unit(REFERENCE + 0.1 * OTHER), unit(REFERENCE + 0.5 * OTHER)
    links, _ = mutual_links({MUG: REFERENCE, PAN: OTHER}, [first, second], encoder())
    assert len(set(links.values())) == len(links)
    assert links == {MUG: 0}


@pytest.mark.parametrize(
    "vectors",
    [
        [[1, 0, 0], [0, 1, 0], [1, 0, 0]],  # one vector too few
        [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]],  # one too many
        [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0, 0]],  # a wider one
        [],  # nothing at all
    ],
)
def test_vectors_that_do_not_match_the_crops_are_refused(vectors):
    references, candidates = {MUG: 0, PAN: 1}, [2, 3]
    assert mutual_links(references, candidates, lambda _: vectors) == ({}, False)


def test_inconsistent_vector_shapes_are_refused():
    references, candidates = {MUG: 0, PAN: 1}, [2, 3]
    good = [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]]
    assert mutual_links(references, candidates, encoder(*good)) == (
        {MUG: 0, PAN: 1},
        False,
    )
    assert mutual_links(references, candidates, encoder(*good, [0, 0, 1])) == (
        {},
        False,
    )
    assert mutual_links(references, candidates, encoder(*good[:3])) == ({}, False)
    assert mutual_links(references, candidates, encoder(*good[:-1], [1, 0])) == (
        {},
        False,
    )
    assert mutual_links(references, candidates, encoder()) == (
        {},
        False,
    )  # one flat list
    assert mutual_links(references, candidates, encoder([], [], [], [])) == (
        {},
        False,
    )  # no width

    def unavailable(_):
        raise RuntimeError("encoder unavailable")

    with pytest.raises(RuntimeError, match="unavailable"):
        mutual_links(references, candidates, unavailable)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 0.0])
def test_a_non_finite_or_zero_vector_links_nothing(bad):
    vectors = [[1, 0, 0], [0, 1, 0], [bad, 0, 0], [0, 1, 0]]
    assert mutual_links({MUG: 0, PAN: 1}, [2, 3], encoder(*vectors)) == ({}, False)


@settings(max_examples=60, deadline=None)
@given(data=st.data(), noise=st.floats(0.0, 0.3))
def test_links_follow_the_items_through_any_permutation(data, noise):
    base = np.eye(6)
    rng = np.random.default_rng(data.draw(st.integers(0, 10**6)))
    items = data.draw(st.lists(st.integers(0, 5), min_size=2, max_size=6, unique=True))
    crops = data.draw(st.lists(st.integers(0, 5), min_size=2, max_size=6, unique=True))
    vectors = [base[k] + noise * rng.normal(size=6) for k in items + crops]
    references = {n: None for n in range(len(items))}
    order = data.draw(st.permutations(crops))
    permuted = vectors[: len(items)] + [
        vectors[len(items) + crops.index(j)] for j in order
    ]
    links, _ = mutual_links(references, order, encoder(*permuted))
    plain, _ = mutual_links(references, crops, encoder(*vectors))
    # The permuted candidates are the same crops, so the links are the same ones, moved.
    assert {k: order.index(crops[j]) for k, j in plain.items()} == links
    if noise == 0:
        assert links == {
            i: order.index(key) for i, key in enumerate(items) if key in order
        }


@settings(max_examples=80, deadline=None)
@given(data=st.data())
def test_no_crop_is_linked_twice_and_every_link_is_a_clear_winner(data):
    base = np.eye(5)
    rng = np.random.default_rng(data.draw(st.integers(0, 10**6)))
    items = data.draw(st.lists(st.integers(0, 4), min_size=2, max_size=5))
    crops = data.draw(st.lists(st.integers(0, 4), min_size=2, max_size=5))
    # Some crops are exact copies of one another: they must never both be linked.
    vectors = [
        base[k] + (0.0 if data.draw(st.booleans()) else 0.05) * rng.normal(size=5)
        for k in items + crops
    ]
    references = {n: None for n in range(len(items))}
    links, _ = mutual_links(references, crops, encoder(*vectors))
    assert len(set(links.values())) == len(links), "a crop was linked to two items"
    for item, crop in links.items():
        score = cosine(vectors[item], vectors[len(items) + crop])
        assert score >= 0.88
        for other in range(len(crops)):
            if other != crop:
                rival = cosine(vectors[item], vectors[len(items) + other])
                assert score - rival >= 0.025 and 1 - score <= 0.8 * (1 - rival)


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_low_scores_and_broken_vectors_link_nothing(data):
    rng = np.random.default_rng(data.draw(st.integers(0, 10**6)))
    count = data.draw(st.integers(2, 6))
    # Random directions in a space much larger than the count: cosines stay far below 0.88.
    vectors = unit(rng.normal(size=(2 * count, 40))).tolist()
    references, candidates = {n: None for n in range(count)}, [None] * count
    assert mutual_links(references, candidates, encoder(*vectors)) == ({}, True)
    which = data.draw(st.integers(0, 2 * count - 1))
    for broken in ([float("nan")] * 40, [float("inf")] * 40, [0.0] * 40, [1.0] * 39):
        vectors[which] = broken
        assert mutual_links(references, candidates, encoder(*vectors)) == ({}, False)
