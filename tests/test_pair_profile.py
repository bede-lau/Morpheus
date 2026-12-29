"""A changed angle needs two independent pixel votes before restoring a pair."""

import numpy as np
import pytest

from pipeline.training import temporal_pairs as pairs


def _tiles():
    # Repeated vertical stripes have a distinctive left/right ordering.
    image = np.empty((48, 32, 3), np.uint8)
    image[:] = (45, 54, 30)
    image[:, 4:11] = (220, 225, 168)
    image[:, 22:26] = (135, 155, 88)
    other = np.empty_like(image)
    other[:] = (57, 42, 157)
    other[:, 6:16] = (180, 125, 225)
    return image, other


def _changed(image, kind):
    if kind == "mirror":
        return image[:, ::-1].copy()
    return np.pad(image, ((0, 0), (8, 8), (0, 0)), mode="edge")


@pytest.mark.parametrize("kind", ["mirror", "wider"])
def test_updated_profile_requires_both_prior_views_and_a_unique_color_match(kind):
    old, other = _tiles()
    earlier = old.copy()
    earlier[::4] += 1
    new = _changed(old, kind)
    assert not pairs._looks_like_prior(new, (old, earlier))
    assert pairs._profile_pair_vote(old, earlier, new, other, other, other)

    # A mirror in one reference only conflicts with the other orientation.
    assert not pairs._profile_pair_vote(old, old[:, ::-1], new, other, other, other)
    # A rival can tie in either past view or the return frame.
    for k in (3, 4, 5):
        tiles = [old, earlier, new, other, other, other]
        tiles[k] = old.copy()
        assert not pairs._profile_pair_vote(*tiles)


@pytest.mark.parametrize("reason", ["tiny", "aspect", "flat", "palette"])
def test_profile_cannot_override_insufficient_or_changed_evidence(reason):
    old, other = _tiles()
    if reason == "tiny":
        old = old[:, :15]
    if reason == "flat":
        old[:] = 125
    new = _changed(old, "mirror")
    if reason == "aspect":
        new = np.pad(old, ((0, 0), (16, 16), (0, 0)), mode="edge")
    if reason == "palette":
        new += 15
        # The spatial pattern alone would pass after mirroring.
        assert pairs._looks_like_prior(new[:, ::-1].copy(), (old,))
    assert not pairs._profile_pair_vote(old, old, new, other, other, other)


def _run(kind, scores, *, reverse=False, temporal=None):
    first, second = _tiles()
    original = np.zeros((48, 144, 3), np.uint8)
    original[:, :32] = first
    original[:, 56:88] = second
    original[:, 112:] = (128, 60, 128)
    tracks = [
        {"id": i + 1, "box": [x, 0, x + 32, 48]} for i, x in enumerate((0, 56, 112))
    ]
    returning = original.copy()
    one = _changed(first, kind)
    two = second.copy() if temporal else _changed(second, "mirror")
    returning[:, :32] = two
    returning[:, 56 : 56 + one.shape[1]] = one
    boxes = [[56, 0, 56 + one.shape[1], 48], [0, 0, 32, 48]]
    order = [1, 0] if reverse else [0, 1]
    calls = []

    def encode(tiles):
        # Orthogonal references with controlled reciprocal cosine scores.
        calls.append(len(tiles))
        vectors = np.eye(4)
        for row, slot in enumerate(order, 2):
            vectors[row, slot] = scores[slot]
            vectors[row, row] = np.sqrt(1 - scores[slot] ** 2)
        if temporal and len(calls) == temporal[0]:
            change = temporal[1]
            if change == "opposed":
                vectors[[2, 3]] = vectors[[3, 2]]
            elif change == "tie":
                vectors[3] = vectors[2]
            elif change == "invalid":
                vectors[3, 2] = np.nan
            elif change == "zero":
                vectors[3] = 0
            elif change == "narrow":
                vectors[2] = [0.73, 0.68, 0, 0]
        return vectors

    bank = pairs.TemporalPairs(encode)
    for stamp in (0.0, 0.05, 0.1):
        bank.remember(original, stamp, tracks, set())
    bank.remember(original, 0.15, tracks[2:], set())
    result = bank.match(returning, 0.35, [boxes[i] for i in order], {1, 2, 3})
    return dict(result), boxes, set(bank.rejected), calls


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind", ["mirror", "wider"])
def test_profile_only_restores_the_other_complete_strict_nomination(kind, reverse):
    # Both pixel descriptors fail the initial check. The second object
    # independently passes both temporal votes, the first needs its profile.
    matches, boxes, rejected, calls = _run(kind, (0.89, 0.96), reverse=reverse)
    assert matches == {1: boxes[0], 2: boxes[1]}
    assert not rejected
    assert (
        0 < len(calls) <= 3 and max(calls) == 4
    )  # no additional encoding for the profile


def test_no_fill_by_elimination_or_without_a_verified_partner():
    matches, boxes, rejected, _ = _run("mirror", (0.85, 0.96))
    assert matches == {2: boxes[1]} and rejected == {1}
    matches, _, rejected, _ = _run("mirror", (0.89, 0.89))
    assert not matches and rejected == {1, 2}


@pytest.mark.parametrize("view", [2, 3])
@pytest.mark.parametrize("change", ["opposed", "tie", "invalid", "zero", "narrow"])
def test_profile_cannot_override_unusable_or_opposed_temporal_evidence(view, change):
    # Partner 2 passes directly by texture even if the temporal votes vanish.
    # The mirrored member 1 still needs reciprocal support in both views.
    matches, boxes, rejected, calls = _run(
        "mirror", (0.89, 0.96), temporal=(view, change)
    )
    assert matches == {2: boxes[1]} and rejected == {1}
    assert len(calls) <= 3


def test_direct_partner_with_agreeing_temporal_views_allows_mirror():
    matches, boxes, rejected, calls = _run(
        "mirror", (0.89, 0.96), temporal=(0, "clean")
    )
    assert matches == {1: boxes[0], 2: boxes[1]} and not rejected
    assert len(calls) <= 3
