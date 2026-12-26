import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.person_votes import Votes

HI = 0.96
LO = 0.15


def _confirm(tracker, track_id, frames=2):
    for _ in range(frames):
        result = tracker.update({track_id: HI})
    return result


def test_two_consecutive_high_scores_are_required():
    tracker = Votes()
    assert tracker.update({1: HI}) == {1: False}
    assert tracker.update({1: HI}) == {1: True}
    assert tracker.update({1: HI}) == {1: True}


def test_single_spike_is_insufficient():
    tracker = Votes()
    tracker.update({1: HI})
    assert tracker.update({1: LO}) == {1: False}
    # The streak restarted, so one high score is still not enough.
    assert tracker.update({1: HI}) == {1: False}
    assert tracker.update({1: HI}) == {1: True}


def test_partial_cabinet_and_separated_spikes_do_not_confirm():
    votes = Votes()
    for value in [.16,.08,.59,.78,.79,.60,.74,.99,None,.95,.55,.97]:
        assert not votes.update({1:value})[1]
    assert votes.update({1:.96})[1]
    assert votes.update({1:.1})[1]
    assert not votes.update({1:.1})[1]


def test_missing_scores_are_tolerated_and_then_forgotten():
    tracker = Votes()
    _confirm(tracker, 1)

    for _ in range(7):
        assert tracker.update({1: None}) == {1: True}

    result = tracker.update({1: None})
    assert result == {1: False}

    # Forgotten means the streak starts over.
    assert tracker.update({1: HI}) == {1: False}
    assert tracker.update({1: HI}) == {1: True}


def test_removed_key_is_forgotten():
    tracker = Votes()
    _confirm(tracker, 1)
    _confirm(tracker, 2)

    for _ in range(9):
        result = tracker.update({2: LO})
    assert 1 not in result
    assert result[2] is False

    assert tracker.update({1: HI, 2: LO})[1] is False
    assert tracker.update({1: HI, 2: LO})[1] is True


def test_multiple_tracks_are_independent():
    tracker = Votes()
    result = tracker.update({1: HI, 2: HI, 3: LO})
    assert result == {1: False, 2: False, 3: False}
    result = tracker.update({3: HI, 1: HI, 2: LO})
    assert result == {1: True, 2: False, 3: False}


@pytest.mark.parametrize(
    "bad",
    [float("nan"), float("inf"), -float("inf"), -0.01, 1.01, 2.0, "0.9"],
)
def test_invalid_scores_are_rejected(bad):
    tracker = Votes()
    assert tracker.update({1: bad}) == {1: False}
    _confirm(tracker,1)
    for _ in range(8):
        result = tracker.update({1: bad})
    assert result == {1: False}


@settings(max_examples=200, deadline=None)
@given(st.lists(st.dictionaries(st.integers(0, 5), st.one_of(st.none(), st.floats(0.0, 1.0)), max_size=6), max_size=40))
def test_votes_only_follow_a_recent_high_score(frames):
    tracker = Votes()
    # A confirmed ID must have at least two strong votes since acquisition.
    strong = {}
    for frame in frames:
        result = tracker.update(frame)
        assert all(type(v) is bool for v in result.values())
        assert set(result) == set(frame)
        strong = {i: strong.get(i,0)+int(v is not None and v>=.85) for i,v in frame.items()}
        for track_id, vote in result.items():
            if vote:
                assert strong[track_id]>=2


@settings(max_examples=100, deadline=None)
@given(st.data())
def test_valid_floats_never_raise(data):
    frame = data.draw(st.dictionaries(st.integers(0, 20), st.floats(0.0, 1.0, allow_nan=False), max_size=10))
    tracker = Votes()
    assert isinstance(tracker.update(frame), dict)
