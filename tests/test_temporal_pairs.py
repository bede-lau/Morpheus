"""Extra views may corroborate an identity, never infer it by elimination."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training.persistent_perception import PersistentPerception
from pipeline.training.swap_recovery import SwapRecovery
from pipeline.training.temporal_pairs import TemporalPairs, _support

BOXES = [[i * 16, 0, i * 16 + 12, 12] for i in range(4)]
TRACKS = [{"id": i + 1, "box": box} for i, box in enumerate(BOXES)]


def frame(indices=(0, 1, 2, 3)):
    rgb = np.zeros((16, 64, 3), np.uint8)
    for idx, (x, y, u, v) in zip(indices, BOXES, strict=True):
        rgb[y:v, x:u] = idx + 1
    return rgb


def encode(images):
    return np.eye(4)[[int(im[0, 0, 0]) - 1 for im in images]]


def enroll(bank, *, staggered=False):
    for stamp in (0, 0.05, 0.10):
        bank.remember(frame(), stamp, TRACKS[:3], set())
    if staggered:
        bank.remember(frame(), 0.13, TRACKS[1:3], set())
    bank.remember(frame(), 0.16, TRACKS[2:3], set())


def tiles():
    return [frame()[:12, :12], frame()[:12, 16:28]]


def support(first, second, *, latest=None, historic=None, targets=None):
    # Test the policy separately from the similarity thresholds in SwapRecovery.
    batches = iter([first, second])
    return _support(
        latest or tiles(),
        historic or tiles(),
        targets or tiles(),
        lambda _: next(batches),
    )


def vectors(a, b):
    x, y, z, w = np.eye(4)
    return np.stack(
        [x, y, a * x + np.sqrt(1 - a * a) * z, b * y + np.sqrt(1 - b * b) * w]
    )


@given(st.permutations((0, 1)), st.permutations((0, 1)), st.booleans())
def test_one_return_among_replacements_never_fills_its_partner(
    order, placement, staggered
):
    bank = TemporalPairs(encode)
    enroll(bank, staggered=staggered)
    changed = frame((*[0 if i == 0 else 3 for i in placement], 2, 3))
    boxes = [BOXES[i] for i in order]
    assert bank.match(changed, 0.32, boxes, {1, 2, 3}) == [
        (1, BOXES[placement.index(0)])
    ]
    assert set(bank.rejected) == {2}
    assert not bank.missing and bank.pair is None
    assert not bank.match(changed, 0.36, boxes, {1, 2, 3})


@pytest.mark.parametrize("staggered", [False, True])
def test_changed_group_remains_vetoed_and_control_survives(staggered):
    bank = TemporalPairs(encode)
    enroll(bank, staggered=staggered)
    assert bank.match(frame((3, 3, 2, 0)), 0.25, BOXES[:2], {1, 2, 3}) == []
    assert set(bank.rejected) == {1, 2}
    local = TRACKS[:3]
    assert not bank.restore([], local)
    assert local == TRACKS[2:3]


def test_clear_swap_stays_on_one_encoder_call():
    calls = []

    def counting(images):
        calls.append(len(images))
        return encode(images)

    bank = TemporalPairs(counting)
    enroll(bank)
    assert dict(bank.match(frame((1, 0, 2, 3)), 0.30, BOXES[:2], {1, 2, 3})) == {
        1: BOXES[1],
        2: BOXES[0],
    }
    assert calls == [4]


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((4, 3)),
        np.eye(2),
        np.eye(5),
        np.full((4, 4), np.nan),
        np.full((4, 4), np.inf),
        np.zeros((4, 0)),
        [[1, 2], [1], [1, 2], [1, 2]],
    ],
)
def test_malformed_view_cannot_authorize_any_recovery(side, invalid):
    evidence = [vectors(1, 1), vectors(1, 1)]
    evidence[side] = invalid
    assert support(*evidence) == {}


def test_partner_must_independently_pass_both_appearance_checks():
    assert support(vectors(0.95, 0.87), vectors(0.95, 0.89)) == {0: 0, 1: 1}
    assert support(vectors(0.95, 0.87), vectors(0.95, 0.87)) == {0: 0}
    assert support(vectors(0.89, 0.89), vectors(0.89, 0.89)) == {}


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("direction", ["candidate", "reference", "both"])
def test_tied_or_reversed_vote_in_either_view_blocks_links(swap, direction):
    best = vectors(1, 1)
    bad = best.copy()
    if direction == "candidate":
        bad[3] = bad[2]
    elif direction == "reference":
        bad[1] = bad[0]
    else:
        bad[[2, 3]] = bad[[3, 2]]
    assert support(*([bad, best] if swap else [best, bad])) == {}


@pytest.mark.parametrize("side", ["latest", "historic"])
@pytest.mark.parametrize("conflict", ["contrast", "shape"])
def test_consistent_embeddings_cannot_override_conflicting_pixels(side, conflict):
    refs = tiles()
    dest = tiles()
    if conflict == "shape":
        refs[0] = np.ones((12, 2, 3), np.uint8)
    else:
        refs[0] = np.full_like(refs[0], 128)
        dest[0][::2] = 255
    assert support(vectors(1, 1), vectors(1, 1), **{side: refs}, targets=dest) == {1: 1}


@pytest.mark.parametrize(
    "reason", ["expired", "retired", "covered", "cut", "rejected", "new_control"]
)
def test_weak_partner_requires_a_recent_live_pair_and_continuous_witness(reason):
    bank = TemporalPairs(encode)
    enroll(bank)
    stamp, alive = 0.3, {1, 2, 3}
    if reason == "expired":
        stamp = 1.1
    elif reason == "retired":
        alive.remove(2)
    elif reason == "covered":
        bank.remember(frame(), 0.2, TRACKS[2:3], {3})
    elif reason == "cut":
        bank.remember(frame(), 0.2, [], set())
    elif reason == "rejected":
        bank.rejected[1] = 0.5
    else:
        bank.remember(frame(), 0.2, TRACKS[3:], set())
    assert not bank.match(frame((0, 3, 2, 3)), stamp, BOXES[:2], alive)


def test_new_arrival_cannot_replace_the_original_visible_witness():
    bank = TemporalPairs(encode)
    for stamp in (0, 0.05, 0.1):
        bank.remember(frame(), stamp, TRACKS[:3], set())
    bank.remember(frame(), 0.16, TRACKS[2:], set())
    bank.remember(frame(), 0.20, TRACKS[3:], set())
    assert not bank.match(frame((0, 3, 2, 3)), 0.3, BOXES[:2], {1, 2, 3, 4})


def test_unrelated_losses_do_not_form_a_cohort():
    bank = TemporalPairs(encode)
    bank.remember(frame(), 0, TRACKS[:3], set())
    bank.remember(frame(), 0.05, TRACKS[1:3], set())
    bank.remember(frame(), 0.30, TRACKS[2:3], set())
    assert not bank.missing and bank.pair is None


def test_history_is_bounded_owns_pixels_and_excludes_covered_frames():
    bank = TemporalPairs(encode)
    rgb = frame()
    for i in range(15):
        bank.remember(rgb, i / 30, TRACKS[:3], set())
    rgb[:] = 0
    assert len(bank.history) <= 8
    assert all(view[1][0, 0, 0] == 1 for _, view in bank.history)
    bank.remember(frame(), 0.51, TRACKS[:3], {1})
    assert all(1 not in view for stamp, view in bank.history if stamp == 0.51)


@pytest.mark.parametrize(
    "bad",
    [
        [-4, 0, 3, 12],
        [0, -2, 12, 12],
        [0, 0, 65, 12],
        [0, 0, 12, 17],
        [2, 0, 2, 12],
        [2, 0, 1, 12],
        [0, 1, 12, 1],
        [0, 0, np.nan, 12],
    ],
)
def test_invalid_return_box_never_reaches_the_encoder(bad):
    def forbidden(_):
        pytest.fail("Unsafe crop reached the encoder")

    bank = TemporalPairs(forbidden)
    enroll(bank)
    try:
        assert not bank.match(frame(), 0.3, [bad, BOXES[1]], {1, 2, 3})
    except ValueError:
        pass  # Rejecting the input before inference is also safe.


def test_opt_in_and_reset_clear_each_stream():
    kwargs = {"continuous": True, "swap_encoder": encode, "refresh": None}
    with pytest.raises(ValueError):
        PersistentPerception(**kwargs, temporal_pairs=True)
    with PersistentPerception(**kwargs, small_objects=True) as original:
        assert type(original.swaps) is SwapRecovery
    with PersistentPerception(
        **kwargs, small_objects=True, temporal_pairs=True
    ) as stream:
        assert isinstance(stream.swaps, TemporalPairs)
        enroll(stream.swaps)
        assert stream.swaps.pair and stream.swaps.history
        stream.reset()
        assert not stream.swaps.history and stream.swaps.pair is None
        assert not stream.swaps.missing and not stream.swaps.rejected


@pytest.mark.parametrize("bad", [[-7, 0, 2, 6], [0, 0, 80, 14], [0, 0, 0.1, 10]])
def test_invalid_reference_box_cannot_enter_crop_history(bad):
    bank = TemporalPairs(encode)
    try:
        bank.remember(frame(), 0.1, [{"id": 1, "box": bad}, *TRACKS[1:3]], set())
    except ValueError:
        pass
    assert 1 not in bank.previous
    assert all(1 not in view for _, view in bank.history)


@pytest.mark.parametrize("reason", ["expired", "covered", "scene_cut", "lost_witness"])
def test_staggered_group_cannot_use_base_matching_to_escape_a_context_veto(reason):
    bank = TemporalPairs(encode)
    enroll(bank, staggered=True)
    if reason == "covered":
        bank.remember(frame(), 0.22, TRACKS[2:3], {3})
    if reason == "scene_cut":
        bank.remember(frame(), 0.22, [], set())
    if reason == "lost_witness":
        bank.remember(frame(), 0.22, TRACKS[3:], set())
    # A *simultaneous* loss already supports strict visual matching. A
    # staggered loss is synthetic and requires its own continuity proof.
    stamp = 1.0 if reason == "expired" else 0.3
    assert not bank.match(frame(), stamp, BOXES[:2], {1, 2, 3, 4})


def test_context_witness_must_last_without_a_handoff():
    bank = TemporalPairs(encode)
    for stamp in (0, 0.05, 0.1):
        bank.remember(frame(), stamp, TRACKS, set())
    bank.remember(frame(), 0.16, TRACKS[2:], set())
    bank.remember(frame(), 0.19, TRACKS[2:3], set())
    bank.remember(frame(), 0.21, TRACKS[3:], set())
    assert not bank.match(frame((0, 3, 2, 3)), 0.30, BOXES[:2], {1, 2, 3, 4})


def test_staggered_strict_match_cannot_republish_an_active_veto():
    bank = TemporalPairs(encode)
    enroll(bank, staggered=True)
    bank.rejected[1] = 0.5
    matches = bank.match(frame(), 0.30, BOXES[:2], {1, 2, 3})
    visible = TRACKS[2:3]
    bank.restore(matches, visible)
    assert 1 not in dict(matches)
    assert all(t["id"] != 1 for t in visible)


def test_duplicate_reference_ids_discard_the_entire_history():
    bank = TemporalPairs(encode)
    enroll(bank)
    bank.remember(frame(), 0.20, [TRACKS[0], {**TRACKS[1], "id": 1}], set())
    assert not bank.missing and not bank.previous
    assert not bank.history and bank.pair is None
    assert not bank.match(frame(), 0.25, BOXES[:2], {1, 2, 3})


def test_prefetch_uses_only_both_missing_ids_at_both_times():
    bank = TemporalPairs(encode)
    enroll(bank)
    assert sorted(int(tile[0, 0, 0]) for tile in bank.prefetch_crops()) == [1, 1, 2, 2]
    bank.match(frame(), 0.30, BOXES[:2], {1, 2, 3})
    assert not bank.prefetch_crops()


def test_closely_spaced_history_cannot_count_as_two_exposures():
    bank = TemporalPairs(encode)
    for stamp in (0.05, 0.07, 0.09):
        bank.remember(frame(), stamp, TRACKS[:3], set())
    bank.remember(frame(), 0.12, TRACKS[2:3], set())
    assert bank.pair is None
    assert not bank.match(frame((0, 3, 2, 3)), 0.25, BOXES[:2], {1, 2, 3})


@given(st.floats(min_value=0.0, max_value=0.99, allow_nan=False))
def test_duplicate_pixel_footprints_do_not_supply_two_votes(offset):
    def forbidden(_):
        pytest.fail("Duplicate footprints reached the encoder")

    bank = TemporalPairs(forbidden)
    enroll(bank)
    alias = [x + offset for x in BOXES[0]]
    assert not bank.match(frame(), 0.3, [BOXES[0], alias], {1, 2, 3})
    assert not bank.missing and bank.pair is None


def test_expired_veto_does_not_block_fresh_visual_evidence():
    bank = TemporalPairs(encode)
    enroll(bank)
    bank.rejected[1] = 0.2
    assert bank.match(frame((0, 3, 2, 3)), 0.30, BOXES[:2], {1, 2, 3}) == [
        (1, BOXES[0])
    ]
    assert set(bank.rejected) == {2}


@pytest.mark.parametrize("staggered", [False, True])
@pytest.mark.parametrize(
    "continuing,visible,seen,expected",
    [
        pytest.param([], [], 0.16, False, id="witness-disappears-at-return"),
        pytest.param([BOXES[2]], [], 0.16, True, id="continuing-patch"),
        pytest.param([[36, 0, 48, 12]], [], 0.16, True, id="exactly-half-iou"),
        pytest.param([[37, 0, 49, 12]], [], 0.16, False, id="below-half-iou"),
        pytest.param([BOXES[3]], [], 0.16, False, id="different-continuing-region"),
        pytest.param([BOXES[2]], [], 0.10, False, id="stale-memory-only"),
        pytest.param([], [(3, False)], 0.10, True, id="direct-current-view"),
        pytest.param([], [(4, False)], 0.16, False, id="new-id-is-not-the-witness"),
        pytest.param([BOXES[2]], [(3, True)], 0.16, False, id="partial-veto"),
        pytest.param(
            [BOXES[2], [33, 0, 45, 12]], [], 0.16, False, id="two-competing-regions"
        ),
    ],
)
def test_current_witness_required_before_temporal_receipt(
    staggered, continuing, visible, seen, expected
):
    from types import SimpleNamespace

    from pipeline.training.return_reservations import VerifiedReturns

    bank = TemporalPairs(encode)
    enroll(bank, staggered=staggered)
    views = [SimpleNamespace(identity=key, partial=partial) for key, partial in visible]
    instances = [
        SimpleNamespace(identity=i + 1, seen=seen if i == 2 else 0.1, box=box)
        for i, box in enumerate(BOXES)
    ]
    bank.check_witness(continuing, views, instances, 0.16)
    # The memory still holds the old witness even when it vanished this
    # frame. Only temporal matching can recover a single returning member.
    changed = frame((0, 3, 2, 3))
    if not expected:
        changed[:, 32:44] = 0
    matches = bank.match(changed, 0.2, BOXES[:2], {1, 2, 3, 4})
    if expected:
        assert isinstance(matches, VerifiedReturns)
        assert matches == [(1, BOXES[0])]
    else:
        assert not matches


def test_one_continuing_region_cannot_witness_two_recent_instances():
    from types import SimpleNamespace

    bank = TemporalPairs(encode)
    enroll(bank)
    instances = [
        SimpleNamespace(identity=3, seen=0.16, box=BOXES[2]),
        SimpleNamespace(identity=4, seen=0.16, box=[33, 0, 45, 12]),
    ]
    bank.check_witness([BOXES[2]], [], instances, 0.16)
    assert not bank.match(frame((0, 3, 2, 3)), 0.2, BOXES[:2], {1, 2, 3, 4})


def test_missing_witness_does_not_override_strict_simultaneous_swap():
    from pipeline.training.return_reservations import VerifiedReturns

    bank = TemporalPairs(encode)
    enroll(bank)
    bank.check_witness([], [], [], 0.16)
    matches = bank.match(frame((1, 0, 2, 3)), 0.2, BOXES[:2], {1, 2, 3})
    assert dict(matches) == {1: BOXES[1], 2: BOXES[0]}
    assert not isinstance(matches, VerifiedReturns)
