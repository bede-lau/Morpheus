import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pipeline.training import semantic_perception as perception


PRIMARY = (.20, .000001, .000001)
REFERENCE_OWL = {
    "wide": (.024, .0002, .060),
    "tight": (.285, .0006, .153),
    "foreground": (.380, .0018, .145),
}


def _index(value):
    value = int(value)
    if value < 10:
        return value
    if value < 13:
        return value - 10
    if value < 20:
        return value - 13
    return value - 20


def _kind(value):
    value = int(value)
    if value < 10:
        return "tight"
    if value < 13:
        return "medium"
    if value < 20:
        return "wide"
    return "foreground"


def candidate(index, *, context=True, foreground=True):
    crop = np.full((3, 3, 3), index, dtype=np.uint8)
    views = (np.full((5, 5, 3), 10 + index, dtype=np.uint8),
             np.full((7, 7, 3), 13 + index, dtype=np.uint8)) if context else ()
    mask = np.full((4, 4, 3), 20 + index, dtype=np.uint8) if foreground else None
    return perception.Candidate(perception.Estimate(perception.LABEL, pos_base=(index, 0., 0.)),
                                crop, views, mask)


def score(crops, query):
    return [PRIMARY[_index(crop[0, 0, 0])] for crop in crops]


def embed(crops):
    return np.eye(3)[[_index(crop[0, 0, 0]) for crop in crops]]


def confirm(crops, query, table=None):
    table = REFERENCE_OWL if table is None else table
    kind = _kind(crops[0][0, 0, 0])
    return [table[kind][_index(crop[0, 0, 0])] for crop in crops]


def rgb_evidence(crops, query, support=(0,)):
    index = _index(crops[0][0, 0, 0])
    if index in support:
        return np.array([-.3, -.8]), np.array([7.8, 8.])
    return np.array([-12., -12.]), np.array([-3., -3.])


def choose(candidates, *, table=None, reference=(1., 0., 0.), evidence=None):
    return perception.choose(candidates, "flashlight", score, {}, confirm=lambda crops, query:
                             confirm(crops, query, table), embed=embed, reference=reference,
                             primary_evidence=evidence)


@settings(max_examples=6, deadline=None)
@given(order=st.permutations((0, 1, 2)))
def test_consensus_is_independent_of_proposal_order(order):
    candidates = tuple(candidate(i) for i in order)
    estimate, evidence = choose(candidates, evidence=rgb_evidence)
    assert estimate.pos_base == (0, 0., 0.)
    assert evidence["branch"] == "memory-evidence-consensus"
    assert evidence["consensus"]["credible"] == [order.index(0)]
    assert evidence["consensus"]["wide_conflict"] == "model_conflict"
    assert evidence["wide_owl_confidence"] == pytest.approx(.024)


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_partial_depth_masks_cannot_relax_wide_veto(missing):
    proposals = tuple(candidate(i, foreground=i != missing) for i in range(3))
    with pytest.raises(perception.SelectionError, match="strongly disagrees"):
        choose(proposals, evidence=rgb_evidence)


def test_missing_rgb_evidence_cannot_relax_wide_veto():
    with pytest.raises(perception.SelectionError, match="strongly disagrees"):
        choose(tuple(candidate(i) for i in range(3)))


@pytest.mark.parametrize("margins", [(-.2, .3), (.2, -.2), (0., 0.)])
def test_mixed_rival_evidence_cannot_clear_wide_veto(margins):
    def evidence(crops, query):
        if _index(crops[0][0, 0, 0]) == 2:
            return np.array([-12., -12.]), np.array(margins)
        return rgb_evidence(crops, query)
    with pytest.raises(perception.SelectionError, match="do not uniquely support") as rejected:
        choose(tuple(candidate(i) for i in range(3)), evidence=evidence)
    assert rejected.value.evidence["status"] == "ambiguous"


@pytest.mark.parametrize("local", [np.zeros((2, 1)), np.full((2, 2), np.nan)])
def test_invalid_current_evidence_fails_closed(local):
    with pytest.raises(perception.SelectionError, match="invalid current RGB evidence"):
        choose(tuple(candidate(i) for i in range(3)), evidence=lambda crops, query: local)


def test_reference_needs_strong_masked_confirmation():
    table = dict(REFERENCE_OWL, foreground=(.0002, .0008, .300))
    with pytest.raises(perception.SelectionError, match="do not uniquely support") as rejected:
        choose(tuple(candidate(i) for i in range(3)), table=table, evidence=rgb_evidence)
    assert rejected.value.evidence["status"] == "absent"


def test_saved_reference_without_a_mask_keeps_the_wide_veto():
    candidates = tuple(candidate(i, foreground=False) for i in (0, 1, 2))

    with pytest.raises(perception.SelectionError, match="strongly disagrees") as rejected:
        choose(candidates)

    assert rejected.value.evidence["status"] == "ambiguous"


def test_saved_reference_without_local_views_keeps_wide_veto():
    candidates = tuple(candidate(i, context=False, foreground=False) for i in (0, 1, 2))
    table = {"wide": REFERENCE_OWL["wide"], "tight": REFERENCE_OWL["wide"],
             "foreground": REFERENCE_OWL["foreground"]}

    with pytest.raises(perception.SelectionError, match="strongly disagrees") as rejected:
        choose(candidates, table=table)

    assert rejected.value.evidence["status"] == "ambiguous"


def test_saved_reference_still_rejects_memory_conflicts_and_absence():
    candidates = tuple(candidate(i) for i in (0, 1, 2))

    with pytest.raises(perception.SelectionError) as ambiguous:
        choose(candidates, reference=(0., 1., 0.), evidence=rgb_evidence)
    assert ambiguous.value.evidence["status"] == "ambiguous"
    assert ambiguous.value.evidence["reference_mismatch"] is True

    with pytest.raises(perception.SelectionError) as absent:
        choose(candidates, reference=tuple([1. / np.sqrt(3.)] * 3), evidence=rgb_evidence)
    assert absent.value.evidence["status"] == "absent"
    assert absent.value.evidence["reference_mismatch"] is True


def test_current_rgb_evidence_resolves_reference_conflict_and_duplicate():
    table = {"wide": (.197, .156, .020), "tight": (.042, .0002, .293),
             "foreground": (.082, .0002, .181)}
    candidates = tuple(candidate(i) for i in (0, 1, 2))

    estimate, evidence = choose(candidates, table=table,
                                evidence=lambda crops, query: rgb_evidence(crops, query, support=(0,)))

    assert estimate.pos_base == (0, 0., 0.)
    assert evidence["branch"] == "memory-evidence-consensus"
    assert evidence["consensus"]["credible"] == [0]
    assert evidence["memory"]["similarity"] == pytest.approx(1.)


def test_current_rgb_evidence_preserves_credible_duplicate():
    table = {"wide": (.197, .156, .020), "tight": (.042, .0002, .293),
             "foreground": (.082, .0002, .181)}
    candidates = tuple(candidate(i) for i in (0, 1, 2))

    with pytest.raises(perception.SelectionError, match="do not uniquely support") as rejected:
        choose(candidates, table=table,
               evidence=lambda crops, query: rgb_evidence(crops, query, support=(0, 2)))

    assert rejected.value.evidence["status"] == "ambiguous"


def test_current_rgb_evidence_rejects_when_best_is_not_supported():
    table = {"wide": (.197, .156, .020), "tight": (.042, .0002, .293),
             "foreground": (.082, .0002, .181)}
    candidates = tuple(candidate(i) for i in (0, 1, 2))

    with pytest.raises(perception.SelectionError, match="do not uniquely support") as rejected:
        choose(candidates, table=table,
               evidence=lambda crops, query: rgb_evidence(crops, query, support=()))

    assert rejected.value.evidence["status"] == "absent"


@pytest.mark.parametrize("scenario", [
    "unique", "unverified", "insufficient_normals", "rival", "duplicate",
    "no_depth_match", "weak_rgb", "stale_depth",
])
def test_verified_reference_requires_current_unique_relief(monkeypatch, scenario):
    from dataclasses import replace

    candidates = tuple(replace(candidate(i), grasp_cloud=(np.ones((20, 3)), 0.)) for i in range(3))
    cache = {}

    def weak_score(crops, query):
        return [(3.e-5, 4.e-6, 1.e-9)[_index(c[0, 0, 0])] for c in crops]

    def current(crops, query):
        if _index(crops[0][0, 0, 0]) == 0:
            return np.full(2, -9.), np.full(2, -3. if scenario == "weak_rgb" else -1.)
        return rgb_evidence(crops, query)

    def shade(c, depth, camera):
        coverage = .25 if scenario == "insufficient_normals" else .95
        return np.full_like(c.crop, depth), 20, coverage

    def owl(crops, query):
        if crops[0][0, 0, 0] == 90:
            return [.015, .0005, .0003]
        if crops[0][0, 0, 0] == 91:
            return {"duplicate": [.015, .010, .0003], "rival": [.0001, .015, .0003]}.get(
                scenario, [.0001, .0005, .0003])
        return [.001, .15, .0002]

    monkeypatch.setattr(perception.semantic_relief, "shade", shade)

    def select(depth):
        return perception.select_visible(
            candidates, "target", weak_score, cache, confirm=owl, embed=embed,
            reference=(1., 0., 0.), primary_evidence=current,
            verified_reference=scenario != "unverified", depth_context=(depth, {}))

    if scenario in ("unique", "stale_depth"):
        estimate, evidence = select(90)
        assert estimate is candidates[0].estimate
        assert evidence["owl_depth"] == [.015, .0005, .0003]
        if scenario == "unique":
            return
    with pytest.raises(perception.SelectionError):
        select(90 if scenario in ("unverified", "insufficient_normals", "weak_rgb") else 91)


@pytest.mark.parametrize("margins", [(-1e-7, -1e-7), (-1e-7, -3.), (-3., -1e-7)])
def test_strong_rival_cannot_be_dismissed_by_a_fractional_class_lead(margins):
    proposals = tuple(candidate(i) for i in (0, 1))
    table = {"wide": (.197, .156), "tight": (.010, .100), "foreground": (.082, .181)}

    def current(crops, query):
        if _index(crops[0][0, 0, 0]) == 1:
            return np.full(2, -6.90675), np.array(margins)
        return rgb_evidence(crops, query)

    def language(crops, query):
        return [(.8, .001)[_index(c[0, 0, 0])] for c in crops]

    with pytest.raises(perception.SelectionError) as rejected:
        perception.choose(proposals, "target", language, {}, embed=embed,
                          confirm=lambda crops, query: confirm(crops, query, table),
                          reference=(1., 0., 0.), primary_evidence=current)
    report = rejected.value.evidence
    assert report["status"] == "ambiguous"
    assert report["consensus"]["wide_conflict"] == "duplicate_targets"
    assert report["consensus"]["credible"] == [0, 1]


@pytest.mark.parametrize("case", ["weak", "tight_veto", "masked_veto", "masked_duplicate"])
def test_strong_reference_with_weak_wide_detection_keeps_local_vetoes(case):
    candidates = tuple(candidate(i) for i in range(3))
    table = {
        "wide": (.0031, .0061, .0002),
        "tight": (.015, .0002, .0001),
        "foreground": (.008, .0003, .0001),
    }
    if case == "tight_veto":
        table["tight"] = (.002, .10, .0001)
    if case == "masked_veto":
        table["foreground"] = (.002, .10, .0001)
    if case == "masked_duplicate":
        table["foreground"] = (.20, .16, .0001)

    if case == "weak":
        estimate, report = choose(candidates, table=table, evidence=rgb_evidence)
        assert estimate is candidates[0].estimate
        assert report["branch"] == "memory-no-strong-owl-disagreement"
        return

    with pytest.raises(perception.SelectionError) as rejected:
        choose(candidates, table=table, evidence=rgb_evidence)
    assert rejected.value.evidence["status"] == "ambiguous"
