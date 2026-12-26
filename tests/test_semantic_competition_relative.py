from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_competition, semantic_lift, semantic_model, semantic_owl, semantic_perception
from pipeline.training.vision_perception import Estimate
from test_semantic_competition_monotone import QUERY, RIVAL, rival_models


MAC_MARGINS = (1.965, 1.772)
MAC_TARGET_OWL, MAC_RIVAL_OWL = .00992, .01918
GAP = 1.75
BELOW_GAP = float(np.nextafter(np.float32(GAP), np.float32(0.)))
OWL_MARGIN = semantic_owl.STRONG_MARGIN
OWL_FLOOR = semantic_owl.STRONG_SCORE


@pytest.mark.parametrize("margins,target_owl,rival_owl,reason", [
    (MAC_MARGINS, MAC_TARGET_OWL, MAC_RIVAL_OWL, "relative-agreement"),
    ((GAP, GAP), 0., OWL_MARGIN, "relative-agreement"),
    ((BELOW_GAP, GAP), 0., OWL_MARGIN, None),
    ((GAP, BELOW_GAP), 0., OWL_MARGIN, None),
    ((GAP, GAP), 0., np.nextafter(OWL_MARGIN, 0.), None),
    ((GAP, GAP), MAC_TARGET_OWL, np.nextafter(OWL_FLOOR, 0.), "relative-agreement"),
    ((GAP, GAP), MAC_TARGET_OWL, OWL_FLOOR, "agreement"),
])
def test_relative_agreement_boundaries(monkeypatch, margins, target_owl, rival_owl, reason):
    model, confirm = rival_models(monkeypatch, margins, target_owl, rival_owl)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    report = semantic_competition.compare(image, image, QUERY, QUERY, model, confirm, diagnostics=True)
    row, = report["alternatives"]
    assert row["margin"] == np.asarray(margins, dtype=np.float32).tolist()
    assert row["reason"] == reason
    assert report["veto"] == (None if reason is None else row)


def test_relative_agreement_is_monotone(monkeypatch):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    margins = (BELOW_GAP, GAP, 1.9, 2.)
    target_scores = (.02, MAC_TARGET_OWL, .001, 0.)
    rival_scores = (0., OWL_MARGIN, .01, MAC_RIVAL_OWL, OWL_FLOOR, .04)
    vetoes = np.empty(tuple(map(len, (margins, margins, target_scores, rival_scores))), dtype=np.int8)
    for i, j, k, m in np.ndindex(vetoes.shape):
        model, confirm = rival_models(monkeypatch, (margins[i], margins[j]), target_scores[k], rival_scores[m])
        vetoes[i, j, k, m] = semantic_competition.compare(image, image, QUERY, QUERY, model, confirm)["veto"] is not None
    assert vetoes[1, 1, 1, 3]
    assert not vetoes[1, 1, 1, 2]
    for axis in range(vetoes.ndim):
        assert np.all(np.diff(vetoes, axis=axis) >= 0), axis


def test_relative_agreement_excludes_compatible_labels(monkeypatch):
    model, confirm = rival_models(monkeypatch, MAC_MARGINS, MAC_TARGET_OWL, MAC_RIVAL_OWL, compatible=True)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    report = semantic_competition.compare(image, image, QUERY, QUERY, model, confirm, diagnostics=True)
    assert report["alternatives"][0]["compatible"]
    assert report["veto"] is None


@pytest.mark.parametrize("warm", [False, True])
def test_veto_preserves_zero_actuation_as_owl_support_increases(monkeypatch, warm):
    tight = np.zeros((4, 4, 3), dtype=np.uint8)
    masked = np.ones_like(tight)
    candidate = semantic_perception.Candidate(Estimate(semantic_perception.LABEL, pos_base=(.5, 0., .2)),
                                               tight, (tight,), masked)
    monkeypatch.setattr(semantic_perception, "discover_candidates", lambda *_: (candidate,))
    monkeypatch.setattr(physics.mj, "mj_step", lambda *_: pytest.fail("Ambiguous target moved"))
    task = "Pick up the " + QUERY
    for target_owl, rival_owl in product((MAC_TARGET_OWL, .005), (MAC_RIVAL_OWL, OWL_FLOOR)):
        model, score_owl = rival_models(monkeypatch, MAC_MARGINS, target_owl, rival_owl)
        model.evidence = lambda crops, _: (np.full(len(crops), 5.), np.zeros(len(crops)))

        def confirm(crops, query):
            return [score_owl([crop], query)[0] if np.array_equal(crop, masked) else .01 for crop in crops]

        monkeypatch.setattr(semantic_model, "load", lambda: model)
        monkeypatch.setattr(semantic_owl, "load", lambda: SimpleNamespace(score=confirm, fits_phrase=lambda _: True))
        if warm:
            skill = dict(provenance=semantic_lift.PROVENANCE, task=task, layout="tabletop", seed=0,
                         categories=None, segments=[("move", "unfamiliar", 0., 0., .1, 0., 40)],
                         visual_reference=model.embed([tight])[0].tolist())
            replay = semantic_lift.revalidate(skill, starts=1)
            assert replay["no_motion"]
            result, = replay["cases"]
            assert result["no_motion"]
        else:
            result = semantic_lift.discover(task)
        assert result["commanded_control_steps"] == 0
        assert result["failure_code"] == "ambiguous"
        assert result["recognition"]["branch"].startswith("competitor-veto-after-")
        expected = "relative-agreement" if rival_owl < OWL_FLOOR else "agreement"
        assert result["recognition"]["competition"]["veto"]["reason"] == expected
