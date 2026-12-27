from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_competition, semantic_lift, semantic_model, semantic_owl, semantic_perception
from pipeline.training.vision_perception import Estimate
from test_semantic_competitor_calibration import models


QUERY, RIVAL = "elephant", "rhino"
MAC_MARGINS = (4.351, 3.952)
MAC_TARGET_OWL, MAC_RIVAL_OWL = .00248, .00605


def rival_models(monkeypatch, margins, target_owl, rival_owl, *, compatible=False):
    model, confirm = models(monkeypatch, QUERY, target_owl, {RIVAL: (*margins, rival_owl)})
    model.images = lambda _: torch.eye(4, dtype=torch.float64)[:2]
    model.text = lambda labels: torch.tensor(
        [(0., 0., 1., 0.) if label == QUERY else (*margins, float(compatible), float(not compatible))
         for label in labels for _ in semantic_model.TEMPLATES], dtype=torch.float64)
    return model, confirm


def test_mac_weak_owl_support_does_not_clear_veto(monkeypatch):
    model, confirm = rival_models(monkeypatch, MAC_MARGINS, MAC_TARGET_OWL, MAC_RIVAL_OWL)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    veto = semantic_competition.compare(image, image, QUERY, QUERY, model, confirm)["veto"]
    assert veto["prompt"] == RIVAL
    assert veto["margin"] == pytest.approx(MAC_MARGINS)
    assert veto["reason"] == "strong-siglip"


def test_veto_is_monotone_on_evidence_grid(monkeypatch):
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    margins = (1.5, 1.8, 1.999, 2., 4.351)
    target_scores = (.04, .02, .00605, .00248, 0.)
    rival_scores = (0., .00248, .00605, .019, .02, .04, .08)
    shape = tuple(map(len, (margins, margins, target_scores, rival_scores)))
    vetoes = np.empty(shape, dtype=np.int8)
    for i, j, k, m in product(*(range(length) for length in shape)):
        model, confirm = rival_models(monkeypatch, (margins[i], margins[j]), target_scores[k], rival_scores[m])
        report = semantic_competition.compare(image, image, QUERY, QUERY, model, confirm)
        vetoes[i, j, k, m] = report["veto"] is not None
    assert not vetoes[0].any()
    assert vetoes[3:, 3:].all()
    assert vetoes[1, 1, -1, -1]
    for axis in range(vetoes.ndim):
        assert np.all(np.diff(vetoes, axis=axis) >= 0), axis


def test_compatible_label_remains_excluded_with_strong_siglip_and_weak_owl(monkeypatch):
    model, confirm = rival_models(monkeypatch, MAC_MARGINS, MAC_TARGET_OWL, MAC_RIVAL_OWL, compatible=True)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    report = semantic_competition.compare(image, image, QUERY, QUERY, model, confirm, diagnostics=True)
    assert report["alternatives"][0]["compatible"]
    assert report["veto"] is None


@pytest.mark.parametrize("warm", [False, True])
def test_mac_veto_stops_actuation(monkeypatch, warm):
    model, score_owl = rival_models(monkeypatch, MAC_MARGINS, MAC_TARGET_OWL, MAC_RIVAL_OWL)
    tight = np.zeros((4, 4, 3), dtype=np.uint8)
    masked = np.ones_like(tight)
    candidate = semantic_perception.Candidate(Estimate(semantic_perception.LABEL, pos_base=(.5, 0., .2)),
                                               tight, (tight,), masked)

    def confirm(crops, query):
        return [score_owl([crop], query)[0] if np.array_equal(crop, masked) else .01 for crop in crops]

    model.evidence = lambda crops, _: (np.full(len(crops), 5.), np.zeros(len(crops)))
    monkeypatch.setattr(semantic_model, "load", lambda: model)
    monkeypatch.setattr(semantic_owl, "load", lambda: SimpleNamespace(score=confirm, fits_phrase=lambda _: True))
    monkeypatch.setattr(semantic_perception, "discover_candidates", lambda *_: (candidate,))
    monkeypatch.setattr(physics.mj, "mj_step", lambda *_: pytest.fail("Ambiguous target moved"))
    task = "Pick up the " + QUERY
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
    assert result["recognition"]["competition"]["veto"]["reason"] == "strong-siglip"
