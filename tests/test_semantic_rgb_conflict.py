from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_competition, semantic_lift, semantic_perception as perception
from pipeline.training.vision_perception import Estimate

from test_semantic_competitor_calibration import models


@pytest.mark.parametrize("query,rival", [("shark","fish"),("pitcher","vase")])
@pytest.mark.parametrize("reverse", [False,True])
@pytest.mark.parametrize("wide_margin,reject", [(.9,True),(-.9,False)])
def test_wide_detector_cannot_override_consistent_rgb_conflict(
        monkeypatch, query, rival, reverse, wide_margin, reject):
    model,_ = models(monkeypatch,query,.28,{rival:(.9,1.33,.21)})
    text = model.text

    def logits(phrases):
        vectors = text(phrases)
        vectors[:,2] = 0.
        for i, phrase in enumerate(phrases):
            if phrase==rival:
                n = len(semantic_competition.semantic_model.TEMPLATES)
                vectors[i*n:(i+1)*n,:3] = model.torch.tensor([.9,1.33,wide_margin])
        return vectors

    model.text = logits
    model.images = lambda batch: model.torch.eye(4)[2:3] if len(batch)==1 else model.torch.eye(4)[:2]
    tight,masked,medium,wide,other = [np.full((n,n,3),n,dtype=np.uint8) for n in range(4,9)]
    candidate = perception.Candidate(Estimate(perception.LABEL,pos_base=(.5,0.,.2)),
                                     tight,(medium,wide),masked)
    distractor = perception.Candidate(Estimate(perception.LABEL,pos_base=(.7,0.,.2)),other)
    candidates = (distractor,candidate) if reverse else (candidate,distractor)
    model.score = MethodType(
        lambda self,crops,q: [.000001 if crop is other else .00398 for crop in crops],model)

    def confirm(crops, phrase):
        return [.507 if crop is wide and phrase==query else
                .28 if crop is masked and phrase==query else
                .21 if crop is masked else .001 for crop in crops]

    if not reject:
        selected,report = perception.select_visible(candidates,query,model.score,{},
                                                    confirm=confirm,competition=model)
        assert selected is candidate.estimate
        assert report["branch"]=="wide"
        return

    monkeypatch.setattr(semantic_lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(semantic_lift.semantic_owl,"load",lambda:SimpleNamespace(score=confirm))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:candidates)
    monkeypatch.setattr(physics.mj,"mj_step",lambda *_:pytest.fail("Conflicted target moved"))
    run = semantic_lift.discover("Pick up the "+query)
    assert run["commanded_control_steps"]==0
    assert run["failure_code"]=="ambiguous"
    assert run["recognition"]["branch"]=="rgb-conflict-after-wide"
    assert run["recognition"]["competition"]["rgb_conflict"]["prompt"]==rival
