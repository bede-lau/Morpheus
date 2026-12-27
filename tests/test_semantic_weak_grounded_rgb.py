from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_competition, semantic_lift, semantic_perception as p
from pipeline.training.vision_perception import Estimate

from test_semantic_competitor_calibration import models


@pytest.mark.parametrize("query,rival", [("shark","fish"),("pitcher","vase")])
@pytest.mark.parametrize("reverse", [False,True])
def test_wide_match_needs_grounded_rgb_without_a_consistent_three_crop_rival(monkeypatch,query,rival,reverse):
    model,_ = models(monkeypatch,query,.047,{rival:(.4,.96,.017)})
    text = model.text

    def logits(phrases):
        vectors = text(phrases)
        for i, phrase in enumerate(phrases):
            n = len(semantic_competition.semantic_model.TEMPLATES)
            vectors[i*n:(i+1)*n,:3] = model.torch.tensor(
                [.4,.96,-.71] if phrase==rival else [0.,0.,0.])
        return vectors

    model.text = logits
    model.images = lambda batch: model.torch.eye(4)[2:3] if len(batch)==1 else model.torch.eye(4)[:2]
    tight,masked,medium,wide,other = [np.full((n,n,3),n,np.uint8) for n in range(4,9)]
    target = p.Candidate(Estimate(p.LABEL,pos_base=(.5,0.,.2)),tight,(medium,wide),masked)
    distractor = p.Candidate(Estimate(p.LABEL,pos_base=(.7,0.,.2)),other)
    candidates = (distractor,target) if reverse else (target,distractor)
    model.score = MethodType(lambda self,crops,q:[1e-7 if c is other else .000291 for c in crops],model)
    model.evidence = lambda crops,q: ([-8.,-8.],[-1.,-1.])

    def confirm(crops,q):
        return [(.113 if c is wide else .047 if c is masked else .001) if q==query
                else .017 for c in crops]

    monkeypatch.setattr(semantic_lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(semantic_lift.semantic_owl,"load",lambda:SimpleNamespace(score=confirm))
    monkeypatch.setattr(p,"discover_candidates",lambda *_:candidates)
    monkeypatch.setattr(physics.mj,"mj_step",lambda *_:pytest.fail("Weak RGB match moved"))
    run = semantic_lift.discover("Pick up the "+query)
    assert run["commanded_control_steps"]==0
    assert run["failure_code"]=="ambiguous"
    competition = run["recognition"]["competition"]
    assert competition["grounded_rival"]["prompt"]==rival
    assert competition.get("rgb_conflict") is None

    outcomes = []
    for support in (-10.,-8.,-6.,-4.):
        model.evidence = lambda crops,q: ([support,support],[-1.,-1.])
        try:
            chosen,_ = p.select_visible(candidates,query,model.score,{},confirm=confirm,
                primary_evidence=model.evidence,competition=model,depth_context=(np.ones((10,10)),{}))
        except p.SelectionError:
            outcomes.append(False)
        else:
            outcomes.append(chosen is target.estimate)
    assert outcomes==[False,False,True,True]

    unmasked = p.Candidate(target.estimate,tight,(medium,wide))
    with pytest.raises(p.SelectionError,match="no depth-isolated RGB evidence") as rejected:
        p.select_visible((unmasked,distractor),query,model.score,{},confirm=confirm,
            primary_evidence=model.evidence,competition=model,depth_context=(np.ones((10,10)),{}))
    assert rejected.value.evidence["status"]=="ambiguous"
