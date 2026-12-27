import numpy as np
import pytest

from pipeline.training import semantic_competition, semantic_perception as p
from pipeline.training.vision_perception import Estimate

from test_semantic_competitor_calibration import models


@pytest.mark.parametrize("query,rival", [("bottle","hat"),("pitcher","vase")])
@pytest.mark.parametrize("masked,relief_owl,relief_rival,relief_lead,accept", [
    (.002,.071,.009,1.48,True),
    (.284,.088,.003,.95,False),
    (.002,.019,.009,1.48,False),
    (.002,.071,.069,1.48,False),
    (.002,.071,.009,-.1,False),
])
def test_rgb_rival_requires_independent_depth_rebuttal(
        monkeypatch,query,rival,masked,relief_owl,relief_rival,relief_lead,accept):
    model,confirm = models(monkeypatch,query,masked,{rival:(1.5,1.4,.005)})
    text = model.text

    def logits(phrases):
        vectors = text(phrases)
        for i, phrase in enumerate(phrases):
            n = len(semantic_competition.semantic_model.TEMPLATES)
            vectors[i*n:(i+1)*n,:3] = model.torch.tensor(
                [1.5,1.4,2.24] if phrase==rival else [0.,0.,0.])
        return vectors

    model.text = logits
    model.images = lambda batch: model.torch.eye(4)[2:3] if len(batch)==1 else model.torch.eye(4)[:2]
    tight,foreground,medium,wide = [np.full((n,n,3),n,np.uint8) for n in range(4,8)]
    candidate = p.Candidate(Estimate(p.LABEL),tight,(medium,wide),foreground)
    depth,camera = np.ones((7,7)),{}

    def detector(crops,phrase):
        return [.039 if crop is wide and phrase==query else confirm([crop],phrase)[0] for crop in crops]

    def corroborate(prop,z,calibration,request,rivals,*args):
        assert prop is candidate and z is depth and calibration is camera
        assert request==query and rivals==(rival,)
        return dict(reason="not_corroborated",request_owl=relief_owl,owl=relief_rival,
                    request_siglip=relief_lead,siglip=0.)

    monkeypatch.setattr(p.semantic_relief,"corroborate",corroborate)

    def select():
        return p.select_visible((candidate,),query,lambda crops,_:[.000008]*len(crops),{},
                                confirm=detector,competition=model,depth_context=(depth,camera))

    if accept:
        estimate,report = select()
        assert estimate is candidate.estimate
    else:
        with pytest.raises(p.SelectionError) as rejected:
            select()
        report = rejected.value.evidence
        assert report["status"]=="ambiguous"
    assert report["competition"]["rgb_conflict"]["prompt"]==rival
