from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_lift, semantic_model, semantic_owl, semantic_perception
from pipeline.training.vision_perception import Estimate


def props():
    def crop(i,k):
        return np.full((4,4,3),i*10+k,dtype=np.uint8)

    return tuple(semantic_perception.Candidate(
        Estimate(semantic_perception.LABEL,pos_base=(i,0.,0.)),
        crop(i,0),(crop(i,3),crop(i,1)),crop(i,2)) for i in range(2))


def score(crops,_):
    return [.0001 if image[0,0,0]<10 else .0000001 for image in crops]


def owl(crops,_,*,wide=.25,tight=.015,foreground=.014):
    return [(tight,wide,foreground,.025)[crops[0][0,0,0]],.002]


@pytest.mark.parametrize(("wide","foreground","logits","margin","accepted"),[
    (.10,.002,(-12.,-12.),(-1.,-1.),True),
    (.25,.031,(-12.,-12.),(-1.,-1.),True),
    (.25,.014,(-4.,-5.),(1.,1.),True),
    (.25,.014,(-4.,-11.),(1.,1.),False),
    (.25,.014,(-4.,-5.),(1.,-1.),False),
])
def test_wide_veto_targets_only_strong_spikes_lacking_local_support(wide,foreground,logits,margin,accepted):
    candidates = props()

    def choose():
        return semantic_perception.choose(candidates,"object",score,{},confirm=lambda images,q:
            owl(images,q,wide=wide,foreground=foreground),primary_evidence=lambda images,q:(logits,margin))

    if accepted:
        assert choose()[0] is candidates[0].estimate
    else:
        with pytest.raises(semantic_perception.SelectionError,match="not corroborated"):
            choose()


def test_unlocalized_spike_cannot_emit_cold_or_saved_program_commands(monkeypatch):
    def embed(crops):
        return np.eye(semantic_model.EMBEDDING_SIZE)[[int(c[0,0,0]>=10) for c in crops]]

    monkeypatch.setattr(semantic_model,"load",lambda:SimpleNamespace(
        score=score,embed=embed,fits_phrase=lambda _:True))
    monkeypatch.setattr(semantic_owl,"load",lambda:SimpleNamespace(score=owl,fits_phrase=lambda _:True))
    monkeypatch.setattr(semantic_perception,"discover_candidates",lambda *_:props())
    monkeypatch.setattr(physics.mj,"mj_step",lambda *_:pytest.fail("An ungrounded target emitted commands."))
    skill = dict(provenance=semantic_lift.PROVENANCE,task="Pick up the object",layout="tabletop",seed=0,
                 categories=("avocado","water bottle","sponge"),
                 segments=[("move","unfamiliar",0.,0.,.1,0.,40)],
                 visual_reference=embed([props()[0].crop])[0].tolist())
    for result in (semantic_lift.discover(skill["task"]),semantic_lift.evaluate(skill)):
        assert result["failure_code"]=="absent"
        assert "not corroborated" in result["reason"]
        assert result["commanded_control_steps"]==0
