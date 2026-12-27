from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift, semantic_perception as perception
from pipeline.training.semantic_request import descriptive_base


@pytest.mark.parametrize("query,bare",[
    ("small metal lantern","lantern"),("blue water bottle","water bottle"),
    ("red tape roll","tape roll"),("fish-shaped toy","toy"),
    ("water bottle",None),("tape roll",None),("fish",None),
])
def test_description_base(query,bare):
    assert descriptive_base(query)==bare


def test_unsupported_modifiers_stop_cold_saved_and_unseen_before_any_commands(monkeypatch):
    class Model:
        def score(self,crops,query):
            return [.2]*len(crops)

        def fits_phrase(self,phrase):
            return True

        def embed(self,crops):
            return np.ones((len(crops),lift.semantic_model.EMBEDDING_SIZE))

    model = Model()
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(perception,"choose",lambda candidates,*a,**k:
                        (candidates[0].estimate,dict(status="selected",query=a[0])))
    task = "Pick up the small metal lantern"
    scene = dict(seed=6023,layout="tabletop",categories=None)
    reference = [1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1)
    skill = dict(task=task,provenance=lift.PROVENANCE,segments=[["hold","",0.,0.,0.,0.,40]],
                 visual_reference=reference)
    counter = lift.ControlCounter()
    cold = lift.discover(task,**scene,control_counter=counter,record=False)
    _,warm,_ = lift.nominal_lift(task,scene,skill,control_counter=counter)
    held = lift.revalidate(skill,scene=scene,starts=1,control_counter=counter)
    assert counter.steps==0
    for case in (cold,warm,held["cases"][0]):
        assert case["failure_code"]=="unsupported_description"
    assert held["cases"][0]["no_motion"]


@pytest.mark.parametrize("query,expected",[
    ("small fish",[("small fish","fish")]),("water bottle",[]),("tape roll",[]),
    ("water bottle with a cap",[("water bottle with a cap","water bottle")]),
    ("water bottle for flying",[("water bottle for flying","water bottle")]),
])
def test_supported_selected_crops_and_existing_clause_preflight(monkeypatch,query,expected):
    crop = np.zeros((4,4,3),dtype=np.uint8)
    candidate = perception.Candidate(SimpleNamespace(pos_base=(1.,0.,0.)),crop,(crop,crop))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:[candidate])
    monkeypatch.setattr(perception,"choose",lambda *a,**k:(candidate.estimate,dict(status="selected")))
    calls = []
    def support(views,full,bare):
        assert all(view is crop for view in views)
        calls.append((full,bare))
        return True
    tracker = perception.SemanticTracker({},query,None,{},None,None,None,supports_clause=support)
    tracker.recognize(crop,np.ones((4,4)),0.,dict(width=4,height=4))
    assert calls==expected
    assert tracker.error is None and tracker.estimates[perception.LABEL] is candidate.estimate
