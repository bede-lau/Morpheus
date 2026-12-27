import numpy as np
import pytest

from pipeline.training import semantic_perception as perception
from pipeline.training.vision_perception import Estimate


@pytest.mark.parametrize("nearest,rival,locks",[
    (.025,.046,False),
    (.025,.048,True),
    (.027,.048,False),
    (.023,.046,False),
])
def test_shallow_lock_requires_uniqueness_and_nearest_separation(monkeypatch,nearest,rival,locks):
    rgb = np.zeros((2,2,3),dtype=np.uint8)
    tracker = perception.SemanticTracker({},"tool",None,{},None,None,None)
    label = perception.LABEL
    tracker.estimates[label] = Estimate(label,pos_base=(0.,0.,0.))
    tracker.selection = dict(status="selected",confidence=.4,runner_up=.01,
                             confirmer=dict(status="selected",confidence=.08043,margin=.0316))
    target,other = [perception.Candidate(
        Estimate(label,pos_base=(distance,0.,0.),state="tracked",visible_px=20),
        rgb,shallow=shallow) for distance,shallow in ((nearest,True),(rival,False))]
    monkeypatch.setattr(perception,"discover_candidates",lambda *args:(other,target))
    estimate, = tracker.update(rgb,np.ones((2,2)),0.)
    assert bool(tracker.first_seen)==locks
    assert (estimate.state,estimate.visible_px)==(("tracked",20) if locks else ("unseen",0))
