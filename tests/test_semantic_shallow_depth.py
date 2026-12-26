import numpy as np
import pytest

from pipeline.training import semantic_perception as perception
from pipeline.training import semantic_owl
from pipeline.training.vision_perception import Estimate


def _frame():
    calibration = dict(fx=130.,fy=130.,cx=80.,cy=60.,
                       T_mount_camera=np.eye(4).ravel(),
                       work_volume=([-.8,-.8,.86],[.8,.8,1.4]))
    rgb = np.zeros((120,160,3),dtype=np.uint8)
    depth = np.ones(rgb.shape[:2],dtype=np.float32)
    depth[57:60,75:84] += .006
    return rgb,depth,calibration


@pytest.mark.parametrize("case",["strong","weak-owl","weak-margin","weak-primary","absent","ambiguous","blind"])
def test_shallow_lock_requires_unique_current_support_and_strong_independent_evidence(case):
    rgb,depth,camera = _frame()
    tracker = perception.SemanticTracker(camera,"tool",None,{},None,None,None)
    observed, = perception.discover_candidates(rgb,depth,camera)
    assert observed.shallow and observed.estimate.visible_px==27
    assert not perception.discover_candidates(rgb,depth,dict(camera,pixel_scale=4))
    tracker.estimates[perception.LABEL] = Estimate(perception.LABEL,pos_base=observed.estimate.pos_base)
    tracker.selection = dict(status="selected",confidence=.4,runner_up=.01,
                             confirmer=dict(status="selected",confidence=semantic_owl.STRONG_SCORE,
                                            margin=semantic_owl.STRONG_MARGIN))
    if case=="weak-owl":
        tracker.selection["confirmer"].update(confidence=.00341,margin=.00117)
    elif case=="weak-margin":
        tracker.selection["confirmer"]["margin"] = .00117
    elif case=="weak-primary":
        tracker.selection["confidence"] = perception.MIN_SCORE/2
    elif case=="absent":
        depth.fill(1.)
    elif case=="blind":
        depth.fill(0.)
    elif case=="ambiguous":
        depth[61:64,75:84] += .006
    estimate, = tracker.update(rgb,depth,0.)
    assert (estimate.state,estimate.visible_px)==(("tracked",27) if case=="strong" else ("unseen",0))
    assert bool(tracker.first_seen)==(case=="strong")
