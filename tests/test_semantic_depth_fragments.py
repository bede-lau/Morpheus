import numpy as np
import pytest

from pipeline.training import semantic_perception as perception


@pytest.mark.parametrize("scenario",["fragments","missing","distractor","three","support_mismatch"])
def test_initial_lock_requires_two_observed_fragments_matching_selected_surface(monkeypatch,scenario):
    p = perception
    eye = np.eye(4).ravel()
    camera = {"T_mount_camera":eye}
    tracker = p.SemanticTracker(camera,"object",None,{},None,None,None)
    crop = np.zeros((2,2,3),dtype=np.uint8)
    x,z = np.meshgrid(np.linspace(.57,.59,5),np.linspace(.02,.06,5))
    left = np.column_stack((x.ravel(),np.full(x.size,-.01),z.ravel()))
    right = left+[.035,.02,0.]
    support = 0.
    selected = np.concatenate((left,right))
    tracker.grasp_cloud = (selected,support)
    tracker.selection = {"status":"selected"}
    center = (.6,0.,.035)
    tracker.estimates[p.LABEL] = p.Estimate(p.LABEL,center,state="tracked")
    if scenario=="distractor":
        right = right+[0.,0.,.025]
    candidates = [p.Candidate(p.Estimate(p.LABEL,pos),crop,grasp_cloud=(cloud,plane)) for pos,cloud,plane in (
        ((.58,0.,.035),left,support),
        ((.62,0.,.035),right,.03 if scenario=="support_mismatch" else support))]
    if scenario=="three":
        candidates += [p.Candidate(p.Estimate(p.LABEL,center),crop,grasp_cloud=(right,support))]
    elif scenario=="missing":
        candidates = []
    monkeypatch.setattr(p,"discover_candidates",lambda *a:candidates)
    e, = tracker.update(crop,np.ones((2,2)),.05)
    if scenario=="fragments":
        assert e.state=="tracked" and e.visible_px==len(selected)
        assert e.pos_base!=center and tracker.first_seen=={p.LABEL:.05}
    else:
        assert e.state=="unseen" and not tracker.first_seen
