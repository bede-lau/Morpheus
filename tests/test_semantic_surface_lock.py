import numpy as np
import pytest

from pipeline.training import semantic_perception as p


def scene():
    camera = dict(width=40,height=30,fx=100.,fy=100.,cx=19.5,cy=14.5,
                  T_mount_camera=np.diag([1.,-1.,-1.,1.]).ravel(),
                  work_volume=((-1.,-1.,-2.),(1.,1.,0.)))
    depth = np.ones((30,40),dtype=np.float32)
    depth[11:15,16:21] = .990
    detail = dict(camera,width=160,height=120,fx=400.,fy=400.,cx=79.5,cy=59.5,pixel_scale=4)
    cloud = p.point_image(np.full((120,160),.990),detail)[44:60,64:84].reshape(-1,3)
    estimate = p.depth_estimate(cloud,-1.,np.zeros(3))
    selected = p.Candidate(estimate,np.zeros((4,4,3),dtype=np.uint8),grasp_cloud=(cloud,-1.))
    return camera,detail,depth,selected


def tracker_for(monkeypatch):
    camera,detail,depth,selected = scene()
    tracker = p.SemanticTracker(camera,"object",None,{},None,None,None)
    selection = dict(status="selected",confidence=.9,runner_up=.01,
                     confirmer=dict(status="selected",confidence=.1,margin=.06))
    monkeypatch.setattr(p,"discover_candidates",lambda rgb,d,c: (
        (selected,) if c is detail else detections(d,c)))
    monkeypatch.setattr(p,"select_visible",lambda *a,**k:(selected.estimate,selection))
    rgb = np.zeros((30,40,3),dtype=np.uint8)
    tracker.recognize(np.repeat(np.repeat(rgb,4,axis=0),4,axis=1),
                      np.ones((120,160),dtype=np.float32),0.,detail)
    assert tracker.projected_surface is not None
    return tracker,rgb,depth


def detections(depth,camera):
    points = p.point_image(depth,camera)
    return tuple(p.Candidate(p.replace(p.depth_estimate(points[ys,xs],-1.,np.zeros(3)),
                                       pos_base=tuple(points[ys,xs].mean(axis=0)+[.10,0.,0.])),
                             np.zeros((4,4,3),dtype=np.uint8),grasp_cloud=(points[ys,xs],-1.),
                             shallow=True)
                 for ys,xs in p.components((depth>0.)&(depth<1.),points))


@pytest.mark.parametrize("case",["erased","moved","replaced","weak","conflicting","blackout","tie"])
def test_surface_lock_requires_fresh_unique_depth(monkeypatch,case):
    tracker,rgb,depth = tracker_for(monkeypatch)
    live, = tracker.update(rgb,depth,0.)
    assert live.state=="tracked" and tracker.surface_locked
    altered = depth.copy()
    if case=="erased":
        altered.fill(1.)
    elif case=="moved":
        altered = np.roll(depth,8,axis=1)
    elif case=="replaced":
        altered[11:15,16:21] = .982
    elif case=="weak":
        altered[12:15,16:21] = 1.
    elif case=="conflicting":
        altered[11,16] = .980
    elif case=="blackout":
        altered.fill(0.)
    else:
        alternatives = tuple(p.Candidate(p.Estimate(p.LABEL,(live.pos_base[0]+offset,*live.pos_base[1:])),
                                         rgb) for offset in (-.012,.012))
        monkeypatch.setattr(p,"discover_candidates",lambda *a:alternatives)
    for i in range(p.MAX_COAST+1):
        result, = tracker.update(rgb,altered,.05*(i+1))
        assert result.state==("coasting" if i<p.MAX_COAST else "lost")
    result, = tracker.update(rgb,depth,1.)
    assert result.state=="lost"


def test_projected_lock_coverage_and_step_bound(monkeypatch):
    tracker,_,depth = tracker_for(monkeypatch)
    indices,_,_ = tracker.projected_surface
    rng = np.random.default_rng(123)
    for count in range(len(indices)+1):
        for _ in range(4):
            live = np.ones_like(depth)
            chosen = rng.permutation(indices)[:count]
            live.ravel()[chosen] = depth.ravel()[chosen]
            prior = tracker.estimates[p.LABEL]
            candidates = detections(live,tracker.camera)
            estimate = p._match_projected_surface(tracker.projected_surface,live,tracker.camera,prior,candidates)
            assert (estimate is not None)==(
                bool(candidates) and count>=max(p.MIN_PIXELS,len(indices)*p.SURFACE_COVERAGE))
            if estimate is not None:
                assert np.linalg.norm(np.subtract(estimate.pos_base,prior.pos_base))<p.LOCK_RADIUS
            moved = p.replace(prior,pos_base=(prior.pos_base[0]+.10,*prior.pos_base[1:]))
            assert p._match_projected_surface(tracker.projected_surface,live,tracker.camera,moved,candidates) is None


@pytest.mark.parametrize("case",["explained","occluded","near_occluder","partial_rival","depth_layer"])
def test_projected_lock_accounts_for_the_entire_fragment(monkeypatch,case):
    tracker,rgb,depth = tracker_for(monkeypatch)
    if case=="occluded":
        depth[11,16:21] = 0.
    elif case=="near_occluder":
        depth[11,16:21] = .980
    if case=="partial_rival":
        depth[12:15,21] = .990
    cloud = p.point_image(depth,tracker.camera)
    fragment = cloud[12:15,18:22 if case=="partial_rival" else 21].reshape(-1,3)
    if case=="depth_layer":
        fragment = fragment.copy()
        fragment[:,2] += .009
    candidate = p.Candidate(p.depth_estimate(fragment,-1.,np.zeros(3)),rgb,
                            grasp_cloud=(fragment,-1.))
    prior = tracker.estimates[p.LABEL]
    estimate = p._match_projected_surface(tracker.projected_surface,depth,tracker.camera,prior,(candidate,))
    if case in ("explained","occluded"):
        assert estimate is not None
        assert estimate.visible_px>=p.MIN_PIXELS
    else:
        assert estimate is None


@pytest.mark.parametrize("case",["missing","unrelated","stale"])
def test_projected_lock_requires_current_target_detection(monkeypatch,case):
    tracker,rgb,depth = tracker_for(monkeypatch)
    # Force the cross-resolution branch without changing the surface points.
    candidate, = detections(depth,tracker.camera)
    candidate = p.replace(candidate,estimate=p.replace(candidate.estimate,pos_base=(.08,0.,-.99)))
    monkeypatch.setattr(p,"discover_candidates",lambda *a:(candidate,))
    live, = tracker.update(rgb,depth,0.)
    assert live.state=="tracked" and tracker.surface_locked
    if case=="missing":
        current = ()
    elif case=="unrelated":
        depth[3:6,3:6] = .990
        current = tuple(c for c in detections(depth,tracker.camera) if c.grasp_cloud[0][:,0].max()<-.1)
        assert current
    else:
        current = (candidate,)
        depth[11:15,16:21] = .989
    monkeypatch.setattr(p,"discover_candidates",lambda *a:current)
    for i in range(p.MAX_COAST+1):
        estimate, = tracker.update(rgb,depth,.05*(i+1))
        assert estimate.state==("coasting" if i<p.MAX_COAST else "lost")


@pytest.mark.parametrize("case",["table","sparse","line","patch"])
def test_thin_detector_requires_resolved_relief(case):
    camera,_,depth,_ = scene()
    depth.fill(1.)
    if case=="sparse":
        depth[6:20:3,6:24:3] = .997
    elif case=="line":
        depth[11,12:24] = .997
    elif case=="patch":
        depth[11:15,16:21] = .997
    rgb = np.zeros((*depth.shape,3),dtype=np.uint8)
    assert not p.discover_candidates(rgb,depth,camera)
    proposed = p.discover_candidates(rgb,depth,dict(camera,thin_surface_association=True))
    assert len(proposed)==(1 if case=="patch" else 0)
    assert all(c.thin_surface for c in proposed)


@pytest.mark.parametrize("case",["unique","weak","occluded","distractor","tie","empty","near_occluder"])
def test_thin_proposals_only_associate_under_strong_current_evidence(monkeypatch,case):
    camera,detail,depth,selected = scene()
    depth[11:15,16:21] = .997
    xyz = p.point_image(np.full((120,160),.997),detail)[44:60,64:84].reshape(-1,3)
    estimate = p.depth_estimate(xyz,-1.,np.zeros(3))
    selected = p.replace(selected,estimate=estimate,grasp_cloud=(xyz,-1.))
    detect = p.discover_candidates
    tracker = p.SemanticTracker(camera,"object",None,{},None,None,None)
    selection = dict(status="selected",confidence=.9,runner_up=.01,
                     confirmer=dict(status="selected",confidence=.1,margin=.06))
    monkeypatch.setattr(p,"select_visible",lambda *a,**k:(estimate,selection))
    monkeypatch.setattr(p,"discover_candidates",lambda rgb,d,c:(selected,) if c is detail else detect(rgb,d,c))
    rgb = np.zeros((*depth.shape,3),dtype=np.uint8)
    tracker.recognize(np.zeros((120,160,3),dtype=np.uint8),np.ones((120,160)),0.,detail)
    assert tracker.projected_surface is not None
    if case=="weak":
        selection["confirmer"]["confidence"] = .001
    elif case=="occluded":
        depth[11,16:21] = 0.
    elif case=="distractor":
        depth[11:15,16:21] = 1.
        depth[11:15,25:30] = .997
    elif case=="empty":
        monkeypatch.setattr(p,"discover_candidates",lambda *a:())
    elif case=="near_occluder":
        depth[11,16] = .990
    elif case=="tie":
        candidate, = detect(rgb,depth,dict(camera,thin_surface_association=True))
        monkeypatch.setattr(p,"discover_candidates",lambda *a:(candidate,p.replace(candidate)))
    result, = tracker.update(rgb,depth,0.)
    assert result.state==("tracked" if case in ("unique","occluded") else "unseen")
    assert tracker.surface_locked==(case in ("unique","occluded"))


@pytest.mark.parametrize("fringe_samples",[0,1,2])
def test_mixed_relief_component_requires_observed_fringe(monkeypatch,fringe_samples):
    camera,detail,depth,selected = scene()
    depth.fill(1.)
    depth[11:15,16:21] = .997
    depth[11:13,16:21] = .985
    high = np.repeat(np.repeat(depth,4,axis=0),4,axis=1)
    xyz = p.point_image(high,detail)
    mask = np.zeros(high.shape,dtype=bool)
    mask[44:60,64:84] = True
    mask[56:60,80:84] = False
    mask[56,80:80+fringe_samples] = True
    cloud = xyz[mask]
    estimate = p.depth_estimate(cloud,-1.,np.zeros(3))
    selected = p.replace(selected,estimate=estimate,grasp_cloud=(cloud,-1.))
    tracker = p.SemanticTracker(camera,"object",None,{},None,None,None)
    selection = dict(status="selected",confidence=.9,runner_up=.01,
                     confirmer=dict(status="selected",confidence=.1,margin=.06))
    detect = p.discover_candidates
    monkeypatch.setattr(p,"select_visible",lambda *a,**k:(estimate,selection))
    monkeypatch.setattr(p,"discover_candidates",lambda rgb,d,c:(selected,) if c is detail else detect(rgb,d,c))
    tracker.recognize(np.zeros((*high.shape,3),dtype=np.uint8),high,0.,detail)
    rgb = np.zeros((*depth.shape,3),dtype=np.uint8)
    components = detect(rgb,depth,dict(camera,thin_surface_association=True))
    assert [len(c.grasp_cloud[0]) for c in components if c.thin_surface]==[20]
    projected = p._match_projected_surface(tracker.projected_surface,depth,camera,estimate,components,
                                          fringe=tracker.projected_fringe)
    assert (projected is not None)==(fringe_samples==2)
    if projected is not None:
        assert projected.visible_px==19
