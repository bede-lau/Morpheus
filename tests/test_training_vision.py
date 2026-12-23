"""Offline camera association, registration, safety and partial scan tests."""
import asyncio
import base64
from dataclasses import replace
import math
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("hypothesis")
pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import given, strategies as st, settings
from pipeline.training import vision_api
from pipeline.training.vision import (CameraRun, Observation, Tracker, LOOKALIKE_PROBE_OFFSETS, MAX_AGE,
                                      foreground, locate_box, overlaps)
from pipeline.training.partial_scan import GRID, completion, experiment, rectangles, rescan_regions


def obs(y=1., label="avocado", f=(1.,0.), score=.42):
    return Observation(np.array([2.02,y]), [.4,.3,.1,.2], score, np.array(f), label)


@given(st.floats(0.,.35),st.floats(0.,1.))
def test_alternate_consent_requires_the_same_target_in_the_front_camera(distance,cosine):
    from pipeline.training.vision_api import same_inspected_object, unique_example
    from pipeline.training.vision_match import AMBIGUOUS_EXAMPLE, EXAMPLE_LABEL

    inspected=obs(label=EXAMPLE_LABEL)
    candidate=obs(1.+distance,EXAMPLE_LABEL,f=(cosine,math.sqrt(1.-cosine**2)))
    observed=unique_example([candidate,obs(1.9,"water bottle")],EXAMPLE_LABEL)
    assert same_inspected_object(inspected,observed)==(
        abs(candidate.xy[1]-inspected.xy[1])<=.12 and cosine>=.80)
    assert unique_example([candidate,obs(1.8,EXAMPLE_LABEL)],EXAMPLE_LABEL) is None
    assert unique_example([candidate,obs(1.8,AMBIGUOUS_EXAMPLE)],EXAMPLE_LABEL) is None
    assert not same_inspected_object(inspected,obs(label="avocado"))


def test_missing_wrong_and_ambiguous_never_move_a_lock():
    tracker = Tracker("avocado")
    assert tracker.update([obs()])=="confirming"
    assert tracker.update([obs()])=="tracking"
    for bad in ([],[obs(label="ball")],[obs(f=(0.,1.))],[obs(score=.02)]):
        tracker.update(bad)
        assert not tracker.locked and tracker.lost_sight
        assert tracker.update([obs(1.6)])=="review"
        tracker.confirm_identity()
        assert tracker.update([obs(1.6)])=="confirming"
        assert np.allclose(tracker.estimate,[2.02,1.])
    assert tracker.update([obs(1.61)])=="tracking"
    assert tracker.estimate[1] == pytest.approx(1.605)
    assert overlaps([.4,.3,.1,.2],[.42,.34,.05,.09])
    assert not overlaps([.4,.3,.1,.2],[.51,.34,.05,.09])


@given(st.floats(.45,2.2),st.floats(-.055,.055))
def test_consistent_localisation_with_jitter(y, jitter):
    tracker = Tracker("fruit")
    for change in [0.,jitter,-jitter,jitter]:
        tracker.update([obs(y+change, "fruit")])
    assert tracker.locked and abs(tracker.estimate[1]-y) < .06


def localize(pose,plane,box,depth):
    return locate_box(box,foreground(pose,plane,depth))


def floor_ranges(pose,plane,offset=0.):
    from pipeline.training.vision import DEPTH_SIZE, camera_rays

    pose=dict(pose,eye=np.asarray(pose["eye"])+offset*np.asarray(pose["right"]))
    i,j=np.indices((DEPTH_SIZE,DEPTH_SIZE))
    eye,rays=camera_rays(pose,i.ravel(),j.ravel())
    slope=rays[:,2]-rays[:,:2]@plane[:2]
    distance=np.full(len(rays),5.)
    np.divide(plane[2]+eye[:2]@plane[:2]-eye[2],slope,out=distance,where=slope<-.001)
    return np.rint(np.clip(distance,.1,5.)*1000).astype(np.uint16).reshape(i.shape)


@given(st.lists(st.tuples(st.integers(0,191),st.integers(0,191)),min_size=12,max_size=50))
def test_zoom_keeps_all_supported_surfaces(points):
    from pipeline.training.vision import Foreground
    rows,cols=np.array(points).T
    left,top,side=Foreground(rows,cols,np.zeros((len(rows),2))).crop()
    assert 160<=side<=512 and 0<=left<=512-side and 0<=top<=512-side
    for y,x in points:
        assert left <= (x+.5)*512/192 < left+side
        assert top <= (y+.5)*512/192 < top+side


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
def test_native_camera_replans_and_freezes_on_stale_frames():
    import torch
    torch.set_num_threads(1)
    run=CameraRun("g1","avocado")
    for _ in range(15):
        run.advance([obs()],.1)
    before=run.trial.w.d.qpos.copy()
    for frame,age in [([obs(1.7)],MAX_AGE+.001),([], .1),([obs(1.7,"apple")],.1),([obs(1.7)],.1)]:
        run.advance(frame,age)
        assert np.array_equal(before,run.trial.w.d.qpos)
        assert not run.trial.hold and run.replans==0
    assert run.state=="review" and run.result()["interrupted"]
    run.tracker.confirm_identity()
    run.advance([obs(1.7)],.1)
    assert run.state=="confirming" and np.array_equal(before,run.trial.w.d.qpos)
    run.advance([obs(1.7)],.1)
    assert not run.result()["interrupted"]
    assert run.replans==1 and run.result()["goalY"]==pytest.approx(1.7-run.standoff)
    for _ in range(200):
        if run.state=="passed":
            break
        run.advance([obs(1.7)],.1)
    assert run.state=="passed" and run.trial.completed[-1]["hold"]>=.5
    with pytest.raises(ValueError):
        run.advance([obs()],.1)


def camera_jpeg():
    import io
    from PIL import Image
    image=Image.new("RGB",(512,512),"gray")
    image.paste("white",(0,0,40,40))
    data=io.BytesIO()
    image.save(data,format="JPEG")
    return base64.b64encode(data.getvalue()).decode()


def test_api_rejects_reuse_and_ground_truth(monkeypatch, tmp_path):
    class FakeDetector:
        def prompts(self,q):return ([q],None)
        def infer_color(self,*args):return []
    class FakeRun:
        pose={}
        state="searching"
        def __init__(self,*args):self.seq=0
        def advance(self,*args,blank=False,side_views=(),color=None,deadline=None):self.seq+=1
        def result(self):return dict(seq=self.seq)
    monkeypatch.setattr(vision_api,"CameraRun",FakeRun)
    monkeypatch.setattr(vision_api,"Detector",FakeDetector)
    monkeypatch.setattr(vision_api,"ASSETS",tmp_path)
    (tmp_path/"owlv2").mkdir()
    (tmp_path/"owlv2/model.safetensors").touch()
    async def check():
        async with TestClient(TestServer(vision_api.app())) as client:
            prefix=vision_api.PREFIX
            async def post(route,data):
                return await client.post(prefix+route,json=data)
            start=await post("/start",dict(query="apple",robot="g1"))
            frame=dict(ticket=(await start.json())["ticket"],jpeg=camera_jpeg(),depthMm=base64.b64encode(bytes(192*192*2)).decode())
            assert (await post("/frame",dict(**frame,y=2))).status==400
            assert (await post("/frame",{**frame,"depthMm":"AA=="})).status==400
            assert (await post("/frame",frame)).status==200
            assert (await post("/frame",frame)).status==400
            assert (await post("/start",dict(query="x"*49,robot="g1"))).status==400
    asyncio.run(check())


@given(st.lists(st.integers(0,2),min_size=64,max_size=64),st.integers(0,2**64-1))
@settings(max_examples=80)
def test_geometry_proposals_preserve_observations_and_exact_boxes(cells, bits):
    cells=np.array(cells).reshape(8,8)
    proposed=np.array(list(f"{bits:064b}")).reshape(8,8)=="1"
    training,verified=completion(cells==1,cells==2,proposed)
    assert np.array_equal(verified,cells==1)
    assert np.array_equal(training[cells==0],proposed[cells==0])
    assert np.array_equal(training[cells!=0],verified[cells!=0])
    rebuilt=np.zeros_like(cells)
    for l,r,b,t in rectangles(cells==2):
        rebuilt[b:t,l:r]+=1
    assert np.array_equal(rebuilt,cells==2)


@pytest.mark.skipif(not GRID.exists(),reason="Prepare the kitchen grid")
def test_partial_scan_footprint_ablation():
    rows=experiment()
    assert len(rows)==8 and all(not r["observedChanged"] for r in rows)
    for r in rows:
        assert r["accepted"]>0
        if r["policy"]=="observed_only":
            assert r["collisions"]==0
        elif r["addedObstacle"]:
            assert r["collisions"]>0

def test_rescan_only_requests_missing_route_sections():
    axis=np.arange(5)*.05+.025
    footprint=np.zeros((5,5),bool)
    footprint[:,2]=True
    free=footprint.copy()
    blocked=np.zeros_like(free)
    assert rescan_regions(footprint,free,blocked,axis,axis)["status"]=="clear"
    free[2:4,2]=False
    assert rescan_regions(footprint,free,blocked,axis,axis)==dict(
        status="rescan",regions=[[.1,.1,.15,.2]])
    blocked[3,2]=True
    assert rescan_regions(footprint,free,blocked,axis,axis)==dict(status="blocked",regions=[])


@given(st.floats(.55, 2.4), st.floats(-.10,.10))
def test_depth_localization_axial_roundtrip(distance, yaw):
    from pipeline.training.vision import DEPTH_SIZE, decode_depth
    pose=dict(eye=[2.02,-.35,.22],look=[math.sin(yaw),math.cos(yaw),0],
              right=[math.cos(yaw),-math.sin(yaw),0],fov=70)
    mm=np.zeros((DEPTH_SIZE,DEPTH_SIZE),dtype="<u2")
    mm[90:102,90:102]=round(distance*1000)
    depth=decode_depth(mm.tobytes())
    xy=localize(pose,[0,0,0],[.46,.46,.08,.08],depth)
    assert xy is not None
    assert np.allclose(xy,[2.02+distance*math.sin(yaw),distance*math.cos(yaw)-.35],atol=.012)


def test_depth_missing_floor_only_or_disconnected_fail_closed():
    from pipeline.training.vision import DEPTH_SIZE, decode_depth
    with pytest.raises(ValueError):
        decode_depth(b"")
    pose=dict(eye=[2.02,1.,.8],look=[0,0,-1],right=[1,0,0],fov=70)
    mm=np.zeros((DEPTH_SIZE,DEPTH_SIZE),dtype="<u2")
    for value in [0,800,65535,300]:
        mm.fill(value)
        assert localize(pose,[0,0,0],[.4,.4,.2,.2],mm) is None
    mm.fill(0)
    mm[95:97,95:97]=600
    assert localize(pose,[0,0,0],[.4,.4,.2,.2],mm) is None
    mm[31:63,79:113]=600
    mm[129:161,79:113]=600
    assert localize(pose,[0,0,0],[.4,.15,.2,.7],mm) is None

def test_aisle_depth_filters_far_cabinet_and_rejects_competing_returns():
    from pipeline.training.vision import DEPTH_SIZE
    pose=dict(eye=[2.02,-.6,.24],look=[0,1,0],right=[1,0,0],fov=70)
    depth=np.full((DEPTH_SIZE,DEPTH_SIZE),3400,dtype="<u2")
    box=[.45,.46,.1,.08]
    assert localize(pose,[0,0,0],box,depth) is None
    depth[89:103,90:102]=1600
    xy=localize(pose,[0,0,0],box,depth)
    assert np.allclose(xy,[2.02,1.])
    depth[89:103,96:102]=2400
    assert localize(pose,[0,0,0],box,depth) is None

@pytest.mark.parametrize("mm", [200,2250,2350,3200])
def test_depth_outside_aisle_rejected(mm):
    from pipeline.training.vision import DEPTH_SIZE
    pose=dict(eye=[2.02,0 if mm!=200 else -.3,.20],look=[0,1,0],right=[1,0,0],fov=70)
    depth=np.full((DEPTH_SIZE,DEPTH_SIZE),mm,dtype="<u2")
    assert localize(pose,[0,0,0],[.46,.46,.08,.08],depth) is None


def test_crop_consensus_requires_separation_and_finite_features():
    from pipeline.training.vision_match import consensus, strong_match
    labels=["item","other","third"]
    features=np.tile([.6,.8],(3,1))
    decision=consensus(labels,np.array([[1.,0,-2],[1.,0,-2],[-.1,0,-2]]),features)
    assert decision.label=="item" and decision.votes==2
    assert strong_match(decision.logit,decision.gap,decision.votes)
    assert np.allclose(decision.feature,[.6,.8])
    for invalid in (np.eye(3),np.zeros((3,3)),np.full((3,3),np.nan),
                    np.tile([-6.,-8.,-8.],(3,1)),np.tile([1.,.90,.91],(3,1))):
        assert consensus(labels,invalid,features) is None
    assert consensus(labels,np.tile([3.,1.,1.],(3,1)),np.zeros((3,2))) is None


def test_marginal_frames_never_initialize_reacquire_or_update_a_goal():
    from dataclasses import replace
    track=Tracker("avocado")
    weak=replace(obs(1.055),score=-4.2,margin=.8,votes=3)
    assert track.update([weak])=="lost"
    assert track.update([obs()])=="confirming"
    assert track.update([weak])=="lost"
    assert track.update([obs()])=="confirming"
    assert track.update([obs()])=="tracking"
    for count in range(1,4):
        assert track.update([weak])=="tracking"
        assert track.weak_frames==count and track.estimate[1]==1.
    assert track.update([weak])=="lost"
    assert track.update([weak])=="lost"
    for unsafe in (replace(weak,xy=np.array([2.02,1.3])),replace(weak,feature=np.array([.8,.6])),
                   replace(weak,label="other"),replace(weak,votes=1),replace(weak,margin=.01)):
        assert track.update([obs()])=="review" and track.lost_sight
        track.confirm_identity()
        assert track.update([obs()])=="confirming"
        assert track.update([obs()])=="tracking" and not track.lost_sight
        assert track.update([unsafe])=="lost"
        assert track.estimate[1]==1.


def test_depth_proposal_rejects_partial_and_separated_objects():
    from pipeline.training.vision import Foreground
    def bounds(x):
        i,j=np.meshgrid(np.arange(64,76),np.array(x))
        return Foreground(i.flatten(),j.flatten(),np.zeros((i.size,2))).bounds()
    assert bounds(range(85,96))==pytest.approx([85/192,64/192,11/192,12/192])
    assert bounds([*range(65,78),*range(91,105)]) is None
    assert bounds(range(0,16)) is None
    assert bounds(range(182,192)) is None


def test_identical_distractor_cannot_steal_a_previously_locked_track():
    tracker=Tracker("avocado")
    tracker.update([obs()])
    tracker.update([obs()])
    assert tracker.update([obs(1.6),obs()])=="ambiguous"
    assert tracker.update([])=="separate"
    for _ in range(5):
        assert tracker.update([obs(1.6)])=="review"
        assert not tracker.locked and tracker.estimate[1]==1.
    assert tracker.update([obs()])=="review"
    tracker.confirm_identity()
    assert tracker.update([obs()])=="confirming"
    assert tracker.update([obs()])=="tracking"
    assert tracker.update([obs(1.6)])=="confirming"


@given(st.floats(.6,1.8),st.floats(.24,.43),st.integers(0,10000))
def test_component_separation_uses_depth_when_pixels_touch(y,gap,seed):
    from pipeline.training.vision import Foreground
    i,j=np.indices((6,10))
    xy=np.stack([2.02+j*.008,y+i*.01+(j>=5)*gap],axis=-1).reshape(-1,2)
    order=np.random.default_rng(seed).permutation(60)
    parts=Foreground((70+i.ravel())[order],(80+j.ravel())[order],xy[order]).components()
    assert len(parts)==2 and all(len(p.xy)==30 for p in parts)
    assert sorted(np.mean(p.xy[:,1]) for p in parts)==pytest.approx([y+.025,y+gap+.025])


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
def test_unclassified_surface_blocks_motion_and_recovery_requires_two_frames():
    from dataclasses import replace
    import torch
    torch.set_num_threads(1)
    run=CameraRun("g1","avocado")
    side=replace(obs(.6,"bottle"),xy=np.array([2.43,.6]))
    for _ in range(4):
        run.advance([side,obs(1.8)],.1)
    assert run.result()["detection"]["label"]=="avocado" and run.trial.elapsed>0
    q=run.trial.w.d.qpos.copy()
    obstacle=replace(side,score=0.,label="",surface=np.array([[2.20,.6],[2.4,.6]]))
    for frame in ([obstacle,obs(1.8)],[obs(1.8),obstacle]):
        run.advance(frame,.1)
        assert run.state=="blocked" and not run.tracker.locked and not run.trial.hold
        assert np.array_equal(q,run.trial.w.d.qpos)
    run.advance([obs(1.8),side],.1)
    assert run.state=="confirming" and np.array_equal(q,run.trial.w.d.qpos)
    run.advance([obs(1.8),side],.1)
    assert run.state=="tracking" and not np.array_equal(q,run.trial.w.d.qpos)


def test_diffusion_cannot_change_measured_space_even_with_a_bad_prior():
    import torch
    from pipeline.training.scan_diffusion import sample
    class AlwaysFree(torch.nn.Module):
        def forward(self,inputs):
            return -torch.ones_like(inputs[:,:1])
    mask=np.indices((80,48)).sum(axis=0)%3
    free,occupied=mask==1,mask==2
    samples=sample(AlwaysFree(),free,occupied,count=3,steps=3)
    assert samples.shape==(3,80,48) and samples.dtype==bool
    assert samples[:,free].all() and not samples[:,occupied].any()
    assert samples[:,mask==0].all()
    with pytest.raises(ValueError):
        sample(AlwaysFree(),free,free)


@pytest.mark.skipif(not GRID.exists(),reason="Prepare the kitchen grid")
def test_masked_twins_have_identical_inputs_but_different_collision_truth(tmp_path):
    import torch
    from pipeline.training.scan_diffusion import train_prior,evaluate
    from pipeline.training.scan_report import comparison,write_report
    torch.set_num_threads(1)
    model,loss=train_prior(steps=3)
    assert len(loss)==3 and np.isfinite(loss).all()
    rows=evaluate(model,tmp_path)
    assert len(rows)==16 and all(r["observedChanged"]==0 for r in rows)
    assert len(list(tmp_path.glob("*/*.xml")))==32
    for row in rows[:8]:
        twin=next(r for r in rows[8:] if r["policy"]==row["policy"] and
                  r["missingPercent"]==row["missingPercent"])
        assert twin["accepted"]==row["accepted"] and twin["collisions"]>=row["collisions"]
    plots=comparison(tmp_path)
    for percentage,case in plots.items():
        assert not case["baseHit"] and case["hit"] and case["obstacle"]
        assert len(case["samples"])==16
        assert case["withoutObstacle"]["fixed_gap"]["status"]=="rescan"
        assert case["withoutObstacle"]["new_view"]["status"]=="clear"
        occupied=case["withObstacle"]
        for mode in ("fixed_gap","new_view","camera_1","camera_2"):
            assert occupied[mode]["status"]=="blocked"
        assert occupied["stale_once"]["status"]=="conflict"
        assert occupied["stale_all"]["status"]=="clear" and case["hit"]
        for mode in ("stale_once","stale_all"):
            assert case["withoutObstacle"][mode]["status"]=="clear"
            assert len(occupied[mode]["eyes"])>=2
        assert case["size"]==("0.55 × 1.00 m" if percentage==25 else "0.55 × 2.00 m")
    write_report(tmp_path)
    assert "/*SCAN_DATA*/" not in (tmp_path/"comparison.html").read_text()


@given(st.lists(st.integers(0,2),min_size=25,max_size=25),st.integers(0,2**25-1))
def test_rescan_only_adds_measurements_inside_the_requested_patch(cells,bits):
    from pipeline.training.rescan import integrate,request_patch
    cells=np.array(cells).reshape(5,5)
    route=np.array(list(f"{bits:025b}")).reshape(5,5)=="1"
    free,blocked=cells==1,cells==2
    patch=request_patch(route,free,blocked)
    assert not (patch&~route).any() and not (patch&(free|blocked)).any()
    if (route&blocked).any():
        assert not patch.any()
    updated,walls=integrate(free,blocked,patch,np.ones_like(free),np.zeros_like(free))
    assert np.array_equal(updated,free|patch) and np.array_equal(walls,blocked)
    if patch.any():
        with pytest.raises(ValueError):
            integrate(free,blocked,patch,patch,patch)


@pytest.mark.skipif(not GRID.exists(),reason="Prepare the kitchen grid")
def test_ideal_rescan_and_interrupted_scan_against_withheld_geometry():
    from pipeline.training.rescan import experiment as rescan
    rows=rescan()
    assert len(rows)==8 and all(row["collisions"]==0 for row in rows)
    for mode,accepted in [("full_patch",100),("missing_strip",34)]:
        assert sum(row["accepted"] for row in rows if row["mode"]==mode)==accepted


@given(st.integers(200,3400),st.integers(0,191),st.integers(0,191),st.integers(0,65535))
def test_clearance_requires_a_real_return_behind_each_obstacle_ray(mm,i,j,new):
    from dataclasses import replace
    from pipeline.training.vision import Clearance
    check=Clearance()
    depth=np.full((192,192),mm,dtype=np.uint16)
    pixels=(np.array([i,i]),np.array([j,(j+1)%192]))
    blocker=replace(obs(.6,"bottle"),surface=np.array([[2.15,.6],[2.06,.6]]),pixels=pixels)
    check.remember(depth,[blocker])
    assert not check.clear(None)
    depth.fill(mm+100)
    depth[i,j]=new
    assert check.clear(depth)==(mm+15<new<=5000)
    depth[i,j]=mm+16
    assert check.clear(depth)
    # A rejected, interrupted clearance cannot erase the remembered surface.
    depth[i,j]=0
    assert not check.clear(depth)


@pytest.mark.parametrize("invalid",[0,99,5001,65535])
def test_depth_hole_is_relevant_only_on_the_visible_path(invalid):
    from pipeline.training.vision import missing_path_depth
    pose=dict(eye=[2.02,.5,.85],look=[0,0,-1],right=[1,0,0],fov=70)
    image=np.full((192,192),850,dtype=np.uint16)
    image[95,8]=invalid
    assert not missing_path_depth(image,pose,[0,0,0],-.6,.5)
    image[95,95]=invalid
    assert missing_path_depth(image,pose,[0,0,0],-.6,.5)
    assert missing_path_depth(image,pose,[0,0,0],.5,-.6)
    assert not missing_path_depth(image,pose,[0,0,0],-.6,.01)


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
def test_stale_and_intermittent_depth_cannot_clear_an_obstruction():
    from dataclasses import replace
    import torch
    torch.set_num_threads(1)
    run=CameraRun("g1","avocado")
    good=np.full((192,192),1800,dtype=np.uint16)
    for _ in range(3):
        run.advance([obs(1.8)],.1,good)
    before=run.trial.w.d.qpos.copy()
    blocked=good.copy()
    blocked[80,100]=1250
    obstacle=replace(obs(.55,"bottle"),surface=np.array([[2.15,.55]]),
                     pixels=(np.array([80]),np.array([100])))
    run.advance([obs(1.8),obstacle],.1,blocked)
    assert run.state=="blocked"
    held_pose=run.pose.copy()
    for depth,age,state in ((good,.1,"confirming"),(good,1.02,"stale"),(blocked,.1,"unverified"),
                            (good,.1,"review"),(good,.1,"confirming"),(None,.1,"unverified"),
                            (good,.1,"review"),(good,.1,"confirming")):
        run.advance([obs(1.8)],age,depth)
        assert run.state==state and not run.trial.hold
        assert run.pose==held_pose and run.clearance_pose is None
        if state=="review":
            run.tracker.confirm_identity()
        assert np.array_equal(before,run.trial.w.d.qpos) and run.credit==0
    run.advance([obs(1.8)],.1,good)
    assert run.state=="confirming" and run.clearance_pose==held_pose and run.pose["fov"]!=held_pose["fov"]
    assert np.array_equal(before,run.trial.w.d.qpos) and run.clearance.ranges.any()
    run.advance([obs(1.8)],.1,good)
    assert run.state=="tracking" and not np.array_equal(before,run.trial.w.d.qpos)
    assert not run.clearance.ranges.any()


@given(st.integers(1,7),st.integers(0,2**32-1))
def test_silhouettes_separate_nearby_floor_objects_without_order_assumptions(gap,seed):
    from pipeline.training.vision import Foreground
    rows,cols=np.indices((8,12))
    cols[:,6:]+=gap
    order=np.random.default_rng(seed).permutation(rows.size)
    r,c=rows.ravel()[order],cols.ravel()[order]
    cloud=Foreground(r+40,c+70,np.column_stack((2.+c*.004,1.+r*.004)))
    parts=cloud.components()
    assert len(parts)==2 and all(len(part.xy)==48 for part in parts)
    assert sorted(int(p.cols.min()) for p in parts)==[70,76+gap]


def test_visual_reference_needs_both_shape_and_color_and_two_views():
    from pipeline.training.vision_match import Appearance,Example,EXAMPLE_LABEL
    a=np.array([1.,0.])
    b=np.array([0.,1.])
    signature=Appearance(np.stack([a,a,a]),a)
    example=Example(signature)
    assert Example().identify(signature)==("Candidate",None)
    assert example.identify(Appearance(np.stack([a,b,a]),a))[0]==EXAMPLE_LABEL
    assert example.identify(Appearance(np.stack([a,a,a]),b))[0]=="Other object"
    assert example.identify(Appearance(np.stack([b,a,b]),a))[0]=="Other object"


@given(st.floats(.745,.775))
def test_refresh_uses_original_and_recent_appearance_and_preserves_old_examples(shape):
    from pipeline.training.vision_match import Appearance, Example, EXAMPLE_LABEL, OTHER_LABEL

    def appearance(similarity, color):
        feature=np.array([similarity,np.sqrt(1-similarity**2)])
        return Appearance(np.tile(feature,(3,1)),color,color)

    color=np.array([1.,0.])
    original=appearance(1.,color)
    latest=appearance(.84,color)
    changed=appearance(shape,color)
    wrong_color=appearance(shape,color[::-1])
    example=Example(original)
    assert example.identify(latest)[0]==EXAMPLE_LABEL and example.identify(changed)[0]==OTHER_LABEL
    assert example.supports_recovery(latest,changed)
    assert not example.supports_recovery(latest,wrong_color)
    updated=example.with_recovery(changed)
    independently_unfamiliar=appearance(.70,color)
    assert updated.identify(original)[0]==updated.identify(changed)[0]==EXAMPLE_LABEL
    assert not updated.supports_recovery(changed,independently_unfamiliar)


@pytest.mark.parametrize("registered",[True,False])
def test_refresh_approval_needs_two_fresh_registered_observations(registered):
    from dataclasses import replace
    from pipeline.training.vision_match import EXAMPLE_LABEL, OTHER_LABEL

    tracker=Tracker(EXAMPLE_LABEL)
    previous=obs(1.4,EXAMPLE_LABEL)
    tracker.record_match(previous,[previous],())
    tracker.anchor=previous.feature
    tracker.lost_sight=tracker.identity_uncertain=True
    candidate=obs(1.42,OTHER_LABEL)
    assert not tracker.offer_recovery(obs(1.6,OTHER_LABEL))
    assert tracker.offer_recovery(candidate) and tracker.recovery_review and tracker.estimate is None
    tracker.confirm_identity()
    fresh=replace(candidate,label=EXAMPLE_LABEL)
    assert tracker.update([fresh],corroborated=True)=="confirming"
    assert not tracker.locked and tracker.estimate is None
    state=tracker.update([fresh],corroborated=registered)
    assert tracker.locked==registered
    assert (state=="tracking")==registered
    assert tracker.approved is None


@given(st.floats(.9,1.3),st.floats(.15,.45),st.integers(1,8),st.booleans(),st.booleans())
def test_isolated_live_review_requires_registered_depth_at_every_stage(y,shift,gap,second,example):
    from pipeline.training.vision_match import EXAMPLE_LABEL

    label=EXAMPLE_LABEL if example else "avocado"
    tracker=Tracker(label)
    original,returned=obs(y,label),obs(y+shift,label)

    def observe(candidate, corroborated=True):
        return tracker.update([candidate],corroborated=corroborated,require_review_geometry=True)

    assert observe(original)=="confirming"
    assert observe(original)=="tracking"
    tracker.interrupt()
    for _ in range(gap):
        assert observe(returned,False)=="unverified"
        with pytest.raises(ValueError):
            tracker.confirm_identity()
    assert observe(returned)=="review"
    tracker.confirm_identity()
    if second:
        assert observe(returned)=="confirming"
    assert observe(returned,False)=="unverified"
    assert tracker.pending is None and tracker.approved is None
    assert not tracker.locked and np.array_equal(tracker.estimate,original.xy)
    for _ in range(3):
        assert observe(returned)=="review"
    tracker.confirm_identity()
    assert observe(returned)=="confirming"
    assert observe(returned)=="tracking"
    assert np.array_equal(tracker.estimate,returned.xy)


@pytest.mark.parametrize("taught",[True,False])
def test_taught_instance_takes_priority_over_named_match_with_one_crop_encoding(monkeypatch,taught):
    from PIL import Image
    from pipeline.training import vision
    from pipeline.training.vision_match import Appearance, Example, EXAMPLE_LABEL, Match, TaskRecognition

    a,b=np.eye(2)
    anchor=Appearance(np.tile(a,(3,1)),a)
    visible=anchor if taught else Appearance(np.tile(b,(3,1)),b)
    part_marker=object()
    operations=[]
    class Matcher:
        def encode(self,image,box):
            operations.append("encode")
            return part_marker
        def appearance(self,image,box,rows,cols,side,*,encoded):
            assert encoded is part_marker
            operations.append("visual")
            return visible
        def classify(self,image,box,prompts,*,encoded):
            assert encoded is part_marker and prompts[0]==["water bottle"]
            operations.append("named")
            return Match("water bottle",1.,.7,3,b)

    rows,cols=np.indices((8,8)).reshape(2,-1)+50
    xy=np.column_stack((2.+rows*.001,1.+cols*.001))
    monkeypatch.setattr(vision,"foreground",lambda *args:vision.Foreground(rows,cols,xy))
    detector=vision.Detector.__new__(vision.Detector)
    detector.matcher=Matcher()
    prompts=TaskRecognition({EXAMPLE_LABEL:Example(anchor)},"water bottle",(["water bottle"],None))
    [detection]=detector.infer_color(Image.new("RGB",(512,512)),None,{},prompts)
    assert detection.label==(EXAMPLE_LABEL if taught else "water bottle")
    assert operations==(["encode","visual"] if taught else ["encode","visual","named"])


def test_a_surface_matching_both_taught_appearances_never_authorizes_motion():
    from pipeline.training.vision_match import Appearance, Example, TaskRecognition, EXAMPLE_LABELS, AMBIGUOUS_EXAMPLE

    signature=Appearance(np.tile([1.,0.],(3,1)),np.array([1.,0.]))
    examples={label:Example(signature) for label in EXAMPLE_LABELS}
    for label in EXAMPLE_LABELS:
        prompts=TaskRecognition(examples,label,None)
        assert prompts.identify(signature)==(AMBIGUOUS_EXAMPLE,None)
        tracker=Tracker(label)
        tracker.update([obs(1.0,label)])
        assert tracker.update([obs(1.0,label)])=="tracking"
        assert tracker.update([obs(1.0,label),obs(1.5,AMBIGUOUS_EXAMPLE)],corroborated=True)=="ambiguous"
        assert not tracker.locked and tracker.identity_uncertain
        assert tracker.update([obs(1.0,label)],corroborated=True)=="review"


def test_teaching_api_cannot_move_from_preview_or_reuse_a_choice(monkeypatch,tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from pipeline.training.vision_match import Appearance,EXAMPLE_LABEL
    now=[100.]
    monkeypatch.setattr(vision_api,"time",SimpleNamespace(monotonic=lambda:now[0]))
    advanced=[]
    extra_surface=[]
    isolated=[False]
    class FakeDetector:
        matcher=True
        def infer_color(self,color,depth,pose,prompts):
            out=[]
            for i in (1,0):
                vec=np.eye(2)[i]
                sample=Appearance(np.tile(vec,(3,1)),vec)
                name,score=prompts.identify(sample)
                out.append(replace(obs(1+i*.7,name),feature=vec,box=[.2+.5*i,.3,.1,.1],
                                   appearance=sample,similarity=score))
            return (out[:1] if isolated[0] else out)+extra_surface
    class FakeRun:
        pose={}
        def __init__(self,robot,query,project,*,task=None):
            assert callable(project)
            self.tracker=Tracker(query)
            self.inactive_tracks={}
            self.state="searching"
        def result(self):
            return dict(state=self.state,locked=self.tracker.locked)
        def advance(self,observed,age,depth,*,blank=False,side_views=(),color=None,deadline=None):
            assert deadline==pytest.approx(now[0]-age+MAX_AGE)
            advanced.append(observed)
            self.state=self.tracker.update(observed)
    monkeypatch.setattr(vision_api,"ASSETS",tmp_path)
    monkeypatch.setattr(vision_api,"CameraRun",FakeRun)
    monkeypatch.setattr(vision_api,"Detector",FakeDetector)
    (tmp_path/"siglip2").mkdir()
    (tmp_path/"siglip2/model.safetensors").touch()
    async def check():
        async with TestClient(TestServer(vision_api.app())) as client:
            async def post(route,expected=200,**data):
                r=await client.post(vision_api.PREFIX+route,json=data)
                assert r.status==expected
                return await r.json()
            async def frame(response):
                return await post("/frame",ticket=response["ticket"],jpeg=camera_jpeg(),
                                  depthMm=base64.b64encode(bytes(192*192*2)).decode())
            start=dict(mode="example",robot="g1")
            await post("/start",400,**start,query="injected")
            first=await post("/start",**start)
            now[0]+=1.5
            stale=await frame(first)
            assert stale["state"]=="scanning" and stale["choices"]==[]
            preview=await frame(stale)
            assert preview["state"]=="choosing" and len(preview["choices"])==2
            assert not advanced and not preview["locked"]
            for index in (-1,2,False,1.0,"0"):
                await post("/choose",400,index=index,ticket=preview["ticket"])
            await post("/choose",400,index=0,ticket=stale["ticket"])
            await post("/choose",400,index=0,ticket=preview["ticket"],label="forged")
            now[0]+=2.
            args=dict(index=1,ticket=preview["ticket"])
            chosen=await post("/choose",**args)
            assert not advanced and not chosen["locked"]
            await post("/choose",400,**args)
            confirm=await frame(chosen)
            assert confirm["state"]=="confirming"
            assert advanced[0][0].label==EXAMPLE_LABEL and advanced[0][1].label=="Other object"
            tracking=await frame(confirm)
            assert tracking["locked"]
            await post("/resolve",400,ticket=tracking["ticket"])
            extra_surface.append(obs(1.,EXAMPLE_LABEL))
            duplicate=await frame(tracking)
            assert duplicate["state"]=="ambiguous"
            extra_surface.clear()
            isolated[0]=True
            review=await frame(duplicate)
            assert review["state"]=="review" and not review["locked"]
            await post("/resolve",400,ticket=duplicate["ticket"])
            await post("/resolve",400,ticket=review["ticket"],xy=[2.,1.])
            frozen=len(advanced)
            now[0]+=1.5
            await post("/dismiss",400,ticket=review["ticket"],approve=True)
            dismissed=await post("/dismiss",ticket=review["ticket"])
            assert not dismissed["locked"] and len(advanced)==frozen
            await post("/resolve",400,ticket=review["ticket"])
            await post("/dismiss",400,ticket=review["ticket"])
            await post("/resolve",400,ticket=dismissed["ticket"])
            review=await frame(dismissed)
            assert review["state"]=="review" and not review["locked"]
            frozen=len(advanced)
            now[0]+=1.5
            resolved=await post("/resolve",ticket=review["ticket"])
            assert not resolved["locked"] and len(advanced)==frozen
            await post("/resolve",400,ticket=review["ticket"])
            confirm=await frame(resolved)
            assert confirm["state"]=="confirming" and not confirm["locked"]
            tracking=await frame(confirm)
            assert tracking["locked"]
            extra_surface.append(obs(1.,EXAMPLE_LABEL))
            duplicate=await frame(tracking)
            extra_surface.clear()
            expired=await frame(duplicate)
            now[0]+=61.
            await post("/resolve",400,ticket=expired["ticket"])
            await post("/dismiss",400,ticket=expired["ticket"])
            isolated[0]=False
            # A new paired run must never inherit a previous example or lock.
            pair=dict(mode="pair",robot="g1")
            initial=await frame(await post("/start",**pair))
            assert initial["views"]==0
            turning=await post("/choose",index=0,ticket=initial["ticket"])
            assert turning["state"]=="turning" and turning["views"]==1
            frozen=len(advanced)
            await post("/angle",400,action="capture",ticket=initial["ticket"])
            await post("/angle",400,action="capture",ticket=turning["ticket"],yaw=180)
            now[0]+=3.
            capture=await post("/angle",action="capture",ticket=turning["ticket"])
            now[0]+=1.5
            retry=await frame(capture)
            assert retry["state"]=="retry" and not retry["choices"]
            extra_surface.append(obs(1.02,""))
            crowded=await frame(await post("/angle",action="capture",ticket=retry["ticket"]))
            assert crowded["state"]=="retry" and crowded["choices"]==[]
            extra_surface.clear()
            preview=await frame(await post("/angle",action="capture",ticket=crowded["ticket"]))
            adjust=await post("/angle",action="adjust",ticket=preview["ticket"])
            assert adjust["state"]=="turning" and adjust["choices"]==[]
            await post("/choose",400,index=0,ticket=preview["ticket"])
            view=await frame(await post("/angle",action="capture",ticket=adjust["ticket"]))
            assert view["state"]=="choosing" and len(view["choices"])==1
            await post("/choose",400,index=1,ticket=view["ticket"])
            second=await post("/choose",index=0,ticket=view["ticket"])
            assert second["views"]==2 and len(advanced)==frozen and not second["locked"]
            await post("/angle",400,action="skip",ticket=second["ticket"])
            await post("/choose",400,index=0,ticket=view["ticket"])
            confirm=await frame(second)
            assert confirm["state"]=="confirming" and not confirm["locked"]
            assert (await frame(confirm))["locked"]
            preview=await frame(await post("/start",**pair))
            turning=await post("/choose",index=0,ticket=preview["ticket"])
            skipped=await post("/angle",action="skip",ticket=turning["ticket"])
            assert skipped["views"]==1 and (await frame(skipped))["state"]=="confirming"
            fresh=await frame(await post("/start",**start))
            assert fresh["state"]=="choosing" and not fresh["locked"]
            now[0]+=61.
            await post("/choose",400,index=0,ticket=fresh["ticket"])
            distance=dict(mode="distance",robot="g1")
            await post("/start",400,**distance,position=1.15)
            preview=await frame(await post("/start",**distance))
            turning=await post("/choose",index=0,ticket=preview["ticket"])
            assert turning["state"]=="turning" and turning["views"]==1
            frozen=len(advanced)
            await post("/angle",400,action="capture",ticket=turning["ticket"],position=.35)
            capture=await post("/angle",action="capture",ticket=turning["ticket"])
            retry=await frame(capture)
            assert retry["state"]=="retry" and retry["choices"]==[] and len(advanced)==frozen
            two=dict(robot="g1",task="Approach the selected object, then approach the second selected object.")
            monkeypatch.setattr(vision_api,"Kitchen",lambda _:None)
            monkeypatch.setattr(vision_api,"camera_target_ranges",lambda task,*_:{name:(.1,2.) for name in task.names})
            monkeypatch.setattr(vision_api,"registered_teaching_choices",lambda items,*_,**__:sorted(items,key=lambda o:o.box[0]))
            await post("/start",400,**two,mode="pair")
            preview=await frame(await post("/start",**two))
            assert preview["teachingTarget"]==EXAMPLE_LABEL and len(preview["choices"])==2
            now[0]+=59.
            other=await post("/choose",index=0,ticket=preview["ticket"])
            assert other["views"]==1 and len(other["choices"])==1 and other["teachingTarget"]=="Second selected object"
            await post("/choose",400,index=0,ticket=preview["ticket"])
            now[0]+=2.
            await post("/choose",400,index=0,ticket=other["ticket"])
            preview=await frame(await post("/start",**two))
            other=await post("/choose",index=0,ticket=preview["ticket"])
            selected=await post("/choose",index=0,ticket=other["ticket"])
            assert selected["views"]==2 and selected["teachingTarget"] is None and len(advanced)==frozen
            preview=await frame(await post("/start",**two))
            other=await post("/choose",index=0,ticket=preview["ticket"])
            assert other["canDeferSecond"]
            await post("/defer",400,ticket=preview["ticket"])
            await post("/rescan",400,ticket=other["ticket"])
            deferred=await post("/defer",ticket=other["ticket"])
            assert deferred["secondDeferred"] and not deferred["canDeferSecond"]
            assert deferred["views"]==1 and not deferred["locked"] and len(advanced)==frozen
            await post("/defer",400,ticket=deferred["ticket"])
            await post("/choose",400,index=0,ticket=other["ticket"])
    asyncio.run(check())


@given(st.floats(.01,.21),st.floats(.23,.45),st.sampled_from((-1.,1.)),st.floats(.832,.999))
def test_deferred_choice_rejects_the_first_object_and_off_aisle_candidates(inside,outside,sign,shape):
    from dataclasses import replace
    from types import SimpleNamespace
    from pipeline.training.vision_match import Appearance,Example,OTHER_LABEL

    first,novel=[Appearance(np.tile(vec,(3,1)),vec) for vec in np.eye(2)]
    turned=Appearance(np.tile([shape,np.sqrt(1-shape*shape)],(3,1)),novel.colors)
    example=Example(first)
    assert example.identify(turned)[0]==OTHER_LABEL
    original=replace(obs(1.80),appearance=first,box=[.1,.3,.1,.1])
    different_view=replace(obs(1.15),appearance=turned,box=[.6,.3,.1,.1],xy=np.array([2.02,1.15]))
    allowed=replace(obs(1.45),appearance=novel,box=[.4,.3,.1,.1],xy=np.array([2.02+sign*inside,1.45]))
    outside_aisle=replace(obs(1.2),appearance=novel,box=[.8,.3,.1,.1],xy=np.array([2.02+sign*outside,1.2]))
    views=tuple(SimpleNamespace(depth=side) for side in ("left","right"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vision_api,"registered_side_parts",lambda observations,views: [None]*len(observations))
        patch.setattr(vision_api,"registered_silhouette_points",lambda *_:(np.zeros((4,3)),)*3)
        visible=vision_api.registered_teaching_choices([original,different_view,outside_aisle,allowed],views,"center",{},
                                                       require_pair=False)
        choices, preceding=vision_api.deferred_teaching_choices(visible,example,first,None)
        assert len(choices)==1 and choices[0] is allowed
        assert preceding is None


@given(st.floats(.01,.11),st.floats(.93,1.17))
def test_deferred_rotation_reserves_nearby_similar_views(displacement,angle):
    from dataclasses import replace
    from pipeline.training.vision_match import Appearance,Example

    def appearance(direction,colors):
        return Appearance(np.tile([np.cos(direction),np.sin(direction)],(3,1)),np.array(colors))

    reference=appearance(0.,[1.,0.])
    known=replace(obs(1.25),appearance=appearance(.54,[0.,1.]),xy=np.array([2.02,1.25]))
    changed=replace(obs(1.25+displacement),appearance=appearance(angle,[0.,1.]),
                    xy=np.array([2.02,1.25+displacement]))
    example=Example(reference)
    assert not example.may_be_same_object(changed.appearance,reference)
    choices, preceding=vision_api.deferred_teaching_choices([known],example,reference,None)
    assert not choices and preceding[1] is known.appearance
    empty, retained=vision_api.deferred_teaching_choices([],example,reference,preceding)
    assert not empty and retained is preceding
    choices, updated=vision_api.deferred_teaching_choices([changed],example,reference,preceding)
    assert not choices and updated[1] is changed.appearance

    far=replace(changed,xy=np.array([2.02,1.65]))
    choices, unchanged=vision_api.deferred_teaching_choices([far],example,reference,preceding)
    assert len(choices)==1 and choices[0] is far and unchanged is preceding


@given(st.floats(.781,.829),st.floats(-.009,.009),st.floats(1.55,2.1))
def test_deferred_similar_shape_and_registered_heights_reserve_a_relocated_object(shape,nudge,y):
    from dataclasses import replace
    from pipeline.training.vision_match import Appearance,Example,OTHER_LABEL

    original=Appearance(np.tile([1.,0.],(3,1)),np.array([1.,0.]),depth_heights=(.24,.29,.35))
    turned=Appearance(np.tile([shape,np.sqrt(1-shape*shape)],(3,1)),np.array([0.,1.]),
                      depth_heights=(.24+nudge,.29+nudge,.35+nudge))
    example=Example(original)
    assert example.identify(turned)[0]==OTHER_LABEL
    item=replace(obs(y),appearance=turned,xy=np.array([2.02,y]))
    prior=(np.array([2.02,1.05]),original)
    choices, reserved=vision_api.deferred_teaching_choices([item],example,original,prior)
    assert not choices and reserved[1] is turned
    # A distinctly taller object or a missing measurement supplies no veto.
    for heights in ((.24+nudge,.29+nudge,.377),None):
        candidate=replace(item,appearance=replace(turned,depth_heights=heights))
        choices, reserved=vision_api.deferred_teaching_choices([candidate],example,original,prior)
        assert len(choices)==1 and choices[0] is candidate and reserved is prior


@given(st.permutations((0,1,2)),st.floats(.781,.829),st.floats(-.009,.009))
def test_late_teaching_filters_lookalikes_without_removing_a_distinct_candidate(order,shape,height_shift):
    from dataclasses import replace
    from pipeline.training.vision_match import Appearance

    reference=Appearance(np.tile([1.,0.,0.],(3,1)),np.array([1.,0.]),depth_heights=(.27,.31,.35))
    peer=Appearance(np.tile([shape,np.sqrt(1-shape*shape),0.],(3,1)),np.array([0.,1.]),
                    depth_heights=(.27+height_shift,.31+height_shift,.35+height_shift))
    distinct=Appearance(np.tile([0.,0.,1.],(3,1)),np.array([1.,0.]),depth_heights=(.11,.13,.16))
    items=[replace(obs(1.2+.25*i),appearance=appearance) for i,appearance in enumerate((reference,peer,distinct))]
    items[1].xy[0]=2.35  # The peer can still look identical while it sits outside the aisle.
    scene=[items[i] for i in order]
    candidates=[item for item in scene if item is not items[1]]
    raw=[replace(item,appearance=replace(item.appearance,depth_heights=None)) for item in scene]
    (selected,)=vision_api.unambiguous_teaching_choices(candidates,scene,raw)
    assert selected is items[2]
    assert not vision_api.unambiguous_teaching_choices([items[0]],scene,raw)
    raw_peer=replace(items[1],appearance=replace(peer,views=reference.views,depth_heights=None))
    (selected,)=vision_api.unambiguous_teaching_choices(candidates,candidates,[*raw,raw_peer])
    assert selected is items[2]
    (isolated,)=vision_api.unambiguous_teaching_choices([items[0]],candidates,[])
    assert isolated is items[0]


@given(st.floats(1.85,2.20),st.floats(.7,1.95),st.floats(-np.pi,np.pi))
def test_teaching_height_profile_uses_only_registered_depth_above_the_room_floor(x,y,yaw):
    from dataclasses import replace
    from types import SimpleNamespace
    from pipeline.training.vision_match import Appearance

    plane=np.array([.04,-.03,.02])
    coordinate=np.linspace(-.08,.08,32)
    height=np.linspace(.07,.3,len(coordinate))
    xy=np.column_stack([x+coordinate*np.cos(yaw),y+coordinate*np.sin(yaw)])
    points=np.column_stack([xy,height+xy@plane[:2]+plane[2]])
    sample=Appearance(np.tile([1.,0.],(3,1)),np.array([1.,0.]))
    item=replace(obs(y),appearance=sample)
    views=tuple(SimpleNamespace(depth=None) for _ in range(2))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vision_api,"layout",lambda:{"plane":plane})
        patch.setattr(vision_api,"registered_side_parts",lambda *_:[(None,None)])
        patch.setattr(vision_api,"registered_silhouette_points",lambda *_:(points,points,points))
        (registered,)=vision_api.registered_teaching_choices([item],views,None,{},require_pair=False)
        assert registered.appearance.depth_heights == pytest.approx(np.quantile(np.tile(height,3),[.80,.90,.98]))
        assert item.appearance.depth_heights is None
        patch.setattr(vision_api,"registered_silhouette_points",lambda *_:())
        assert not vision_api.registered_teaching_choices([item],views,None,{},require_pair=False)


@given(st.booleans(),st.floats(.121,.60),st.sampled_from((-1.,1.)))
def test_late_preview_cannot_lock_onto_a_displaced_match(prior_confirmation,displacement,direction):
    from dataclasses import replace
    from pipeline.training.vision_match import SECOND_EXAMPLE_LABEL

    track=Tracker(SECOND_EXAMPLE_LABEL)
    track.selection=obs(1.20,SECOND_EXAMPLE_LABEL)
    track.anchor=track.selection.feature.copy()
    track.estimate=track.selection.xy.copy()
    if prior_confirmation:
        assert track.update([track.selection],corroborated=True)=="confirming"
    changed=replace(track.selection,xy=track.selection.xy+np.array([0.,direction*displacement]))
    assert track.update([changed],corroborated=True)=="selection_changed"
    assert not track.locked and track.pending is None and track.last_position is None
    assert track.selection is not None


@given(st.floats(-.10,.10),st.sampled_from((.50,1.60)))
def test_late_preview_requires_two_registered_observations_of_the_selected_bounds(jitter,scale):
    from dataclasses import replace
    from pipeline.training.vision_match import SECOND_EXAMPLE_LABEL

    track=Tracker(SECOND_EXAMPLE_LABEL)
    track.selection=obs(1.20,SECOND_EXAMPLE_LABEL)
    track.anchor=track.selection.feature.copy()
    selected=track.selection
    close=replace(selected,xy=selected.xy+np.array([0.,jitter]))
    resized=replace(close,box=[*close.box[:2],*(extent*scale for extent in close.box[2:])])
    assert track.update([resized],corroborated=True)=="selection_changed"
    assert track.update([selected,close],corroborated=True)=="selection_changed"
    assert track.update([selected],corroborated=True)=="confirming"
    assert track.update([selected],corroborated=False)=="unverified"
    assert track.update([selected],corroborated=True)=="confirming"
    assert track.update([close],corroborated=True)=="tracking"
    assert track.locked and track.selection is None


@given(st.floats(.25,.95),st.sampled_from((-1.,1.)),st.floats(-.10,.10))
def test_distance_example_requires_unique_registered_object_away_from_the_first_position(change,sign,lateral):
    from types import SimpleNamespace
    from pipeline.training.vision_api import second_distance_candidate

    origin=np.array([2.02,1.05])
    candidate=obs(1.05+sign*change,"candidate")
    candidate.xy[0]=origin[0]+lateral
    bystander=obs(1.05+sign*change,"bystander")
    bystander.xy[0]=origin[0]+.36
    duplicate=obs(1.05+sign*change,"duplicate")
    duplicate.xy[0]=origin[0]-.11
    views=tuple(SimpleNamespace(depth=side) for side in ("left","right"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vision_api,"registered_side_parts",lambda observations,views: ["parts"]*len(observations))
        def check_surface(selected, parts, depths, pose):
            assert selected is candidate and parts=="parts" and depths==("center","left","right")
            return True
        patch.setattr(vision_api,"has_consistent_silhouettes",check_surface)
        assert second_distance_candidate([bystander,candidate],origin,views,"center",{}) is candidate
        for extra in (obs(1.05,"original still visible"),duplicate):
            assert second_distance_candidate([candidate,bystander,extra],origin,views,"center",{}) is None
        patch.setattr(vision_api,"has_consistent_silhouettes",lambda *_:False)
        assert second_distance_candidate([candidate],origin,views,"center",{}) is None


def test_disconnected_lamp_detail_inside_the_same_depth_group_is_one_choice():
    from pipeline.training.vision import Foreground
    mask=np.ones((13,14),bool)
    mask[2:-2,2:-2]=False
    mask[4:8,5:9]=True
    i,j=np.where(mask)
    cloud=Foreground(i+50,j+60,np.column_stack((2.+.004*j,1.+.003*i)))
    (item,)=cloud.components()
    assert len(item.xy)==int(mask.sum())


@given(st.integers(100,230),st.integers(30,90),st.integers(15,70))
def test_chromaticity_tolerates_uniform_exposure_but_rejects_channel_swaps(r,g,b):
    from pipeline.training.vision_match import chromaticity
    pixels=np.tile([r,g,b],(25,1))
    reference=chromaticity(pixels)
    assert reference@chromaticity(pixels*.55)==pytest.approx(1.,abs=1e-5)
    if r>=g*1.5:
        assert reference@chromaticity(pixels[:,[1,0,2]])<.65
    assert chromaticity(np.zeros((30,3))) is None


def test_clipped_and_dark_objects_do_not_enroll_or_match():
    from PIL import Image
    from pipeline.training.vision_match import Appearance,Example,foreground_colors,EXAMPLE_LABEL
    rows,cols=np.indices((16,16))
    def sample(rgb):
        image=Image.new("RGB",(64,64),rgb)
        return Appearance(np.tile([1.,0.],(3,1)),*foreground_colors(image,rows.ravel(),cols.ravel(),16))
    bright=sample((224,176,32))
    dim=sample((112,88,16))
    green=sample((30,185,35))
    assert bright.colors@dim.colors==0
    assert Example(bright).identify(dim)[0]==EXAMPLE_LABEL
    assert Example(bright).identify(green)[0]=="Other object"
    for invalid in [sample((255,254,28)),sample((12,12,1))]:
        assert not invalid.usable and Example().identify(invalid)[0]=="Poor lighting"
        assert Example(bright).identify(invalid)[0]=="Poor lighting"
        assert Example(invalid).identify(bright)[0]=="Poor lighting"


def test_exposure_route_needs_stronger_semantic_evidence():
    from pipeline.training.vision_match import Appearance,Example
    color=np.array([1.,0.])
    original=Appearance(np.tile([1.,0.],(3,1)),color,color)
    altered=Appearance(np.tile([.8,.6],(3,1)),color[::-1],color)
    assert Example(original).identify(altered)[0]=="Other object"

def test_confirmed_views_cannot_mix_shape_and_color_or_adopt_a_third_reference():
    from pipeline.training.vision_match import Appearance, Example, EXAMPLE_LABEL
    def view(degrees, color):
        angle=np.deg2rad(degrees)
        return Appearance(np.tile([np.cos(angle),np.sin(angle)],(3,1)),np.eye(2)[color])
    original, rear = view(0,0), view(32,1)
    pair=Example(original).with_angle(rear)
    assert pair.identify(original)[0]==pair.identify(rear)[0]==EXAMPLE_LABEL
    # Near the first in shape but only the second in color.
    assert pair.identify(view(-20,1))[0]=="Other object"
    with pytest.raises(ValueError):
        pair.with_angle(original)
    with pytest.raises(ValueError):
        Example(original).with_angle(view(90,1))
    with pytest.raises(ValueError):
        Example().with_angle(original)


@given(st.floats(.15,.85),st.lists(st.integers(0,4),min_size=1,max_size=40))
def test_no_sequence_of_unconfirmed_survivors_can_take_over(gap, sequence):
    from dataclasses import replace
    track=Tracker("avocado")
    track.update([obs()])
    track.update([obs()])
    twin=obs(1.+gap)
    assert track.update([twin,obs()])=="ambiguous"
    for index in sequence:
        scene=[[],[obs()],[twin],[obs(),twin],[replace(obs(),label="unknown")]][index]
        assert track.update(scene) in ("review","separate","ambiguous")
        assert not track.locked and not track.pending and track.estimate[1]==1.
    assert track.update([obs()])=="review"
    track.confirm_identity()
    assert track.update([obs()])=="confirming"
    assert track.update([obs()])=="tracking"


@given(st.floats(.25,.8),st.floats(-.11,.11),st.booleans(),st.booleans())
def test_lone_match_at_a_witnessed_twin_position_cannot_be_reviewed(gap,jitter,reverse,interrupt):
    from pipeline.training.vision_match import EXAMPLE_LABEL

    track=Tracker(EXAMPLE_LABEL)
    original=obs(1.,EXAMPLE_LABEL)
    twin=obs(1.+gap,EXAMPLE_LABEL)
    assert track.update([original])=="confirming"
    assert track.update([original])=="tracking"
    pair=[twin,original] if reverse else [original,twin]
    assert track.update(pair)=="ambiguous"
    if interrupt:
        track.interrupt()
    else:
        track.update([])
    remaining=obs(1.+gap+jitter,EXAMPLE_LABEL)
    assert track.update([remaining])=="separate"
    assert track.lookalike_only and not track.locked and track.review is track.pending is None
    assert not track.offer_recovery(remaining)
    with pytest.raises(ValueError):
        track.confirm_identity()
    assert track.update([original])=="review" and not track.lookalike_only
    track.confirm_identity()
    assert track.update([original])=="confirming"
    assert track.update([original])=="tracking"
    assert track.at_lookalike_position(twin)


@given(st.floats(1.35,1.9),st.integers(0,1))
def test_witnessed_twin_position_clears_only_on_three_fresh_floor_views(y,missing):
    from types import SimpleNamespace
    from pipeline.training.vision import SIDE_OFFSETS, SideView
    from pipeline.training.vision_match import EXAMPLE_LABEL

    track=Tracker(EXAMPLE_LABEL)
    original,twin=obs(1.,EXAMPLE_LABEL),obs(y,EXAMPLE_LABEL)
    track.update([original])
    track.update([original])
    track.update([original,twin])
    seen=[]
    def appears_clear(point,eyes):
        seen.append((point,eyes))
        return True
    run=SimpleNamespace(tracker=track,pose=dict(eye=[2.02,0.,1.],right=[1.,0.,0.]),
                        floor=SimpleNamespace(sees_clear_patch=appears_clear))
    depth=np.full((192,192),1000,dtype=np.uint16)
    offsets=tuple(SideView(offset,depth,[]) for offset in SIDE_OFFSETS)
    CameraRun.clear_vacated_lookalike_positions(run,[],depth,[offsets[missing]])
    CameraRun.clear_vacated_lookalike_positions(run,[twin],depth,offsets)
    assert not seen and track.update([twin])=="separate"
    CameraRun.clear_vacated_lookalike_positions(run,[],depth,offsets)
    assert len(seen)==1 and len(seen[0][1])==3 and not track.lookalike_positions
    assert track.update([twin])=="review" and not track.locked


@given(st.floats(.26,.46),st.floats(1.4,1.95),st.permutations([0,1,2]),st.integers(1,8))
def test_witnessed_twins_keep_independent_reservations(offset,y,order,sightings):
    from dataclasses import replace
    from types import SimpleNamespace
    from pipeline.training.vision import SIDE_OFFSETS, SideView
    from pipeline.training.vision_match import EXAMPLE_LABEL, OTHER_LABEL

    track=Tracker(EXAMPLE_LABEL)
    original,first,second=obs(1.,EXAMPLE_LABEL),obs(1.,EXAMPLE_LABEL),obs(y,EXAMPLE_LABEL)
    first.xy[0]+=offset
    occupied=replace(first,label=OTHER_LABEL)
    assert track.update([original])=="confirming"
    assert track.update([original])=="tracking"
    assert track.update([original,first])=="ambiguous"
    revised=[original,occupied,second]
    for _ in range(sightings):
        assert track.update([revised[i] for i in order])=="ambiguous"
    assert len(track.lookalike_positions)==2

    seen=[]
    def appears_clear(point,eyes):
        assert len(eyes)==3
        seen.append(tuple(point))
        return True

    run=SimpleNamespace(tracker=track,pose=dict(eye=[2.02,0.,1.],right=[1.,0.,0.]),
                        floor=SimpleNamespace(sees_clear_patch=appears_clear))
    depth=np.full((192,192),1000,dtype=np.uint16)
    views=tuple(SideView(offset,depth,[]) for offset in SIDE_OFFSETS)
    CameraRun.clear_vacated_lookalike_positions(run,[occupied],depth,views)
    assert seen==[tuple(second.xy)]
    assert track.at_lookalike_position(first) and not track.at_lookalike_position(second)
    assert track.update([first])=="separate" and track.lookalike_only
    assert track.update([original])=="review"
    track.confirm_identity()
    assert track.update([original])=="confirming"
    assert track.update([original])=="tracking"
    track.interrupt()
    assert track.update([first])=="separate" and track.lookalike_only
    CameraRun.clear_vacated_lookalike_positions(run,[],depth,views)
    assert seen==[tuple(second.xy),tuple(first.xy)]
    assert track.update([first])=="review" and not track.locked


@given(st.lists(st.floats(.055,.11),min_size=4,max_size=8))
def test_witnessed_twin_stays_withheld_while_moving_and_after_a_gap(increments):
    from pipeline.training.vision_match import EXAMPLE_LABEL

    tracker=Tracker(EXAMPLE_LABEL)
    original=obs(1.,EXAMPLE_LABEL)
    y=1.4
    twin=obs(y,EXAMPLE_LABEL)
    tracker.update([original])
    tracker.update([original])
    assert tracker.update([original,twin])=="ambiguous"
    tracker.follow_lookalikes([twin],corroborated=True)
    for delta in increments:
        y+=delta
        twin=obs(y,EXAMPLE_LABEL)
        tracker.follow_lookalikes([twin],corroborated=True)
        assert tracker.update([twin],corroborated=True,require_review_geometry=True)=="separate"
        assert tracker.lookalike_only and tracker.review is tracker.pending is None
    assert tracker.lookalike_frame==((twin,True),)
    tracker.interrupt()
    assert not tracker.lookalike_frame
    assert tracker.update([twin],corroborated=True,require_review_geometry=True)=="separate"
    assert tracker.lookalike_only and not tracker.locked


@pytest.mark.parametrize("fault",["stale","missing","depth","two_peers","two_sources","unlike","jump"])
def test_unverified_lookalike_motion_cannot_reserve_a_new_location(fault):
    from pipeline.training.vision_match import EXAMPLE_LABEL, OTHER_LABEL

    tracker=Tracker(EXAMPLE_LABEL)
    original,twin=obs(1.,EXAMPLE_LABEL),obs(1.4,EXAMPLE_LABEL)
    tracker.update([original])
    tracker.update([original])
    tracker.update([original,twin])
    sources=[twin,obs(1.60,OTHER_LABEL)] if fault=="two_sources" else [twin]
    tracker.follow_lookalikes(sources,corroborated=True)
    candidate=obs(1.49,EXAMPLE_LABEL)
    if fault=="stale":
        tracker.interrupt()
        return_to_scene=[candidate]
    elif fault=="missing":
        return_to_scene=[]
    elif fault=="two_peers":
        return_to_scene=[candidate,obs(1.31,OTHER_LABEL)]
    elif fault=="unlike":
        return_to_scene=[obs(1.49,EXAMPLE_LABEL,f=(0.,1.))]
    elif fault=="jump":
        return_to_scene=[obs(1.55,EXAMPLE_LABEL)]
    else:
        return_to_scene=[candidate]
    tracker.follow_lookalikes(return_to_scene,corroborated=fault!="depth")
    assert len(tracker.lookalike_positions)==1
    assert np.array_equal(tracker.lookalike_positions[0],twin.xy)
    if fault in ("depth","missing","jump"):
        assert not any(known for _,known in tracker.lookalike_frame)


@pytest.mark.parametrize("failed_view",["missing_eye","visible_surface","contradictory_floor"])
def test_lookalike_gap_requires_a_clear_shifted_view_before_review(failed_view):
    from types import SimpleNamespace
    from pipeline.training.vision import SIDE_OFFSETS, SideView
    from pipeline.training.vision_match import EXAMPLE_LABEL

    tracker=Tracker(EXAMPLE_LABEL)
    original,twin,jumped=obs(1.,EXAMPLE_LABEL),obs(1.9,EXAMPLE_LABEL),obs(1.5,EXAMPLE_LABEL)
    tracker.update([original])
    tracker.update([original])
    tracker.update([original,twin])
    tracker.interrupt()
    assert tracker.update([jumped],corroborated=True,require_review_geometry=True)=="separate"
    assert tracker.review is None and len(tracker.lookalike_gap_sites)==2

    depth=np.full((192,192),1200,dtype=np.uint16)
    views=tuple(SideView(offset,depth,[]) for offset in SIDE_OFFSETS)
    parked=dict(eye=[2.02,-.7,1.],right=[1.,0.,0.],look=[0.,1.,0.],fov=70.)
    seen=[]
    def sees_clear(point,eyes):
        assert len(eyes)==3
        seen.append(tuple(eyes[0][0]["eye"]))
        return clear or point[1]<1.5

    def witness_evidence(point,eyes):
        visible=sees_clear(point,eyes)
        return visible,not visible

    clear=True
    run=SimpleNamespace(tracker=tracker,pose=parked,lookalike_probe_pose=None,
                        lookalike_probe_step=0,lookalike_empty_views=0,project=lambda pose:pose,
                        floor=SimpleNamespace(sees_clear_patch=sees_clear,witness_patch_evidence=witness_evidence))
    run.reset_lookalike_probe=lambda:CameraRun.reset_lookalike_probe(run)
    def scan(observations=(),eyes=views):
        CameraRun.clear_vacated_lookalike_positions(run,observations,depth,eyes)
        CameraRun.check_lookalike_gap(run,observations,depth,eyes)

    scan()
    assert tracker.lookalike_gap_sites and run.lookalike_probe_pose==parked
    assert np.isclose(run.pose["eye"][0]-parked["eye"][0],.08)
    if failed_view=="missing_eye":
        scan(eyes=views[:1])
    elif failed_view=="visible_surface":
        scan([jumped])
    else:
        clear=False
        scan()
    assert tracker.lookalike_gap_sites and run.pose==parked and run.lookalike_probe_pose is None
    assert run.lookalike_empty_views==0
    assert tracker.update([jumped],corroborated=True,require_review_geometry=True)=="separate"

    clear=True
    scan()
    scan()
    assert not tracker.lookalike_gap_sites and run.pose==parked and run.lookalike_probe_pose is None
    assert seen[-1][0]==pytest.approx(parked["eye"][0]+.08)
    assert tracker.update([original],corroborated=True,require_review_geometry=True)=="review"
    assert not tracker.locked and tracker.approved is None


@pytest.mark.parametrize("measurements,clears",[
    ([(False,False),(False,False),(True,False),(True,False)],True),
    ([(False,False)]+[(i%2==0,False) for i in range(len(LOOKALIKE_PROBE_OFFSETS))],False),
    ([(False,False),(True,False),(False,True)],False),
])
def test_witness_probe_from_unknown_floor_requires_two_complete_groups(measurements,clears):
    from types import SimpleNamespace
    from pipeline.training.vision import SIDE_OFFSETS, SideView
    from pipeline.training.vision_match import EXAMPLE_LABEL

    tracker=Tracker(EXAMPLE_LABEL)
    tracker.lookalike_gap_sites=(np.array([1.9,1.]),np.array([2.3,1.5]))
    depth=np.full((192,192),1200,dtype=np.uint16)
    views=tuple(SideView(offset,depth,[]) for offset in SIDE_OFFSETS)
    parked=dict(eye=[2.02,-.7,1.],right=[1.,0.,0.],look=[0.,1.,0.],fov=70.)
    run=SimpleNamespace(tracker=tracker,pose=parked,lookalike_probe_pose=None,
                        lookalike_probe_step=0,lookalike_empty_views=0,project=lambda pose:pose,
                        floor=SimpleNamespace(witness_patch_evidence=lambda point,eyes:measurement))
    run.reset_lookalike_probe=lambda:CameraRun.reset_lookalike_probe(run)
    positions=[]
    for measurement in measurements:
        assert tracker.lookalike_gap_sites
        positions.append(run.pose["eye"])
        CameraRun.check_lookalike_gap(run,[],depth,views)

    assert bool(tracker.lookalike_gap_sites)!=clears
    offsets=np.asarray(positions)-parked["eye"]
    expected=np.array([(0.,0.),*LOOKALIKE_PROBE_OFFSETS[:len(positions)-1]])
    np.testing.assert_allclose(offsets[:,[0,2]],expected,atol=1e-8)
    if clears:
        np.testing.assert_allclose(offsets[-2:,2],[-.16,-.16])
    assert run.pose==parked and run.lookalike_probe_pose is None and run.lookalike_empty_views==0


@pytest.mark.parametrize("lateral",[-.39,.39])
def test_witness_floor_patch_can_be_measured_outside_the_walking_grid(lateral):
    from pipeline.training.vision import DEPTH_SIZE, SIDE_OFFSETS, camera_rays
    from pipeline.training.vision_floor import FloorWatch

    floor=FloorWatch([0.,0.,0.])
    position=np.array([2.02+lateral,1.05])
    assert np.min(np.linalg.norm(floor.points[:,:,:2]-position,axis=-1))>.08
    rows,cols=np.indices((DEPTH_SIZE,DEPTH_SIZE))
    views=[]
    for offset in (0.,*SIDE_OFFSETS):
        pose=dict(eye=[2.02+offset,-.7,1.],right=[1.,0.,0.],look=[0.,.8,-.6],fov=70.)
        eye,rays=camera_rays(pose,rows.ravel(),cols.ravel())
        distance=np.full(len(rays),5.)
        np.divide(-eye[2],rays[:,2],out=distance,where=rays[:,2]<-.001)
        depth=np.rint(np.clip(distance,.1,5.)*1000).astype(np.uint16).reshape(rows.shape)
        views.append((pose,depth))
    assert floor.sees_clear_patch(position,views)
    pose,depth=views[-1]
    u,v,visible=floor.project_floor(np.array([[*position,0.]]),pose,depth)
    assert visible[0]
    row,col=int(v[0]*DEPTH_SIZE),int(u[0]*DEPTH_SIZE)
    measured=depth[row,col]
    depth[row,col]=0
    assert floor.witness_patch_evidence(position,views)==(False,False)
    depth[row,col]=measured-120
    assert floor.witness_patch_evidence(position,views)==(False,True)
    assert not floor.sees_clear_patch(position,views)


@given(st.floats(1.82,2.23),st.floats(.75,1.10),st.integers(0,2),st.sampled_from((-120,120)))
def test_inspected_surface_requires_current_depth_and_survives_a_shorter_route(x,y,missing_eye,error):
    from types import SimpleNamespace
    from pipeline.training.vision import DEPTH_SIZE, SIDE_OFFSETS, SideView, camera_rays
    from pipeline.training.vision_floor import FloorWatch

    floor=FloorWatch([0.,0.,0.])
    floor.remember_inspected_surface(np.array([[x,y],[2.04,1.85]]))
    pose=dict(eye=[2.02,-.7,1.],right=[1.,0.,0.],look=[0.,.8,-.6],fov=70.)
    run=SimpleNamespace(pose=pose,floor=floor)
    rows,cols=np.indices((DEPTH_SIZE,DEPTH_SIZE))
    eye,rays=camera_rays(pose,rows.ravel(),cols.ravel())
    distance=np.full(len(rays),5.)
    np.divide(-eye[2],rays[:,2],out=distance,where=rays[:,2]<-.001)
    clean=np.rint(np.clip(distance,.1,5.)*1000).astype(np.uint16).reshape(rows.shape)
    corrupt=[clean.copy() for _ in range(3)]
    measured_pose=dict(pose,eye=[2.02+(0.,*SIDE_OFFSETS)[missing_eye],-.7,1.])
    points=floor.inspected_route_points(-.7,.78)
    assert len(points)==1
    u,v,visible=floor.project_floor(points,measured_pose,clean)
    assert visible.all()
    corrupt[missing_eye][int(v[0]*DEPTH_SIZE),int(u[0]*DEPTH_SIZE)]=0
    def inspect(images,stop,supplemental=None):
        views=tuple(SideView(offset,depth,[]) for offset,depth in zip(SIDE_OFFSETS,images[1:],strict=True))
        return CameraRun.inspection_route_clear(run,-.7,stop,images[0],views,supplemental)

    assert not inspect(corrupt,.78)
    assert run.inspection_can_supplement==(missing_eye!=0)
    extra=SideView(-.24,clean,[])
    assert inspect(corrupt,.78,extra)==(missing_eye!=0)
    if missing_eye:
        both_sides=[clean, np.zeros_like(clean), np.zeros_like(clean)]
        assert not inspect(both_sides,.78,extra)
        assert not run.inspection_can_supplement
        extra_pose=dict(pose,eye=[2.02+extra.offset,-.7,1.])
        u_extra,v_extra,agrees=floor.project_floor(points,extra_pose,clean)
        assert agrees.all()
        conflict=clean.copy()
        row,col=int(v_extra[0]*DEPTH_SIZE),int(u_extra[0]*DEPTH_SIZE)
        conflict[row,col]=int(conflict[row,col])+error
        assert not inspect(corrupt,.78,SideView(extra.offset,conflict,[]))
        assert run.inspection_can_supplement
    row,col=int(v[0]*DEPTH_SIZE),int(u[0]*DEPTH_SIZE)
    corrupt[missing_eye][row,col]=int(clean[row,col])+error
    assert not inspect(corrupt,.78,extra)
    assert not run.inspection_can_supplement
    assert inspect(corrupt,.20)
    short=floor.fork()
    short.forget_inspected_route(-.7,.20)
    assert np.array_equal(short.inspected,floor.inspected)
    assert inspect([clean]*3,.78)
    released=floor.fork()
    released.forget_inspected_route(-.7,.78)
    assert released.inspected.sum()==1 and floor.inspected.sum()==2


@pytest.mark.parametrize("event",["gap","jump","wrong","weak","extra","appearance"])
def test_changed_evidence_revokes_approval_even_after_one_fresh_frame(event):
    t=Tracker("avocado")
    t.update([obs(),obs(1.4)])
    assert t.update([obs()])=="review"
    t.confirm_identity()
    with pytest.raises(ValueError):
        t.confirm_identity()
    assert t.update([obs()])=="confirming"
    changed={"gap":[], "jump":[obs(1.2)], "wrong":[obs(label="bottle")],
             "weak":[obs(score=.01)],"extra":[obs(),obs(1.6,"other")],
             "appearance":[obs(f=(.71,.704))]}
    assert t.update(changed[event]) in ("review","separate","ambiguous")
    assert t.update([obs()])=="review" and not t.locked and t.pending is None


def test_single_merged_surface_cannot_authorize_motion_or_an_oversized_review():
    from dataclasses import replace
    t=Tracker("avocado")
    t.update([obs()])
    t.update([obs()])
    assert t.update([obs(),obs(1.25,"bottle")])=="tracking"
    merged=replace(obs(),box=[.4,.3,.19,.2])
    for _ in range(3):
        assert t.update([merged])=="separate"
        with pytest.raises(ValueError):
            t.confirm_identity()
    assert t.update([obs(),obs(1.6,"bottle")])=="confirming"
    assert t.update([obs(),obs(1.6,"bottle")])=="tracking"


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
def test_native_review_after_late_frame_preserves_physics_and_requires_new_approval():
    import torch
    torch.set_num_threads(1)
    run=CameraRun("go2","avocado")
    for _ in range(6):
        run.advance([obs()],.08)
    assert run.state=="tracking"
    trial=run.trial
    frozen=(trial.w.d.qpos.copy(),trial.w.d.qvel.copy(),trial.elapsed,run.target)
    def paused():
        assert np.array_equal(trial.w.d.qpos,frozen[0])
        assert np.array_equal(trial.w.d.qvel,frozen[1])
        assert (trial.elapsed,run.target)==frozen[2:]
        assert not run.tracker.locked and not trial.hold and run.replans==0
    run.advance([obs(),obs(1.7)],.08)
    paused()
    run.advance([obs(1.7)],.08)
    assert run.state=="review"
    run.tracker.confirm_identity()
    run.advance([obs(1.7)],.08)
    assert run.state=="confirming"
    paused()
    run.advance([obs(1.7)],MAX_AGE+.001)
    assert run.state=="stale"
    paused()
    for _ in range(4):
        run.advance([obs(1.7)],.08)
        assert run.state=="review"
        paused()
    run.tracker.confirm_identity()
    run.advance([obs(1.7)],.08)
    paused()
    run.advance([obs(1.7)],.08)
    assert run.state=="tracking" and trial.elapsed>frozen[2] and run.replans==1


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
def test_expiry_during_floor_accept_keeps_old_route_and_depth_evidence(monkeypatch):
    import torch
    from pipeline.training import vision
    from pipeline.training.vision_floor import FloorWatch
    torch.set_num_threads(1)
    run=CameraRun("g1","avocado")
    for _ in range(6):
        run.advance([obs()],.08)
    run.advance([obs(),obs(1.8)],.08)
    run.advance([obs(1.8)],.08)
    run.tracker.confirm_identity()
    run.advance([obs(1.8)],.08)
    assert run.state=="confirming"

    trial=run.trial
    previous=run.floor
    previous.deferred[0,0]=True
    frozen=(trial.w.d.qpos.copy(),trial.w.d.qvel.copy(),trial.elapsed,run.target,trial.goal.copy())
    clock=[99.5]
    monkeypatch.setattr(vision,"monotonic",lambda:clock[0])
    accept=FloorWatch.accept
    def slow_accept(draft,frame,*,defer_from=None):
        assert draft is not previous
        accept(draft,frame,defer_from=defer_from)
        draft.deferred[0,0]=False
        clock[0]=100.
    with monkeypatch.context() as patch:
        patch.setattr(FloorWatch,"accept",slow_accept)
        run.advance([obs(1.8)],.08,deadline=100.)
    assert run.state=="stale" and run.floor is previous and previous.deferred[0,0]
    assert np.array_equal(trial.w.d.qpos,frozen[0]) and np.array_equal(trial.w.d.qvel,frozen[1])
    assert (trial.elapsed,run.target)==frozen[2:4] and np.array_equal(trial.goal,frozen[4])
    assert not run.tracker.locked and not run.tracker.approved and run.replans==0
    run.advance([obs(1.8)],.08,deadline=101.)
    assert run.state=="review" and trial.elapsed==frozen[2]


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
@pytest.mark.parametrize("allowed_ticks",[0,1,3])
def test_clock_is_rechecked_after_policy_compute_on_every_tick(monkeypatch,allowed_ticks):
    import torch
    from pipeline.training import vision
    torch.set_num_threads(1)
    run=CameraRun("go2","avocado")
    for _ in range(6):
        run.advance([obs()],.08)
    trial=run.trial
    elapsed=trial.elapsed
    sequence,sent=trial.monitor.last,trial.monitor.sent
    clock=[99.5]
    monkeypatch.setattr(vision,"monotonic",lambda:clock[0])
    actor=trial.actor
    calls=[]
    def slow_policy(features):
        calls.append(features)
        if len(calls)>allowed_ticks:
            clock[0]=100.
        return actor(features)
    monkeypatch.setattr(trial,"actor",slow_policy)
    run.advance([obs()],.16,deadline=100.)
    assert run.state=="stale" and run.credit==0.
    assert len(calls)==allowed_ticks+1
    assert trial.elapsed==pytest.approx(elapsed+.02*allowed_ticks)
    assert trial.monitor.last==sequence+allowed_ticks
    assert trial.monitor.sent==pytest.approx(elapsed+.02*(allowed_ticks-1) if allowed_ticks else sent)
    assert not trial.hold and not run.tracker.locked


@given(st.lists(st.sampled_from(["missing","other","copy","weak","outage"]),min_size=1,max_size=40),
       st.floats(.5,2.0))
def test_outage_requires_review_even_when_copy_is_identical(events,y):
    tracker=Tracker("avocado")
    tracker.interrupt()
    assert not tracker.identity_uncertain
    assert tracker.update([obs()])=="confirming"
    assert tracker.update([obs()])=="tracking"
    tracker.interrupt()
    for event in events+["copy","copy"]:
        if event=="outage":
            tracker.interrupt()
        else:
            state=tracker.update({"missing":[], "other":[obs(y,"bottle")],
                                  "copy":[obs(y)], "weak":[obs(y,score=.01)]}[event])
            assert (state=="review")== (event=="copy")
        assert tracker.interrupted and not tracker.locked and tracker.approved is None
        assert tracker.pending is None and np.array_equal(tracker.estimate,[2.02,1.])
    tracker.confirm_identity()
    assert tracker.update([obs(y)])=="confirming" and tracker.interrupted
    assert tracker.update([obs(y)])=="tracking" and not tracker.interrupted


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
def test_blank_depth_color_and_stale_cancel_pending_review_approval():
    import torch
    torch.set_num_threads(1)
    run=CameraRun("go2","avocado")
    for _ in range(4):
        run.advance([obs()],.1)
    trial=run.trial
    pose=trial.w.d.qpos.copy()
    velocities=trial.w.d.qvel.copy()
    clock=trial.elapsed
    for kw in (dict(depth=np.zeros((192,192),np.uint16)), dict(blank=True),
               dict(depth=np.full((192,192),65535,np.uint16)),dict(age=MAX_AGE+.001)):
        run.advance([obs(1.6)],**{"age":.08,**kw})
        assert run.state in ("lost","stale") and not run.visible
        assert run.tracker.approved is None and run.tracker.review is None
        with pytest.raises(ValueError):
            run.tracker.confirm_identity()
        for _ in range(4):
            run.advance([obs(1.6)],.08)
            assert run.state=="review"
        run.tracker.confirm_identity()
        run.advance([obs(1.6)],.08)
        assert run.state=="confirming" and run.replans==0 and trial.elapsed==clock
        assert np.array_equal(pose,trial.w.d.qpos) and np.array_equal(velocities,trial.w.d.qvel)
        assert run.credit==0 and not trial.hold


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
def test_two_confirmations_require_a_new_optical_view_without_body_motion():
    import torch
    torch.set_num_threads(1)
    run=CameraRun("g1","avocado")
    original=run.pose.copy()
    body=run.trial.w.d.qpos.copy()
    run.advance([obs()],.1)
    assert run.state=="confirming" and run.pose["fov"]!=original["fov"]
    assert all(run.pose[k]==original[k] for k in ("eye","right","look"))
    assert np.array_equal(run.trial.w.d.qpos,body)
    run.advance([obs()],.1)
    assert run.state=="tracking" and run.pose["fov"]==original["fov"]
    assert run.trial.elapsed>0


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
@pytest.mark.parametrize("fault",["frozen","late","new blocker","jump","hole","duplicate"])
def test_final_optical_check_cannot_release_a_stale_or_blocked_path(fault):
    from dataclasses import replace
    import torch
    torch.set_num_threads(1)
    run=CameraRun("go2","avocado")
    target=obs(1.8)
    good=np.full((192,192),1800,dtype=np.uint16)
    for _ in range(3):
        run.advance([target],.08,good)
    blocker=replace(obs(.55,"bottle"),surface=np.array([[2.1,.55]]),
                    pixels=(np.array([85]),np.array([98])))
    obstructed=good.copy()
    obstructed[85,98]=1200
    run.advance([target,blocker],.08,obstructed)
    assert run.state=="blocked"
    registered=run.pose
    saved=run.clearance.ranges.copy()
    body=run.trial.w.d
    start=(body.qpos.copy(),body.qvel.copy(),run.trial.elapsed,run.target)
    def frozen():
        assert np.array_equal(body.qpos,start[0]) and np.array_equal(body.qvel,start[1])
        assert (run.trial.elapsed,run.target)==start[2:] and run.replans==run.credit==0
        assert not run.trial.hold and not run.tracker.locked
        assert np.array_equal(run.clearance.ranges,saved)
    for _ in range(2):
        run.advance([target],.08,good)
        assert run.state=="confirming"
        frozen()
    assert run.clearance_pose==registered and run.pose["fov"]!=registered["fov"]
    if fault=="frozen":
        for _ in range(10):
            run.advance([target],.08,good,blank=True)
            frozen()
            assert run.clearance_pose==registered and run.tracker.interrupted
        run.advance([target],.08,good)
        assert run.state=="unverified"
    else:
        obstacles=[target]
        image=good.copy()
        if fault=="new blocker":
            obstacles.append(blocker)
        elif fault=="jump":
            obstacles=[obs(1.25)]
        elif fault=="hole":
            image[100:140,90:100]=0
        elif fault=="duplicate":
            obstacles.append(obs(1.4))
        run.advance(obstacles,MAX_AGE+.01 if fault=="late" else .08,image)
    frozen()
    assert run.pose==registered and run.clearance_pose is None
    run.advance([target],.08,obstructed)
    frozen()


@given(st.floats(.55,1.95),st.lists(st.integers(0,4),min_size=1,max_size=50))
def test_unobserved_swaps_cannot_take_over_at_any_location(y,events):
    track=Tracker("avocado")
    assert track.update([])=="lost" and not track.lost_sight
    assert track.update([obs()])=="confirming"
    assert track.update([obs()])=="tracking"
    reference=track.anchor.copy()
    assert track.update([])=="lost" and track.lost_sight
    twin=obs(y)
    choices=[[],[twin],[obs(y,"ball")],[obs(y,score=.01)],[obs(y,f=(0.,1.))]]
    for index in events:
        state=track.update(choices[index])
        assert (state=="review")== (index==1)
        assert not track.locked and track.pending is None and track.lost_sight
        assert np.array_equal(track.anchor,reference) and track.estimate[1]==1.
    assert track.update([twin])=="review" and not track.interrupted
    track.confirm_identity()
    assert track.update([twin])=="confirming"
    assert track.update([])=="lost" and not track.locked and track.approved is None
    assert track.update([twin])=="review"
    track.confirm_identity()
    assert track.update([twin])=="confirming" and track.lost_sight
    assert track.update([twin])=="tracking" and not track.lost_sight


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
def test_live_camera_gap_keeps_physics_frozen_but_visible_motion_replans():
    import torch
    torch.set_num_threads(1)
    run=CameraRun("g1","avocado")
    for _ in range(5):
        run.advance([obs()],.08)
    trial=run.trial
    body=trial.w.d
    frozen=body.qpos.copy(),body.qvel.copy(),trial.elapsed,run.target
    for frame in [[],[obs(1.6,"bottle")],[obs(1.6)],[obs()]]*6:
        run.advance(frame,.08)
        assert not run.tracker.locked and run.result()["lostSight"]
        assert not run.result()["interrupted"] and not trial.hold and not run.credit
        assert np.array_equal(body.qpos,frozen[0]) and np.array_equal(body.qvel,frozen[1])
        assert (trial.elapsed,run.target)==frozen[2:] and run.replans==0
    run.tracker.confirm_identity()
    run.advance([obs()],.08)
    assert trial.elapsed==frozen[2]
    run.advance([obs()],.08)
    assert run.state=="tracking" and not run.result()["lostSight"]
    run.advance([obs(1.8)],.08)
    assert run.state=="confirming"
    run.advance([obs(1.8)],.08)
    assert run.state=="tracking" and run.replans==1


def test_showing_a_distinct_neighbor_cannot_hide_a_gap_in_the_track():
    t=Tracker("avocado")
    t.update([obs()])
    t.update([obs()])
    assert t.update([obs(),obs(1.25,"bottle")])=="tracking"
    assert t.update([obs(1.25,"bottle")])=="lost" and t.lost_sight
    for _ in range(6):
        assert t.update([obs(),obs(1.6,"bottle")])=="separate"
        assert not t.locked and t.review is None
    assert t.update([obs()])=="review"
    t.confirm_identity()
    assert t.update([obs()])=="confirming"
    assert t.update([obs()])=="tracking"


@given(st.permutations([0,1,2]), st.floats(.14,.30))
def test_clutter_needs_unique_registered_surfaces_in_both_side_views(order,displacement):
    from pipeline.training.vision import Foreground, SideView, SIDE_OFFSETS, registered_side_parts

    objects = [obs(1.), obs(1.55,"bottle"), obs(1.95,"lantern")]
    rows, cols = np.indices((4,4)).reshape(2,-1)

    def part(item, offset=0.):
        xy = item.xy + np.column_stack((cols-1.5,rows-1.5))*.01 + [offset,0.]
        return Foreground(rows,cols,xy)

    surfaces = [part(objects[i]) for i in order]
    depth = np.empty((0,0))  # Registration uses the decoded foreground, not raw depth.
    left = SideView(SIDE_OFFSETS[0],depth,surfaces)
    right = SideView(SIDE_OFFSETS[1],depth,surfaces[::-1])
    matched = registered_side_parts(objects,(left,right))
    assert matched is not None
    assert all(a is b is surfaces[order.index(i)] for i,(a,b) in enumerate(matched))
    assert registered_side_parts(objects,(left,)) is None
    for wrong in ([surfaces[0],surfaces[0],surfaces[1]],
                  [surfaces[0],surfaces[1],part(objects[order[2]],displacement)]):
        assert registered_side_parts(objects,(left,SideView(right.offset,depth,wrong))) is None


@given(st.permutations([0,1,2]), st.floats(-.03,.03),
       st.sampled_from(["depth","movement","replacement","duplicate","missing","extra"]))
def test_clutter_approval_requires_stable_bystanders_on_both_fresh_frames(order,jitter,fault):
    track = Tracker("avocado")
    target = obs()
    bottle = obs(1.55,"water bottle",f=(.75,.66))
    lantern = obs(1.50,"lamp post",f=(.72,-.69))
    bottle.xy[0], lantern.xy[0] = 2.36, 1.62
    bottle.box[0], lantern.box[0] = .72, .12
    items = [target,bottle,lantern]
    initial = [items[i] for i in order]
    assert track.update(initial,corroborated=True)=="confirming"
    assert track.update(initial,corroborated=True)=="tracking"
    assert track.update([lantern,bottle])=="lost"
    assert track.update(initial)=="separate"
    assert track.update(initial,corroborated=True)=="review"
    track.confirm_identity()
    assert track.update(initial,corroborated=True)=="confirming"
    previous = track.estimate.copy()

    changed = obs(1.55+jitter,bottle.label,f=(.75,.66))
    changed.xy[0], changed.box[0] = bottle.xy[0], bottle.box[0]
    if fault=="movement":
        changed.xy[1] += .18
    if fault=="replacement":
        changed.feature = np.array([0.,-1.])
    if fault=="duplicate":
        changed.label = target.label
    followup = [target,changed,lantern]
    if fault=="missing":
        followup = [target,lantern]
    if fault=="extra":
        followup.append(obs(1.9,"cup",f=(0.,1.)))
    assert track.update(followup,corroborated=fault!="depth") in ("separate","ambiguous")
    assert track.approved is None and track.pending is None and not track.locked
    assert np.array_equal(track.estimate,previous)
    if fault=="duplicate":
        assert track.update(initial,corroborated=True)=="separate"
        initial = [target]
    assert track.update(initial,corroborated=True)=="review"
    track.confirm_identity()
    assert track.update(initial,corroborated=True)=="confirming"
    assert track.update(initial,corroborated=True)=="tracking"


@given(st.lists(st.floats(.055,.075),min_size=4,max_size=5), st.booleans(),
       st.sampled_from(["none","missing","late","unregistered","jump","appearance","post-return"]))
def test_moved_bystander_needs_continuous_registered_observations(increments,two,fault):
    track = Tracker("avocado")
    target = obs(f=(1.,0.,0.))
    bottle = obs(1.55,"water bottle",f=(.6,.8,0.))
    bottle.xy[0], bottle.box[0] = 2.36, .72

    def bystanders(y, angle=0.):
        lamp = obs(y,"lamp post",f=(0.,math.sin(angle),math.cos(angle)))
        lamp.xy[0], lamp.box[0] = 1.62, .12
        return [bottle,lamp] if two else [lamp]

    origin = 1.40
    initial = [target,*bystanders(origin)]
    assert track.update(initial,corroborated=True)=="confirming"
    assert track.update(initial,corroborated=True)=="tracking"
    assert track.update(bystanders(origin),corroborated=True)=="lost"
    y=origin
    for index, increment in enumerate(increments):
        y += increment
        if index==1:
            if fault=="missing":
                assert track.update([])=="lost"
            if fault=="late":
                track.interrupt()
            if fault=="jump":
                y += .15
        angle=math.radians(15*(index+1)) if fault=="appearance" else 0.
        assert track.update(bystanders(y,angle),
                            corroborated=not (index==1 and fault=="unregistered"))=="lost"
        assert not track.locked and track.pending is None
    returned = [target,*bystanders(y)]
    if fault=="post-return":
        assert track.update(returned,corroborated=True)=="review"
        assert track.update([target],corroborated=True)=="review"
    if fault=="none":
        assert track.update(returned,corroborated=True)=="review"
    else:
        for _ in range(3):
            assert track.update(returned,corroborated=True)=="separate"
        returned = [target]
        assert track.update(returned)=="review"
    assert not track.locked and np.array_equal(track.estimate,target.xy)
    track.confirm_identity()
    assert track.update(returned,corroborated=True)=="confirming"
    assert track.update(returned,corroborated=True)=="tracking"


@given(st.permutations([0,1,2]), st.floats(.055,.085),
       st.sampled_from(["none","recolored","twins","substitution","stale","no-depth"]))
def test_taught_target_context_requires_unique_registered_appearances(order,step,fault):
    from pipeline.training.vision_match import Appearance, Example, EXAMPLE_LABEL, OTHER_LABEL

    first, second, third = np.eye(3)
    taught = Example(Appearance(np.tile(first,(3,1)),first))
    track = Tracker(EXAMPLE_LABEL)

    def make(x,y,box_x,feature,color):
        appearance = Appearance(np.tile(feature,(3,1)),color)
        label,evidence = taught.identify(appearance)
        result = obs(y,label,f=appearance.feature)
        result.xy[0], result.box[0] = x, box_x
        result.appearance, result.similarity = appearance, evidence
        return result

    target = make(2.02,1.,.4,first,first)
    lookalike = make(2.36,1.45,.72,[.79,math.sqrt(1-.79**2),0.],third)
    assert lookalike.label==OTHER_LABEL and lookalike.feature @ target.feature < .80
    normal = make(2.36,1.45,.72,second,second)
    right = lookalike if fault=="recolored" else normal

    def neighbors(y):
        if fault=="twins":
            return [right,make(1.62,y,.12,second,second)]
        return [right,make(1.62,y,.12,third,third)]

    def scene(y):
        items = [target,*neighbors(y)]
        return [items[i] for i in order]

    assert track.update(scene(1.40),corroborated=True)=="confirming"
    assert track.update(scene(1.40),corroborated=True)=="tracking"
    assert track.update(neighbors(1.40),corroborated=True)=="lost"
    y=1.40
    for i in range(5):
        y+=step
        if fault=="substitution" and i==2:
            right=lookalike
        if fault=="substitution" and i==3:
            right=normal
        assert track.update(neighbors(y),corroborated=not (fault=="no-depth" and i==2))=="lost"
    if fault=="stale":
        track.interrupt()
    if fault=="none":
        returned=scene(y)
    else:
        for _ in range(3):
            assert track.update(scene(y),corroborated=True)=="separate"
            assert not track.locked and track.review is None
        returned=[target]
    assert track.update(returned,corroborated=True)=="review"
    assert not track.locked and np.array_equal(track.estimate,target.xy)
    track.confirm_identity()
    assert track.update(returned,corroborated=True)=="confirming"
    assert track.update(returned,corroborated=True)=="tracking"


@given(st.floats(-math.pi,math.pi),st.floats(-1.,1.))
def test_visible_footprint_uses_all_bounded_eyes_and_is_yaw_invariant(angle,shift):
    from pipeline.training.vision import Foreground, footprint_area, observed_footprint

    rows,cols = np.indices((8,9)).reshape(2,-1)
    width,length = .08,.19
    surface = np.column_stack((rows*width/7,cols*length/8))
    rotation = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    rotated = surface @ rotation + [2.,shift]
    assert footprint_area(rotated)==pytest.approx(width*length)
    detection = obs()
    detection.surface=rotated
    part = Foreground(rows+40,cols+60,rotated)
    larger = Foreground(rows+40,cols+60,1.2*rotated)
    assert observed_footprint(detection,(part,larger))==pytest.approx(
        (width*length,1.2**2*width*length))
    assert observed_footprint(detection,(part,)) is None
    clipped = Foreground(rows,cols+60,rotated)
    assert observed_footprint(detection,(part,clipped)) is None


@given(st.integers(0,2),st.integers(0,5),st.sampled_from([0,65535]))
def test_gaps_at_any_registered_silhouette_edge_invalidate_depth_support(eye,edge_row,invalid):
    from pipeline.training.vision import Foreground, has_complete_ranges

    rows,cols = np.indices((6,8)).reshape(2,-1)
    xy = np.column_stack((2.+cols*.01,1.+rows*.01))
    target = obs()
    target.pixels = (rows+45,cols+62)
    left = Foreground(rows+46,cols+70,xy)
    right = Foreground(rows+44,cols+55,xy)
    depths = tuple(np.full((192,192),2000,dtype=np.uint16) for _ in range(3))
    assert has_complete_ranges(target,(left,right),depths)

    pixels = (target.pixels,(left.rows,left.cols),(right.rows,right.cols))[eye]
    near_row = pixels[0].min()+edge_row
    edge = pixels[1].max()
    depths[eye][near_row,edge+2] = invalid
    assert has_complete_ranges(target,(left,right),depths)
    depths[eye][near_row,edge+1] = invalid
    assert not has_complete_ranges(target,(left,right),depths)


@given(st.integers(5,8), st.integers(100,450), st.sampled_from([-1,1]))
def test_peer_view_requires_an_owned_return_toward_the_camera(strip,delta,edge):
    from pipeline.training.vision import DEPTH_SIZE, camera_rays, supports_projection

    pose = dict(eye=[0.,0.,1.],right=[1.,0.,0.],look=[0.,1.,0.],fov=70.)
    rows,cols = np.indices((12,18)).reshape(2,-1)
    rows,cols = rows+71,cols+83
    eye,rays = camera_rays(pose,rows,cols)
    points = eye+2.*rays
    side = dict(pose,eye=[.15,0.,1.])
    displacement = .15*DEPTH_SIZE/(4*math.tan(math.radians(pose["fov"]/2)))
    side_cols = np.floor(cols+.5-displacement).astype(int)
    depth = np.full((DEPTH_SIZE,DEPTH_SIZE),2000,dtype=np.uint16)
    owned = np.zeros(depth.shape,bool)
    owned[rows,side_cols] = True
    column = edge*side_cols
    changed = column>=column.max()-strip
    selected = rows[changed],side_cols[changed]

    depth[selected] = 2020
    assert supports_projection(points,side,depth,owned)
    depth[selected] = 2000+delta
    assert not supports_projection(points,side,depth,owned)
    depth[selected] = 2000-delta
    assert supports_projection(points,side,depth,owned)
    depth[selected] = 0
    assert not supports_projection(points,side,depth,owned)
    depth[selected] = 2000-delta
    owned[selected] = False
    assert not supports_projection(points,side,depth,owned)


@given(st.floats(.781,.845),st.sampled_from(
    ["valid","strong","same-area","one-wide-eye","no-depth","unregistered","smaller-target"]))
def test_only_borderline_matches_with_separate_depth_footprints_allow_clutter_review(score,case):
    from pipeline.training.vision_match import Appearance, Example, EXAMPLE_LABEL, OTHER_LABEL

    first, second = np.eye(2)
    target = obs(label=EXAMPLE_LABEL)
    target.appearance = Appearance(np.tile(first,(3,1)),first)
    target.similarity = (1.,1.,1.)
    target.footprint = (.011,.014)
    taught = Example(target.appearance)
    if case=="strong":
        score=.90
    shape = np.array([score,math.sqrt(1-score*score)])
    bystander = obs(1.45,OTHER_LABEL,f=shape)
    bystander.xy[0],bystander.box[0] = 1.66,.12
    bystander.appearance = Appearance(np.tile(shape,(3,1)),second)
    label,bystander.similarity = taught.identify(bystander.appearance)
    assert label==OTHER_LABEL
    bystander.footprint = {
        "same-area": (.011,.014),
        "one-wide-eye": (.004,.010),
        "no-depth": None,
    }.get(case,(.004,.007))
    track = Tracker(EXAMPLE_LABEL)
    frames = [target,bystander]
    if case=="smaller-target":
        target.footprint=(.008,.014)
    assert track.update(frames,corroborated=True)=="confirming"
    assert track.update(frames,corroborated=True)=="tracking"
    target = obs(label=EXAMPLE_LABEL)
    target.appearance = taught.reference
    target.similarity,target.footprint = (1.,1.,1.),(.012,.014)
    for distance in (.00,.06,.12,.18):
        last = replace(bystander,xy=bystander.xy+[0.,distance])
        assert track.update([last],corroborated=case!="unregistered")=="lost"
    returned=[target,last]
    if case=="valid":
        assert track.update(returned,corroborated=True)=="review"
        track.confirm_identity()
        assert track.update(returned,corroborated=True)=="confirming"
        withheld = replace(last,footprint=(.004,.010))
        assert track.update([target,withheld],corroborated=True)=="separate"
        assert track.approved is None
    else:
        assert track.update(returned,corroborated=True)=="separate"
    assert not track.locked and track.estimate[1]==1.
    assert track.update([target],corroborated=True)=="review"


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
@pytest.mark.parametrize("robot",["g1","go2"])
def test_side_surface_checks_the_proposed_stop_before_replanning(robot):
    import torch
    torch.set_num_threads(1)
    run=CameraRun(robot,"avocado")
    from pipeline.training.vision import SideView, Foreground
    part=Foreground(np.array([83,84]),np.array([95,96]),np.array([[2.16,.56],[2.38,.56]]))
    def ranges(offset=0.):
        return floor_ranges(run.pose,run.floor.plane,offset)
    obstacle=(SideView(.15,np.full_like(ranges(),1400),[part]),)
    for _ in range(4):
        run.advance([obs()],.08,ranges(),side_views=obstacle)
    assert run.tracker.locked and len(run.result()["sideOffsets"])==2
    body=run.trial.w.d
    q,v=body.qpos.copy(),body.qvel.copy()
    before=run.target,run.trial.elapsed
    for _ in range(8):
        run.advance([obs(1.8)],.08,ranges(),side_views=obstacle)
        assert run.state=="unverified" and not run.tracker.lost_sight
        assert (run.target,run.trial.elapsed)==before
        assert run.replans==run.credit==0 and not run.trial.hold
        assert np.array_equal(q,body.qpos) and np.array_equal(v,body.qvel)
    for missing in ((),(SideView(-.15,ranges(-.15),[]),),(SideView(.15,np.zeros_like(ranges()),[]),)):
        run.advance([obs(1.8)],.08,ranges(),side_views=missing)
        assert run.state=="unverified" and run.target==before[0] and np.array_equal(q,body.qpos)
    for _ in range(2):
        run.advance([obs(1.8)],.08,ranges(),side_views=(SideView(.15,ranges(.15),[]),))
        assert run.state=="confirming" and run.replans==0 and np.array_equal(q,body.qpos)
    run.advance([obs(1.8)],.08,ranges(),side_views=(SideView(.15,ranges(.15),[]),))
    assert not run.side_memory
    assert run.state=="tracking" and run.replans==1 and run.trial.elapsed>before[1]


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
@pytest.mark.parametrize("robot",["g1","go2"])
def test_smooth_motion_needs_registered_color_before_a_longer_goal(monkeypatch,robot):
    import torch
    from pipeline.training.vision import SideView
    from pipeline.training.vision_floor import FloorImage
    torch.set_num_threads(1)
    run=CameraRun(robot,"avocado")
    color=np.full(run.floor.points.shape,100,dtype=np.float32)
    side=SideView(.15,floor_ranges(run.pose,run.floor.plane,.15),[],color.copy())
    monkeypatch.setattr(run.floor,"sample",lambda pose,rgb,*_:FloorImage(rgb,np.ones(rgb.shape[:2],bool)))
    def frame(y):
        side.depth=floor_ranges(run.pose,run.floor.plane,.15)
        run.advance([obs(y)],.08,floor_ranges(run.pose,run.floor.plane),side_views=(side,),color=color)
    frame(1.)
    frame(1.)
    assert run.tracker.locked and run.result()["colorOffset"] is None
    # Each jump fits the live tracker, yet their smoothed sum eventually
    # exceeds the planner's dead band without a "confirming" frame.
    side.color=None
    for i in range(10):
        previous=run.result()
        q,v=run.trial.w.d.qpos.copy(),run.trial.w.d.qvel.copy()
        y=float(run.tracker.estimate[1])+.11
        frame(y)
        if not run.tracker.locked:
            break
        assert run.replans==0
    assert run.state=="unverified" and run.result()["colorOffset"]==.15
    for _ in range(4):
        frame(y)
        assert run.replans==0 and run.result()["seconds"]==previous["seconds"]
        assert np.array_equal(q,run.trial.w.d.qpos) and np.array_equal(v,run.trial.w.d.qvel)
    side.color=color.copy()
    for _ in range(3):
        frame(y)
    assert run.replans==1 and run.state=="tracking"


@pytest.mark.skipif(not GRID.exists(),reason="Prepare kitchen assets")
@pytest.mark.parametrize("robot",["g1","go2"])
def test_shorter_route_carries_obstacle_across_camera_motion(monkeypatch,robot):
    """Use real robot state with controlled projections to isolate the handoff."""
    from dataclasses import replace
    import torch
    from pipeline.training.vision import SideView, SIDE_OFFSETS
    from pipeline.training.vision_floor import FloorImage
    torch.set_num_threads(1)
    run=CameraRun(robot,"avocado")
    # This fixture uses a uniform synthetic image and supplies its own
    # floor projections. Scan color is exercised with registered RGB views.
    monkeypatch.setattr(run,"floor_color",None)
    color=np.full((512,512,3),100,dtype=np.uint8)
    side_color=color.copy()
    bottle=replace(obs(.65,"bottle"),xy=np.array([2.16,.65]),surface=np.array([[2.16,.65]]),
                   pixels=(np.array([80]),np.array([100])))
    visible=np.ones(run.floor.points.shape[:2],bool)
    hidden=visible.copy()
    hidden[29:34,37:43]=False
    rgb=np.full(run.floor.points.shape,100,dtype=np.float32)
    def sample(pose,image,*_):
        return FloorImage(rgb,hidden if image is side_color and hide else visible)
    monkeypatch.setattr(run.floor,"sample",sample)
    hide=False
    def frame(y,*,obstacle=False,right=True):
        depth=floor_ranges(run.pose,run.floor.plane)
        if obstacle:
            depth[80,100]=1200
        views=[SideView(offset,floor_ranges(run.pose,run.floor.plane,offset),[],
                        side_color if right and offset>0 else None) for offset in SIDE_OFFSETS]
        run.advance([obs(y),bottle] if obstacle else [obs(y)],.08,depth,
                    color=color,side_views=views)
    for _ in range(3):
        frame(1.8)
    frame(1.8,obstacle=True)
    assert run.state=="blocked" and run.floor.obstacles.any()
    body=run.trial.w.d
    q,v=body.qpos.copy(),body.qvel.copy()
    for _ in range(4):
        frame(1.,obstacle=True,right=False)
        assert run.replans==0 and np.array_equal(q,body.qpos) and np.array_equal(v,body.qvel)
    for _ in range(4):
        frame(1.,obstacle=True)
    assert run.replans==1 and run.floor.disputed.any() and not run.clearance.ranges.any()
    assert not np.array_equal(q,body.qpos)
    q,v=body.qpos.copy(),body.qvel.copy()
    hide=True
    for _ in range(6):
        frame(1.8)
        assert run.replans==1 and np.array_equal(q,body.qpos) and np.array_equal(v,body.qvel)
    assert run.state=="unverified"
    hide=False
    for _ in range(3):
        frame(1.8)
    assert run.replans==2 and run.state=="tracking" and not run.floor.disputed.any()


@given(st.permutations([0,1,2]),st.integers(1,12),st.floats(.20,.35))
def test_distant_decoy_cannot_clear_a_merged_pair(order,frames,gap):
    tracker=Tracker("avocado")
    items=[obs(),obs(1.+gap,"bottle"),obs(2.,"bottle")]
    for _ in range(2):
        tracker.update([items[i] for i in order])
    assert tracker.locked
    for _ in range(frames):
        assert tracker.update([items[i] for i in order if i!=1])=="separate"
        assert not tracker.locked and tracker.review is None
    # All three returning while two are still touching cannot clear the hold.
    assert tracker.update(items)=="separate"
    items[1]=obs(1.48,"bottle")
    assert tracker.update(items)=="confirming"
    assert tracker.update(items)=="tracking"


@given(st.floats(.04,1.4),st.floats(.05,.5),st.booleans())
def test_split_clearance_keeps_the_nearest_veto_and_only_defers_far_cells(y,gap,reverse):
    from pipeline.training.vision import Clearance
    from pipeline.training.vision_floor import FloorWatch
    floor=FloorWatch([0.,0.,0.])
    check=Clearance()
    near=np.array([[2.01,y]])
    far=np.array([[2.21,y+gap]])
    entries=[(near,1200,1),(far,1800,2)]
    image=np.zeros((192,192),dtype=np.uint16)
    for surface,mm,column in entries[::-1] if reverse else entries:
        floor.remember_surface(surface)
        # The center ray saw both surfaces in succession.
        idx=np.array([0,0]),np.array([0,column])
        image[idx]=mm
        check.register(idx,image,np.repeat(surface[:,1],2))
    boundary=floor.first_deferred_row(-.91,y-.40)
    assert boundary is not None
    image.fill(2100)
    image[0,2]=0
    # The far object still fills a previously near ray. Its depth must
    # prove the near surface left without having to see through the far one.
    image[0,0]=1800
    assert not check.clear(image)
    assert check.clear(image,defer_from=boundary)
    image[0,0]=1215
    assert not check.clear(image,defer_from=boundary)
    image[0,0]=1216
    assert check.clear(image,defer_from=boundary)
    for col in (0,1):
        image[0,col]=0
        assert not check.clear(image,defer_from=boundary)
        image[0,col]=2100
    floor.accept(None,defer_from=boundary)
    assert floor.disputed.sum()==floor.deferred.sum()==1
    assert np.all(floor.y[floor.deferred.any(axis=1)]-.01>y)


@given(st.floats(.25,.36),st.floats(-.02,.02),st.permutations([0,1,2]),st.booleans())
def test_position_exchange_with_unchanged_detection_count_holds(gap,jitter,order,decoy):
    from dataclasses import replace
    t=Tracker("avocado")
    target=obs(1.5)
    bottle=obs(1.5-gap,"bottle")
    extra=obs(2.1,"lantern")
    def ordered(*pair):
        items=[*pair,extra]
        return [items[i] for i in order if i<2 or decoy]
    assert t.update(ordered(target,bottle))=="confirming"
    assert t.update(ordered(target,bottle))=="tracking"
    shifted=replace(target,xy=bottle.xy+np.array([.12,jitter]))
    other=replace(bottle,xy=target.xy+np.array([-.12,jitter]))
    assert t.update(ordered(shifted,other))=="separate"
    assert t.update(ordered(target,bottle))=="separate"
    assert not t.locked and t.pending is None and t.review is None
    assert t.update([target])=="review"
    t.confirm_identity()
    assert t.update([target])=="confirming"
    assert t.update([target])=="tracking"


@given(st.floats(.25,.36),st.booleans())
def test_nearby_stationary_object_allows_a_target_to_move_away(gap,reverse):
    t=Tracker("avocado")
    target=obs(1.5)
    bottle=obs(1.5-gap,"bottle")
    for frame in ([target,bottle],[target,bottle]):
        t.update(frame[::-1] if reverse else frame)
    assert t.locked
    moved=obs(1.85)
    assert t.update([moved,bottle])=="confirming"
    assert t.update([bottle,moved])=="tracking"
    assert not t.identity_uncertain
