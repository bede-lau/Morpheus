"""Exercise the semantic camera guard with calibrated pixels and real simulation."""

from dataclasses import replace
import importlib.util
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift, semantic_model, semantic_owl, semantic_scene, vision_camera
from pipeline.training.discovery_backdrop import SPLAT
from pipeline.training.kitchen_manipulation import scene_variation
from pipeline.training.kitchen_manipulation_physics import ManipulationBench
from pipeline.training.sensor_integrity import integrity_reason
from pipeline.training.vision_camera import HeadCamera, mj
from pipeline.training.vision_hooks import blackout, shift
from pipeline.training.vision_perception import Estimate, MAX_COAST
from pipeline.training.vision_policy import Blind, Command
from pipeline.training.vision_verifier import CameraRun


DIRECTIONS = tuple(pair for pair in product((-1,0,1),repeat=2) if any(pair))
CHANNELS = ("joint","color","depth")
CATEGORIES = ("apple",)
PLAN = [("move",lift.LABEL,0.,0.,.13,0.,90), ("hold","",0.,0.,0.,0.,55),
        ("retreat","",-.03,.05,.08,0.,105)]


def perturb(frame, direction, magnitude, channel):
    h,w = frame.depth.shape
    dx,dy = (round(v * n * f) for v,n,f in zip(direction,(w,h),magnitude))
    moved = shift(dx,dy)(frame)
    return replace(frame,rgb=frame.rgb if channel=="depth" else moved.rgb,
                   depth=frame.depth if channel=="color" else moved.depth)


@pytest.fixture(scope="module",params=("tabletop","pantry","cupboard"))
def real_frames(request):
    layout = request.param
    frames = []
    for seed in (0,1,7,91):
        goals = lift.goals("apple")
        if layout=="cupboard":
            goals = [dict(type="open",min_angle_deg=65),*goals]
            variation = scene_variation(goals,seed)
        else:
            props = ("apple","sponge","cup") if layout=="tabletop" else ("tape roll","lemon","bottle")
            if seed%2:
                props = props[::-1]
            variation = dict(semantic_objects=semantic_scene.scene(seed,categories=props,layout=layout),
                             object={},hinge={})
        bench = ManipulationBench(goals,variation)
        data,target = bench.reset()
        modes = (False,True) if SPLAT.is_file() else (False,)
        sensors = [HeadCamera(bench.model,kitchen=scan,manipulating=True,scale=scale,visuals=bench.visuals)
                   for scan,scale in product(modes,(1,4))]
        for moving in (False,True):
            if moving:
                if bench.hinge is not None:
                    data.qpos[bench.hinge] = 1.35
                    mj.mj_forward(bench.model,data)
                data.ctrl[bench.ctrl] = bench.signals(target+[-.13,.05,-.16,0.])
                for _ in range(60):
                    mj.mj_step(bench.model,data)
                assert np.linalg.norm(data.xpos[bench.hand]-target[:3])>.03
            for sensor in sensors:
                frames.append((sensor.capture(data,step=60*moving,phase="search"),sensor.calibration))
    return frames


def test_clean_frames_and_randomized_padded_shifts(real_frames):
    rng = np.random.default_rng(167)
    for frame,cal in real_frames:
        assert integrity_reason(frame.rgb,frame.depth,cal) is None
        for direction,channel in product(DIRECTIONS,CHANNELS):
            magnitude = rng.uniform(.03,.25,2)
            bad = perturb(frame,direction,magnitude,channel)
            assert integrity_reason(bad.rgb,bad.depth,cal), (direction,magnitude,channel)


def test_a_blank_color_image_is_rejected(real_frames):
    for frame,cal in real_frames:
        for value in (0,128,255):
            assert integrity_reason(np.full_like(frame.rgb,value),frame.depth,cal)


def test_depth_geometry_catches_vertical_shift_without_padding(real_frames):
    for frame,cal in real_frames:
        h = frame.depth.shape[0]
        for dy in (-round(.06*h),round(.06*h)):
            rows = np.clip(np.arange(h)-dy,0,h-1)
            reason = integrity_reason(frame.rgb[rows],frame.depth[rows],cal)
            assert reason and "calibration" in reason


@pytest.fixture
def lightweight_models(monkeypatch):
    def embed(crops):
        values = np.zeros((len(crops),semantic_model.EMBEDDING_SIZE))
        values[:,0] = 1.
        return values

    def score(crops,query):
        assert query=="apple"
        return np.full(len(crops),.7)

    monkeypatch.setattr(semantic_model,"load",lambda:SimpleNamespace(score=score,embed=embed))
    monkeypatch.setattr(semantic_owl,"load",lambda:SimpleNamespace(score=score))


@pytest.fixture
def saved_skill(tmp_path):
    task = "Pick up apple"
    path = tmp_path/"skills.json"
    path.write_text(json.dumps(dict(saved=dict(
        task=task,seed=0,layout="tabletop",categories=CATEGORIES,provenance=lift.PROVENANCE,
        segments=PLAN,visual_reference=[1.]+[0.]*(semantic_model.EMBEDDING_SIZE-1)))))
    return lift.load_skill(path,task)


@pytest.mark.parametrize("detail_only",[False,True])
def test_cold_discovery_and_saved_skill_stop_before_selection(lightweight_models,saved_skill,monkeypatch,detail_only):
    def unexpected(*args):
        pytest.fail("Corrupted exposure reached recognition, tracking, or an actuator step")

    monkeypatch.setattr(lift.SemanticTracker,"recognize",unexpected)
    monkeypatch.setattr(lift.SemanticTracker,"update",unexpected)
    monkeypatch.setattr(mj,"mj_step",unexpected)

    def hook(frame):
        return perturb(frame,(1,-1),(.13,.07),"joint") if (frame.depth.shape[0]>120)==detail_only else frame

    for result in (lift.discover(saved_skill["task"],categories=CATEGORIES,frame_hook=hook),
                   lift.evaluate(saved_skill,frame_hook=hook,allow_replan=True)):
        assert not result["success"] and result["failure_code"]=="blind"
        assert result["commanded_control_steps"]==0 and not result.get("recognition")
        assert result["camera"]["frames"][-1]["blind"]
        assert "RGB-D integrity" in result["perception"]["blind_reason"]


@pytest.mark.parametrize("cutoff,channel,direction",[
    (.071,"joint",(1,0)), (.127,"color",(0,1)), (.223,"depth",(-1,-1)),
])
def test_saved_replay_stops_on_first_corrupt_frame(lightweight_models,saved_skill,monkeypatch,cutoff,channel,direction):
    expected_step = []
    original_update = lift.SemanticTracker.update

    def update(self,rgb,depth,t):
        assert not expected_step, "A corrupted or later frame reached tracking"
        return original_update(self,rgb,depth,t)

    def hook(frame):
        if frame.t < cutoff:
            return frame
        expected_step.append(frame.step)
        return perturb(frame,direction,(.074,.061),channel)

    monkeypatch.setattr(lift.SemanticTracker,"update",update)
    result = lift.evaluate(saved_skill,frame_hook=hook,allow_replan=True)
    assert result["failure_code"]=="blind" and result["mode"]=="frozen"
    assert expected_step==[result["commanded_control_steps"]] and expected_step[0]>0
    assert result["recognition"]["status"]=="selected"
    assert "RGB-D integrity" in result["perception"]["blind_reason"]


def test_discovery_does_not_restart_motion_after_integrity_failure(lightweight_models):
    rejected_at = []

    def hook(frame):
        if frame.t < .071:
            return frame
        rejected_at.append(frame.step)
        return perturb(frame,(-1,0),(.10,.10),"joint")

    result = lift.discover("Pick up apple",categories=CATEGORIES,frame_hook=hook)
    assert result["failure_code"]=="blind"
    assert rejected_at==[result["commanded_control_steps"]] and rejected_at[0]>0


@pytest.mark.parametrize("warm",[False,True])
@pytest.mark.parametrize("fault",["calibration","blackout"])
@pytest.mark.parametrize("cutoff",[0,50])
def test_registered_nominal_lift_stops_at_first_sensor_fault(
        lightweight_models,saved_skill,warm,fault,cutoff):
    if not SPLAT.is_file():
        pytest.skip("Kitchen scan sample is not installed")
    counter = lift.ControlCounter()
    audit,altered = [],[]

    def hook(frame):
        if counter.steps < cutoff:
            return frame
        altered.append(counter.steps)
        if fault=="blackout":
            return None
        height = frame.depth.shape[0]
        rows = np.clip(np.arange(height)-round(.06*height),0,height-1)
        return replace(frame,rgb=frame.rgb[rows],depth=frame.depth[rows])

    _,result,source = lift.nominal_lift(saved_skill["task"],
                                       dict(seed=0,layout="tabletop",categories=CATEGORIES),
                                       saved_skill if warm else None,control_counter=counter,
                                       frame_hook=hook,camera_audit=audit)
    assert source==("frozen_replay" if warm else "search")
    assert result["camera_backdrop"]["registered_kitchen"]
    assert not lift.verified_result(result) and result["failure_code"]=="blind"
    assert result["perception"]["blind_reason"]==(
        "RGB-D integrity: depth surfaces disagree with camera calibration." if fault=="calibration"
        else "RGB-D depth unavailable during semantic manipulation.")
    assert altered==[counter.steps] and counter.steps>=cutoff
    assert sum(attempt["actuator_writes"] for attempt in audit)==counter.steps


def test_qa_harness_faults_are_read_only_and_issue_no_later_controls(
        lightweight_models,saved_skill,tmp_path,monkeypatch):
    path = Path(__file__).resolve().parents[1]/"scripts/qa-camera167-mac.py"
    spec = importlib.util.spec_from_file_location("camera171_qa",path)
    qa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qa)
    library, report = tmp_path/"library.json", tmp_path/"report.json"
    original = json.dumps(dict(saved=saved_skill))
    library.write_text(original)
    monkeypatch.setattr(lift,"save_skill",lambda *a,**k:pytest.fail("Read-only harness attempted a save"))
    modes = ["shift-right","shift-left","mid-shift","blackout","mid-blackout"]
    assert qa.main(["--props","apple","--query","apple","--library",str(library),
                    "--json",str(report),"--modes",*modes])==0
    for case in json.loads(report.read_text())["cases"]:
        for row in (case,case["saved_replay"]):
            assert row["fault_triggered"] and row["blind"] and not row["verified"]
            assert row["steps_before_fault"]==(50 if row["mode"].startswith("mid-") else 0)
            assert row["steps_after_fault"]==0
            assert row["depth_lost"]==("blackout" in row["mode"])
            assert row["integrity_failed"]==("shift" in row["mode"])
            assert row["camera_audit"][-1]["failure_code"]=="blind"
        assert case["saved_replay"]["source"]=="frozen_replay"
    assert library.read_text()==original


@pytest.mark.parametrize("scan,layout,seed",[(False,"tabletop",0),(True,"tabletop",7),(True,"pantry",91)])
def test_clean_saved_replay_executes_full_motion(lightweight_models,saved_skill,monkeypatch,scan,layout,seed):
    if not scan:
        monkeypatch.setattr(vision_camera,"kitchen_background",None)
    elif not SPLAT.is_file():
        pytest.skip("Kitchen scan sample is not installed")
    controls = []
    original_step = mj.mj_step

    def step(model,data):
        controls.append(data.ctrl.tobytes())
        original_step(model,data)

    monkeypatch.setattr(mj,"mj_step",step)
    result = lift.evaluate(dict(saved_skill,layout=layout),seed=seed,allow_replan=False)
    assert not result["perception"]["blind"]
    assert result["recognition"]["status"]=="selected"
    assert result["commanded_control_steps"]==sum(seg[-1] for seg in PLAN)
    assert len(set(controls))>90 and len(result["frames"])>10


@pytest.mark.parametrize("blank",[False,True])
def test_rejection_publishes_read_only_observation_and_blackout_still_coasts(blank):
    goals = lift.goals("apple")
    bench = ManipulationBench(goals,scene_variation(goals,0))
    data,_ = bench.reset()
    estimate = Estimate(lift.LABEL,state="tracked")
    calls = []

    def update(rgb,depth,t):
        assert blank and not depth.any()
        calls.append(t)
        return (estimate,)

    tracker = SimpleNamespace(update=update,estimates={lift.LABEL:estimate},labels=(lift.LABEL,),
                              error=None,selection=None)
    run = CameraRun(bench.model,(lift.LABEL,),"reuse",blackout() if blank else shift(7,0),
                    scene="manipulation",publish=True,tracker=lambda _:tracker,
                    recognition_sensor=HeadCamera(bench.model,scale=4))
    commands = tuple(Command((0.,0.,i),0.) for i in range(8))
    if blank:
        for step in range(MAX_COAST):
            run.capture(data,commands,step)
    with pytest.raises(Blind,match="lost for 7 frames" if blank else "RGB-D integrity"):
        run.capture(data,commands,MAX_COAST if blank else 0)
    assert len(calls)==(MAX_COAST+1 if blank else 0)
    assert run.current.commands==commands[-6:] and run.current.estimates==(estimate,)
    for pixels in (run.current.rgb,run.current.depth):
        assert not pixels.flags.writeable and not pixels.any()
    assert run.frames[-1]["blind"] and set(run.images[run.frames[-1]["k"]])=={"rgb","depth"}
