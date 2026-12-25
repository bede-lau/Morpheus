import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift
from pipeline.training import vision_verifier
from pipeline.training.vision_camera import Frame, calibration
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Command, Observation
from pipeline.training.vision_verifier import CameraRun
from test_semantic_nominal_transfer import SCENE, TASK, saved_skill


@pytest.fixture
def cli():
    path = Path(__file__).resolve().parents[1]/"scripts/qualify-semantic-lift.py"
    spec = importlib.util.spec_from_file_location("qualify_warm",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("kind", ["blackout-initial","blackout-mid","shift","occlusion",None])
def test_warm_loads_under_grayscale_and_never_saves(cli,tmp_path,monkeypatch,capsys,kind):
    path = tmp_path/"skills.json"
    saved = saved_skill()
    original = json.dumps({TASK:saved}).encode()
    path.write_bytes(original)
    raw = Frame(np.full((2,8,3),(30,60,90),np.uint8),np.full((2,8),.8,np.float32),0.,0,"reuse")
    seen = []

    def exercise(hook,counter,audit):
        frame = hook(raw)
        if kind=="blackout-initial" or kind=="blackout-mid" and counter.steps>=50:
            assert frame is None
        else:
            assert np.all(frame.rgb[...,0]==frame.rgb[...,2])
            if kind=="shift":
                assert not frame.depth[:,0].any() and (frame.depth[:,1:]==.8).all()
            if kind=="occlusion":
                assert not frame.depth[:,2:6].any() and (frame.depth[:,:2]==.8).all()
        if kind=="blackout-mid":
            for _ in range(50):
                counter.issued()
            assert hook(raw) is None
        seen.append(hook)
        audit.append(dict(initial_image_sha256="digest",actuator_writes=counter.steps))

    def nominal(task,scene,skill,*,frame_hook,control_counter,camera_audit,**kwargs):
        assert skill==json.loads(original)[TASK]
        exercise(frame_hook,control_counter,camera_audit)
        success = kind not in ("blackout-initial","blackout-mid")
        backdrop = dict(status="registered_scan",registered_kitchen=True)
        return skill,dict(success=success,failure_code=None if success else "blind",
                          camera_backdrop=backdrop),"frozen_replay"

    def held(skill,*,frame_hook,control_counter,camera_audit,**kwargs):
        exercise(frame_hook,control_counter,camera_audit)
        return dict(passed=3,total=3,registered_kitchen_passed=3)

    monkeypatch.setattr(lift,"nominal_lift",nominal)
    monkeypatch.setattr(lift,"revalidate",held)
    monkeypatch.setattr(lift,"save_skill",lambda *a,**k:pytest.fail("Read-only qualification attempted a save"))
    args = ["--warm-read-only","--skill-library",str(path),"--query",TASK,"--grayscale"]
    success = kind not in ("blackout-initial","blackout-mid")
    assert cli.main(args+(["--intervention",kind] if kind else []))==int(not success)
    report = json.loads(capsys.readouterr().out)
    assert report["cases"][0]["source"]=="frozen_replay"
    assert report["actuator_writes"]==report["commanded_control_steps"]==(50 if kind=="blackout-mid" else 0)
    assert len(seen)==(2 if success else 1) and all(h is seen[0] for h in seen)
    assert path.read_bytes()==original


def test_warm_report_cannot_alias_library(cli,tmp_path):
    path = tmp_path/"skills.json"
    path.write_bytes(b"{}")
    alias = tmp_path/"alias.json"
    alias.hardlink_to(path)
    with pytest.raises(SystemExit,match="2"):
        cli.main(["--warm-read-only","--skill-library",str(path),"--query",TASK,"--json",str(alias)])
    assert path.read_bytes()==b"{}"


def test_frozen_and_held_attempts_receive_fresh_hooked_tracking_and_recognition(monkeypatch):
    for module in (lift.semantic_model,lift.semantic_owl):
        monkeypatch.setattr(module,"load",lambda:SimpleNamespace(score=None,embed=None))
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[dict(category="mug")])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k:SimpleNamespace(model=None,visuals=()))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k:None)
    monkeypatch.setattr(vision_verifier,"HeadCamera",lambda *a,**k:None)
    raw = Frame(np.full((2,2,3),5,np.uint8),np.full((2,2),.8,np.float32),0.,0,"reuse")
    calls = []

    def hook(frame):
        calls.append(frame)
        return replace(frame,rgb=np.full_like(frame.rgb,17))

    def trial(bench,plan,*,frame_hook,initial_recognition,policy_audit,phase,**kwargs):
        assert frame_hook is hook and initial_recognition is None
        tracker = SimpleNamespace(selection=None,error=None,update=lambda rgb,*a:checked(rgb))
        def checked(rgb):
            assert (rgb==17).all()
            return ()
        def recognize(rgb,*a):
            checked(rgb)
            tracker.selection = {}
        tracker.recognize = recognize
        sensor = SimpleNamespace(capture=lambda *a,**k:raw,calibration=calibration(),pixel_scale=4)
        camera = CameraRun(None,(),phase,frame_hook,scene="manipulation",tracker=lambda _:tracker,
                           recognition_sensor=sensor)
        camera.sensor = sensor
        camera.policy_audit = policy_audit
        camera.capture(None,(),0)
        return dict(success=True,mode="frozen",reason=None,perception={"blind":False}),camera.current,()

    monkeypatch.setattr(lift,"_trial",trial)
    monkeypatch.setattr(lift,"verify_lift_identity",lambda result,*a,**k:result)
    audit,counter = [],lift.ControlCounter()
    skill,_,source = lift.nominal_lift(TASK,SCENE,saved_skill(),control_counter=counter,
                                      frame_hook=hook,camera_audit=audit)
    held = lift.revalidate(skill,scene=SCENE,starts=3,control_counter=counter,
                           frame_hook=hook,camera_audit=audit)
    assert source=="frozen_replay" and held["passed"]==3
    assert len(calls)==2*len(audit)==8
    digest = CameraRun._image_digest(np.full_like(raw.rgb,17),raw.depth)
    assert [entry["pose_seed"] for entry in audit]==[None,907,908,909]
    assert all(entry["source"]=="frozen_replay" and entry["initial_image_sha256"]==digest
               and entry["recognition_image_sha256"]==digest for entry in audit)


@pytest.mark.parametrize("fallback",["staged_depth_pinch","vertical"])
def test_replanned_held_fallbacks_keep_the_hook(monkeypatch,fallback):
    for module in (lift.semantic_model,lift.semantic_owl):
        monkeypatch.setattr(module,"load",lambda:SimpleNamespace(score=None,embed=None))
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[dict(category="mug")])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k:SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k:None)
    monkeypatch.setattr(lift,"_yaw_recoveries",lambda *_:())
    monkeypatch.setattr(lift,"depth_pinch",lambda *_:(.56,.04,-.145,.6) if fallback!="vertical" else None)
    monkeypatch.setattr(lift,"verify_lift_identity",lambda result,*a,**k:result)
    skill = saved_skill()
    skill.pop("grasp_frame")
    vertical = [("grip","",0.,0.,0.,.04,30)]
    generic = [("grip","",0.,0.,0.,.053,30),("retreat","",0.,0.,.13,.053,80)]
    monkeypatch.setattr(lift,"_vertical_recovery",lambda *_:vertical)
    def learn(initial,run,**kw):
        run(generic)
        return generic,[0.]
    monkeypatch.setattr(lift,"learn",learn)
    commands = (Command((.55,.02,-.13),.053),Command((.55,.02,.14),.053))
    estimates = (Estimate(lift.LABEL,(.55,.02,-.13),(.12,.06,.05),20,1.,"tracked"),)
    calls = []
    raw = Frame(np.zeros((2,2,3),np.uint8),np.ones((2,2),np.float32),0.,0,"reuse")

    def hook(frame):
        calls.append(frame)
        return replace(frame,rgb=np.full_like(frame.rgb,22))

    def trial(bench,plan,*,frame_hook,initial_recognition,policy_audit,capture_cloud,
              watch_approach=False,fresh_approach=False,**kwargs):
        assert frame_hook is hook and initial_recognition is None
        frame = frame_hook(raw)
        if not plan:
            capture_cloud(([],0.))
        policy_audit["initial_image_sha256"] = CameraRun._image_digest(frame.rgb,frame.depth)
        return (dict(success=fresh_approach or plan==vertical,score=0.,reason=None,
                     perception={"blind":watch_approach},_approach_lock_lost=watch_approach),
                Observation(frame.rgb,frame.depth,{},commands,estimates),())

    monkeypatch.setattr(lift,"_trial",trial)
    audit = []
    held = lift.revalidate(skill,scene=SCENE,starts=1,frame_hook=hook,camera_audit=audit,clock=lambda:0.)
    assert held["passed"]==1
    expected = ["frozen_replay","replan","depth_pinch","staged_depth_pinch"] if fallback!="vertical" else [
        "frozen_replay","replan","replan","vertical","vertical"]
    assert [e["source"] for e in audit]==expected
    assert len(calls)==len(audit)
    assert all(e["initial_image_sha256"]==CameraRun._image_digest(np.full_like(raw.rgb,22),raw.depth)
               for e in audit)
