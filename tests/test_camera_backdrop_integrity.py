import gzip
import json
from pathlib import Path
import runpy
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from pipeline.training import discovery_backdrop as backdrop, semantic_lift, vision_camera
from pipeline.training.discovery_service import DiscoveryJobs


TASK = "Pick up the fish"
IDENT = "1" * 24


@pytest.fixture
def model_data():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody>
          <geom name="floor" type="plane" size="0 0 .1" rgba=".2 .2 .2 1"/>
          <body name="pelvis" pos="2.05 -.2 .94" quat="0 0 0 1"/>
        </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model,data)
    return model,data


@pytest.fixture
def scan_path(request, monkeypatch, tmp_path):
    kind = request.param
    if kind=="registered_scan":
        assert backdrop.SPLAT.is_file(), "Fetch the real scan with node scripts/fetch-sample.mjs --asset=splat"
        return backdrop.SPLAT
    path = tmp_path / backdrop.SPLAT.name
    if kind=="mismatched_scan":
        path.write_bytes(gzip.compress(struct.pack("<IIIBBBB",backdrop.MAGIC,2,1,0,8,0,0)+b"\0"*19))
    elif kind=="corrupt_scan":
        path.write_bytes(b"not an SPZ")
    elif kind=="truncated_scan":
        path.write_bytes(gzip.compress(b"truncated")[:-3])
    monkeypatch.setattr(backdrop,"SPLAT",path)
    return path


def run_service(jobs):
    run = dict(task=TASK,seed=41,layout="tabletop",room="kitchen",progress={})
    result = dict(status="failed")
    jobs._semantic(run,result,check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None)
    return result


@pytest.mark.parametrize(("scan_path","status"),[
    ("missing_scan","missing_scan"),("corrupt_scan","corrupt_scan"),
    ("truncated_scan","corrupt_scan"),("mismatched_scan","mismatched_scan"),
],indirect=["scan_path"],ids=["missing","garbage","truncated-gzip","wrong-valid-spz"])
def test_nonregistered_capture_and_service_refusal(scan_path,status,model_data,monkeypatch,tmp_path):
    model,data = model_data
    camera = vision_camera.HeadCamera(model,kitchen=True)
    camera.capture(data,step=0,phase="search")
    info = camera.backdrop_provenance()
    assert backdrop.backdrop_status(scan_path)["status"]==status
    assert info["status"] == status
    assert not info["registered_kitchen"] and info["total_frames"]==1
    assert info["fallback"] == (status!="mismatched_scan")
    assert info["sample_free"] == (status=="missing_scan")
    assert (info["actual_sha256"] is None) == (status=="missing_scan")
    nominal = dict(success=True,frames=[],camera_backdrop=info,observation=dict(backdrop=info))
    monkeypatch.setattr(semantic_lift,"nominal_lift",lambda *a,**kw: ({},nominal,"search"))
    save = Mock()
    monkeypatch.setattr(semantic_lift,"save_skill",save)
    result = run_service(DiscoveryJobs(tmp_path))
    assert result["status"]=="failed" and result["failure_code"]=="camera_backdrop_"+status
    assert result["camera_backdrop"]==info and result["error"]==info["reason"]
    save.assert_not_called()


def test_real_scan_is_composited_and_cached_cameras_notice_removal(model_data, monkeypatch, tmp_path):
    assert backdrop.SPLAT.is_file(), "Fetch the real scan with node scripts/fetch-sample.mjs --asset=splat"
    path = tmp_path / backdrop.SPLAT.name
    path.symlink_to(backdrop.SPLAT)
    monkeypatch.setattr(backdrop,"SPLAT",path)
    model,data = model_data
    camera = vision_camera.HeadCamera(model,kitchen=True)
    assert camera.backdrop_provenance()["status"]=="not_captured"
    registered = camera.capture(data,step=0,phase="search")
    info = camera.backdrop_provenance()
    assert info["status"]=="registered_scan" and info["registered_kitchen"]
    assert info["composited_frames"]==1 and info["actual_sha256"]==backdrop.EXPECTED_SPLAT_SHA256
    path.unlink()
    missing = camera.capture(data,step=1,phase="search")
    assert np.any(registered.rgb!=missing.rgb) and np.any(registered.depth!=missing.depth)
    info = camera.backdrop_provenance()
    assert info["status"]=="missing_scan" and not info["registered_kitchen"]
    assert (info["composited_frames"],info["total_frames"])==(1,2)


@pytest.mark.parametrize("disabled",[False,True])
def test_sample_free_override_is_not_registered(disabled,model_data,monkeypatch):
    model,data = model_data
    def synthetic(*, width,height,**kwargs):
        return np.full((height,width,3),255,np.uint8),np.full((height,width),.5,np.float32)

    monkeypatch.setattr(vision_camera,"kitchen_background",None if disabled else synthetic)
    camera = vision_camera.HeadCamera(model,kitchen=True)
    camera.capture(data,step=0,phase="search")
    info = camera.backdrop_provenance()
    assert info["status"]=="synthetic_override"
    assert info["sample_free"] and not info["registered_kitchen"] and info["fallback"]==disabled


def test_archived_provenance_is_read_without_reclassifying_or_rewriting(tmp_path):
    jobs = DiscoveryJobs(tmp_path)
    record = dict(id=IDENT,room="kitchen",kind="semantic-lift",status="passed")
    jobs._archive(record,{})
    file = tmp_path / (IDENT+".json")
    old = file.read_bytes()
    legacy = jobs.read(IDENT)
    assert legacy["camera_backdrop"]["status"]=="legacy_unrecorded"
    assert legacy["camera_backdrop"]["registered_kitchen"] is False
    assert file.read_bytes()==old and "camera_backdrop" not in record
    fresh = dict(status="missing_scan",registered_kitchen=False)
    jobs._archive(dict(record,observation=dict(backdrop=fresh)),{})
    assert jobs.read(IDENT)["observation"]["backdrop"]==fresh
    assert "camera_backdrop" not in jobs.read(IDENT)


def test_positive_cli_reports_fallback_without_saving(monkeypatch, tmp_path, capsys):
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/qualify-semantic-lift.py"))["main"]
    info = dict(status="missing_scan",registered_kitchen=False,reason="Kitchen scan missing.")
    result = dict(success=True,camera_backdrop=info)
    monkeypatch.setattr(semantic_lift,"nominal_lift",lambda *a,**kw: ({},result,"search"))
    save = Mock()
    monkeypatch.setattr(semantic_lift,"save_skill",save)
    assert cli(["--query",TASK,"--skill-library",str(tmp_path/"skills.json")])==1
    report = json.loads(capsys.readouterr().out)
    case, = report["cases"]
    assert not report["registered_kitchen_success"] and report["camera_backdrop"]==[info]
    assert not case["passed"] and case["success"] and case["failure_code"]=="camera_backdrop_missing_scan"
    save.assert_not_called()


@pytest.mark.parametrize(("scan_path","status"),[
    ("registered_scan","registered_scan"),("missing_scan","missing_scan"),("corrupt_scan","corrupt_scan"),
],indirect=["scan_path"],ids=["registered","missing","corrupt"])
def test_replay_captures_current_scan_not_saved_skill_claim(scan_path,status,model_data,monkeypatch,tmp_path):
    model,data = model_data

    class Bench:
        def __init__(self,*args,**kwargs):
            self.model,self.visuals = model,()

        def execute(self,program,*,camera,**kwargs):
            camera.capture(data,(),0)
            return dict(evidence={},frames=[])

    class Tracker:
        selection = error = None
        first_seen = {}
        selected_views = ()

        def __init__(self,*args,**kwargs):
            pass

        def recognize(self,*args):
            self.selection = dict(status="selected")

        def update(self,*args):
            return ()

    fake_model = SimpleNamespace(score=None,embed=None)
    monkeypatch.setattr(semantic_lift.semantic_model,"load",lambda:fake_model)
    monkeypatch.setattr(semantic_lift.semantic_owl,"load",lambda:fake_model)
    monkeypatch.setattr(semantic_lift.semantic_scene,"scene",lambda *a,**kw: ())
    monkeypatch.setattr(semantic_lift,"ManipulationBench",Bench)
    monkeypatch.setattr(semantic_lift,"SemanticTracker",Tracker)
    monkeypatch.setattr(semantic_lift,"manipulation_verdict",lambda *a: (True,1.))
    monkeypatch.setattr(semantic_lift,"verify_lift_identity",lambda r,*a,**kw: r)
    library = tmp_path / semantic_lift.LIBRARY_NAME
    library.write_text(json.dumps({"older":dict(task=TASK,seed=41,layout="tabletop",categories=None,
        segments=[["hold","",0.,0.,0.,0.,40]],provenance=semantic_lift.PROVENANCE,
        visual_reference=[1.]+[0.]*(semantic_lift.semantic_model.EMBEDDING_SIZE-1),
        camera_backdrop=dict(status="registered_scan",registered_kitchen=True))}))
    skill = semantic_lift.load_skill(library,TASK)
    replay = semantic_lift.evaluate(skill,allow_replan=False)
    info = replay["camera_backdrop"]
    assert backdrop.backdrop_status(scan_path)["status"]==status
    assert replay["success"] and replay["mode"]=="frozen"
    assert info["status"]==status
    assert info==replay["observation"]["backdrop"] and info["recognition"]["total_frames"]==1
    registered = status=="registered_scan"
    assert semantic_lift.registered_kitchen_success(replay)==registered
    result = run_service(DiscoveryJobs(tmp_path))
    assert (result["status"]=="passed")==registered and result["source"]=="frozen_replay"
    assert result["camera_backdrop"]["status"]==status
    if registered:
        assert result["revalidation"]["registered_kitchen_passed"]==3
    else:
        assert result["failure_code"]=="camera_backdrop_"+status
        previous = library.read_bytes()
        with pytest.raises(semantic_lift.UnregisteredBackdrop) as exc:
            semantic_lift.save_skill(library,skill,require_registered_kitchen=True)
        assert exc.value.failure_code=="camera_backdrop_"+status
        assert library.read_bytes()==previous
