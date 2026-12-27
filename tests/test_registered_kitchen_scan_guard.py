from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import discovery_backdrop as backdrop, semantic_lift as lift
from pipeline.training.discovery_service import DiscoveryJobs


TASK = "Pick up apple"
SCENE = dict(seed=0,layout="tabletop",categories=["apple"])
CLI = Path(__file__).resolve().parents[1]/"scripts/qualify-semantic-lift.py"


@pytest.fixture
def library(tmp_path):
    path = tmp_path/lift.LIBRARY_NAME
    path.write_text(json.dumps(dict(saved=dict(
        task=TASK,**SCENE,provenance=lift.PROVENANCE,
        segments=[["move","unfamiliar",0.,0.,.13,0.,90],["hold","",0.,0.,0.,0.,55]],
        visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1)))))
    return path


@pytest.fixture
def models(monkeypatch):
    def embed(crops):
        values = np.zeros((len(crops),lift.semantic_model.EMBEDDING_SIZE))
        values[:,0] = 1.
        return values

    def score(crops,query):
        assert query=="apple"
        return np.full(len(crops),.7)

    monkeypatch.setattr(lift.semantic_model,"load",lambda:SimpleNamespace(score=score,embed=embed))
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:SimpleNamespace(score=score))


@pytest.fixture
def scan(tmp_path,monkeypatch):
    source = backdrop.SPLAT
    path = tmp_path/source.name
    monkeypatch.setattr(backdrop,"SPLAT",path)
    return source,path


def run(entry,library,capsys,counter):
    saved = lift.load_skill(library,TASK)
    options = dict(control_counter=counter,require_registered_kitchen=True)
    if entry=="cold":
        return lift.discover(TASK,**SCENE,**options)
    if entry=="warm":
        _,result,source = lift.nominal_lift(TASK,SCENE,saved,**options)
        assert source=="frozen_replay"
        return result
    if entry=="held":
        held = lift.revalidate(saved,starts=3,**options)
        case, = held["cases"]
        assert held["registered_kitchen_passed"]==0
        return case
    if entry.startswith("api"):
        jobs = DiscoveryJobs(library.parent if entry=="api_warm" else library.parent/"cold")
        result = dict(status="failed")
        jobs._semantic(dict(task=TASK,props=["apple"],room="kitchen",progress={},**SCENE),
                       result,check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None,
                       control_counter=counter)
        return dict(result,reason=result["error"],commanded_control_steps=counter.steps)
    cli = runpy.run_path(str(CLI))["main"]
    options = ["--skill-library",str(library),"--warm-read-only"] if entry=="cli_warm" else []
    assert cli(["--props","apple","--query",TASK,*options])==1
    report = json.loads(capsys.readouterr().out)
    case, = report["cases"]
    assert not case["passed"] and not report["registered_kitchen_success"]
    if entry=="cli_warm":
        assert report["actuator_writes"]==case["commanded_control_steps"]
    return case


@pytest.mark.parametrize("entry",["cold","warm","held","api_cold","api_warm","cli_cold","cli_warm"])
@pytest.mark.parametrize("status",["missing_scan","mismatched_scan","corrupt_scan"])
def test_unregistered_asset_stops_before_model_or_motion(entry,status,scan,library,monkeypatch,capsys):
    _,path = scan
    if status=="mismatched_scan":
        path.write_bytes(gzip.compress(struct.pack("<IIIBBBB",backdrop.MAGIC,2,1,0,8,0,0)+b"\0"*19))
    elif status=="corrupt_scan":
        path.write_bytes(b"not a gzip SPZ")
    before = library.read_bytes()
    monkeypatch.setattr(lift.semantic_model,"load",lambda:pytest.fail("Models must not see a fallback scan"))
    result = run(entry,library,capsys,lift.ControlCounter())
    assert result["commanded_control_steps"]==0
    assert result["failure_code"]=="camera_backdrop_"+status
    assert result["camera_backdrop"]["reason"]==result["reason"]
    assert library.read_bytes()==before


@pytest.mark.parametrize("entry",["cold","warm","held","api_cold","api_warm","cli_cold","cli_warm"])
def test_scan_removed_between_camera_frames_stops_before_next_write(
        entry,scan,library,models,monkeypatch,capsys):
    source,path = scan
    assert source.is_file(), "Fetch the registered kitchen SPZ before running C175 integration tests"
    shutil.copyfile(source,path)
    before = library.read_bytes()
    issued = lift.ControlCounter.issued
    signals = lift.ManipulationBench.signals

    def remove(counter):
        issued(counter)
        if counter.steps==7:
            path.unlink()

    def assert_scan_on_write(bench,target):
        assert path.is_file(), "Attempted to issue new controls after scan removal"
        return signals(bench,target)

    monkeypatch.setattr(lift.ControlCounter,"issued",remove)
    monkeypatch.setattr(lift.ManipulationBench,"signals",assert_scan_on_write)
    result = run(entry,library,capsys,lift.ControlCounter())
    assert result["commanded_control_steps"]==7
    assert result["failure_code"]=="camera_backdrop_missing_scan"
    assert "is missing" in result["reason"]
    assert library.read_bytes()==before


def test_cached_registration_not_reused_for_replaced_inode(scan):
    source,path = scan
    shutil.copyfile(source,path)
    assert backdrop.registered_status()["registered_kitchen"]
    info = path.stat()
    replacement = path.with_suffix(".new")
    replacement.write_bytes(b"\0"*info.st_size)
    os.utime(replacement,ns=(info.st_atime_ns,info.st_mtime_ns))
    replacement.replace(path)
    assert backdrop.registered_status()["status"]=="corrupt_scan"


@pytest.mark.parametrize("detail",[False,True])
def test_registered_file_is_not_enough_without_composited_pixels(detail,scan,models,monkeypatch):
    source,path = scan
    shutil.copyfile(source,path)
    capture = lift.HeadCamera.capture

    def no_composite(sensor,*args,**kwargs):
        frame = capture(sensor,*args,**kwargs)
        if (sensor.pixel_scale>1)==detail:
            frame = replace(frame,backdrop=dict(frame.backdrop,registered_kitchen=False,composited_frames=0))
        return frame

    monkeypatch.setattr(lift.HeadCamera,"capture",no_composite)
    monkeypatch.setattr(lift.SemanticTracker,"recognize",lambda *args:pytest.fail("Unregistered exposure reached selection"))
    result = lift.discover(TASK,**SCENE,require_registered_kitchen=True)
    assert result["commanded_control_steps"]==0
    assert result["failure_code"]=="camera_backdrop_uncomposited_scan"
    assert "contributed no pixels" in result["reason"]


@pytest.mark.parametrize("registered",[True,False])
def test_healthy_replay_and_explicit_sample_free_tooling(registered,scan,library,models,capsys):
    source,path = scan
    if registered:
        shutil.copyfile(source,path)
    cli = runpy.run_path(str(CLI))["main"]
    before = library.read_bytes()
    opts = [] if registered else ["--sample-free"]
    assert cli(["--props","apple","--query",TASK,"--skill-library",str(library),"--warm-read-only",*opts])==0
    report = json.loads(capsys.readouterr().out)
    case, = report["cases"]
    assert case["commanded_control_steps"]>7
    assert case["camera_backdrop"]["registered_kitchen"] is registered
    assert case["camera_backdrop"]["sample_free"] is not registered
    assert case["failure_code"] is None and case["passed"]
    assert case["held_starts"]["registered_kitchen_passed"]==(3 if registered else 0)
    assert library.read_bytes()==before


@pytest.mark.parametrize("entry",["api_warm","cli_warm"])
def test_scan_removed_during_held_qualification_is_not_certified(entry,scan,library,models,monkeypatch,capsys):
    source,path = scan
    shutil.copyfile(source,path)
    before = library.read_bytes()
    checked = []
    original = lift.revalidate

    def remove_at_held_start(*args,**kwargs):
        counter = kwargs["control_counter"]
        checked.append(counter.steps)
        path.unlink()
        return original(*args,**kwargs)

    monkeypatch.setattr(lift,"revalidate",remove_at_held_start)
    result = run(entry,library,capsys,lift.ControlCounter())
    assert checked==[result["commanded_control_steps"]] and checked[0]>0
    assert result["failure_code"]=="camera_backdrop_missing_scan"
    assert result["reason"].startswith("Unseen start: ")
    assert library.read_bytes()==before


def test_scan_removed_after_save_replay_does_not_replace_library(scan,library,monkeypatch):
    source,path = scan
    shutil.copyfile(source,path)
    before = library.read_bytes()
    skill = lift.load_skill(library,TASK)
    def remove_after_replay(*args,**kwargs):
        assert kwargs["require_registered_kitchen"]
        info = backdrop.registered_status()
        assert info["registered_kitchen"]
        path.unlink()
        return dict(success=True,camera_backdrop=info)

    monkeypatch.setattr(lift,"evaluate",remove_after_replay)
    with pytest.raises(lift.UnregisteredBackdrop) as error:
        lift.save_skill(library,skill,require_registered_kitchen=True)
    assert error.value.failure_code=="camera_backdrop_missing_scan"
    assert library.read_bytes()==before
    assert sorted(library.parent.iterdir())==[library]
