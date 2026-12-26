import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift, semantic_perception as perception, vision_verifier
from pipeline.training.vision_camera import Frame, accumulate_backdrop, calibration, merge_backdrops
from pipeline.training.vision_perception import Estimate


@pytest.mark.parametrize("locked",[True,False])
def test_track_lock_cli_observes_the_actual_discover_probe(monkeypatch,tmp_path,locked):
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/inspect-track-lock.py"))
    label = perception.LABEL
    high = Estimate(label,(0.,0.,0.),(.04,.03,.01),30,state="tracked")
    rgb = np.full((2,2,3),127,dtype=np.uint8)
    pixels = np.array([[0,0,1],[1,0,1],[1,1,1]],dtype=float)
    estimate = Estimate(label,(.020 if locked else .052,0.,0.),high.extent,3,state="tracked")

    def candidates(image,depth,camera):
        transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
        xyz = (pixels-np.array([camera["cx"],camera["cy"],0.]))/[
            camera["fx"],camera["fy"],1.]
        points = xyz @ transform[:3,:3].T + transform[:3,3]
        return (perception.Candidate(high if image.shape[1]==640 else estimate,rgb,
                                     grasp_cloud=(points,.01)),)

    class Sensor:
        def __init__(self,*args,scale=1,**kwargs):
            self.calibration = calibration(scale)
            self.pixel_scale = scale
            self._backdrop_info = None

        def capture(self,data,*,step,phase):
            shape = self.calibration["height"],self.calibration["width"]
            info = dict(status="non_kitchen",registered_kitchen=False,fallback=False,sample_free=False,
                        scan_file=None,expected_sha256=None,actual_sha256=None,expected_bytes=None,
                        actual_bytes=None,composited_frames=0,total_frames=1,reason=None)
            self._backdrop_info = accumulate_backdrop(self._backdrop_info,info)
            return Frame(np.full((*shape,3),127,dtype=np.uint8),np.ones(shape,dtype=np.float32),
                         step*.05,step,phase,info)

        def backdrop_provenance(self):
            return merge_backdrops([self._backdrop_info] if self._backdrop_info else [],sensor=True)

    observed = []

    class Bench:
        model = None
        visuals = ()

        def execute(self,plan,*,camera,**kwargs):
            assert not plan
            try:
                camera.capture(None,(),0)
                camera.require(label)
                step = 0
                while camera.waiting():
                    step += 1
                    camera.capture(None,(),step)
                if camera.tracker.estimates[label].state!="tracked":
                    raise vision_verifier.Blind("No live target lock before the first action.")
                return dict(success=False,score=0.,evidence={"association_unverified":True})
            except vision_verifier.Blind as exc:
                camera.blind = str(exc)
                raise
            finally:
                observed.append((camera.tracker.estimates[label],camera.index,camera.blind))

    model = SimpleNamespace(score=None,embed=None)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *args,**kwargs:[])
    monkeypatch.setattr(lift.semantic_scene,"validate_categories",tuple)
    monkeypatch.setattr(lift,"ManipulationBench",lambda *args:Bench())
    monkeypatch.setattr(lift,"HeadCamera",Sensor)
    monkeypatch.setattr(vision_verifier,"HeadCamera",Sensor)
    monkeypatch.setattr(perception,"discover_candidates",candidates)
    monkeypatch.setattr(perception,"select_visible",lambda *args,**kwargs:(high,{"status":"selected"}))

    def stop(progress):
        raise cli["ProbeFinished"]

    with pytest.raises(cli["ProbeFinished"]):
        lift.discover("Pick up the fish",record=False,progress=stop)
    prefix = tmp_path/"pair"
    assert cli["main"](["--props","local-fish","--seed","0","--query","fish",
                        "--prop-revision","improved","--out",str(prefix)])==0
    assert len(observed)==2 and observed[0]==observed[1]
    with np.load(prefix.with_suffix(".npz"),allow_pickle=False) as data:
        assert set(data.files)=={"selected_index","selected_position_m","selected_extent_m"} | {
            f"{name}_{field}" for name in ("recognition","control")
            for field in ("rgb","depth_m","intrinsics","T_mount_camera")}
        assert int(data["selected_index"])==0
        assert np.array_equal(data["selected_extent_m"],high.extent)
        for name,width in (("recognition",640),("control",160)):
            assert data[name+"_rgb"].shape[1:]==(width,3) and data[name+"_rgb"].dtype==np.uint8
            assert data[name+"_depth_m"].shape[1]==width and data[name+"_depth_m"].dtype==np.float32
            assert data[name+"_intrinsics"].shape==(4,) and data[name+"_T_mount_camera"].shape==(4,4)
    report = json.loads(prefix.with_suffix(".json").read_text())
    assert report["status"]==("locked" if locked else "blind")
    assert report["frame_count"]==len(report["frames"])==observed[0][1]
    candidate = report["frames"][0]["candidates"][0]
    assert candidate["accepted"]==locked
    assert candidate["reason"]==("nearest_separated" if locked else "outside_lock_radius")
    assert candidate["bbox_xyxy_px"]==[0,0,1,1] and candidate["pixel_count"]==3

    def check_keys(value):
        if isinstance(value,dict):
            for key,item in value.items():
                assert key not in {"pose","id","body","geom","contact","segmentation","label"}
                check_keys(item)
        elif isinstance(value,list):
            for item in value:
                check_keys(item)

    check_keys(report)


@pytest.mark.parametrize("mode",["success","failure","no_tolerance"])
def test_projection_wrapper_observes_without_changing_result(monkeypatch,tmp_path,mode):
    from test_semantic_surface_lock import tracker_for, detections

    path = Path(__file__).resolve().parents[1]/"scripts/inspect-track-lock.py"
    cli = runpy.run_path(str(path))
    tracker,rgb,depth = tracker_for(monkeypatch)
    baseline,_,_ = tracker_for(monkeypatch)
    depth[3:6,3:6] = .990
    candidates = detections(depth,tracker.camera)
    if mode=="failure":
        depth[11,16] = .980
    monkeypatch.setattr(perception,"discover_candidates",lambda *a:candidates)
    expected = baseline.update(rgb,depth,0.)
    if mode=="no_tolerance":
        matcher = perception._match_projected_surface

        def production_call(*args,**kwargs):
            with monkeypatch.context() as m:
                m.setattr(perception,"SUPPORT_BIN",.004,raising=False)
                return matcher(*args,**kwargs)

        monkeypatch.delattr(perception,"SUPPORT_BIN")
        monkeypatch.setattr(perception,"_match_projected_surface",production_call)
    trace = cli["LockTrace"]()
    assert trace.track(tracker,rgb,depth,0.,perception.SemanticTracker.update)==expected
    report = trace.write(tmp_path/"projection")
    frame, = report["frames"]
    call, = frame["projection_calls"]
    assert call["success"]==(expected[0].state=="tracked")== (mode!="failure")
    assert not any(row["accepted"] for row in frame["candidates"])
    if mode=="success":
        assert call["detections"]==[dict(candidate_index=0,relation="unrelated"),
                                    dict(candidate_index=1,relation="overlapping_support")]
    elif mode=="failure":
        assert call["reason"]=="unknown" and call["detections"]==[]
    else:
        assert [d["relation"] for d in call["detections"]]==["unknown","unknown"]

    def check_keys(value):
        if isinstance(value,dict):
            assert not {"pose","id","body","geom","contact","segmentation","label"} & value.keys()
            for item in value.values():
                check_keys(item)
        elif isinstance(value,list):
            for item in value:
                check_keys(item)

    check_keys(report)


def test_projection_diagnostic_has_no_introspection():
    path = Path(__file__).resolve().parents[1]/"scripts/inspect-track-lock.py"
    script = path.read_text()
    assert not any(api in script for api in ("settrace","gettrace","import inspect","from inspect",
                                            "import ast","_getframe","f_locals","__code__"))
