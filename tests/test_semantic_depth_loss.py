from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift, vision_verifier
from pipeline.training.vision_camera import Frame


@pytest.mark.parametrize("audit",[False,True])
@pytest.mark.parametrize("hooked",[False,True])
@pytest.mark.parametrize("loss",[0,1])
def test_semantic_trial_stops_at_first_missing_depth(monkeypatch,audit,hooked,loss):
    rgb = np.full((2,2,3),100,np.uint8)
    valid = np.full((2,2),.8,np.float32)
    missing = np.zeros_like(valid)
    observer = SimpleNamespace(update=lambda *_:(),selection=None,first_seen={},selected_views=(),estimates={})
    attempts = []

    def capture(_,*,step,phase):
        attempts.append(step)
        return Frame(rgb,missing if not hooked and step>=loss else valid,0.,step,phase)

    def hook(frame):
        return None if frame.step>=loss else frame

    monkeypatch.setattr(vision_verifier,"HeadCamera",lambda *a,**k:SimpleNamespace(
        capture=capture,backdrop_provenance=lambda:None))

    def execute(plan,*,camera,on_control_step,**kwargs):
        step = 0
        while step<=loss:
            camera.capture(None,(),step)
            on_control_step()
            step += 1
        pytest.fail("Semantic camera did not stop on the first missing depth frame")

    bench = SimpleNamespace(model=None,visuals=(),execute=execute)
    telemetry = dict(actuator_writes=0,tracking_frames=0) if audit else None
    counter = lift.ControlCounter()
    result,_,_ = lift._trial(
        bench,[],tracker=lambda _:observer,phase="reuse",check=None,frame_hook=hook if hooked else None,
        record=False,recognition_sensor=None,initial_recognition=None,on_control_step=counter.issued,
        policy_audit=telemetry)
    assert result["failure_code"]=="blind"
    assert result["perception"]["blind_reason"]=="RGB-D depth unavailable during semantic manipulation."
    assert attempts==list(range(loss+1))
    assert counter.steps==loss
    if audit:
        assert telemetry["actuator_writes"]==loss
        assert telemetry["tracking_frames"]==loss+1
