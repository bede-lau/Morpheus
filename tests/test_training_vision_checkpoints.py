"""Return plans bind to completed stops rather than a target's new location."""
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.partial_scan import GRID
from pipeline.training.vision_task import camera_target_ranges, compile_camera_task


CUP = "Go to the cup, wait one second, approach the avocado, then return to the cup, then wait one second."
RECORDED = ("Stop 1.45 m short of the avocado, wait one second, approach the avocado, "
            "wait one second, then return to the first recorded stop near the avocado, then wait one second.")


@pytest.mark.parametrize(("text","checkpoint"),[(CUP,"cup"),(RECORDED,"visual1")])
def test_checkpoint_plan_has_an_explicit_reverse_leg(text,checkpoint):
    task=compile_camera_task(text,1.06)
    assert task.returns==(("return1",checkpoint),)
    assert task.step_targets[-2:]==(None,None)
    room=SimpleNamespace(origin=(2.02,-.91),targets={"cup":.835,"home":0.})
    low,high=camera_target_ranges(task,room,1.06)["avocado"]
    assert low < 1.60 < high and task.rear_stops=={"home","return1"}


@given(
    st.integers(-140, -60),
    st.integers(3, 235),
    st.sampled_from([88, 106]),
    st.integers(1, 64),
)
def test_recorded_return_bounds_match_the_ordered_stops(origin_cm, cup_cm, near_cm, difference_cm):
    far_cm = near_cm + difference_cm
    room = SimpleNamespace(origin=(2.02, origin_cm / 100), targets={"cup": cup_cm / 100})
    text = (f"Go to the cup, stop {far_cm / 100:.2f} m short of the avocado, wait one second, "
            "approach the avocado, return to the first recorded stop near the avocado, then wait one second.")
    task = compile_camera_task(text, near_cm / 100)
    earliest_cm = max(2, origin_cm + cup_cm + far_cm + 3)
    latest_cm = min(225, origin_cm + 235 + near_cm)
    if difference_cm < 3 or earliest_cm > latest_cm:
        with pytest.raises(ValueError):
            camera_target_ranges(task, room, near_cm / 100)
    else:
        bounds = camera_target_ranges(task, room, near_cm / 100)["avocado"]
        assert bounds == pytest.approx((earliest_cm / 100, latest_cm / 100))


@pytest.mark.parametrize("text",[
    "Approach the avocado, then return to the cup",
    "Approach the avocado, then return to the recorded stop near the water bottle",
    "Go to the cup, then return to the cup, then approach the avocado",
    RECORDED.replace("first recorded","last recorded"),
])
def test_checkpoint_must_refer_to_a_real_earlier_visit(text):
    with pytest.raises(ValueError):
        compile_camera_task(text,.88)


@pytest.mark.skipif(not GRID.exists(),reason="Prepare the registered kitchen")
@pytest.mark.parametrize("robot",["g1","go2"])
def test_return_binds_to_the_verified_goal_from_before_the_target_moved(monkeypatch,robot):
    import torch
    from pipeline.training.vision import CameraRun, Observation, camera_standoff
    torch.set_num_threads(1)
    task=compile_camera_task(RECORDED,camera_standoff(robot))
    run=CameraRun(robot,task.query,task=task)
    trial=run.trial
    for _ in range(300):
        y=1.62 if not trial.completed else 1.86
        avocado=Observation(np.array([2.02,y]),[.4,.4,.1,.1],.95,np.array([1.,0.]),task.query)
        run.advance([avocado],.16)
        if run.rear:
            break
    assert run.rear and len(trial.completed)==4
    first=trial.completed[0]["goal"]
    assert trial.completed[2]["goal"][0]>first[0]+.25
    assert trial.goal.tolist()==first
    before=trial.elapsed,run.target,trial.completed.copy()
    xy=trial.w.d.qpos.copy()
    assert trial.replans[-1]["cause"]=="return to verified checkpoint"
    # Real rear stereo is exercised separately, including absent frames.
    monkeypatch.setattr(run.rear_watch,"check",lambda *_,**_kw:("clear",None,1.))
    run.advance([],.16)
    assert run.state=="confirming" and np.array_equal(trial.w.d.qpos,xy)
    assert (trial.elapsed,run.target,trial.completed)==before
    run.command("slow down")
    assert trial.goal.tolist()==first and (trial.elapsed,run.target,trial.completed)==before
    for _ in range(150):
        run.advance([],.16)
        if trial.status!="running":
            break
    assert trial.status=="passed" and trial.completed[:4]==before[2]
    assert trial.completed[4]["goal"]==trial.completed[5]["goal"]==first
