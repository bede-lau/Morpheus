"""Rear evidence gates for return travel in the camera task route."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.vision import DEPTH_SIZE, SIDE_OFFSETS, SideView, camera_rays
from pipeline.training.vision_rear import RearWatch
from pipeline.training.vision_task import compile_camera_task, camera_target_ranges


@pytest.mark.parametrize("standoff",[.88,1.06])
def test_explicit_home_can_be_followed_by_another_visit(standoff):
    task=compile_camera_task("Approach the avocado, wait one second, return to the start, "
                             "wait one second, approach the avocado, return home",standoff)
    assert task.actions==("visual1","wait1","home","wait1","visual2","home")
    assert task.step_targets==("avocado","avocado",None,None,"avocado",None)
    room=SimpleNamespace(origin=(2.02,-.91),targets={"home":0.})
    assert camera_target_ranges(task,room,standoff)["avocado"][1]==2.25
    with pytest.raises(ValueError,match="before returning"):
        compile_camera_task("Return home, then approach the avocado",standoff)


PLANE=np.array([.017,-.007,0.])
TILT=math.radians(50.)
POSE=dict(eye=[2.02,1.23,1.16],look=[0.,-math.cos(TILT),-math.sin(TILT)],right=[-1.,0.,0.],fov=92.)


def sensors(*, block=None, hole=None):
    i,j=np.indices((DEPTH_SIZE,DEPTH_SIZE))
    rgb=np.full((512,512,3),[91,126,106],dtype=np.uint8)
    def depth(offset):
        pose=dict(POSE,eye=np.asarray(POSE["eye"])+offset*np.asarray(POSE["right"]))
        eye,rays=camera_rays(pose,i.ravel(),j.ravel())
        vertical=rays[:,2]-rays[:,:2]@PLANE[:2]
        floor_height=eye[2]-eye[:2]@PLANE[:2]
        ranges=np.full(len(rays),float("inf"))
        down=vertical<0
        ranges[down]=-floor_height/vertical[down]
        if block is not None:
            upper=np.full_like(ranges,float("inf"))
            upper[down]=(.22-floor_height)/vertical[down]
            xy=eye[:2]+rays[down,:2]*upper[down,None]
            hits=down.copy()
            hits[down]=(abs(xy[:,0]-2.02)<.08)&(abs(xy[:,1]-block)<.07)
            ranges[hits]=upper[hits]
        live=(ranges>=.1)&(ranges<=5.)
        if hole is not None:
            xy=eye[:2]+rays[live,:2]*ranges[live,None]
            live[live] &= abs(xy[:,1]-hole)>.035
        out=np.zeros_like(ranges,dtype=np.uint16)
        out[live]=np.rint(ranges[live]*1000).astype(np.uint16)
        return out.reshape(DEPTH_SIZE,DEPTH_SIZE)
    return depth(0.),rgb,[SideView(offset,depth(offset),[],rgb.copy()) for offset in SIDE_OFFSETS]


def test_clear_rear_floor_requires_distinct_live_ranges_and_color():
    watch=RearWatch(PLANE)
    depth,rgb,views=sensors()
    assert watch.check(POSE,.90,-.91,depth,rgb,views,camera_rays)==("clear",None,1.)
    views[1].color=None
    assert watch.check(POSE,.90,-.91,depth,rgb,views,camera_rays)[0]=="unverified"
    views[1].color=rgb
    views[1].depth=depth.copy()
    assert watch.check(POSE,.90,-.91,depth,rgb,views,camera_rays)[0]=="unverified"


@given(st.integers(20,45),st.sampled_from(((0,), (1,), (2,), (0,1,2))))
def test_bias_in_any_rear_range_view_vetoes_the_return(error,channels):
    watch=RearWatch(PLANE)
    depth,rgb,views=sensors()
    assert watch.check(POSE,.90,-.91,depth,rgb,views,camera_rays)==("clear",None,1.)

    def drift(index,image):
        if index not in channels:
            return image
        return np.where(image!=0,np.minimum(image.astype(int)+error,5000),image).astype(np.uint16)

    sides=[SideView(view.offset,drift(index,view.depth),[],view.color) for index,view in enumerate(views,1)]
    state,reason,coverage=watch.check(POSE,.90,-.91,drift(0,depth),rgb,sides,camera_rays)
    assert state=="range_drift" and "below the kitchen floor" in reason and coverage==0.


@given(st.floats(-1.,.90))
def test_low_rear_obstacles_and_missing_depth_veto_return(location):
    watch=RearWatch(PLANE)
    for settings,state in [({"block":location},"blocked"),({"hole":location},"unverified")]:
        depth,rgb,views=sensors(**settings)
        assert watch.check(POSE,.90,-.91,depth,rgb,views,camera_rays)[0]==state


@pytest.mark.parametrize(("fault","reason"),[
    ("temperature","Overtemperature"),
    ("signal","Controller signal failed"),
    ("reboot","Controller reboot detected"),
])
@pytest.mark.parametrize("robot",["g1","go2"])
def test_controller_fault_cannot_execute_verified_rear_motion(monkeypatch,robot,fault,reason):
    from dataclasses import replace
    from pipeline.training.partial_scan import GRID
    from pipeline.training.vision import CameraRun, Observation, camera_standoff

    if not GRID.exists():
        pytest.skip("Prepare the registered kitchen grid")
    import torch
    torch.set_num_threads(1)
    task=compile_camera_task("Approach the avocado, then return home",camera_standoff(robot))
    run=CameraRun(robot,task.query,task=task)
    trial=run.trial
    avocado=Observation(np.array([2.02,1.85]),[.4,.4,.1,.1],.95,np.array([1.,0.]),task.query)
    for _ in range(100):
        run.advance([avocado],.16)
        if run.rear:
            break
    assert run.rear and len(trial.completed)==1
    # Geometry is checked separately. Isolate the simulated controller fault
    # after both rear views are about to authorize the first step.
    monkeypatch.setattr(run.rear_watch,"check",lambda *_,**_kw: ("clear",None,1.))
    pose=trial.w.d.qpos.copy()
    elapsed=trial.elapsed
    def bad_sample(now):
        sample=trial.monitor.simulated(now)
        if fault=="temperature":
            channel,limit=next(iter(trial.monitor.limits.items()))
            return replace(sample,temperatures={**sample.temperatures,channel:limit})
        if fault=="reboot":
            return replace(sample,boot=sample.boot+1)
        raise RuntimeError("Simulated signal loss")
    run.advance([],.16)
    assert run.state=="confirming" and trial.elapsed==elapsed
    trial.read_sample=bad_sample
    run.advance([],.16)
    assert run.state=="fault" and reason in trial.reason
    assert trial.elapsed==elapsed and np.array_equal(trial.w.d.qpos,pose)
    assert len(trial.completed)==1 and not trial.w.d.ctrl.any()
    trial.read_sample=trial.monitor.simulated
    with pytest.raises(ValueError,match="ended"):
        run.advance([],.16)
    assert np.array_equal(trial.w.d.qpos,pose)


@pytest.mark.parametrize("second_view",[False,True])
def test_late_rear_clearance_cannot_confirm_or_advance(monkeypatch,second_view):
    from pipeline.training import vision
    from pipeline.training.partial_scan import GRID
    from pipeline.training.vision import CameraRun, Observation, camera_standoff

    if not GRID.exists():
        pytest.skip("Prepare the registered kitchen grid")
    import torch
    torch.set_num_threads(1)
    task=compile_camera_task("Approach the avocado, then return home",camera_standoff("g1"))
    run=CameraRun("g1",task.query,task=task)
    trial=run.trial
    avocado=Observation(np.array([2.02,1.85]),[.4,.4,.1,.1],.95,np.array([1.,0.]),task.query)
    for _ in range(100):
        run.advance([avocado],.16)
        if run.rear:
            break
    assert run.rear and len(trial.completed)==1
    clock=[99.5]
    monkeypatch.setattr(vision,"monotonic",lambda:clock[0])
    def clear(*_,**_kw):
        return "clear",None,1.
    monkeypatch.setattr(run.rear_watch,"check",clear)
    if second_view:
        run.advance([],.16,deadline=100.)
        assert run.state=="confirming" and run.rear_frames==1
    frozen=(trial.w.d.qpos.copy(),trial.w.d.qvel.copy(),trial.elapsed,run.target,run.goal_step)
    def slow_clear(*_,**_kw):
        clock[0]=100.
        return clear()
    monkeypatch.setattr(run.rear_watch,"check",slow_clear)
    run.advance([],.16,deadline=100.)
    assert run.state=="stale" and run.rear_frames==0 and run.credit==0.
    assert np.array_equal(frozen[0],trial.w.d.qpos) and np.array_equal(frozen[1],trial.w.d.qvel)
    assert (trial.elapsed,run.target,run.goal_step)==frozen[2:]
    monkeypatch.setattr(run.rear_watch,"check",clear)
    run.advance([],.16,deadline=101.)
    assert run.state=="confirming" and trial.elapsed==frozen[2]
    run.advance([],.16,deadline=101.)
    assert run.state=="tracking" and trial.elapsed>frozen[2]
