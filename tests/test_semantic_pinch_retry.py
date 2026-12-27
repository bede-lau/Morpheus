from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift
from pipeline.training.kitchen_manipulation_physics import ManipulationBench
from pipeline.training.vision_camera import Frame
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Blind, Command, Observation
from pipeline.training.vision_verifier import CameraRun


@pytest.mark.parametrize("failure", [None,"lock_loss","blackout","unexpected_blind"])
def test_replay_tries_original_pinch_before_staging(monkeypatch,failure):
    for module in (lift.semantic_model,lift.semantic_owl):
        monkeypatch.setattr(module,"load",lambda:SimpleNamespace(score=None,embed=None))
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[{"category":"fixture"}])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k:SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k:None)
    monkeypatch.setattr(lift,"_yaw_recoveries",lambda *_:())
    monkeypatch.setattr(lift,"_vertical_recovery",lambda *_:None)
    monkeypatch.setattr(lift,"verify_lift_identity",lambda result,*a,**k:result)
    monkeypatch.setattr(lift,"depth_pinch",lambda *_:(.56,.04,-.145,.6))
    label = lift.LABEL
    program = [("grip","",0.,0.,0.,.053,80),("retreat","",0.,0.,.13,.053,80)]
    commands = (Command((.55,.02,-.13),.053),Command((.55,.02,.14),.053))
    lock = (Estimate(label,(.55,.02,-.13),(.12,.06,.05),20,1.,"tracked"),)
    calls = []

    def trial(bench,plan,*,capture_cloud,watch_approach=False,fresh_approach=False,**kwargs):
        calls.append((plan,watch_approach,fresh_approach))
        if not plan:
            capture_cloud(([],0.))
        failed = watch_approach and failure is not None
        result = dict(success=fresh_approach or watch_approach and not failed,score=0.,
                      reason="camera blind" if failed else None,perception={"blind":failed})
        if watch_approach and failure=="lock_loss":
            result["_approach_lock_lost"] = True
        return result,Observation(None,np.full((2,2),not (failed and failure=="blackout")),
                                  {},commands,lock),()

    monkeypatch.setattr(lift,"_trial",trial)
    plan,result,_ = lift._run("fixture",0,program=program,reference=[1.],record=True,clock=lambda:0.)
    assert len(calls)==(4 if failure=="lock_loss" else 3)
    original,watched,staged = calls[2]
    assert watched and not staged
    assert [r[:2]+(r[-1],) for r in original[:2]]==[("move",label,112),("retreat","",100)]
    assert original[0][2:5]==pytest.approx((.01,.02,.075))
    assert original[1][2:5]==pytest.approx((0.,0.,-.09))
    if failure=="lock_loss":
        assert calls[3]==(plan,False,True)
        assert plan[2:]==original[2:]
        assert sum(r[-1] for r in plan)==sum(r[-1] for r in original)
    else:
        assert plan==original
    assert result["success"]==(failure in (None,"lock_loss"))


@pytest.mark.parametrize("depth_present,index,seen,expected", [
    (True,0,True,True),(False,0,True,False),(True,1,True,False),(True,0,False,False),
])
def test_only_first_traverse_lock_loss_with_depth_enables_recovery(depth_present,index,seen,expected):
    label = lift.LABEL
    bench = ManipulationBench([],dict(object={},hinge={}))
    camera = CameraRun(bench.model,(label,),"reuse",None,scene="manipulation",tracker=lambda _:SimpleNamespace(
        update=lambda *a: (Estimate(label,state="lost"),),
        estimates={label:Estimate(label,state="lost")},missing={label:7},
        first_seen={label:0.} if seen else {}))
    depth = np.full((2,2),.8 if depth_present else 0.,np.float32)
    camera.sensor = SimpleNamespace(capture=lambda *a,**k:Frame(
        np.zeros((2,2,3),np.uint8),depth,0.,0,"reuse"))
    camera.required = label
    camera.watch_approach = True
    camera.segment_index = index
    with pytest.raises(Blind):
        camera.capture(None,(),0)
    assert camera.approach_lock_lost is expected
