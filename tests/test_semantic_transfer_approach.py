from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_lift as lift
from pipeline.training.kitchen_manipulation_physics import BASE, HOME, ManipulationBench
from pipeline.training.vision_camera import Frame
from pipeline.training.vision_hooks import shift
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Blind, Command, Feedback, Observation, resolve
from pipeline.training.vision_verifier import CameraRun


@pytest.mark.parametrize("shift", [(0.,0.,0.),(.02,-.03,.01)])
def test_pinch_approach_preserves_height_and_resolves_descent_against_live_lock(monkeypatch,shift):
    anchor = np.array((.55,.02,-.13))
    site = anchor+(.01,.02,-.01)
    monkeypatch.setattr(lift,"depth_pinch",lambda *_:(*map(float,site),.6))
    view = Observation(None,np.ones((2,2)),{},(Command((.35,0.,.14),0.),),
                       (Estimate(lift.LABEL,tuple(map(float,anchor)),(.12,.06,.05),20,1.,"tracked"),))
    plan = lift._depth_pinch_recovery(Feedback(view,0.,False),([],0.))
    assert all(lift._valid_plan_action(row) for row in plan)
    assert sum(row[-1] for row in plan)==638
    waypoint = resolve(view,(*plan[0][:6],plan[0][-1]))
    assert waypoint[:3]==pytest.approx((*site[:2],.14))
    live = Estimate(lift.LABEL,tuple(anchor+shift),state="tracked")
    at_waypoint = Observation(None,view.depth,{},(Command(waypoint[:3],0.),),(live,))
    descent = resolve(at_waypoint,(*plan[1][:6],plan[1][-1]))
    assert descent[:3]==pytest.approx(site+shift)


@pytest.mark.parametrize("failure", ["blackout","shift"])
def test_approach_stops_without_further_writes(failure):
    bench = ManipulationBench([],dict(object={},hinge={}),wrist_yaw=True)
    label = lift.LABEL
    plan = [("move",label,0.,0.,0.,0.,.6,92),("move",label,.1,0.,-.1,0.,.6,120)]
    anchor = (BASE[0]-HOME[0],BASE[1]-HOME[1],HOME[2]-.848)
    reached = bench.control_steps(plan[0][-1])
    writes, rejected_at = [],[]

    class Tracker:
        estimates = {label:Estimate(label,anchor,state="tracked")}
        missing = {label:0}

        def update(self,rgb,depth,time):
            if depth[0,1] and not depth[0,0]:
                self.estimates[label] = Estimate(label,anchor,state="coasting")
            return tuple(self.estimates.values())

    def capture(data, *, step, phase):
        if failure=="blackout" and step and not rejected_at:
            rejected_at.append(len(writes))
        depth = np.array([[.8,0.],[0.,0.]],np.float32)
        return Frame(np.zeros((2,2,3),np.uint8),depth,float(data.time),step,phase)

    def hook(frame):
        if failure=="blackout":
            return None if frame.step else frame
        if frame.step>=reached:
            return lift_frame_shift(frame)
        return frame

    lift_frame_shift = shift(1,0)

    camera = CameraRun(bench.model,(label,),"reuse",hook,scene="manipulation",tracker=lambda _:Tracker())
    camera.sensor = SimpleNamespace(capture=capture)
    camera.fresh_approach = True
    with pytest.raises(Blind,match="unavailable" if failure=="blackout" else "fresh RGB-D lock"):
        bench.execute(plan,camera=camera,on_control_step=lambda:writes.append(1))
    assert len(writes)==(rejected_at[0] if failure=="blackout" else reached)
