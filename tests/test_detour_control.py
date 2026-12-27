"""Independent optical scenes and decision counterfactuals for moving passes."""
import math
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from pipeline.training.cart_motion import Tracker
from pipeline.training.crossing_api import Session
from pipeline.training.detour_control import DetourPilot, project
from test_crossing_control import SIGN, WALL, _render, check_hold, encode


def scene(height, x, *, extra=(), gap=None):
    box = ((.98, x-.12, 0), (1.22, x+.12, .60), (211, 58, 30))
    return _render(height, [WALL, SIGN, box, *extra], gap=gap)


@settings(max_examples=40, deadline=None)
@given(height=st.sampled_from([1.25,.54]), side=st.sampled_from([-1,1]),
       offset=st.floats(.24,.46))
def test_mirrored_lane_choice_comes_from_pixels(height, side, offset):
    pilot = DetourPilot(height)
    view = project(*scene(height,side*offset), height, 0)
    assert view[1][1] == pytest.approx(side*offset, abs=.025)
    for _ in range(6):
        result = pilot.decide(view)
    assert result["mode"] == "detouring"
    assert side*result["lateral"] < 0 and result["speed"] > 0
    assert result["side"] == ("left" if side<0 else "right")


@pytest.mark.parametrize("side", [-1, 1])
def test_same_final_image_different_velocity_changes_decision(side):
    def replay(rate):
        pilot = DetourPilot(.54)
        for i in range(10):
            x = side*(.22 + (i-9)*.06*rate)
            result = pilot.decide(project(*scene(.54,x),.54,0))
        return result
    inward = replay(-.35)
    outward = replay(.06)
    assert inward["mode"] == "yielding"
    check_hold(inward)
    assert outward["mode"] == "detouring"
    assert side*(outward["forecast"]-inward["forecast"])>.14


@pytest.mark.parametrize("height", [.54,1.25])
def test_closed_lane_missing_floor_and_unknown_return_hold(height):
    obstacle = ((.72, .19, .01), (.83, .40, .52), (75,75,75))
    for rgb, depth in [scene(height,0),scene(height,-.29,extra=[obstacle]),
                       scene(height,-.29,gap=(.24,.74))]:
        pilot = DetourPilot(height)
        for _ in range(7):
            check_hold(pilot.decide(project(rgb,depth,height,0)))


def test_no_blind_pass_on_loss_of_front_or_side_camera():
    pilot = DetourPilot(1.25)
    rgb, depth = scene(1.25, -.30)
    pilot.sign = 1
    pilot.committed = True
    pilot.station.extend([2.3]*6)
    for missing in (None, "", encode(np.zeros_like(depth))):
        pilot.flank = missing
        result = pilot.decide(project(rgb,depth,1.25,0))
        check_hold(result)
        assert "side view" in result["reason"].lower()
    for age in [.36, math.inf, math.nan]:
        check_hold(pilot.step(encode(rgb),encode(depth),age))
    check_hold(pilot.step("", "", .03))
    pilot.heading = math.nan
    check_hold(pilot.step(encode(rgb),encode(depth),.01))


def test_same_pixels_override_conflicting_simulator_data(monkeypatch):
    def world(robot, side):
        # Intentionally contradictory renderer metadata and commands. Neither
        # influences the optical evidence or the integrated gyro.
        truth = 1 if side=="left" else -1
        return SimpleNamespace(heading=0., command=lambda name: None,
                               advance=lambda *a,**kw:dict(box=[truth,0,0],time=3.+truth,
                                                          pose={"eye":[truth,0,1]},contact=False))
    monkeypatch.setattr("pipeline.training.crossing_api.CrossingWorld", world)
    a, b = Session("go2","left"), Session("go2","right")
    for session in (a,b):
        session.issue({})
    for i in range(10):
        rgb, depth = scene(.54, -.42+.006*i)
        decisions = []
        for session, command in ((a,"block"),(b,"reverse")):
            frame = dict(id=session.id,ticket=session.ticket,command=command,
                         rgb=encode(rgb),depth=encode(depth))
            for key in ("pose","box","heading","side","velocity","forecast","offset","time"):
                with pytest.raises(ValueError):
                    session.frame({**frame,key:0})
            decisions.append(session.frame(frame)["decision"])
            with pytest.raises(ValueError):
                session.frame(frame)
        assert decisions[0]==decisions[1]
    assert decisions[0]["side"]=="left" and decisions[0]["speed"]>0


@given(x=st.floats(-.52,.52), v=st.floats(-.35,.35))
def test_short_horizon_forecast_and_single_spike(x,v):
    tracker = Tracker()
    for i in range(12):
        result = tracker.update(x+.06*i*v)
    assert result[2] == pytest.approx(x+1.26*v,abs=.002)
    spike = tracker.update(x+3)
    assert spike is None or abs(spike[2]-x-1.32*v)<.01
    assert tracker.update(None) is None
    assert tracker.update(x) is None
