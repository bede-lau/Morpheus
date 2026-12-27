"""Independent ray-cast and identity checks for the multi-obstacle mode."""
import math
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from pipeline.training.crossing_api import Session
from pipeline.training.crowd_control import CrowdPilot, margin
from pipeline.training.crowd_sensor import forward_view, observe_movers
from pipeline.training.multi_tracks import Tracks
from test_crossing_control import _render, SIGN, WALL, check_hold, encode


def images(height, x, other, paint=(120,120,120), gap=None):
    first = ((.86,x-.12,.02),(1.11,x+.12,.56),paint)
    second = ((1.64,other-.14,.01),(1.94,other+.14,1.74),paint)
    return _render(height,[WALL,SIGN,first,second],gap=gap,floor_color=paint)


@settings(max_examples=40,deadline=None)
@given(height=st.sampled_from([.54,1.25]),x=st.floats(.23,.35),
       side=st.sampled_from([-1,1]), gray=st.integers(26,245))
def test_unknown_shapes_are_separated_even_when_camouflaged(height,x,side,gray):
    rgb,depth=images(height,side*x,-side*.31,(gray,)*3)
    front=forward_view(rgb,depth,height,0.)
    assert front[0] is not None
    near,far=observe_movers(front,front[0],None,height,0,0)
    assert near[0]==pytest.approx(side*x,abs=.05)
    assert far[0]==pytest.approx(-side*.31,abs=.055)
    assert near[3]<.65 and far[3]>.95
    pilot=CrowdPilot(height)
    for _ in range(7):
        result=pilot.decide((front,[near,far],{}))
        check_hold(result)
    assert {t["kind"] for t in result["tracks"]}=={"unknown"}
    assert [t["large"] for t in sorted(result["tracks"],key=lambda t:t["h"])]==[False,True]


@given(speed=st.floats(.15,1.),duration=st.integers(1,6),flipped=st.booleans())
def test_crossing_maintains_ids_through_occlusion(speed,duration,flipped):
    tracker=Tracks()
    for i in range(34):
        x=(i-15)*.06*speed
        detections=[(x,1.,.14,.6),(-x,1.32,.16,1.55)]
        if 12<=i<12+duration:
            detections.pop(0)
        if (i%2==0)==flipped:
            detections.reverse()
        a,b=tracker.update(detections)
        assert (a["id"],b["id"])==(1,2)
        assert a["missed"]==(i-11 if 12<=i<12+duration else 0)
    assert a["x"]>0>b["x"] and a["vx"]>0>b["vx"]


def test_people_have_more_space_and_a_prediction_can_veto_a_clear_gap():
    obstacle=dict(x=-.27,vx=0.,r=.12,kind="unknown",missed=0)
    person=dict(obstacle,kind="person")
    assert margin(obstacle,1)>margin(person,1)>0
    assert margin(dict(person,vx=.4),1)<0
    assert margin(dict(person,missed=5),1)<margin(person,1)


def test_missing_images_stop_then_expire_without_reusing_identity():
    pilot=CrowdPilot(1.25)
    for _ in range(6):
        pilot.update_tracks([(-.3,1.,.12,.56),(.3,2.,.17,1.7)])
    for i in range(12):
        result=pilot.step("","",.01)
        check_hold(result)
        assert all(t["missed"]==i+1 for t in result["tracks"])
    assert result["tracks"]==[]
    assert pilot.update_tracks([(-.3,1.,.12,.56)])[0]["id"]==3
    assert Tracks().update([(math.nan,1.,.1,.5),(0,0,-1,.2)])==[]


def test_actor_data_and_commands_cannot_change_decisions(monkeypatch):
    def world(robot,side,scenario):
        return SimpleNamespace(heading=0.,command=lambda name:None,
            advance=lambda *a,**kw:dict(actors=[scenario,side],time=.06,contact=False))
    monkeypatch.setattr("pipeline.training.crossing_api.CrowdWorld",world)
    sessions=[Session("g1",crowd="left",scenario="pair"),
              Session("g1",crowd="right",scenario="basket")]
    for s in sessions:
        s.issue({})
    for i in range(12):
        rgb,depth=images(1.25,-.32+i*.005,-.34)
        # Model independent exposures even if the projection quantizes identically.
        rgb[0,0,0]=i
        depth[0,0]=100+i
        decisions=[]
        for s,cmd in zip(sessions,("reverse","cross")):
            data=dict(id=s.id,ticket=s.ticket,rgb=encode(rgb),depth=encode(depth),command=cmd)
            for key in ("actors","heading","pose","scenario","crowd","time","tracks"):
                with pytest.raises(ValueError):
                    s.frame({**data,key:1})
            decisions.append(s.frame(data)["decision"])
            with pytest.raises(ValueError):
                s.frame(data)
        assert decisions[0]==decisions[1]
        if decisions[0]["speed"]>0:
            assert decisions[0]["side"]=="left"
            break
    else:
        pytest.fail("No detour decision")
