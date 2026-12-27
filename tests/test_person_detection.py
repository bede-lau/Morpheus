"""Check the sensor boundary and semantic association independently of the model."""
import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.crowd_control import CrowdPilot, margin
from pipeline.training.person_detection import proposals
from pipeline.training.crowd_sensor import forward_view, observe_movers
from test_crowd_control import images
from test_crossing_control import encode, check_hold


@given(reverse=st.booleans(), height=st.floats(.22,2.0), misses=st.integers(1,7))
def test_image_evidence_follows_depth_association(reverse,height,misses):
    pilot = CrowdPilot(1.25)
    human = (.27,1.6,.14,height)
    other = (-.30,2.5,.14,height)
    high,low = ([1,2,12,60],.94), ([90,10,24,65],.03)
    for i in range(2):
        # Order, height, and ID cannot determine the label.
        tracks = pilot.update_tracks([human,other][::(-1 if reverse ^ bool(i) else 1)],
                                     {human:high,other:low})
        assert [t["box"] for t in tracks]==[low[0],high[0]]
        assert tracks[0]["kind"]=="unknown"
        assert tracks[1]["kind"]==("person" if i else "unknown")
    for _ in range(misses):
        a,b = pilot.update_tracks([other],{other:low})
        assert b["kind"]=="person" and "box" not in b
    for _ in range(8-misses):
        a,b = pilot.update_tracks([other],{other:low})
    assert b["kind"]=="unknown" and b["large"]
    assert margin(b,-1)==margin(dict(b,kind="person"),-1)


def test_disjoint_crops_and_no_image_from_side_or_other_object():
    pytest.importorskip("PIL")
    rgb,z = images(1.25,.3,-.31)
    front = forward_view(rgb,z,1.25,0.)
    near,far = observe_movers(front,front[0],None,1.25,0.,0)
    color = np.zeros_like(rgb)
    color[:,:96,0] = 255
    color[:,96:,2] = 255
    crops = list(proposals(color,front,front[0],[far,near,(.45,4.9,.13,1.)]))
    assert [key for key,_,_ in crops]==[far,near]
    for key,box,crop in crops:
        assert min(box)>=0 and box[0]+box[2]<=192 and box[1]+box[3]<=192
        r,_,b = np.asarray(crop).astype(float).mean((0,1))
        assert (r>b)==(key==near)


def test_model_failure_keeps_depth_and_clears_confirmations():
    class Broken:
        def detect(self,*args):
            raise RuntimeError("test device loss")
    pilot = CrowdPilot(1.25,Broken())
    for _ in range(2):
        pilot.votes.update({1:.99,2:.99})
    rgb,z = images(1.25,.31,-.31)
    result = pilot.step(encode(rgb),encode(z),.01)
    assert result["semantic"]=="offline"
    assert [t["kind"] for t in result["tracks"]]==["unknown","unknown"]
    assert any(t["large"] for t in result["tracks"])
    check_hold(result)


def test_timed_out_inference_cannot_create_a_track(monkeypatch):
    class Slow:
        def detect(self,*args):
            return {d:([0,0,16,16],.99) for d in args[-1]}
    pilot = CrowdPilot(1.25,Slow())
    rgb,z = images(1.25,.31,-.31)
    from types import SimpleNamespace
    clock = iter([0.,.33])
    monkeypatch.setattr("pipeline.training.crossing_control.time",SimpleNamespace(monotonic=lambda:next(clock)))
    result = pilot.step(encode(rgb),encode(z),.04)
    assert result["tracks"]==[] and result["mode"]=="stopped"
    check_hold(result)
