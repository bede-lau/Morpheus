"""Geometry, command coverage and independent full-body checks for room imports."""
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
from hypothesis import given, strategies as st, settings
import torch

from pipeline.training.environment import Environment, overlaps, CLEARANCE
from pipeline.training.physics import ASSETS, World
from pipeline.training import server

ROOT = Path(__file__).resolve().parents[1]
native = pytest.mark.skipif(not (ASSETS/"go2/policy.onnx").exists(),reason="Prepare training models")


def sample(name="studio"):
    return json.loads((ROOT/f"public/rooms/{name}.json").read_text())


@given(x=st.integers(-100,100), y=st.integers(-100,100), heading=st.integers(-360,360))
def test_translation_and_heading_preserve_local_physics(x,y,heading):
    room = sample()
    angle = math.radians(heading)
    room.update(start=[x,y],headingDegrees=heading,bounds=[x-5,y-5,x+5,y+5],
                obstacles=[[x+3,y+3,x+4,y+4,.8]],unknown=[],
                stops={"plant":[x+1.25*math.cos(angle), y+1.25*math.sin(angle)]})
    env = Environment("go2",room)
    assert env.targets["plant"] == pytest.approx(1.25)
    assert env.xy([1.25,0]) == pytest.approx(room["stops"]["plant"])
    assert env.xy(env.boxes[-1][:2]) == pytest.approx([x+3.5,y+3.5])
    world = ET.Element("worldbody")
    env.add_geometry(world)
    assert len(world.findall("geom"))==5
    assert env.info()["revision"]==Environment("go2",dict(reversed(list(room.items())))).revision


@given(x=st.floats(0,1.85),y=st.floats(-CLEARANCE,CLEARANCE),layer=st.sampled_from(["obstacles","unknown"]))
def test_clearance_never_certifies_hidden_or_blocked_floor(x,y,layer):
    room = sample()
    rect = [x-.02,y-.02,x+.02,y+.02]
    room[layer] = [rect + ([.1] if layer=="obstacles" else [])]
    with pytest.raises(ValueError,match="Route crosses"):
        Environment("g1",room)


@given(x=st.integers(-100,100),y=st.integers(-100,100),u=st.integers(-100,100),v=st.integers(-100,100))
def test_sweep_direction_symmetry(x,y,u,v):
    start,stop,rect = [x,y],[u,v],[-1,-1,1,1]
    assert overlaps(start,stop,rect)==overlaps(stop,start,rect)


@pytest.mark.parametrize("change",[
    {"scaleConfirmed":1},{"units":"cm"},{"version":True},{"headingDegrees":float("nan")},
    {"start":[float("inf"),0]},{"bounds":[1,1,-1,-1]},{"obstacles":[[0,2,1,3,0]]},
    {"unknown":None},{"stops":{"home":[1,0]}},{"stops":{"desk":[0,1]}},
    {"stops":{"wait2":[1,0]}},{"stops":{"a":[1,0],"b":[1.1,0]}},{"xml":"ignored?"},
])
def test_bad_inputs_fail_closed(change):
    with pytest.raises(ValueError):
        Environment("go2",{**sample(),**change})


@pytest.mark.parametrize("text",["Go to the chair","Visit the desk, then jump","wait 1 second",
    "visit desk and wait 0 seconds","Do not visit the desk","Visit the desk unless blocked",
    "Visit desk, then visit desk","visit desk, " + "wait 1 second, "*12 + "return home"])
def test_fail_whole_request_on_unknown_or_disallowed_step(text):
    with pytest.raises(ValueError):
        Environment("g1",sample()).plan(text)


def test_custom_never_falls_through_to_agent(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    job=server.Job("g1","Visit the desk, then fly","custom",sample())
    job.run(job.train)
    assert job.status=="refine" and not job.agents.calls and not job.qualified


@native
@pytest.mark.parametrize("name,robot",[("studio","g1"),("gallery","go2")])
def test_native_import_through_job_and_archive(tmp_path,monkeypatch,name,robot):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    torch.set_num_threads(1)
    room=sample(name)
    first,second=room["stops"]
    task=f"Visit the {first}, wait 1 second, then go to the {second}, pause for two seconds, visit {first} and return home."
    job=server.Job(robot,task,"custom",room)
    job.run(job.train)
    assert job.qualified and not job.agents.calls,job.logs[-3:]
    assert job.physics["preflight"] and job.physics["native"]
    assert len(job.results)==4 and all(len(r["completed"])==6 for r in job.results)
    assert job.results[0]["completed"][2]["goalXY"]==pytest.approx(room["stops"][second])
    assert json.loads((job.folder/"environment.json").read_text())==room
    saved=server.archived(job.id)
    assert saved["environment"]["revision"]==job.contract["mapRevision"]
    assert not saved["qualified"] and saved["archived"]


@native
def test_preflight_failure_skips_optimizer(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    def fail(*_):
        raise ValueError("Bad reset")
    monkeypatch.setattr(server,"preflight",fail)
    monkeypatch.setattr(server,"train",lambda *a,**kw:pytest.fail("training before preflight"))
    job=server.Job("go2","visit desk","custom",sample())
    job.run(job.train)
    assert job.status=="failed" and not job.qualified and not job.results
    assert job.logs[-1]["message"]=="Bad reset"
