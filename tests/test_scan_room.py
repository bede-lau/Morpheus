"""Cross-frame invariants and independent qualification for imported scan rooms."""
import copy
import math
import json

from hypothesis import given, settings, strategies as st
import pytest
import torch

from pipeline.training import server
from pipeline.training.environment import Environment
from pipeline.training.physics import ASSETS


def corridor():
    return dict(version=2, name="Around the island", units="m", scaleConfirmed=True,
                bounds=[0,0,6,5], start=[1,1], headingDegrees=23, stops={"goal":[5,1],"chair":[3,4]},
                obstacles=[[2,0,3.5,2.75,1.1]],unknown=[[3.5,0,4,2.4]])


@settings(max_examples=24,deadline=None)
@given(heading=st.integers(-720,720),x=st.integers(-50,50),y=st.integers(-50,50))
def test_rotate_and_translate_scan(heading,x,y):
    data=corridor()
    data["headingDegrees"]=heading
    for coords in [data["start"],*data["stops"].values(),data["bounds"],*data["obstacles"],*data["unknown"]]:
        for i in range(0,min(len(coords),4),2):
            coords[i]+=x
            coords[i+1]+=y
    room=Environment("go2",data)
    assert not room.clear([0,0],room.goals["goal"])
    path=room.paths["goal"]
    assert len(path)>2 and room.targets["goal"]>4
    assert room.xy(path[0])==pytest.approx(data["start"])
    assert room.xy(path[-1])==pytest.approx(data["stops"]["goal"])
    for a,b in zip(path,path[1:]):
        # Directly sample the metric boxes, independent of planner intersections.
        for i in range(101):
            px,py=room.xy([u+(v-u)*i/100 for u,v in zip(a,b)])
            for l,d,r,t in room.blocked:
                assert math.hypot(max(l-px,px-r,0),max(d-py,py-t,0)) >= .51-1e-8
    assert room.xy(room.boxes[-1][:2])==pytest.approx([3.75+x,1.2+y])
    assert room.boxes[-1][-1]=="unknown"
    json.dumps(room.info(),allow_nan=False)


@pytest.mark.parametrize("bad",[
    {"units":"ft"},{"version":3},{"scaleConfirmed":False},{"bounds":[0,0,61,4]},
    {"unknown":[[0,0,2,2]]},{"stops":{"desk":[2.5,1]}},{"start":[1,math.nan]},
    {"stops":{"desk":[1,1.2]}},{"stops":{"desk":[5,1],"far":[5.1,1.1]}},
    {"unknown":[[2,0,3,5]]},{"unknown":[[2,0,3,4]]},
    {"obstacles":[[2,0,3,2,1]]*1200},{"unknown":[],"obstacles":[[2,0,3,4.9,math.inf]]},
])
def test_refuse_unsafe_or_unmeasured(bad):
    with pytest.raises(ValueError):
        Environment("g1",{**corridor(),**bad})


@pytest.mark.skipif(not all((ASSETS/f).exists() for f in ("g1/motion.pt","go2/policy.onnx")),
                    reason="Prepare walking models")
@pytest.mark.parametrize("robot",["go2","g1"])
def test_real_scan_training_and_tampered_qualification(robot,tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    torch.set_num_threads(1)
    task="Go to the goal, wait 1 second, walk to the chair, pause for 1 second, then return home."
    job=server.Job(robot,task,"custom",corridor())
    job.run(job.train)
    assert job.qualified and len(job.results)==4,job.logs[-6:]
    assert job.physics["preflight"] and job.physics["native"]["updates"]>0 and not job.agents.calls
    steps=job.contract["steps"]
    for row in job.results:
        assert server.verified(row,steps,row["condition"],job.room)
        assert row["sweepClear"] and row["traveledM"]>9
        for field,bad in (("sweepClear",False),("sweptTicks",0),("traveledM",math.nan)):
            assert not server.verified({**row,field:bad},steps,row["condition"],job.room)
        spoof=copy.deepcopy(row)
        spoof["completed"][0]["goalXY"][0]+=1
        assert not server.verified(spoof,steps,row["condition"],job.room)
    assert server.archived(job.id)["environment"]["goals"]==job.room.info()["goals"]
