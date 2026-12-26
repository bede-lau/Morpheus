"""Room registration, ordered language grounding, and closed-loop kitchen trials."""
import math
from pathlib import Path
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("aiohttp")
from pipeline.training import server
from pipeline.training.agents import Agents, compile_program
from pipeline.training.kitchen import Kitchen, EXAMPLES
from pipeline.training.physics import ASSETS, World
from pipeline.training.learning import train
from pipeline.training.trial import Trial, evaluate

ROOT=Path(__file__).resolve().parents[1]
pytestmark=pytest.mark.skipif(not all(path.exists() for path in [
    ROOT/"public/samples/rustic-kitchen-500k.spz",ROOT/"public/samples/rustic-kitchen-collider.glb",
    ROOT/"output/kitchen/mesh-grid.npz",ASSETS/"go2/policy.onnx"]), reason="Prepare kitchen scan, grid and robot models")

PLANS={"g1":["bowl","wait1","sink"],"go2":["cup","bowl","wait1","plate","home"],
       "stretch":["push6","wait1","push12"]}


def test_room_frame_and_counter_registration():
    room=Kitchen("go2")
    assert len(room.rows)>80
    assert not room.info()["scaleConfirmed"]
    for name,item in room.items.items():
        stop=room.xy([room.targets[name],0])
        assert stop[1]==pytest.approx(item["position"][1])
        _,left,right=min(room.rows,key=lambda row:abs(stop[1]-row[0]))
        assert left+.45<stop[0]<right-.45
        assert item["position"][0]<left or item["position"][0]>right
    arm=Kitchen("stretch")
    assert arm.xy([-.021,-.56])==pytest.approx(room.items["bowl"]["position"][:2])


@pytest.mark.parametrize("text,steps",[
    ("Go to the sink and bowl",["bowl","sink"]),
    ("Go to the cup then the plate",["cup"]),
    ("Go to the cup",["cup","plate"]),
    ("Walk to the fridge",["sink"]),
    ("Pick up the bowl",["bowl"]),
    ("Go to the bowl",["wait1","bowl"]),
    ("Go to the bowl",["bowl","bowl"]),
    ("Go to the bowl",["bowl","wait6"]),
    ("Visit the sink",["sink","home"]*7),
])
def test_refine_incomplete_or_unsupported(text,steps):
    with pytest.raises(ValueError):
        Kitchen("g1").validate(text,steps)


def test_rejected_kitchen_job_never_trains(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    job=server.Job("g1","Visit the cup then the sink","kitchen")
    monkeypatch.setattr(Agents,"navigate",lambda *_:dict(task="plan",steps=["cup"],object="kitchen",message="go"))
    job.run(job.train)
    assert job.status=="refine" and job.contract is None and not job.qualified


@pytest.mark.parametrize("robot",PLANS)
def test_room_native_training_and_measured_targets(robot):
    torch.set_num_threads(1)
    room=Kitchen(robot)
    steps=PLANS[robot]
    room.validate(EXAMPLES[robot],steps)
    p=compile_program(dict(scene="scene(.56,.6,.05)" if room.arm else "scene(1.55,.6,.05)",
        reward="reward(6,-.2,-.02,.3)", policy="ppo(32,6,.0003)"),room.arm)
    actor=train(robot,p,7,lambda _:None,lambda:None,steps=steps,targets=room.targets)
    world=World(robot,"bowl" if room.arm else "kitchen",room=room)
    assert len(world.room_geoms)>35 and world.has_prop==room.arm
    for i,condition in enumerate(["clean","physical","text","combined"]):
        previews=[]
        row=evaluate(world,actor,p,steps,82501+i,condition,preview=previews.append)
        assert server.verified(row,steps,condition),row
        assert len(previews)>5 and all(len(f["xy"])==2 for f in previews)
        for item in row["completed"]:
            assert math.dist(item["measuredXY"],item["goalXY"])==pytest.approx(item["error"],abs=.000006)
            if not room.arm:
                assert item["goalXY"]==pytest.approx(room.xy([room.targets[item["destination"]],0]))
            else:
                assert item["contact"]
    if not room.arm:
        trial=Trial(world,actor,p,steps,150)
        with pytest.raises(ValueError):
            trial.change("farther")
        # The entry is wider than the aisle near the bowl. The same lateral
        # position fits at the entry but penetrates the counter farther along.
        world.d.qpos[:2]=[0,.85]
        trial.tick()
        assert trial.status=="running"
        for point in ([room.targets["bowl"],.85],[0,-.8]):
            trial=Trial(world,actor,p,steps,150)
            world.d.qpos[:2]=point
            trial.tick()
            assert trial.status=="failed" and "kitchen" in trial.reason
            assert not world.d.ctrl.any()
