"""Validate the task vocabulary and the frame-to-stage handoff in MuJoCo."""
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.partial_scan import GRID
from pipeline.training.vision_task import compile_camera_task, camera_target_range, camera_target_ranges

TASK = ("Go to the cup, wait one second, stop 1.35 m short of the avocado, "
        "wait one second, then approach the avocado, then wait one second.")


@given(st.sampled_from([.88,1.06]), st.integers(1,5), st.sampled_from([", ",", then "," then "]))
def test_every_command_survives_task_parsing(standoff, hold, separator):
    text=separator.join(("walk to the cup",f"wait {hold} seconds","stop 1.35 m short of the rubber duck",
                         f"hold for {hold} seconds","approach the rubber duck","wait one second"))
    task=compile_camera_task(text,standoff)
    assert task.query=="rubber duck"
    assert task.actions==("cup",f"wait{hold}","visual1",f"wait{hold}","visual2","wait1")
    assert task.standoffs==(("visual1",1.35),("visual2",standoff))
    assert len(task.instructions)==6
    numbered="\n".join(f"{i}. {line}." for i,line in enumerate(task.instructions,1))
    assert compile_camera_task(numbered,standoff)==task


@pytest.mark.parametrize("task",[
    None, "", "wait for one second, approach avocado",
    "Go to the cup, then go to the cup, approach the avocado",
    "Approach the avocado, then approach the avocado",
    "Approach the avocado, then wait 6 seconds",
    "Stop 1 m short of the avocado, then wait 1 second",
    "Approach the avocado and pick it up, then wait one second",
    "Go to the cup, then wait a second",
    "Go to the cup, approach the avocado, then drop the plate",
    "Go to the cup, approach the avocado, then",
    "1. Go to the cup\n3. Approach the avocado",
    "1. Go to the cup\nApproach the avocado",
])
def test_no_partial_task_is_admitted(task):
    with pytest.raises(ValueError):
        compile_camera_task(task,1.06)


def test_selected_object_stays_bound_on_a_recorded_return():
    from pipeline.training.vision_match import EXAMPLE_LABEL

    task=compile_camera_task("Approach the selected object, wait one second, go to the cup, "
                             "return to the recorded stop near the selected object",.88)
    assert task.query==EXAMPLE_LABEL and task.names==(EXAMPLE_LABEL,)
    assert task.step_targets==(EXAMPLE_LABEL,EXAMPLE_LABEL,EXAMPLE_LABEL,None)
    assert task.returns==(("return1","visual1"),)
    assert compile_camera_task("Approach the selected object box",.88).query=="selected object box"


def test_two_taught_targets_keep_separate_route_and_return_bindings():
    from pipeline.training.vision_match import EXAMPLE_LABEL, SECOND_EXAMPLE_LABEL

    task=compile_camera_task("Stop 1.35 m short of the selected object, wait one second, "
                             "approach the second selected object, return to the recorded stop near the selected object",.88)
    assert task.names==(EXAMPLE_LABEL,SECOND_EXAMPLE_LABEL)
    assert task.step_targets==(EXAMPLE_LABEL,EXAMPLE_LABEL,SECOND_EXAMPLE_LABEL,None)
    assert task.returns==(("return1","visual1"),)
    with pytest.raises(ValueError,match="second selected object"):
        compile_camera_task("Approach the second selected object",.88)


@pytest.mark.skipif(not GRID.exists(), reason="Prepare the registered kitchen grid")
@pytest.mark.parametrize("robot",["g1","go2"])
def test_next_stage_cannot_take_a_tick_on_already_used_evidence(robot):
    import torch
    from pipeline.training.vision import CameraRun, Observation, camera_standoff, MAX_AGE
    torch.set_num_threads(1)
    task=compile_camera_task(TASK,camera_standoff(robot))
    run=CameraRun(robot,task.query,task=task)
    trial=run.trial
    def frame(y=1.51,age=.16):
        visual=Observation(np.array([2.02,y]),[.4,.4,.1,.1],.95,np.array([1.,0.]),task.query)
        run.advance([visual],age)
    for _ in range(140):
        frame()
        if trial.index==2:
            break
    assert trial.index==2 and run.goal_step==1
    assert trial.elapsed==pytest.approx(trial.completed[-1]["time"])
    completed=trial.completed.copy()
    pose=trial.w.d.qpos.copy()
    before=run.target,trial.elapsed,run.replans
    frame(age=MAX_AGE+.01)
    assert run.state=="stale"
    frame()
    assert run.state=="review"
    run.tracker.confirm_identity()
    frame()
    assert (run.target,trial.elapsed,run.replans)==before
    assert np.array_equal(trial.w.d.qpos,pose)
    frame()
    assert run.target!=before[0] and run.goal_step==2
    assert trial.elapsed>before[1] and trial.completed==completed
    assert run.replans==0

    run.command("pause")
    pose=trial.w.d.qpos.copy()
    before=run.target,trial.elapsed,run.replans
    for _ in range(12):
        frame(1.86)
    assert run.state=="paused"
    assert np.array_equal(trial.w.d.qpos,pose)
    assert (run.target,trial.elapsed,run.replans)==before and trial.completed==completed
    run.command("resume")
    frame(1.86)
    assert (run.target,trial.elapsed,run.replans)==before
    frame(1.86)
    assert run.replans==1 and trial.completed==completed
    assert run.target-before[0]==pytest.approx(.35)



@pytest.mark.skipif(not GRID.exists(), reason="Prepare the registered kitchen grid")
def test_backward_camera_task_stop_requests_a_forward_route():
    import torch
    from pipeline.training.vision import CameraRun, Observation
    torch.set_num_threads(1)
    task=compile_camera_task("Approach the avocado, then go to the cup",1.06)
    run=CameraRun("go2",task.query,task=task)
    visual=Observation(np.array([2.02,1.8]),[.4,.4,.1,.1],.95,np.array([1.,0.]),task.query)
    for _ in range(110):
        run.advance([visual],.16)
        if run.trial.index==1:
            break
    assert run.trial.index==1 and run.trial.completed[0]["action"]=="visual1"
    elapsed=run.trial.elapsed
    for _ in range(8):
        run.advance([visual],.16)
        assert run.state=="outside" and "behind" in run.result()["routeLimit"]
        assert run.trial.elapsed==elapsed and len(run.trial.completed)==1


def test_task_commands_use_one_ticket_and_reject_partial_requests(monkeypatch, tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from pipeline.training import vision_api

    starts = []
    prompts = []
    class Detector:
        def prompts(self, query, competitors=()):
            prompts.append((query, competitors))
            return ([query,*competitors], None)

    class Run:
        def __init__(self, robot, query, project, *, task):
            starts.append((robot, query, task.actions))
            self.tracker = SimpleNamespace(review=None)
            self.commands = []
        def result(self):
            return dict(commands=self.commands)
        def command(self, text):
            self.commands.append(text)

    monkeypatch.setattr(vision_api, "Kitchen", lambda _: example_room())
    monkeypatch.setattr(vision_api, "CameraRun", Run)
    monkeypatch.setattr(vision_api, "Detector", Detector)
    monkeypatch.setattr(vision_api, "ASSETS", tmp_path)
    (tmp_path/"owlv2").mkdir()
    (tmp_path/"owlv2/model.safetensors").touch()

    async def check():
        async with TestClient(TestServer(vision_api.app())) as client:
            async def post(route, data):
                return await client.post(vision_api.PREFIX+route, json=data)
            assert (await post("/start", dict(robot="g1",task=TASK+" then lift it"))).status==400
            assert (await post("/start", dict(robot="g1",query="avocado",task=TASK))).status==400
            rejected=await post("/plan",dict(robot="g1",task="Go to the plate, then approach avocado"))
            assert rejected.status==400
            planned=await post("/plan",dict(robot="g1",task=TASK))
            plan=await planned.json()
            assert planned.status==200 and plan["target"]=="avocado"
            assert plan["targetRange"]==pytest.approx([1.305,2.25]) and len(plan["instructions"])==6
            assert starts==[]
            result=await post("/start", dict(robot="g1",task=TASK))
            assert result.status==200
            token=(await result.json())["ticket"]
            assert starts==[("g1","avocado",("cup","wait1","visual1","wait1","visual2","wait1"))]
            payload={"ticket":token,"text":"pause"}
            assert (await post("/command",dict(payload,y=1.1))).status==400
            accepted=await post("/command",payload)
            assert accepted.status==200
            body=await accepted.json()
            assert body["ticket"]!=token and body["commands"]==["pause"]
            assert (await post("/command",payload)).status==400
            two=TASK.replace("approach the avocado","approach the rubber duck")
            preview=await post("/plan",dict(robot="g1",task=two))
            multi=await preview.json()
            assert multi["stepTargets"]==["avocado"]*4+["rubber duck"]*2
            assert set(multi["targets"])=={"avocado","rubber duck"}
            assert prompts==[("avocado",())]
            assert (await post("/start",dict(robot="g1",task=two))).status==200
            assert prompts[-1]==("avocado",("rubber duck",))
    asyncio.run(check())



def example_room():
    return SimpleNamespace(origin=[2.02,-.91],targets=dict(cup=.835,bowl=1.382,plate=2.795,sink=2.11))


@pytest.mark.parametrize("task",[
    "Go to the plate, then approach the avocado",
    "Go to the bowl, then go to the cup, then approach the avocado",
    "Approach the avocado, then go to the cup",
])
def test_whole_route_checks_future_stops_before_start(task):
    with pytest.raises(ValueError):
        camera_target_range(compile_camera_task(task,.88),example_room(),.88)


@given(st.floats(.65,1.10),st.floats(1.20,1.60),st.floats(0.,1.))
def test_preview_window_respects_every_leg(cup,distance,fraction):
    room=example_room()
    room.targets["cup"]=cup
    standoff=.88
    task=compile_camera_task(f"Go to the cup, stop {distance:.2f} m short of the avocado, approach the avocado",standoff)
    low,high=camera_target_range(task,room,standoff)
    target=low+(high-low)*fraction
    positions=[room.origin[1],room.origin[1]+cup,*[target-offset for _,offset in task.standoffs]]
    assert all(b>=a+.03-1e-9 for a,b in zip(positions,positions[1:]))
    assert positions[-1]+.91<=2.35 and target-positions[1]>=standoff


@pytest.mark.parametrize(("text","target"),[
    ("Walk to the avocado.","avocado"),
    ("Go to a rubber duck.","rubber duck"),
    ("Approach the cup.","cup"),
])
def test_one_camera_destination_from_the_training_box(text,target):
    task=compile_camera_task(text,.88)
    assert task.query==target and task.actions==("visual1",)
    assert camera_target_range(task,example_room(),.88)==pytest.approx((.02,2.25))


def test_repeated_mapped_stop_cannot_turn_into_a_camera_target():
    with pytest.raises(ValueError):
        compile_camera_task("Go to the cup then go to the cup",.88)


@given(st.floats(1.25,1.60),st.floats(.90,1.25))
def test_multi_target_ranges_preserve_route_order(first, second):
    task=compile_camera_task(f"Go to the cup, stop {first:.2f} m short of the avocado, wait two seconds, "
                             f"stop {second:.2f} m short of the water bottle, wait one second",.88)
    assert task.step_targets==("avocado","avocado","avocado","water bottle","water bottle")
    assert task.names==("avocado","water bottle")
    ranges=camera_target_ranges(task,example_room(),.88)
    a,b=(ranges[name][0]-distance for (_,distance),name in zip(task.standoffs,task.names))
    assert b>=a+.03-1e-9 and a>=-.075+.03-1e-9
    assert max(v[1] for v in ranges.values())<=2.25


def test_inconsistent_multi_target_order_is_rejected_before_a_trial():
    task=compile_camera_task("Stop 1.35 m short of the avocado, approach the water bottle, "
                             "stop 1.34 m short of the avocado",.88)
    with pytest.raises(ValueError,match="cannot fit"):
        camera_target_ranges(task,example_room(),.88)


@pytest.mark.skipif(not GRID.exists(), reason="Prepare the registered kitchen grid")
@pytest.mark.parametrize("robot",["g1","go2"])
def test_handoff_requires_fresh_matches_and_recognizes_the_original_on_return(robot):
    import torch
    from pipeline.training.vision import CameraRun, Observation, camera_standoff, MAX_AGE
    torch.set_num_threads(1)
    task=compile_camera_task("Stop 1.55 m short of the avocado, "
                             "stop 1.25 m short of the water bottle, approach the avocado",camera_standoff(robot))
    run=CameraRun(robot,task.query,task=task)
    trial=run.trial
    def observation(name,y,feature,score=.95):
        return Observation(np.array([2.02,y]),[.4,.4,.1,.1],score,np.array(feature),name)
    a=observation("avocado",1.55,[1.,0.])
    b=observation("water bottle",1.63,[0.,1.])
    def reach(next_step,target):
        for _ in range(140):
            run.advance([target],.16)
            if trial.index==next_step:
                break
        assert trial.index==next_step and run.target_handoff
    def frozen():
        return trial.elapsed,run.target,run.replans,trial.completed.copy()
    reach(1,a)
    held=frozen()
    assert run.tracker.query=="water bottle" and run.tracker.anchor is None
    assert trial.completed[-1]["time"]==pytest.approx(trial.elapsed)
    for observations,age in [([a],.16),([b],MAX_AGE+.1),([b,b],.16)]:
        run.advance(observations,age)
        assert frozen()==held
    run.advance([b],.16)
    assert run.state=="review" and frozen()==held
    run.tracker.confirm_identity()
    run.advance([b],.16)
    assert frozen()==held and run.state=="confirming"
    reach(2,b)
    held=frozen()
    assert run.tracker.query=="avocado" and np.allclose(run.tracker.anchor,[1.,0.])
    run.advance([a],.16)
    assert run.state=="review" and frozen()==held
    run.tracker.confirm_identity()
    run.advance([a],.16)
    assert frozen()==held
    run.advance([a],.16)
    assert not run.target_handoff and run.state=="tracking"
    assert trial.completed==held[3]
