"""Check bounded interpretation and the boundary between a draft and motion."""
from types import SimpleNamespace

import pytest
from hypothesis import given, strategies as st

from pipeline.training.agents import IncompletePlan
from pipeline.training.vision_language import assist_camera_task
from pipeline.training.vision_task import compile_camera_task, camera_target_ranges


SCRIPT = """1. Go to the cup
2. Wait one second
3. Stop 1.35 m short of the avocado
4. Wait one second
5. Approach the water bottle
6. Wait one second"""
NATURAL = ("First make your way to the cup on the counter and stay still for one second. "
           "From there, go partway toward the avocado, leaving a gap of 135 centimeters. "
           "Stay at that stop for one second, then continue up the aisle until you're at the usual "
           "stopping distance from the water bottle. Wait there one second before calling it done.")


class RecordedModels:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def ask(self, role, model, instructions, data, fields):
        self.calls.append((role,data))
        return next(self.responses)


def check_plan(robot,text):
    standoff=.88 if robot=="g1" else 1.06
    task=compile_camera_task(text,standoff)
    room=SimpleNamespace(origin=(2.02,-.91),targets={"cup":.835,"plate":2.795,"home":0.})
    camera_target_ranges(task,room,standoff)
    return task


def response(script=SCRIPT):
    return dict(decision="draft",script=script,message="")


def test_bounded_review_keeps_every_thing_the_camera_will_execute():
    models=RecordedModels(response(),dict(coverage="approve",reason=""))
    task,script=assist_camera_task("g1",NATURAL,check_plan,agents=models)
    assert task.actions==("cup","wait1","visual1","wait1","visual2","wait1")
    assert task.names==("avocado","water bottle")
    assert compile_camera_task(script,.88)==task
    assert [role for role,_ in models.calls]==["camera_interpreter","camera_coverage"]
    assert models.calls[1][1]["request"]==NATURAL and models.calls[1][1]["draft"]==task.instructions
    assert all(set(data)<={"request","robot","draft"} for _,data in models.calls)


@given(st.sampled_from([1.25,1.30,1.40,1.65]),st.integers(2,5))
def test_locally_check_literal_quantities_even_when_a_model_would_approve(distance,wait):
    # One explicit metric changed, but the output is otherwise fully executable.
    draft=SCRIPT.replace("1.35",f"{distance:.2f}")
    models=RecordedModels(response(draft),dict(coverage="approve",reason=""))
    with pytest.raises(IncompletePlan,match="time or distance"):
        assist_camera_task("g1",NATURAL,check_plan,agents=models)
    assert len(models.calls)==1
    source=NATURAL.replace("stay still for one second",f"stay still for {wait} seconds")
    models=RecordedModels(response(),dict(coverage="approve",reason=""))
    with pytest.raises(IncompletePlan,match="time or distance"):
        assist_camera_task("g1",source,check_plan,agents=models)
    assert len(models.calls)==1


@pytest.mark.parametrize("script",[
    "Go to the plate, then approach avocado",
    "Approach the avocado if it is clear",
    "Go to the cup, then approach avocado, then pick it up",
])
def test_translated_geometry_or_language_failure_never_calls_the_reviewer(script):
    models=RecordedModels(response(script))
    with pytest.raises(ValueError):
        assist_camera_task("g1","Please help me plan this task.",check_plan,agents=models)
    assert len(models.calls)==1


def test_auditor_can_reject_another_valid_script():
    models=RecordedModels(response(),dict(coverage="reject",reason="The user requested a return."))
    with pytest.raises(IncompletePlan,match="requested a return"):
        assist_camera_task("g1",NATURAL+" Return to the start.",check_plan,agents=models)
    assert len(models.calls)==2


def test_first_model_can_ask_for_refinement_without_paying_for_review():
    models=RecordedModels(dict(decision="refine",script="",message="Picking up the bottle is unavailable."))
    with pytest.raises(IncompletePlan,match="Picking up"):
        assist_camera_task("go2","Please carry the water bottle back.",check_plan,agents=models)
    assert len(models.calls)==1


def test_numbered_instruction_cannot_be_dropped_even_before_language_review():
    original="\n".join(f"{i}. A separately requested action" for i in range(1,8))
    models=RecordedModels(response())
    with pytest.raises(IncompletePlan,match="every numbered action"):
        assist_camera_task("g1",original,check_plan,agents=models)
    assert len(models.calls)==1


def test_endpoint_serializes_interpretation_and_preserves_local_only_routes(monkeypatch):
    import asyncio
    import threading

    from aiohttp.test_utils import TestClient, TestServer
    from pipeline.training import vision_api

    entered=threading.Event()
    release=threading.Event()
    calls=[]
    room=SimpleNamespace(origin=(2.02,-.91),targets={"cup":.835,"plate":2.795,"home":0.})
    monkeypatch.setattr(vision_api,"Kitchen",lambda _:room)
    def interpret(robot,source,compiler):
        calls.append(source)
        entered.set()
        assert release.wait(3.)
        return compiler(robot,SCRIPT),SCRIPT
    monkeypatch.setattr(vision_api,"assist_camera_task",interpret)
    def forbidden():
        raise AssertionError("Preview must not construct a detector")
    monkeypatch.setattr(vision_api,"Detector",forbidden)

    async def check():
        async with TestClient(TestServer(vision_api.app())) as client:
            async def post(route,text):
                return await client.post(vision_api.PREFIX+route,json={"robot":"g1","task":text})
            invalid=await post("/interpret","Go to the plate, then approach the avocado")
            assert invalid.status==400 and not calls
            local=await post("/interpret",SCRIPT)
            assert local.status==200 and "runTask" not in await local.json() and not calls
            # Start accepts only strict local text. It cannot call the model.
            assert (await post("/start",NATURAL)).status==400 and not calls
            request=asyncio.create_task(post("/interpret",NATURAL))
            try:
                assert await asyncio.to_thread(entered.wait,2.)
                busy=await post("/interpret","Please help me walk over to the cup.")
                assert busy.status==400 and "Another" in (await busy.json())["error"]
                concurrent_local=await post("/plan",SCRIPT)
                assert concurrent_local.status==200
            finally:
                release.set()
            approved=await request
            plan=await approved.json()
            assert approved.status==200 and plan["runTask"]==SCRIPT and plan["modelCalls"]==2
            assert calls==[NATURAL]
    asyncio.run(check())


@pytest.mark.parametrize("request_text",[
    NATURAL.replace("135 centimeters","-135 centimeters"),
    NATURAL.replace("stay still for one second","take a two-second break"),
])
def test_signed_distance_and_hyphenated_duration_cannot_change(request_text):
    models=RecordedModels(response())
    with pytest.raises(IncompletePlan,match="time or distance"):
        assist_camera_task("g1",request_text,check_plan,agents=models)
    assert len(models.calls)==1
