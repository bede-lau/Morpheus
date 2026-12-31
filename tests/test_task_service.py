"""Several steps in Discover: the plan before motion, each step's state, the stop, unseen starts and saving."""
import asyncio
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from pipeline.training import task_sequence, task_service
from pipeline.training.discovery_service import DiscoveryJobs, register_discovery
from test_task_sequence import Room

PATH = "/api/training/discovery"
TASK = "put the cup on the book, then move the sponge to the left"
COMPOSED = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."


def test_composed_text_routes_before_single_lift_parser(tmp_path):
    async def story(client, jobs):
        preview = await client.post(PATH+"/steps", json={"task": COMPOSED})
        refusal = await client.post(PATH, json={"room": "kitchen", "task": COMPOSED, "robot": "so101"})
        unsupported = await client.post(PATH, json={"room": "kitchen", "task": COMPOSED, "robot": "unknown"})
        return await preview.json(), refusal.status, await refusal.json(), unsupported.status

    plan, status, body, unsupported_status = talk(tmp_path, story)
    assert [step["text"] for step in plan["steps"]]==[
        "Put the blue mug beside the sink","Put the sponge on the table",
    ]
    assert status == unsupported_status == 400 and "Unitree G1" in body["error"] and not World.made


@pytest.mark.parametrize("robot", ["so101", "go2"])
def test_sequence_demo_exposes_the_prompt_but_refuses_unsupported_robots(tmp_path, robot):
    async def story(client, jobs):
        demo = await (await client.get(PATH + "/examples?room=sequence-demo")).json()
        assert demo["scene"]["name"] == "sequence-demo"
        assert demo["step_examples"] == [COMPOSED]
        response = await client.post(
            PATH, json={"room": "sequence-demo", "task": COMPOSED, "robot": robot}
        )
        assert response.status == 400
        assert "Unitree G1" in (await response.json())["error"]
        assert jobs.task is None

    talk(tmp_path, story)


def test_missing_asset_keeps_the_composed_plan_pending(tmp_path, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("Missing local tabletop asset: Avocado.glb")

    monkeypatch.setattr(task_service.semantic_scene, "scene", missing)

    async def story(client, jobs):
        response = await client.post(PATH, json={"room": "kitchen", "task": COMPOSED})
        assert response.status == 202
        run_id = (await response.json())["id"]
        await jobs.task
        return await (await client.get(f"{PATH}/{run_id}")).json()

    done = talk(tmp_path, story)
    assert done["status"] == "failed" and done["failure_code"] == "missing_simulation_asset"
    assert "Avocado.glb" in done["error"] and not done["frames"]
    assert [step["state"] for step in done["steps"]] == ["pending", "pending"]
    assert not World.made and not (tmp_path / task_service.LIBRARY_NAME).exists()


class World(Room):
    """The stand-in room with what the Discover run reads from the simulated one."""
    made = []
    spoil = None            # called with each new world

    def __init__(self, items, *, station, check=None, memory=None, progress=None, record=False):
        super().__init__()
        self.items,self.memory,self.learned,self.recorded = items,memory or {},{"cup":{"grasp":1}},record
        self.frames = [dict(time=0.),dict(time=1.)]
        self.grader = SimpleNamespace(finished=lambda plan,data:[self.true(s) for s in plan.steps])
        self.data = None
        self.progress = progress
        World.made.append(self)
        if World.spoil:
            World.spoil(self,len(World.made))

    def act(self, step, seen):
        self.progress(step,"lift")
        return super().act(step,seen)

    def backdrop(self):
        return dict(status="registered_scan",registered_kitchen=True)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    World.made,World.spoil = [],None
    real = task_service.execute
    monkeypatch.setattr(task_service,"execute",lambda *a,**k:real(*a,**k,world=World))


def talk(tmp_path, story):
    async def main():
        @web.middleware
        async def errors(request, handler):
            try:
                return await handler(request)
            except ValueError as exc:
                return web.json_response(dict(error=str(exc)),status=400)
        jobs = DiscoveryJobs(tmp_path)
        app = web.Application(middlewares=[errors])
        register_discovery(app,"/api/training",jobs,asyncio.Lock(),lambda:jobs.active)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            return await story(client,jobs)
        finally:
            await jobs.shutdown()
            await client.close()
    return asyncio.run(main())


def run(tmp_path, task=TASK, **more):
    async def story(client, jobs):
        response = await client.post(PATH,json=dict(room="kitchen",task=task,controller="steps",**more))
        body = await response.json()
        if response.status!=202:
            return response.status,body
        await jobs.task
        return 202,await (await client.get(PATH+"/"+body["id"])).json()
    return talk(tmp_path,story)


def test_replay_can_be_cached_while_checking_other_starts(tmp_path):
    async def story(client, jobs):
        ident = "a"*24
        jobs.current = dict(id=ident, kind="steps", status="refine", progress=dict(stage="revalidate"),
                            frames=[dict(time=0.),dict(time=1.)])
        path = PATH+"/"+ident
        assert len((await (await client.get(path)).json())["frames"]) == 2
        assert (await (await client.get(path+"?have_replay=1")).json())["frames"] == []
        jobs.current["status"] = "passed"
        assert len((await (await client.get(path+"?have_replay=1")).json())["frames"]) == 2
    talk(tmp_path, story)


@pytest.mark.parametrize("options", [{}, {"controller": "steps"}])
def test_composed_custom_props_route_consistently(tmp_path, options):
    async def story(client, jobs):
        response = await client.post(PATH, json=dict(room="kitchen",
            task="Put the cup beside the water bottle, then move the sponge to the left",
            props=["cup", "water bottle", "sponge", "apple"], **options))
        assert response.status == 202, await response.text()
        await jobs.task
        assert jobs.read((await response.json())["id"])["kind"] == "steps"
    talk(tmp_path, story)


def test_the_plan_is_shown_without_looking_or_moving(tmp_path):
    async def story(client, jobs):
        return [await (await client.post(PATH+"/steps",json=dict(task=t))).json() for t in (TASK,"put it on the book","dance")]
    plan,question,unknown = talk(tmp_path,story)
    assert [s["text"] for s in plan["steps"]]==["Put the cup on the book","Move the sponge to the left"]
    assert {s["state"] for s in plan["steps"]}=={"pending"} and plan["message"] is None
    assert not question["steps"] and question["question"] and question["message"]
    assert not unknown["steps"] and unknown["message"]
    assert not World.made


def test_every_step_done_here_and_from_three_starts_is_saved_and_used_again(tmp_path):
    _,first = run(tmp_path)
    assert first["status"]=="passed",first["error"]
    assert [s["state"] for s in first["steps"]]==["verified","verified"] and first["stop"] is None
    assert first["revalidation"]["passed"]==first["revalidation"]["total"]==3
    assert first["source"]=="vision_policy" and len(first["frames"])==2
    assert [w.recorded for w in World.made]==[True,False,False,False]
    assert all(w.memory for w in World.made[1:]) and not World.made[0].memory
    World.made.clear()
    _,again = run(tmp_path)
    assert again["status"]=="passed" and again["source"]=="saved_policy" and World.made[0].memory


def test_the_run_says_which_step_stopped_and_why(tmp_path):
    def spoil(world, n):
        world.faults = {1:"distractor_contact"}
    World.spoil = spoil
    _,done = run(tmp_path)
    assert done["status"]=="failed"
    assert [s["state"] for s in done["steps"]][0]=="verified" and done["steps"][1]["state"]!="verified"
    assert done["stop"]["step"]==2 and done["failure_code"]=="distractor_contact" and done["error"]
    assert len(World.made)==1 and not (tmp_path/task_service.LIBRARY_NAME).exists()


@pytest.mark.parametrize("when", ["before", "after_step", "held"])
def test_checkpoint_write_error_keeps_only_observed_nominal_motion(tmp_path, monkeypatch, when):
    replace = task_sequence._replace

    def mark_frames(world, attempt):
        for frame in world.frames:
            frame["attempt"] = attempt

    def write(path, record):
        if record.get("status") == "running" and len(World.made) == (2 if when == "held" else 1):
            first_done = record["steps"][0]["state"] == "verified"
            if first_done == (when != "before"):
                raise OSError("Checkpoint write failed")
        replace(path, record)

    World.spoil = mark_frames
    monkeypatch.setattr(task_sequence, "_replace", write)
    _, done = run(tmp_path)
    assert done["status"] == "failed" and done["error"]
    assert len(World.made) == (2 if when == "held" else 1)
    nominal = World.made[0]
    assert bool(nominal.commands) == (when != "before")
    assert done["frames"] == (nominal.frames if nominal.commands else [])
    assert done.get("commanded_control_steps", 0) == nominal.commands
    assert not (tmp_path / task_service.LIBRARY_NAME).exists()


def test_a_refusal_before_motion_has_no_commands_and_no_replay(tmp_path):
    def spoil(world, n):
        world.unready = {"sponge":"ambiguous"}
    World.spoil = spoil
    _,done = run(tmp_path)
    assert done["status"]=="failed" and done["commanded_control_steps"]==0 and done["frames"]==[]
    assert [s["state"] for s in done["steps"]]==["pending","pending"]


def test_one_failed_start_saves_nothing(tmp_path):
    def spoil(world, n):
        if n==3:
            world.unready = {"cup":"absent"}
    World.spoil = spoil
    _,done = run(tmp_path)
    assert done["status"]=="failed" and done["failure_code"]=="held_starts_failed"
    assert (done["revalidation"]["passed"],done["revalidation"]["total"],len(done["revalidation"]["cases"]))==(2,3,3)
    assert not (tmp_path/task_service.LIBRARY_NAME).exists()


def test_a_program_that_says_done_is_checked_against_the_simulator(tmp_path):
    def spoil(world, n):
        world.grader = SimpleNamespace(finished=lambda plan,data:[True,False])
    World.spoil = spoil
    _,done = run(tmp_path)
    assert done["status"]=="failed" and len(World.made)==1 and not (tmp_path/task_service.LIBRARY_NAME).exists()


@pytest.mark.parametrize("more,words",[(dict(task="put it on the book"),""),(dict(station="garage"),"station"),
                                       (dict(variation={}),"kitchen counter")])
def test_a_request_it_cannot_follow_starts_nothing(tmp_path, more, words):
    status,body = run(tmp_path,**more)
    assert status==400 and words in body["error"] and not World.made


def test_a_measured_room_that_is_not_there_starts_nothing(tmp_path):
    async def story(client, jobs):
        response = await client.post(PATH,json=dict(room="room-"+"a"*12,task=TASK,controller="steps",room_digest="b"*64))
        return response.status,await response.json()
    status,body = talk(tmp_path,story)
    assert status==400 and body["error"] and not World.made


def test_measured_steps_require_the_current_room_digest(tmp_path, monkeypatch):
    from pipeline.training.room_service import StaleRoom

    def ready(ident, digest):
        assert digest == "b" * 64
        raise StaleRoom()

    async def story(client, jobs):
        monkeypatch.setattr(jobs.rooms, "ready_cell", ready)
        request = {"room": "room-" + "a" * 12, "task": COMPOSED, "controller": "steps"}
        missing = await client.post(PATH, json=request)
        stale = await client.post(PATH, json={**request, "room_digest": "b" * 64})
        return missing.status, stale.status, await stale.json()

    missing, stale, body = talk(tmp_path, story)
    assert (missing, stale) == (400, 409)
    assert body["code"] == "stale_revision" and not World.made


def test_a_changed_room_version_ends_a_saved_task(tmp_path):
    world = World([],station="kitchen",progress=lambda *a:None)
    world.id = dict(id="room-1",revision="a"*64)
    task_sequence.start(TASK,world,tmp_path/"t.json")
    world.id = dict(id="room-1",revision="b"*64)
    with pytest.raises(task_sequence.CheckpointError) as caught:
        task_sequence.resume(tmp_path/"t.json",world)
    assert "room changed" in str(caught.value)


@pytest.mark.parametrize("reason", ["timeout", "cancelled"])
@pytest.mark.parametrize("when", ["between", "during", "before_save", "revision_check"])
def test_interrupted_validation_keeps_completed_evidence_only(tmp_path, monkeypatch, reason, when):
    from pipeline.training import discovery_service

    async def story(client, jobs):
        now = [0.0]
        monkeypatch.setattr(discovery_service, "time", SimpleNamespace(monotonic=lambda: now[0]))

        def interrupt():
            if reason == "cancelled":
                jobs.cancel.set()
            else:
                now[0] += task_service.SECONDS + 1

        def stop_validation(world, n):
            if when == "during" and n == 3:
                interrupt()
            if (when == "between" and n == 2) or (when == "before_save" and n == 4):
                finished = world.grader.finished

                def expire_after_grade(plan, data):
                    result = finished(plan, data)
                    interrupt()
                    return result

                world.grader.finished = expire_after_grade

        if when == "revision_check":
            def during_revision_check(run):
                if reason == "cancelled":
                    assert jobs.stop(run["id"])
                else:
                    interrupt()
                return False

            monkeypatch.setattr(jobs, "_room_changed", during_revision_check)

        World.spoil = stop_validation
        response = await client.post(PATH, json={"room": "kitchen", "task": TASK, "controller": "steps"})
        assert response.status == 202
        started = await response.json()
        await jobs.task
        return jobs.read(started["id"])

    done = talk(tmp_path, story)
    assert done["status"] == "failed" and done["failure_code"] == reason
    assert len(World.made) == {"between": 2, "during": 3, "before_save": 4, "revision_check": 4}[when]
    assert len(done["frames"]) == 2
    held = done["revalidation"]
    completed = 3 if when in ("before_save", "revision_check") else 1
    assert held["total"] == 3 and held["passed"] == len(held["cases"]) == completed
    assert held["cases"][0]["success"] and held["cases"][0]["mode"] == "frozen"
    assert not (tmp_path / task_service.LIBRARY_NAME).exists()


@pytest.mark.parametrize("event", ["cancel", "timeout", "write_error"])
def test_skill_commit_and_archived_verdict_agree(tmp_path, monkeypatch, event):
    from pipeline.training import discovery_service

    library = tmp_path / task_service.LIBRARY_NAME
    replace = task_sequence._replace
    observed = []

    async def story(client, jobs):
        now = [0.0]
        monkeypatch.setattr(discovery_service, "time", SimpleNamespace(monotonic=lambda: now[0]))

        def during_write(path, value):
            if path == library:
                ident = jobs.current["id"]
                observed.append(jobs.read(ident)["progress"]["stage"])
                if event == "cancel":
                    observed.extend([jobs.stop(ident), jobs.pause(ident, True)])
                else:
                    now[0] += task_service.SECONDS + 1
                    if event == "write_error":
                        raise OSError("disk full")
            replace(path, value)

        monkeypatch.setattr(task_sequence, "_replace", during_write)
        response = await client.post(PATH, json={"room": "kitchen", "task": TASK, "controller": "steps"})
        assert response.status == 202
        ident = (await response.json())["id"]
        await jobs.task
        return jobs.read(ident), DiscoveryJobs(tmp_path).read(ident)

    live, archived = talk(tmp_path, story)
    assert live == archived
    assert archived["revalidation"]["passed"] == 3
    assert observed == (["finalizing", False, False] if event == "cancel" else ["finalizing"])
    if event == "write_error":
        assert archived["status"] == "failed" and "save" in archived["error"]
        assert not library.exists()
    else:
        assert archived["status"] == "passed" and not archived.get("failure_code")
        assert task_sequence.load_skill(library, TASK, World.made[0]) is not None
