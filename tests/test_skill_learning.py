"""Goal-parameterised G1 skill discovery, tested against a stand-in physics."""
import json
import math
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("aiohttp")
from pipeline.training import skill_learning as skills
from pipeline.training import server
from pipeline.training import skill_search as real_search

MAPPED = {"oven": [2.49, 2.91, .85], "counter": [1.238, .472, .67], "bowl": [1.238, .472, .645],
          "plate": [1.114, 1.885, .681], "cup": [3.139, -.075, 1.283], "sink": [1., 1.2, .67]}


@pytest.mark.parametrize("text,destination,target", [
    ("Pick up the bowl and move it to the oven", "oven", [2.49, 2.91, .85]),
    ("Carry the bowl to the sink", "sink", [1., 1.2, .67]),
    ("Please put the bowl on the plate.", "plate", [1.114, 1.885, .681]),
    ("Bring the bowl to the oven 10 cm to the left", "oven", [2.39, 2.91, .85]),
    ("Take the bowl to the oven, 5cm left and 10 centimeters forward", "oven", [2.44, 3.01, .85]),
    ("Pick up the bowl and move it 20 cm to the left", "counter", [1.038, .472, .67]),
    ("Pick up the bowl and move it 12 cm back", "counter", [1.238, .352, .67]),
    ("Pick up the bowl and move it onto the oven top 10 cm forward", "oven", [2.49, 3.01, .85]),
])
def test_natural_requests_become_one_composable_goal(text, destination, target):
    goal = skills.parse(text, MAPPED)
    assert goal["destination"] == destination and goal["source"] == "bowl"
    assert goal["target"] == pytest.approx(target)
    assert math.dist(goal["target"], MAPPED[destination]) == pytest.approx(math.sqrt(sum(v*v for v in goal["offset"])))


@pytest.mark.parametrize("text,reason", [
    ("Pick up the bow and move it to the oven", "Did you mean “bowl”.+oven”"),
    ("Carry the owl to the sink", "Did you mean “bowl”"),
    ("Pick up the bowl and open the oven", "open"),
    ("Pick up the bowl, wait, then carry it to the sink", "wait"),
    ("Pick up the bowl and move it to the fridge", "fridge"),
    ("Pick up the bowl and move it to the oven and then wash it", "wash"),
    ("Pick up the mug", "mug"),
    ("Pick up the bowl and move it to the oven 100 cm left", "at most"),
    ("Pick up the bowl and move it to the bowl", "already"),
    ("Pick up the bowl", "Try"),
    ("Walk to the sink", "Try"),
    ("Put the bowl in the oven", "not inside"),
    ("Pick up the bowl and place it inside the oven", "not inside"),
    ("Bring the bowl in the plate", "not inside"),
    ("Bring the bowl to the oven 10 cm higher", "Floating"),
    ("Pick up the bowl and move it up 5 cm", "Floating"),
    ("Bring the bowl to the oven 50 cm left", "hangs off"),
    ("Bring the bowl to the cup 40 cm forward", "hangs off"),
    ("Pick up the bowl and move it to the oven, then open the door", "open"),
    ("Pick up the bow and move it to the oven", "Did you mean “bowl”.+oven”"),
    ("Carry the owl to the sink", "Did you mean “bowl”"),
])


def test_unsupported_requests_are_rejected_not_downgraded(text, reason):
    with pytest.raises(ValueError, match=reason):
        skills.parse(text, MAPPED)


@pytest.mark.parametrize("text,skill", [
    ("Pick up the bow and move it to the oven", True), ("Carry the owl to the sink", True),
    ("Pick up the bowl", True), ("Bring it to the oven", True), ("Put the bowl down 5 cm left", True),
    ("Walk to the bowl, wait one second, then go to the sink", False), ("Visit the cup, then the bowl", False),
    ("Go to the sink", False), ("Push the bowl 6 cm", False), ("Come back to the start", False),
])
def test_routing_sends_typos_and_transfers_to_goal_extraction_without_an_llm(text, skill):
    assert skills.looks_like_transfer(text) is skill


class Physics:
    """A stand-in that succeeds only near a hidden good parameter, measured by physics-like noise."""
    BOUNDS = {"reach": (-.5, .5), "grip": (0., 1.)}
    INITIAL = {"reach": 0., "grip": .5}

    def __init__(self, good=(.3, .8), succeed=True):
        self.good, self.succeed, self.calls, self.checked = good, succeed, [], []

    def run(self, target, params, *, offset=(0., 0.), record=False, check=None):
        if check:
            check()
        self.checked.append(check is not None)
        error = math.hypot(params["reach"]-self.good[0], params["grip"]-self.good[1])
        success = self.succeed and error < .12
        self.calls.append(dict(target=list(target), offset=list(offset), record=record, success=success))
        return dict(score=1-error, success=success, metrics=dict(error=error, seconds=1.5),
                    frames=[dict(t=i, qpos=[0., i], success=None if i else float("nan")) for i in range(3)] if record else [])


search = real_search.maximize  # the installed optimiser, not a stand-in


def modules(physics, maximise=real_search.maximize):
    return {"pipeline.training.g1_transfer": physics,
            "pipeline.training.skill_search": types.SimpleNamespace(maximize=maximise)}


def use(monkeypatch, physics, maximise=search):
    for name, value in modules(physics, maximise).items():
        monkeypatch.setitem(sys.modules, name, value)


GOAL = skills.parse("Pick up the bowl and move it to the oven", MAPPED)


def test_discovery_reports_only_physics_successes_with_held_out_validation():
    physics = Physics()
    logs = []
    report = skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, budget=12, validations=3, log=logs.append)
    assert report["passed"] and report["success"] and physics.succeed
    assert len(report["evaluations"]) == len(report["history"]) == 12 and len(report["validations"]) == 3
    assert all(row["success"] for row in report["validations"])
    assert len(report["frames"]) == 3 and report["frames"][0]["success"] is None  # strict JSON, no NaN
    json.dumps(report, allow_nan=False)
    assert all(physics.checked) and sum(c["record"] for c in physics.calls) == 1
    # The goal offset is folded into the target once. Nominal runs use zero
    # jitter and each held-out run gets one new XY start, never the goal again.
    nominal = physics.calls[:13]
    assert all(c["target"] == [2.49, 2.91, .85] and c["offset"] == [0., 0.] for c in nominal)
    held = physics.calls[13:]
    assert len(held) == 3 and all(c["target"] == [2.49, 2.91, .85] for c in held)
    assert all(len(c["offset"]) == 2 and 0 < math.hypot(*c["offset"]) <= .029 for c in held)
    assert held[0]["offset"] != held[1]["offset"]
    assert [v["offset"] for v in report["validations"]] == [c["offset"] for c in held]
    # The confirmed parameters are exactly the optimiser's best evaluated point.
    assert report["params"] in [row["params"] for row in report["history"]]
    assert report["params"] == max(report["history"], key=lambda row: row["score"])["params"]
    # Every history row carries the physics verdict for that exact candidate.
    seen = []
    spy = types.SimpleNamespace(run=lambda target, params, **k: seen.append(params) or physics.run(target, params, **k))
    other = skills.discover(spy.run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, budget=12, validations=0)
    assert [row["params"] for row in other["history"]] == seen[:12]  # history is the run order, per candidate
    assert [row["success"] for row in report["history"]] == [e["success"] for e in report["evaluations"]]
    # ...and each is the physics verdict for that exact candidate run, not a score threshold.
    assert [row["success"] for row in report["history"]] == [c["success"] for c in physics.calls[:12]]
    assert [row["metrics"] for row in report["history"]] == [e["metrics"] for e in report["evaluations"]]
    assert any(row["success"] for row in report["history"]) and not all(row["success"] for row in report["history"])
    assert any("Candidate 1 of 12" in line for line in logs) and any("Candidate 12 of 12" in line for line in logs)
    assert any("Held-out start 3 of 3" in line for line in logs)


def test_best_candidate_is_confirmed_by_a_run_not_by_the_search_claim():
    def optimistic(evaluate, bounds, **_):
        evaluate(dict(reach=.3, grip=.8))
        return dict(reach=-.5, grip=0.), [dict(params=dict(reach=.3, grip=.8), score=1.)]
    report = skills.discover(Physics().run, optimistic, Physics.BOUNDS, Physics.INITIAL, GOAL, validations=1)
    assert report["passed"] and math.dist([report["params"]["reach"], report["params"]["grip"]], (.3, .8)) < 1e-9


def test_failed_physics_is_an_honest_failure():
    physics = Physics(succeed=False)
    report = skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, budget=6)
    assert not report["passed"] and not report["success"] and not report["validations"]
    assert "did not place" in report["reason"] and len(report["evaluations"]) == 6
    # A search that stops before any trial, or metrics named like report keys, stay honest and strict.
    stopped = skills.discover(physics.run, lambda evaluate, bounds, **_: (None, []), Physics.BOUNDS, Physics.INITIAL, GOAL)
    assert not stopped["passed"] and stopped["reason"] == "No policy candidate could be evaluated."
    class Clash(Physics):
        def run(self, *a, **k):
            return dict(super().run(*a, **k), metrics=dict(score=7, success="yes", seconds=1))
    report = skills.discover(Clash().run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, budget=4, validations=1)
    assert report["evaluations"][0]["metrics"] == dict(score=7, success="yes", seconds=1)
    assert report["evaluations"][0]["success"] is False and report["validations"][0]["success"] is True
    json.dumps(report, allow_nan=False)
    with pytest.raises(Exception):
        skills.discover(physics.run, lambda evaluate, bounds, **_: 1 / 0, Physics.BOUNDS, Physics.INITIAL, GOAL)


def test_cancellation_stops_the_search():
    class Cancelled(Exception):
        pass
    count = []
    def check():
        count.append(1)
        if len(count) > 5:
            raise Cancelled()
    with pytest.raises(Cancelled):
        skills.discover(Physics().run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, check=check)
    assert len(count) == 6


def test_learned_policy_is_reused_for_nearby_goals_after_revalidation(tmp_path):
    store = skills.Store(tmp_path)
    assert store.load(GOAL) is None
    physics = Physics()
    store.save(GOAL, skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, validations=1))
    near = skills.parse("Bring the bowl to the oven 0.5 cm to the left", MAPPED)
    cached = store.load(near)
    assert cached and cached["params"] == pytest.approx({"reach": .3, "grip": .8}, abs=.05)
    far = skills.parse("Bring the bowl to the oven 5 cm to the left", MAPPED)
    assert store.load(far) is None
    before = len(physics.calls)
    older = dict(cached, params=dict(cached["params"], removed=1))
    report = skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, near, older, budget=4, validations=1)
    assert report["passed"] and report["reused"] and len(physics.calls) > before  # still run, never a canned success
    # The stored policy seeds the search under the current parameter names only.
    seeds = []
    def spy(evaluate, bounds, *, initial=None, **_):
        seeds.append(initial)
        return search(evaluate, bounds, initial=initial, **_)
    skills.discover(physics.run, spy, Physics.BOUNDS, Physics.INITIAL, near, older, budget=1, validations=0)
    assert seeds == [{"reach": cached["params"]["reach"], "grip": cached["params"]["grip"]}]
    # A cached policy that no longer works is not reported as passed.
    physics.succeed = False
    report = skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, near, cached, budget=2)
    assert not report["passed"] and store.save(near, report) is None
    store.save(GOAL, skills.discover(Physics().run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, validations=3))
    assert not list((tmp_path / "oven").glob("*.tmp"))


from pathlib import Path
import time
ROOT = Path(__file__).resolve().parents[1]
needs_kitchen = pytest.mark.skipif(not all(p.exists() for p in [
    ROOT/"public/samples/rustic-kitchen-collider.glb", ROOT/"output/kitchen/mesh-grid.npz"]),
    reason="Prepare the kitchen scan and grid")


@needs_kitchen
def test_kitchen_g1_skill_job_passes_only_after_held_out_success(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    physics = Physics()
    use(monkeypatch, physics)
    job = server.Job("g1", "Pick up the bowl and move it to the oven", "kitchen")
    progress = []
    real = physics.run
    def run(*a, **k):
        progress.append(job.snapshot()["skill"])
        return real(*a, **k)
    monkeypatch.setattr(physics, "run", run)
    job.run(job.train)
    assert job.status == "passed" and job.qualified and job.contract["task"] == "skill"
    # Training polls are lightweight progress only.
    assert progress and all(p["frames"] == [] and len(p["history"]) <= 8 for p in progress)
    assert any(p["evaluations"] == 4 for p in progress)
    # History is live: each candidate row appears with the physics verdict as it is measured.
    counts = [p["evaluations"] for p in progress]
    assert counts == sorted(counts) and counts[-1] >= 24
    # Polls stay light: the latest 8 rows, each with the verdict the physics returned for it.
    assert all(len(p["history"]) == min(8, p["evaluations"]) and all("success" in row for row in p["history"])
               for p in progress)
    assert all(row["success"] == c["success"] for p in progress for row, c in zip(p["history"], physics.calls[:len(p["history"])])
               if len(p["history"]) < 8)
    assert not any("full G1" in e["message"] for e in job.snapshot()["logs"])
    skill = job.snapshot()["skill"]
    assert skill["status"] == "passed" and skill["passed"] and skill["frames"] and len(skill["frames"]) == 3
    assert job.frame is None and job.snapshot()["frame"] is None  # reserved for navigation frames
    assert skill["target"] == pytest.approx([2.49, 2.91, .85]) and skill["goal"]["target"] == skill["target"]
    assert len(skill["evaluations"]) == 24 and len(skill["history"]) == 24 and len(skill["validations"]) == 3
    assert skill["metrics"] and skill["params"] and skill["policy"] == "skill-policy.json" and skill["store"]
    assert skill["store"] == f"oven/{skill['store'].split('/')[-1]}" and not skill["store"].startswith("/")
    assert not str(tmp_path) in json.dumps(skill)  # no local paths in the polled or archived skill
    assert all("success" in row and row["success"] == e["success"] for row, e in zip(skill["history"], skill["evaluations"]))
    assert sum(row["success"] for row in skill["history"]) == sum(e["success"] for e in skill["evaluations"])
    json.dumps(skill, allow_nan=False)
    saved = json.loads((tmp_path / job.id / "report.json").read_text())
    assert saved["skill"] == skill and "skillFull" not in saved
    # The policy is plain JSON carrying the parameters and the contract, not a torch object.
    policy = json.loads((tmp_path / job.id / "skill-policy.json").read_text())
    assert policy["params"] == skill["params"] and policy["contract"] == job.contract and policy["target"] == skill["target"]
    assert all(c["target"] == [2.49, 2.91, .85] for c in physics.calls)
    assert sum(c["record"] for c in physics.calls) == 1
    assert all(c["offset"] == [0., 0.] for c in physics.calls[:25]) and len(physics.calls) == 28
    assert [row["success"] for row in skill["history"]] == [c["success"] for c in physics.calls[:24]]
    # No live skill run: the UI replays the saved frames, also for an archived job.
    job.active, job.live_id = True, "live"
    with pytest.raises(ValueError, match="no live run|replays from its saved frames"):
        job.intervene("pause", "live")
    job.intervene("cancel", "live")
    archived = server.archived(job.id)
    assert archived["status"] == "passed" and archived["skill"]["frames"] == skill["frames"]
    assert archived["skill"]["history"] == skill["history"] and archived["skill"]["validations"] == skill["validations"]
    assert not hasattr(job, "skill_play") and job.live == []


@needs_kitchen
def test_kitchen_g1_skill_job_fails_honestly(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    use(monkeypatch, Physics(succeed=False))
    job = server.Job("g1", "Carry the bowl to the sink", "kitchen")
    job.run(job.train)
    assert job.status == "failed" and not job.qualified
    assert "did not place" in job.skill["reason"] and job.snapshot()["skill"]["status"] == "failed"
    assert not (tmp_path / job.id / "skill-policy.json").exists()
    assert not (tmp_path / "skills").exists()


@needs_kitchen
def test_kitchen_g1_skill_job_is_refine_for_unsupported_or_missing_physics(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.setattr(server.Agents, "navigate", lambda *_: pytest.fail("the fixed-stop planner must not run"))
    job = server.Job("g1", "Pick up the bowl and open the oven", "kitchen")
    job.run(job.train)
    assert job.status == "refine" and job.contract is None and not job.qualified
    job = server.Job("g1", "Pick up the bowl and move it to the oven", "kitchen")
    monkeypatch.setitem(sys.modules, "pipeline.training.g1_transfer", None)
    job.run(job.train)
    assert job.status == "refine" and not job.qualified and "not usable yet" in job.logs[-1]["message"]


@needs_kitchen
def test_kitchen_g1_skill_job_can_be_cancelled(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    class Stopped(Exception):
        pass
    physics = Physics()
    use(monkeypatch, physics)
    job = server.Job("g1", "Bring the bowl to the plate", "kitchen")
    real = physics.run
    def run(*a, **k):
        if len(physics.calls) == 3:
            job.cancel.set()
        return real(*a, **k)
    monkeypatch.setattr(physics, "run", run)
    job.run(job.train)
    assert job.status == "cancelled" and not job.qualified and not job.skill["passed"]
    assert len(physics.calls) == 3


@needs_kitchen
def test_navigation_requests_keep_the_fixed_stop_planner(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    use(monkeypatch, Physics())
    monkeypatch.setattr(server.Agents, "navigate", lambda self, room, request: dict(
        task="refine", steps=[], message="Choose a mapped kitchen destination and a navigation task."))
    job = server.Job("g1", "Walk to the fridge", "kitchen")
    job.run(job.train)
    assert job.status == "refine" and job.contract is None and job.skill is None




@needs_kitchen
def test_http_contract_final_get_carries_frames_for_local_replay(monkeypatch, tmp_path):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    monkeypatch.setattr(server, "RUNS", tmp_path)
    physics = Physics()
    use(monkeypatch, physics)
    async def finish(client, ident):
        for _ in range(400):
            response = await client.get("/api/training/" + ident)
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            body = await response.json()
            if not body["active"]:
                return body
            if body["skill"] is None:  # first polls, before the goal is extracted
                assert body["status"] in ("checking", "refine")  # refine lands just before `active` clears
                await asyncio.sleep(.02)
                continue
            assert body["skill"]["frames"] == [] and len(body["skill"]["history"]) <= 8  # light while training
            if body["skill"]["evaluations"]:
                assert all("success" in row for row in body["skill"]["history"])
            await asyncio.sleep(.02)
        pytest.fail("job did not finish")
    async def exercise():
        async with TestClient(TestServer(server.app())) as client:
            created = await client.post("/api/training", json=dict(robot="g1", room="kitchen",
                                                                    task="Pick up the bowl and move it to the oven"))
            assert created.status == 202
            body = await finish(client, (await created.json())["id"])
            assert body["status"] == "passed" and body["qualified"] and body["contract"]["task"] == "skill"
            skill = body["skill"]
            assert set(skill) >= {"goal", "target", "status", "params", "metrics", "history", "evaluations", "validations", "frames"}
            assert isinstance(skill["evaluations"], list) and len(skill["evaluations"]) == 24
            assert all("success" in row for row in skill["history"])
            assert skill["target"] == [2.49, 2.91, .85] and skill["status"] == "passed"
            assert len(skill["history"]) == 24 and len(skill["validations"]) == 3
            assert isinstance(skill["frames"], list) and len(skill["frames"]) == 3
            assert any("Candidate 1 of 24" in e["message"] for e in body["logs"])
            assert body["frame"] is None and body["skill"]["frames"][0] is not None
            # Skills have no live endpoint; the UI replays the saved frames.
            started = await client.post("/api/training/" + body["id"], json=dict(text="start", liveId="x"))
            assert started.status == 400 and "no live run" in (await started.json())["error"]
            # Unsupported wording is a correction on the same endpoint, never a downgraded success.
            rejected = await client.post("/api/training", json=dict(robot="g1", room="kitchen", task="Put the bowl in the oven"))
            assert rejected.status == 202
            body = await finish(client, (await rejected.json())["id"])
            assert body["status"] == "refine" and not body["qualified"] and body["skill"] is None
            assert "not inside" in body["logs"][-1]["message"]
    asyncio.run(exercise())


def test_transfer_physics_contract_when_installed():
    """Signature check against the real module; skipped until g1_transfer.py lands."""
    import inspect
    path = ROOT / "pipeline/training/g1_transfer.py"
    if not path.exists():  # absent: nothing to check. Present: it must import and expose the contract.
        pytest.skip("g1_transfer.py is not installed yet")
    from pipeline.training import g1_transfer
    assert callable(getattr(g1_transfer, "run", None)), "g1_transfer.run(target, params, *, offset, record, check) is missing"
    run = inspect.signature(g1_transfer.run).parameters
    assert ["target", "params"] == [n for n, p in run.items() if p.default is p.empty], list(run)
    assert all(run[n].kind is inspect.Parameter.KEYWORD_ONLY for n in ("offset", "record", "check"))
    assert set(g1_transfer.BOUNDS) == set(g1_transfer.INITIAL), "initial names must be in bounds"


DIRECTIONS = {"left": (0, -1), "right": (0, 1), "forward": (1, 1), "back": (1, -1)}


def test_novel_xy_goals_are_composed_once_and_passed_to_the_physics_exactly():
    from hypothesis import given, settings, strategies as st
    cm = st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False).map(lambda v: round(v, 1))

    @st.composite
    def goals(draw):
        name = draw(st.sampled_from(sorted(skills.EXTENTS)))
        x0, x1, y0, y1 = skills.EXTENTS[name]
        base = MAPPED[name]
        dx, dy = draw(cm), draw(cm)
        target = [base[0] + dx / 100. * draw(st.sampled_from((-1, 1))) if dx else base[0],
                  base[1] + dy / 100. * draw(st.sampled_from((-1, 1))) if dy else base[1]]
        if not (x0 <= target[0] <= x1 and y0 <= target[1] <= y1) or target == base[:2]:
            return None
        words = [f"{v:g} cm {d}" for v, d in ((dx, "left" if target[0] < base[0] else "right"),
                                              (dy, "forward" if target[1] > base[1] else "back")) if v]
        return name, target, " and ".join(words)
    text_of = lambda goal: f"Pick up the bowl and move it to the {goal[0]} {goal[2]}"

    @settings(max_examples=60, deadline=None, database=None)
    @given(goal=goals())
    def check(goal):
        if goal is None:
            return
        name, target, _ = goal
        parsed = skills.parse(text_of(goal), MAPPED)
        assert parsed["destination"] == name and parsed["target"] == pytest.approx([*target, MAPPED[name][2]], abs=1e-9)
        # The goal offset is in the target. The physics sees that target with zero
        # start jitter for the search and one held-out XY start per validation.
        physics = Physics()
        report = skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, parsed, budget=2, validations=2)
        assert all(c["target"] == parsed["target"] for c in physics.calls)
        assert all(c["offset"] == [0., 0.] for c in physics.calls[:3])
        assert all(len(c["offset"]) == 2 and 0 < math.hypot(*c["offset"]) <= skills.HELD_OUT * 2 ** .5 for c in physics.calls[3:])
    check()


def use_rig(monkeypatch, name, physics):
    monkeypatch.setenv("MORPHEUS_TRANSFER_RIG", name)
    monkeypatch.setitem(sys.modules, "pipeline.training." + skills.RIGS[name]["module"], physics)
    monkeypatch.setitem(sys.modules, "pipeline.training.skill_search", types.SimpleNamespace(maximize=real_search.maximize))
    return physics


def test_default_rig_is_the_g1_and_an_unknown_rig_is_never_substituted(monkeypatch):
    monkeypatch.delenv("MORPHEUS_TRANSFER_RIG", raising=False)
    assert skills.rig() == "g1" and skills.RIGS["g1"]["module"] == "g1_transfer"
    monkeypatch.setenv("MORPHEUS_TRANSFER_RIG", " Proxy ")
    assert skills.rig() == "proxy" and skills.RIGS["proxy"]["module"] == "transfer_rig"
    monkeypatch.setenv("MORPHEUS_TRANSFER_RIG", "cart")
    with pytest.raises(ValueError, match="Unknown transfer rig"):
        skills.rig()
    # A rig whose module is missing fails honestly; the G1 is not used in its place.
    monkeypatch.setenv("MORPHEUS_TRANSFER_RIG", "proxy")
    monkeypatch.setitem(sys.modules, "pipeline.training.transfer_rig", None)
    with pytest.raises(ValueError, match="not usable yet.*no other rig was substituted"):
        skills.modules()
    monkeypatch.setitem(sys.modules, "pipeline.training.transfer_rig", types.SimpleNamespace(BOUNDS={}, INITIAL={}))
    with pytest.raises(ValueError, match="run is missing"):
        skills.modules()


def test_proxy_accepts_the_oven_surface_with_validated_xy_offsets_only():
    allowed = skills.PROXY_SURFACES
    assert skills.parse("Pick up the bowl and move it to the oven", MAPPED, allowed)["destination"] == "oven"
    goal = skills.parse("Bring the bowl to the oven 10 cm to the left and 5 cm forward", MAPPED, allowed)
    assert goal["target"] == pytest.approx([2.39, 2.96, .85])
    for text, reason in [
        ("Carry the bowl to the sink", "oven surface only"),
        ("Bring the bowl to the plate", "oven surface only"),
        ("Pick up the bowl and move it 10 cm to the left", "oven surface only"),
        ("Bring the bowl to the oven 50 cm left", "leaves the oven surface"),
        ("Bring the bowl to the oven 18.1 cm left", "leaves the oven surface"),
        ("Bring the bowl to the oven 15.1 cm forward", "leaves the oven surface"),
        ("Put the bowl in the oven", "not inside"),
        ("Pick up the bow and move it to the oven", "Did you mean “bowl”"),
        ("Pick up the bowl and move it to the oven, then open the door", "open"),
    ]:
        with pytest.raises(ValueError, match=reason):
            skills.parse(text, MAPPED, allowed)
    # The stated envelope is accepted at its edges, on the .85 support.
    edge = skills.parse("Bring the bowl to the oven 18 cm left and 15 cm back", MAPPED, allowed)
    assert edge["target"] == pytest.approx([2.31, 2.76, .85])


@needs_kitchen
def test_proxy_job_uses_its_own_physics_cache_and_label(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    g1 = Physics()
    use(monkeypatch, g1)
    proxy = use_rig(monkeypatch, "proxy", Physics(good=(-.2, .3)))
    monkeypatch.setattr(server.Agents, "navigate", lambda *_: pytest.fail("the fixed-stop planner must not run"))
    job = server.Job("g1", "Pick up the bowl and move it to the oven 10 cm to the left", "kitchen")
    job.run(job.train)
    assert job.status == "passed" and job.qualified and not g1.calls and len(proxy.calls) == 28
    assert all(c["target"] == [2.39, 2.91, .85] for c in proxy.calls)
    skill = job.snapshot()["skill"]
    assert job.contract["transferRig"] == "proxy" and skill["model"]["id"] == "proxy"
    assert skill["model"]["module"] == "transfer_rig" and "not a G1 hardware policy" in skill["model"]["note"]
    assert skill["store"] == f"oven/{skill['store'].split('/')[-1]}" and skill["store"]
    assert any("Simulation mode: Proxy rig" in e["message"] for e in job.snapshot()["logs"])
    g1_logs = server.Job("g1", "Pick up the bowl and move it to the oven", "kitchen").log
    assert skills.model("g1")["label"] == "Modified G1 (supported base, added gripper)"
    # Separate caches per rig, plain JSON policies naming their rig, and no local paths anywhere.
    assert [p.name for p in (tmp_path / "skills").iterdir()] == ["proxy"]
    policy = json.loads((tmp_path / job.id / "skill-policy.json").read_text())
    assert policy["rig"] == "proxy" and policy["model"]["id"] == "proxy"
    report = (tmp_path / job.id / "report.json").read_text() + json.dumps(policy) + (tmp_path / "skills" / "proxy").joinpath(
        skill["store"]).read_text()
    assert str(tmp_path) not in report and "/Users/" not in report and "/private/" not in report
    # Other placements are explained on the same rig, without touching the G1.
    job = server.Job("g1", "Carry the bowl to the sink", "kitchen")
    job.run(job.train)
    assert job.status == "refine" and not job.qualified and "oven surface only" in job.logs[-1]["message"]
    job = server.Job("g1", "Pick up the bow and move it to the oven", "kitchen")
    job.run(job.train)
    assert job.status == "refine" and "Did you mean “bowl”" in job.logs[-1]["message"]
    assert not g1.calls and len(proxy.calls) == 28
    assert [row["success"] for row in skill["history"]] == [c["success"] for c in proxy.calls[:24]]


@needs_kitchen
def test_g1_skill_exposes_its_model_and_keeps_a_separate_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("MORPHEUS_TRANSFER_RIG", raising=False)
    monkeypatch.setattr(server, "RUNS", tmp_path)
    use(monkeypatch, Physics())
    job = server.Job("g1", "Pick up the bowl and move it to the oven", "kitchen")
    job.run(job.train)
    assert job.contract["transferRig"] == "g1" and job.skill["model"]["id"] == "g1"
    assert job.skill["model"]["module"] == "g1_transfer"
    assert [p.name for p in (tmp_path / "skills").iterdir()] == ["g1"]
    assert json.loads((tmp_path / job.id / "skill-policy.json").read_text())["rig"] == "g1"


def test_proxy_physics_contract_when_installed():
    """Same run/BOUNDS/INITIAL API as the G1 module. Skipped only while the file is absent."""
    import inspect
    if not (ROOT / "pipeline/training/transfer_rig.py").exists():
        pytest.skip("transfer_rig.py is not installed yet")
    from pipeline.training import transfer_rig
    assert callable(getattr(transfer_rig, "run", None)), "transfer_rig.run(target, params, *, offset, record, check) is missing"
    parameters = inspect.signature(transfer_rig.run).parameters
    assert ["target", "params"] == [n for n, p in parameters.items() if p.default is p.empty], list(parameters)
    assert all(parameters[n].kind is inspect.Parameter.KEYWORD_ONLY for n in ("offset", "record", "check"))
    assert set(transfer_rig.BOUNDS) == set(transfer_rig.INITIAL), "initial names must be in bounds"


def test_recalibrated_surface_does_not_reuse_a_stale_stored_policy(tmp_path):
    store = skills.Store(tmp_path)
    physics = Physics()
    old = dict(GOAL, target=[2.02, 2.82, .85])  # where the cooktop used to be registered
    store.save(old, skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, old, validations=1))
    assert store.load(old) and store.load(GOAL) is None and store.load(GOAL) is None
    store.save(GOAL, skills.discover(physics.run, search, Physics.BOUNDS, Physics.INITIAL, GOAL, validations=1))
    cached = store.load(GOAL)
    assert cached["target"] == pytest.approx([2.49, 2.91, .85]) and len(list((tmp_path / "oven").glob("*.json"))) == 2
    near = skills.parse("Bring the bowl to the oven 0.5 cm to the left", MAPPED)
    assert store.load(near)["target"] == pytest.approx([2.49, 2.91, .85])


def test_cooktop_registration_drives_both_validation_bounds():
    x, y, z = skills.OVEN
    assert (x, y, z) == (2.49, 2.91, .85) and MAPPED["oven"] == [x, y, z]
    assert skills.PROXY_OVEN == pytest.approx((x - .18, x + .18, y - .15, y + .15))
    assert skills.EXTENTS["oven"] == pytest.approx((x - .225, x + .225, y - .22, y + .18))
    goal = skills.parse("Bring the bowl to the oven 18 cm left and 15 cm back", MAPPED, skills.PROXY_SURFACES)
    assert goal["target"] == pytest.approx([x - .18, y - .15, .85])
