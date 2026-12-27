"""Synthetic records only. Never enumerate the one-time final split in a test."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location("release", Path(__file__).parents[1] / "scripts/benchmark-release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)

PLAN = {"compare": (17, 4), "rooms": (1000, 2)}
OBJECTS = ["cup", "sponge", "water bottle"]


def row(job, commit):
    return dict(job, completed=True, moved=True, code=None, unsafe=None, false_done=False,
                scene=[[1., 1., 1.]]*3, version=dict(commit=commit, weights="model"))


@pytest.fixture
def runs():
    jobs = release.compared(*PLAN["compare"], OBJECTS)
    rooms = release.rooms(*PLAN["rooms"])
    return ([row(job, "old") for job in jobs], [row(job, "new") for job in jobs],
            [row(job, "new") for job in rooms])


def test_rule_counts_every_request_and_paired_outcome(runs):
    assert release.judge(*runs, PLAN, OBJECTS)["passed"]
    runs[1][1].update(completed=False, moved=False, code="absent")
    report = release.judge(*runs, PLAN, OBJECTS)
    assert not report["passed"] and report["lost"] == [18]


@pytest.mark.parametrize("change", [
    lambda a, b, c: a.pop(),
    lambda a, b, c: b[0].update(code="error"),
    lambda a, b, c: c[1].update(code="time_limit", completed=False),
    lambda a, b, c: c[-1].update(unsafe={"phase": "carry"}),
    lambda a, b, c: c[-1].update(false_done=True),
    lambda a, b, c: b[0]["version"].update(weights="different"),
    lambda a, b, c: c[1]["version"].update(commit="old"),
    lambda a, b, c: a[1].update(scene=[[1., 1., .99]]*3),
    lambda a, b, c: a[1].update(scene=[[1., 1., 1.]]),
    lambda a, b, c: b[0].update(scene=None),
])
def test_invalid_results_never_pass(runs, change):
    change(*runs)
    assert not release.judge(*runs, PLAN, OBJECTS)["passed"]


@pytest.mark.parametrize("change", [
    lambda a, b, c: c.append(c[-1]),
    lambda a, b, c: b[0].update(action="move"),
    lambda a, b, c: a[1].update(categories=["fish"]),
    lambda a, b, c: c[0].update(arrangement="moved"),
])
def test_duplicate_and_mismatched_requests_are_rejected(runs, change):
    change(*runs)
    with pytest.raises(ValueError, match="Duplicate or mismatched"):
        release.judge(*runs, PLAN, OBJECTS)


def test_a_run_cannot_resume_with_new_weights(runs):
    _, rows, _ = runs
    with pytest.raises(ValueError, match="Different code or weights"):
        release.check_rows(rows, release.compared(*PLAN["compare"], OBJECTS), dict(commit="new", weights="new"))


def test_original_tree_and_both_checkpoint_digests_are_required():
    pins = json.loads(release.SPLIT.read_text())["versions"]
    old = dict(tree=pins["old_tree"], weights=pins["old_weights"] + "0" * 48)
    new = dict(tree="release", weights=pins["release_weights"])
    release.check_version(old, "old", pins)
    release.check_version(new, "release", pins)
    for v, role in [(old, "release"), (new, "old"), (dict(old, weights=new["weights"]), "old"),
                    (dict(new, weights=old["weights"]), "release")]:
        with pytest.raises(ValueError):
            release.check_version(v, role, pins)


def test_fall_detected_even_if_robot_stops_and_object_bounces_back():
    watch = release.RoomWatch()
    bench, data = SimpleNamespace(props=[1, 2]), SimpleNamespace(xpos=np.ones((3, 3)))
    watch(bench, data, "lift")
    data.xpos[2, 2] -= .15
    watch(bench, data, "carry")
    data.xpos[2, 2] += .15
    watch(bench, data, "return")
    assert watch.fall == dict(phase="carry", object=1, drop_m=pytest.approx(.15))


def test_room_deadline_is_an_incomplete_run_not_a_grade(monkeypatch):
    from pipeline.training import task_sequence, task_world

    harness = release._module(release.HERE, "measured_room_actions")
    grader = SimpleNamespace(finished=lambda plan, data: [False])
    world = SimpleNamespace(grader=grader, data=None, matched={})
    monkeypatch.setattr(task_world, "SimulatedWorld", lambda *args, **kwargs: world)

    def interrupt(*args, **kwargs):
        def go(*, check):
            assert not check()
            return dict(status="interrupted", stop=None, replans=0)
        return SimpleNamespace(go=go, plan=None)

    monkeypatch.setattr(task_sequence, "start", interrupt)
    result = harness.trial("galley", "on", 17, moved=None, budget=0.)
    assert result["code"] == "time_limit"
    assert result["status"] == "failed" and not result["claimed"]
