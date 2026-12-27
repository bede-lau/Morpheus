"""The office uses its own geometry, plans and book, never the visitor's kitchen."""
import json

import numpy as np
import pytest

from pipeline import office
from pipeline.landmarks import rect_distance
from pipeline.read_api import validate_replay
from pipeline.task_planner import ROBOTS, slugify


def test_office_has_an_aligned_replacement_and_real_physics_checks():
    detail = office.read("/api/office")
    assert len(detail["scene"]["objects"]) == 100
    assert detail["validation"]["compile"] == "passed"
    assert detail["validation"]["dropProbe"]["status"] == "passed"
    assert detail["visual"]["meshUrl"] is None
    assert detail["visual"]["sourceSha256"] == detail["objects"]["source"]["sha256"]
    assert detail["visual"]["transform"] == detail["objects"]["source"]["transform"]
    assert not detail["scene"]["source"]["scaleConfirmed"]
    assert len(detail["tasks"]) == 3
    json.dumps(detail, allow_nan=False)


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("task", office.TASKS)
def test_all_office_plans_are_bound_to_the_room_and_clear_obstacles(task, robot):
    detail = office.tour()
    result = office.read(f"/api/office/tasks/{slugify(task)}/{robot}")
    assert result["task"] == task
    validate_replay(result, robot, detail["revision"], environment_id="office")
    with pytest.raises(ValueError):
        validate_replay(result, robot, detail["revision"])
    info = office.compute_office_landmarks(detail["scene"])
    replay = result["replay"]
    pts = np.array([f["position"][:2] for f in replay["frames"]])
    samples = np.vstack((pts, (pts[1:] + pts[:-1]) / 2))
    assert rect_distance(samples, info["rects"]).min() >= ROBOTS[robot]["radius"]
    carry = "book" in task
    partial = carry and robot == "go2"
    assert replay["verdict"]["status"] == ("partial" if partial else "completed")
    assert bool(replay.get("carried")) == (carry and not partial)
    if carry and not partial:
        book = detail["objects"]["replacements"][0]
        transfer, = replay["carried"]
        assert transfer["objectId"] == book["id"]
        assert transfer["pickTime"] < transfer["placeTime"] <= replay["duration"]


def test_office_only_serves_the_fixed_catalogue():
    assert office.read("/api/office/tasks/not-a-task/g1") is None
    assert office.read("/api/office/tasks/go-to-the-fireplace/unknown") is None
    assert office.read("/api/office/tasks/../../kitchen") is None
