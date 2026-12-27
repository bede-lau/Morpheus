"""MuJoCo controls for the two-obstacle kitchen trials, independent of vision."""
import json

import mujoco as mj
import pytest
import torch

from pipeline.training.crowd_world import CrowdWorld, NEAR_SPEED, WALK_SPEED
from pipeline.training.physics import ASSETS


@pytest.fixture(params=["g1", "go2"])
def robot(request):
    name = request.param
    if not (ASSETS / name / ("motion.pt" if name == "g1" else "policy.onnx")).exists():
        pytest.skip("Prepare the robot assets first")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield name
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("side,sign", [("right", 1), ("left", -1)])
@pytest.mark.parametrize("scenario", ["case", "basket", "pair", "tower", "plant"])
def test_rendered_obstacles_match_native_colliders_and_allow_a_pass(robot, side, sign, scenario):
    sim = CrowdWorld(robot, side, scenario)
    initial = sim.state()
    json.dumps(initial, allow_nan=False)
    assert sim.world.m.nmocap == 2
    assert "box" not in initial and "size" not in initial
    assert initial["beacon"][:2] == pytest.approx([2.02, 2.52])
    near, person = initial["actors"]
    assert near["kind"] == ("person" if scenario == "pair" else scenario)
    assert person["kind"] == "person"
    if scenario == "tower":
        assert near["size"] == person["size"] == [.34, .39, 1.74]
    if scenario == "plant":
        assert near["size"] == [.34, .39, 1.45]
    assert near["center"][:2] == pytest.approx([2.02 + sign*.36, .05])
    assert person["center"][:2] == pytest.approx([2.02 - sign*.335, .94])
    for i, actor in enumerate(initial["actors"]):
        geom = sim.world.m.geom(f"kitchen_mover{i}")
        w, d, h = actor["size"]
        if actor["kind"] == "basket":
            assert geom.type[0] == mj.mjtGeom.mjGEOM_CYLINDER
            assert geom.size[:2] == pytest.approx([w/2, h/2])
        else:
            assert geom.type[0] == mj.mjtGeom.mjGEOM_BOX
            assert geom.size == pytest.approx([d/2, w/2, h/2])

    with pytest.raises(ValueError, match="contacted"):
        for _ in range(120):
            sim.advance(.21, -.9*sim.heading)
    failed = sim.state()
    assert failed["contact"] and sim.world.m.geom("kitchen_mover0").id in sim.world.d.contact.geom
    with pytest.raises(ValueError, match="contacted"):
        sim.advance(0., 0.)
    assert failed == sim.state()
    assert sim.reset() == initial

    # Feasibility only. The browser test replaces this fixed shift with the pilot.
    previous = initial["actors"]
    for i in range(255):
        state = sim.advance(.21, -.9*sim.heading, sidestep=sign*.2 if i < 30 else 0.)
        assert not state["contact"]
        for index, actor in enumerate(state["actors"]):
            gid = sim.world.m.geom(f"kitchen_mover{index}").id
            assert sim.room.xy(sim.world.d.geom_xpos[gid]) == pytest.approx(actor["center"][:2])
            limit = WALK_SPEED if index else NEAR_SPEED
            assert abs(actor["vx"]) <= limit+1e-8
            moved = actor["stride"] - previous[index]["stride"]
            assert abs(actor["center"][0]-previous[index]["center"][0]) <= moved+1e-8
            assert moved <= .06*limit+1e-8
        near, person = state["actors"]
        if 1.7 <= state["time"] <= 2.8:
            assert person["center"][0] == pytest.approx(2.02)
        if state["time"] > 4.5:
            assert person["center"][0] == pytest.approx(2.02 + sign*.34)
            assert person["stride"] == pytest.approx(.675)
            low, high = (.29, .35) if scenario in ("pair", "tower", "plant") else (.20, .31)
            assert low-1e-8 <= sign*(near["center"][0]-2.02) <= high+1e-8
        previous = state["actors"]
        if state["travel"] > 2.45:
            break
    assert state["travel"] > 2.45


def test_blocking_pedestrian_can_stop_a_robot_after_the_near_pass(robot):
    sim = CrowdWorld(robot)
    sim.command("block")
    with pytest.raises(ValueError, match="contacted"):
        for i in range(220):
            lateral = .20 if i < 30 else -.20 if 101 <= i < 131 else 0.
            sim.advance(.21, -.9*sim.heading, sidestep=lateral)
    assert sim.state()["travel"] > 1.2
    assert sim.state()["contact"]
    assert sim.world.m.geom("kitchen_mover1").id in sim.world.d.contact.geom


def test_commands_reverse_and_resume_without_teleporting(robot):
    sim = CrowdWorld(robot)
    before = sim.advance(0., 0., ticks=65)
    sim.command("reverse")
    assert sim.state() == before
    near, far = sim.advance(0., 0.)["actors"]
    assert before["actors"][0]["vx"] < 0 < near["vx"]
    assert far["vx"] > 0
    for command, x in [("block", 2.02), ("clear", 2.36)]:
        before = sim.state()
        sim.command(command)
        assert sim.state() == before
        assert sim.advance(0., 0., ticks=95)["actors"][1]["center"][0] == pytest.approx(x)
    sim.command("cross")
    assert sim.advance(0., 0., ticks=104)["actors"][1]["center"][0] == pytest.approx(1.685)
    assert sim.advance(0., 0., ticks=120)["actors"][1]["center"][0] == pytest.approx(2.36)
    with pytest.raises(ValueError):
        sim.command("not-a-command")
