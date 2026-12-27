"""Native detour physics controls, independent of the visual planner."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline.training.crossing_world import CrossingWorld, ROLL_SPEED
from pipeline.training.physics import ASSETS


@pytest.fixture(params=["g1", "go2"])
def robot(request):
    name = request.param
    asset = "motion.pt" if name == "g1" else "policy.onnx"
    if not (ASSETS / name / asset).exists():
        pytest.skip("Prepare robot assets first")
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield name
    finally:
        torch.set_num_threads(old)


def test_integrated_gyro_only_needs_angular_velocity(robot):
    sim = CrossingWorld(robot, "right")
    # No robot pose is supplied. A body-frame gyro should register this turn
    # even though the simulated robot hasn't moved.
    fake = SimpleNamespace(qvel=np.array([math.nan]*3 + [0., 0., -.5]))
    for _ in range(500):
        sim._gyro(fake)
    assert sim.heading == pytest.approx(-.5)
    sim.reset()
    assert sim.heading == 0
    for _ in range(30):
        state = sim.advance(.12, .18, sidestep=.04)
        x, y, _ = state["pose"]["look"]
        assert sim.heading == pytest.approx(math.atan2(-x, y), abs=1e-6)
    assert sim.heading > .1


@pytest.mark.parametrize("side, sign", [("right", 1), ("left", -1)])
def test_moving_cart_and_native_clearance(robot, side, sign):
    sim = CrossingWorld(robot, side)
    initial = sim.state()
    assert initial["box"][:2] == pytest.approx([2.02+sign*.46, .23])
    assert initial["beacon"][:2] == pytest.approx([2.02, 2.32])
    with pytest.raises(ValueError, match="contacted"):
        for _ in range(120):
            sim.advance(.21, -.9*sim.heading)
    assert sim.state()["contact"]
    gid = sim.world.m.geom("kitchen_crossing").id
    assert gid in sim.world.d.contact.geom
    assert sim.reset() == initial

    # Scripted gait feasibility check. Only the browser tests exercise the
    # camera planner. An early lateral shift must fit the physical corridor.
    offsets = []
    for frame in range(180):
        state = sim.advance(.21, -.9*sim.heading, sidestep=sign*.2 if frame < 30 else 0.)
        assert not state["contact"]
        assert sim.room.xy(sim.world.d.geom_xpos[gid]) == pytest.approx(state["box"][:2])
        offset = sign * (state["box"][0] - 2.02)
        if state["time"] >= 3.5:
            assert .1699 <= offset <= .3101
        if .9 <= state["travel"] <= 1.4:
            assert .20 < sign * (2.02 - state["pose"]["eye"][0]) < .36
            offsets.append(offset)
        if state["travel"] > 1.65:
            break
    assert state["travel"] > 1.65
    assert max(offsets)-min(offsets) > .075
    assert np.max(np.abs(np.diff(offsets))) <= ROLL_SPEED*.06 + 1e-8


def test_cart_interventions_and_lateral_only_motion(robot):
    sim = CrossingWorld(robot, "right")
    state = sim.advance(0., 0., ticks=75, sidestep=.2)
    assert 2.02-state["pose"]["eye"][0] > .11
    with pytest.raises(ValueError):
        sim.advance(0., 0., sidestep=.221)
    assert sim.state() == state
    sim.command("reverse")
    assert sim.state() == state
    moved = sim.advance(0., 0.)
    assert moved["box"][0] == pytest.approx(state["box"][0] + ROLL_SPEED*.06)
    for command, target in [("block", 2.02), ("clear", 2.49)]:
        previous = sim.state()
        sim.command(command)
        assert sim.state() == previous
        for _ in range(25):
            now = sim.advance(0., 0.)
            assert abs(now["box"][0] - previous["box"][0]) < .024
            previous = now
        assert now["box"][0] == pytest.approx(target)
    sim.command("cross")
    assert sim.advance(0., 0.)["box"][0] == pytest.approx(2.49-ROLL_SPEED*.06)
