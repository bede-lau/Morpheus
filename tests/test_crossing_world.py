"""Native checks for the camera mount and the moving kitchen collider."""
import json
import math

import pytest
import torch

from pipeline.training.crossing_world import CrossingWorld, PARK, SIZE
from pipeline.training.physics import ASSETS


@pytest.fixture(params=["g1", "go2"])
def sim(request):
    robot = request.param
    if not (ASSETS / robot / ("motion.pt" if robot == "g1" else "policy.onnx")).exists():
        pytest.skip("Prepare the robot assets first")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield CrossingWorld(robot)
    finally:
        torch.set_num_threads(previous)


def test_standing_camera_and_mocap_agree(sim):
    a, b, c = sim.room.info()["plane"]
    initial = sim.state()
    assert initial["box"][:2] == pytest.approx([2.60, .38])
    assert initial["beacon"][:2] == pytest.approx([2.02, 1.9])
    assert initial["pose"]["eye"][:2] == pytest.approx([2.02, -.91])
    assert initial["size"] == list(SIZE)
    gid = sim.world.m.geom("kitchen_crossing").id
    assert sim.world.m.geom_size[gid]*2 == pytest.approx(SIZE)
    last_x = 2.60
    for i in range(100):
        state = sim.advance(0., 0., ticks=5)
        assert state["time"] == pytest.approx((i+1)*.1)
        eye = state["pose"]["eye"]
        mount = 1.25 if sim.robot == "g1" else .54
        for (x, y, z), height in [(eye, mount), (state["box"], .33), (state["beacon"], .68)]:
            assert z - (a*x+b*y+c) == pytest.approx(height)
        assert state["pose"]["fov"] == 96
        assert state["pose"]["look"][2] == pytest.approx(-math.sin(math.radians(24)))
        assert math.dist(initial["pose"]["eye"], eye) < .05
        assert not state["contact"]
        x = state["box"][0]
        assert abs(x - last_x) <= .039
        last_x = x
        assert sim.room.xy(sim.world.d.geom_xpos[gid]) == pytest.approx(state["box"][:2])
        if 3.1 <= state["time"] <= 4.4:
            assert x == pytest.approx(2.02)
        if state["time"] <= 1.6 or state["time"] >= 5.9:
            assert x == pytest.approx(2.6)
        json.dumps(state, allow_nan=False)


def test_clear_brake_resume_and_turn(sim):
    sim.command("clear")
    moving = sim.advance(.24, 0., ticks=100)
    assert .30 < moving["travel"] < .47
    stopped = sim.advance(0., 0., ticks=70)
    assert abs(stopped["travel"]-moving["travel"]) < .12
    holding = sim.advance(0., 0., ticks=180)
    assert abs(holding["travel"]-stopped["travel"]) < .06
    done = sim.advance(.24, 0., ticks=360)
    assert done["travel"] > 1.65 and not done["contact"]
    assert done["box"][0] == pytest.approx(2.60)
    sim.reset()
    left = sim.advance(.22, .22, ticks=100)
    assert left["pose"]["look"][0] < -.10


def test_cross_reversal_does_not_teleport(sim):
    sim.command("block")
    middle = sim.advance(0., 0., ticks=35)
    assert 2.02 < middle["box"][0] < 2.60
    sim.command("clear")
    assert sim.state() == middle
    assert sim.advance(0., 0., ticks=1)["box"][0]-middle["box"][0] < .008
    assert sim.advance(0., 0., ticks=240)["box"][0] == pytest.approx(2.60)
    sim.command("cross")
    assert sim.advance(0., 0., ticks=80)["box"][0] == pytest.approx(2.02)
    assert sim.advance(0., 0., ticks=140)["box"][0] == pytest.approx(2.02+PARK)


def test_native_contact_stops_and_latches(sim):
    sim.command("block")
    with pytest.raises(ValueError, match="contacted"):
        sim.advance(.24, 0., ticks=350)
    failed = sim.state()
    assert failed["contact"] and failed["fault"]
    assert sim.world.m.geom("kitchen_crossing").id in sim.world.d.contact.geom
    with pytest.raises(ValueError, match="contacted"):
        sim.advance(0., 0.)
    assert sim.state() == failed
    assert not sim.reset()["contact"]


def test_blind_motion_hits_the_default_crossing_but_yielding_succeeds(sim):
    # Counterfactual for the camera trials. The obstacle timing is identical.
    with pytest.raises(ValueError, match="contacted"):
        sim.advance(.24, 0., ticks=350)
    assert sim.state()["contact"]
    sim.reset()
    sim.advance(.24, 0., ticks=90)
    pause = sim.advance(0., 0., ticks=230)
    assert .2 < pause["travel"] < .5
    finish = sim.advance(.24, 0., ticks=360)
    assert finish["travel"] > 1.6 and not finish["contact"]


def test_loss_of_balance_is_a_terminal_fault(sim):
    # A tipped root at reset should stop before the next camera interval.
    sim.world.d.qpos[3:7] = [0., 1., 0., 0.]
    with pytest.raises(ValueError):
        sim.advance(.2, 0.)
    result = sim.state()
    assert result["fault"] and result["time"] <= .02
    with pytest.raises(ValueError):
        sim.advance(.2, 0.)


def test_invalid_inputs_do_not_advance_time(sim):
    with pytest.raises(ValueError):
        sim.command("skip")
    for v, t, n in [(math.nan, 0., 1), (.1, math.inf, 1), (.1, 0., 0), (.1, 0., True)]:
        with pytest.raises(ValueError):
            sim.advance(v, t, ticks=n)
    assert sim.state()["time"] == 0.
