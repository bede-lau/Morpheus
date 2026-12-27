"""Exercise the controller with ray-cast images independent of the simulator."""
import base64
import inspect
import math
from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from pipeline.training.crossing_api import Session
from pipeline.training.crossing_control import Pilot, MAX_AGE
from pipeline.training.crossing_sensor import observe


def _render(height, boxes=(), gap=None, floor_color=(115, 115, 115)):
    pixel = (np.arange(192) + 0.5 - 96) * np.tan(np.pi * 48 / 180) / 96
    x, y = np.meshgrid(pixel, pixel)
    rays = np.stack((-y, -x, -np.ones_like(x)), axis=-1)
    pitch = np.pi * 24 / 180
    rotation = np.array(
        [[np.sin(pitch), 0, -np.cos(pitch)], [0, 1, 0], [np.cos(pitch), 0, np.sin(pitch)]]
    )
    rays = rays @ rotation.T
    origin = np.array([0, 0, height])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(rays[..., 2] < 0, -height / rays[..., 2], np.inf)
        rgb = np.zeros((192, 192, 3), dtype=np.uint8)
        rgb[np.isfinite(t)] = floor_color
        if gap is not None:
            f = t * rays[..., 0]
            missing = (f >= gap[0]) & (f < gap[1])
            t[missing], rgb[missing] = np.inf, 0
        for lower, upper, color in boxes:
            a = (np.asarray(lower) - origin) / rays
            b = (np.asarray(upper) - origin) / rays
            enter = np.minimum(a, b).max(axis=-1)
            leave = np.maximum(a, b).min(axis=-1)
            hit = (enter > 0) & (enter <= leave) & (enter < t)
            t[hit], rgb[hit] = enter[hit], color
    depth = np.where(t <= 65.535, np.rint(t * 1000), 0).astype(np.uint16)
    return rgb, depth


SIGN = ((2.4, -.09, .05), (2.42, .09, 1.3), (255, 0, 255))
WALL = ((4, -10, 0), (4.1, 10, 6), (90, 90, 90))


def encode(image):
    return base64.b64encode(image).decode("ascii")


def check_hold(decision):
    assert decision["speed"] == decision["turn"] == decision.get("lateral", 0) == 0


@settings(max_examples=50, deadline=None)
@given(height=st.sampled_from([.54, 1.25]), distance=st.floats(.65, 1.25),
       offset=st.floats(-.22, .22), color=st.integers(10, 250))
def test_intrusion_stops_even_when_cart_looks_like_the_floor(height, distance, offset, color):
    pilot = Pilot(height)
    paint = (color,) * 3
    box = ((distance, offset-.13, 0), (distance+.26, offset+.13, .66), paint)
    rgb, depth = _render(height, [WALL, SIGN, box], floor_color=paint)
    pilot.free = 10
    result = pilot.step(encode(rgb), encode(depth), .01)
    assert result["mode"] == "yielding"
    assert result["obstacle"] == pytest.approx(distance, abs=.055)
    check_hold(result)


@pytest.mark.parametrize("height", [.54, 1.25])
def test_unsafe_floor_or_ambiguous_goal_inhibits_motion(height):
    pilot = Pilot(height)
    rgb, depth = _render(height, [WALL, SIGN])
    view = observe(rgb, depth, height)
    assert view["goal"][0] == pytest.approx(2.4, abs=.01)
    pilot.free = 10
    assert pilot.decide(view)["speed"] > 0
    other = ((2.4, .3, .05), (2.42, .48, 1.3), (255, 0, 255))
    for objects, gap in [([WALL, SIGN], (.15, .74)), ([WALL, SIGN, other], None), ([WALL], None)]:
        pilot.free = 10
        rgb, depth = _render(height, objects, gap=gap)
        check_hold(pilot.step(encode(rgb), encode(depth), 0))


@pytest.mark.parametrize("height", [.54, 1.25])
def test_reacquisition_requires_consecutive_clear_observations(height):
    pilot = Pilot(height)
    clear = observe(*_render(height, [WALL, SIGN]), height)
    blocked = dict(clear, obstacle=(.85, 0.))
    for i in range(3):
        decision = pilot.decide(clear)
        assert (decision["speed"] > 0) == (i == 2)
    check_hold(pilot.decide(blocked))
    for _ in range(5):
        check_hold(pilot.decide(clear))
    check_hold(pilot.step("", "", 0))
    for _ in range(5):
        check_hold(pilot.decide(clear))
    assert pilot.decide(clear)["speed"] > 0
    check_hold(pilot.decide(dict(clear, goal=(1.2, 0))))
    check_hold(pilot.decide(dict(clear, obstacle=(math.nan, 0))))


def test_gait_sway_at_the_finish_does_not_restart_walking():
    pilot = Pilot(.54)
    pilot.free = 3
    view = observe(*_render(.54, [WALL, SIGN]), .54)
    for distance in [.776, .791, .778, .785, .775, .799, .786, .771]:
        result = pilot.decide(dict(view, goal=(distance, 0)))
        check_hold(result)
    assert result["mode"] == "arrived"


def test_each_camera_plane_must_be_fresh():
    rgb, depth = _render(1.25, [WALL, SIGN])
    color, ranges = encode(rgb), encode(depth)
    for age in [-.5, MAX_AGE+.001, math.nan, math.inf]:
        check_hold(Pilot(1.25).step(color, ranges, age))
    for a, b in [(color, None), ("", ranges), ("!"*len(color), ranges),
                 (color, encode(np.zeros_like(depth))), (encode(np.zeros_like(rgb)), ranges)]:
        check_hold(Pilot(1.25).step(a, b, .01))
    rgb[0, 0, 0] += 1
    depth[0, 0] += 1
    for a, b in [(color, encode(depth)), (encode(rgb), ranges)]:
        pilot = Pilot(1.25)
        pilot.free = 5
        assert pilot.step(color, ranges, 0)["speed"] > 0
        decision = pilot.step(a, b, 0)
        assert "Repeated" in decision["reason"]
        check_hold(decision)


def test_render_pose_and_command_do_not_cross_into_policy(monkeypatch):
    assert list(inspect.signature(Pilot.step).parameters) == ["self", "rgb", "depth", "age"]
    calls = []
    sim = SimpleNamespace(command=lambda c: calls.append(c),
                          advance=lambda *a, **kw: {"time": .06, "contact": False})
    monkeypatch.setattr("pipeline.training.crossing_api.CrossingWorld", lambda _: sim)
    session = Session("g1")
    ticket = session.issue({"pose": "renderer only"})["ticket"]
    frame = dict(id=session.id, ticket=ticket, rgb="color", depth="range", command="block")
    def see(rgb, depth, age):
        assert 0 <= age < MAX_AGE
        calls.append((rgb, depth))
        return session.pilot.stop("held")
    session.pilot.step = see
    for key in ("pose", "box", "beacon", "time", "speed", "travel", "age"):
        with pytest.raises(ValueError):
            session.frame(dict(frame, **{key: 1}))
    assert calls == []
    session.frame(frame)
    assert calls == [("color", "range"), "block"]
    with pytest.raises(ValueError):
        session.frame(frame)
    assert len(calls) == 2
