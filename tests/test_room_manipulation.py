"""The hand in a measured room: same sizes, same frame as the bench, and honest refusals."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from pipeline import calibrated_room as rooms, room_scan
from pipeline.training import room_manipulation, semantic_lift
from pipeline.training.kitchen_manipulation_physics import BASE, COUNTER, ManipulationBench

FIXTURES = Path(__file__).parent / "fixtures/rooms"


def place(name, change=None):
    data = json.loads((FIXTURES / f"{name}.json").read_text())
    if change:
        change(data)
    scan = room_scan.read(FIXTURES / f"{name}.spz")
    record = rooms.create(data, scan=scan)
    return room_manipulation.workplace(record, scan)


def bench(where, seed=None):
    return ManipulationBench(semantic_lift.goals("thing"), where.variation(seed), wrist_yaw=True)


@pytest.fixture(scope="module", params=["galley", "reading-room"])
def room(request):
    return request.param, place(request.param)


def test_objects_keep_their_measured_size_place_and_weight(room):
    _, where = room
    b = bench(where)
    data, _ = b.reset()
    cell = np.array(where.cell).reshape(4, 4).T
    for body, item in zip(b.props, where.items, strict=True):
        saved = next(o for o in where.record["objects"] if o["id"] == item["ident"])
        assert b.model.body_mass[body] == pytest.approx(saved["massKg"])
        assert np.allclose((cell @ [*saved["position"], 1])[:3], data.xpos[body], atol=.001)
        assert np.allclose(np.ptp(_corners(b.model, b.parts[body][0]), axis=0), saved["dimensions"], atol=.001)


def _corners(model, geom):
    kind, size = model.geom_type[geom], model.geom_size[geom]
    half = (size[0], size[0], size[1]) if kind == mj.mjtGeom.mjGEOM_CYLINDER else size
    return np.array([half, -np.array(half)])


def test_every_solid_shape_is_there_and_the_surface_ends_where_the_robot_expects(room):
    _, where = room
    b = bench(where)
    names = {b.model.geom(i).name for i in range(b.model.ngeom)}
    assert {"env_" + s["id"] for s in where.record["statics"] if s.get("role") != "floor"} <= names
    assert b.supports and b.fixtures and not b.supports & b.fixtures
    front = max(b.model.geom_pos[g][0] + b.model.geom_size[g][0] for g in b.supports)
    assert front == pytest.approx(1.42, abs=.002) and front < BASE[0]


def test_the_robot_bends_its_knees_but_keeps_its_feet_on_the_floor(room):
    name, where = room
    assert where.low == (pytest.approx(COUNTER - .46) if name == "reading-room" else 0)
    b = bench(where)
    data, _ = b.reset()
    feet = [data.xpos[i][2] for link, i in b.links if "ankle_roll" in link]
    assert len(feet) == 2 and all(abs(z - where.low - feet_height()) < .03 for z in feet)


def feet_height():
    b = bench(place("galley"))
    data, _ = b.reset()
    return next(data.xpos[i][2] for link, i in b.links if "ankle_roll" in link)


def test_a_new_start_moves_things_a_little_and_the_same_seed_repeats_it(room):
    _, where = room
    first, again, other = (where.variation(s)["semantic_objects"] for s in (64200000, 64200000, 64200001))
    assert [o["xy"] for o in first] == [o["xy"] for o in again] != [o["xy"] for o in other]
    assert all(np.abs(np.subtract(a["xy"], o["xy"])).max() <= where.area.jitter for a, o in zip(first, where.items))


def test_nothing_moves_when_nobody_touches_it(room):
    _, where = room
    b = bench(where)
    data, _ = b.reset()
    start = data.xpos[list(b.props)].copy()
    for _ in range(400):
        mj.mj_step(b.model, data)
    assert np.linalg.norm(data.xpos[list(b.props)] - start, axis=1).max() < .002


def test_the_built_in_kitchen_is_unchanged():
    variation = dict(semantic_objects=[], object={}, hinge={}, station="kitchen")
    b = ManipulationBench(semantic_lift.goals("thing"), variation, wrist_yaw=True)
    assert b.supports == {b.model.geom("manip_counter").id} and not b.fixtures
