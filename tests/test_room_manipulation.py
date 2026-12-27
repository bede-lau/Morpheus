"""The hand in a measured room: same sizes, same frame as the bench, and honest refusals."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from pipeline import calibrated_room as rooms, room_scan, room_shapes
from pipeline.training import kitchen_manipulation, kitchen_manipulation_physics, room_manipulation, semantic_lift, semantic_scene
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
    data, _ = b.reset()
    front = max(data.geom_xpos[g][0] + np.abs(data.geom_xmat[g][:3]) @ b.model.geom_size[g] for g in b.supports)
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


def test_second_look_reprojects_room_shapes_without_changing_the_first_camera(room):
    _, where = room
    b = bench(where)
    data, _ = b.reset()
    camera = where.sensor(b)
    first = camera.capture(data, step=0, phase="search")
    closer = camera.closer().capture(data, step=0, phase="search")
    assert closer.depth.shape == tuple(2 * n for n in first.depth.shape)
    reference = where.sensor(b, scale=2 * camera.pixel_scale).capture(data, step=0, phase="search")
    np.testing.assert_array_equal(closer.depth, reference.depth)
    np.testing.assert_array_equal(closer.rgb, reference.rgb)
    again = camera.capture(data, step=0, phase="search")
    np.testing.assert_array_equal(again.depth, first.depth)
    np.testing.assert_array_equal(again.rgb, first.rgb)


def test_the_first_picture_shows_the_whole_surface_without_the_hand(room):
    _, where = room
    b = bench(where)
    data, _ = b.reset()
    sensor = where.sensor(b)
    rgb = sensor.capture(data, step=0, phase="x").rgb
    hand = {b.palm, *b.jaws}
    assert not any({int(c.geom1), int(c.geom2)} & hand for c in data.contact)
    x0, y0, x1, y1 = np.array(where.area.surface) + np.tile(where.shift[:2], 2)
    (rx0, ry0), (rx1, ry1) = room_manipulation.REACH
    camera = sensor.calibration
    eye = np.array(camera["T_mount_camera"]).reshape(4, 4)
    spots = [(x, y, z) for x in np.linspace(max(x0, rx0) + .02, min(x1, rx1) - .02, 25) for y in np.linspace(max(y0, ry0) + .02, min(y1, ry1) - .02, 25)
             for z in (where.counter, where.counter + .1)]
    seen = np.array([(BASE[0] - x, BASE[1] - y, z - .848) for x, y, z in spots])
    x, y, z = ((seen - eye[:3, 3]) @ eye[:3, :3]).T
    u, v = np.rint(camera["fx"] * x / z + camera["cx"]).astype(int), np.rint(camera["fy"] * y / z + camera["cy"]).astype(int)
    inside = (u >= 0) & (v >= 0) & (u < rgb.shape[1]) & (v < rgb.shape[0])
    assert inside.mean() > .95
    colours = rgb[v[inside], u[inside]].astype(int)
    fingers = np.rint(np.array(kitchen_manipulation_physics._FINGER_RGBA[:3]) * 255)
    assert (np.abs(colours - fingers).max(axis=1) > 2).all()


def test_the_built_in_kitchen_is_unchanged():
    variation = dict(semantic_objects=semantic_scene.scene(0), object={}, hinge={}, station="kitchen")
    b = ManipulationBench(semantic_lift.goals("thing"), variation, wrist_yaw=True)
    assert b.supports == {b.model.geom("manip_counter").id} and not b.fixtures
    assert b.home == kitchen_manipulation_physics.HOME


def test_actions_say_what_is_possible_and_why_the_rest_is_not():
    for name in ("galley", "reading-room"):
        record = rooms.normalise(json.loads((FIXTURES / f"{name}.json").read_text()))
        rows = room_manipulation.workplace(dict(record, digest="d", revision=1, id="room-x")).actions()
        assert {r["action"] for r in rows} >= {"lift", "move", "on", "beside"}
        assert all(r["ready"] == (r["reason"] is None) == (r["code"] is None) for r in rows)
        assert len({r["text"] for r in rows}) == len(rows)
        assert not any(r["ready"] for r in rows if r["code"] == "no_picture")


def door_room(**change):
    """The galley with a wall cupboard: a solid box with a hinged front."""
    record = json.loads((FIXTURES / "galley.json").read_text())
    floor = next(c for c in record["environment"]["colliders"] if c.get("role") == "floor")
    top = floor["position"][2] + floor["size"][2] / 2
    x, y = floor["position"][:2]
    record = dict(record, objects=[])
    record["environment"] = dict(record["environment"], colliders=[floor, dict(id="unit", name="unit", type="box", position=[x, y, top + .7], quaternion=[1, 0, 0, 0], size=[.4, .5, 1.4])])
    door = dict(id="door", label="unit door", collider="unit", hinge="left", panel=dict(position=[x + .19, y, top + 1.1], size=[.02, .44, .5]),
                handle=[x + .25, y + .17, top + 1.1], reviewed=True)
    return dict(record, doors=[dict(door, **change)])


def test_a_door_is_checked_and_old_records_keep_their_digest():
    old = json.loads((FIXTURES / "galley.json").read_text())
    assert "doors" not in rooms.normalise(old) and "doors" not in rooms.normalise(dict(old, doors=[]))
    kept = rooms.normalise(door_room())["doors"][0]
    assert kept["maxAngleDeg"] == 110 and "massKg" in kept["estimates"]
    for bad in (dict(hinge="top"), dict(collider="nothing"), dict(handle=[9, 9, 9]), dict(hinge="right"), dict(label="Unit!")):
        with pytest.raises(ValueError):
            rooms.normalise(door_room(**bad))


def test_the_robot_stands_in_front_of_a_door_and_it_turns_outwards():
    record = rooms.normalise(door_room())
    record = dict(record, statics=rooms.resolve_statics(record["environment"]["colliders"], [])[0])
    place = room_manipulation.door_place(record, record["doors"][0])
    bench = ManipulationBench([dict(type="open", min_angle_deg=45)], place.variation())
    data, _ = bench.reset()
    joint, handle = bench.model.joint("cupboard_hinge"), bench.model.geom("cupboard_handle").id
    before = data.geom_xpos[handle].copy()
    data.qpos[joint.qposadr[0]] = 1.
    mj.mj_forward(bench.model, data)
    assert before[2] == pytest.approx(record["doors"][0]["handle"][2] + place.low, abs=1e-6)
    assert data.geom_xpos[handle][0] > before[0] + .1          # towards the robot
    assert room_manipulation.door_actions(record)[0]["ready"]


def test_a_model_stands_the_way_the_browser_draws_it():
    triangles, _ = room_manipulation.model("kitchenware_mug_b01")
    points = triangles.reshape(-1, 3)
    assert np.allclose(np.ptp(points, axis=0), 1, atol=1e-6)
    # Open at the top: far more of its surface is near the bottom than across the top.
    low = (np.abs(triangles[:, :, 2].mean(1) + .5) < .03) & (np.hypot(*triangles[:, :, :2].mean(1).T) < .15)
    high = (np.abs(triangles[:, :, 2].mean(1) - .5) < .03) & (np.hypot(*triangles[:, :, :2].mean(1).T) < .15)
    assert low.any() and not high.any()


def furnished(name="galley"):
    import sys
    sys.path.insert(0, str(FIXTURES.parents[2] / "scripts"))
    import measured_room_actions
    _, record = measured_room_actions.store_with(name)
    return record


def test_requests_are_refused_with_a_reason_or_let_through():
    where = room_manipulation.workplace(furnished())
    for text in ("Pick up the mug", "pick up the blue mug", "Pick up the thing with a tree on it", "put the mug on the " + large(where)):
        room_manipulation.require(where, text)
    refused = {r["text"]: r["reason"] for r in where.actions() if not r["ready"]}
    assert refused
    for text, reason in refused.items():
        with pytest.raises(ValueError, match=reason[:20]):
            room_manipulation.require(where, text)


def large(where):
    return max(where.items, key=lambda o: o["dimensions"][0])["category"]


def test_a_door_request_names_a_door_of_the_room():
    record = furnished()
    assert room_manipulation.named_door(record, "Open the fridge door to 60 degrees.") == (record["doors"][0], "Open the cupboard to 60 degrees")
    assert room_manipulation.named_door(record, "Pick up the mug") is None
    with pytest.raises(room_manipulation.NoDoor, match="fridge door"):
        room_manipulation.named_door(record, "open the oven")


def test_replayed_frames_are_in_the_frame_the_browser_draws():
    record = furnished()
    where = room_manipulation.workplace(record)
    b = bench(where)
    data, _ = b.reset()
    b.selected = b.props[1]
    frame = room_manipulation.replay([b.frame(data, 0, 1, "x", 0.)], where, where.area)[0]
    for drawn, o in zip(frame["objects"], where.area.objects, strict=True):
        assert drawn["name"] == o.name and np.allclose(drawn["pos"][:2], o.xy, atol=.002)
        assert drawn["pos"][2] == pytest.approx(where.area.height + o.half_height, abs=.002)
    assert frame["selected_object"] == where.area.objects[1].name


@pytest.mark.parametrize("text,kind,controller", [("Pick up the mug", "semantic-lift", "vision"), ("Move the mug back", "semantic-lift", "vision"),
                                                  ("Put the mug on the book", "steps", "steps"), ("Put the mug beside the book", "steps", "steps"),
                                                  ("Open the fridge door", "manipulation", None), ("Push the mug 10 cm back", "push", None)])
def test_discover_picks_the_way_from_the_words(tmp_path, monkeypatch, text, kind, controller):
    import sys
    sys.path.insert(0, str(FIXTURES.parents[2] / "scripts"))
    import measured_room_actions
    from pipeline.training.discovery_service import DiscoveryJobs
    store, record = measured_room_actions.store_with("galley", tmp_path / "rooms")
    assert store.check(record)["ready"], store.check(record)["problems"]
    jobs, begun = DiscoveryJobs(tmp_path / "runs", rooms=store), []
    monkeypatch.setattr(jobs, "_begin", lambda run, seed, scene, place=None: begun.append((run, scene, place)))
    jobs.launch(record["id"], text, room_digest=record["digest"])
    (run, scene, place), = begun
    assert run["kind"] == kind and run.get("controller") == controller and run["room_revision"]["digest"] == record["digest"]
    assert (place is None) == (kind == "push") and scene.name == record["id"]


def test_discover_refuses_what_the_room_cannot_do_before_anything_starts(tmp_path):
    import sys
    sys.path.insert(0, str(FIXTURES.parents[2] / "scripts"))
    import measured_room_actions
    from pipeline.training.discovery_service import DiscoveryJobs, public_room
    store, record = measured_room_actions.store_with("reading-room", tmp_path / "rooms")
    jobs = DiscoveryJobs(tmp_path / "runs", rooms=store)
    refused = [a for a in public_room(record["id"], store)["actions"] if not a["ready"]]
    assert {a["action"] for a in refused} >= {"lift", "open"}
    for action in refused:
        with pytest.raises(ValueError) as problem:
            jobs.launch(record["id"], action["text"], room_digest=record["digest"])
        assert str(problem.value) == action["reason"]


def test_the_camera_sees_the_room_in_front_of_a_door():
    """An oval thing or a mug on the counter is a mesh in the physics, which the camera draws from its own triangles."""
    from pipeline.training.vision_camera import HeadCamera
    record = furnished()
    door, task = room_manipulation.named_door(record, "open the fridge door")
    place = room_manipulation.door_place(record, door)
    b = ManipulationBench(kitchen_manipulation.parse_task(task)[0], place.variation())
    drawn = place.visuals(b.model)
    assert len(drawn) == 1 and b.model.geom("env_object_mug").rgba[3] == 0
    HeadCamera(b.model, visuals=drawn)
    data = mj.MjData(b.model)
    mj.mj_forward(b.model, data)
    placed = []                                     # every shape of the mug, where the simulator itself puts it
    for g in range(b.model.ngeom):
        if b.model.geom(g).name.split("/")[0] == "env_object_mug":
            mesh = b.model.mesh(int(b.model.geom_dataid[g]))
            points = b.model.mesh_vert[mesh.vertadr[0]:][:mesh.vertnum[0]]
            placed.append(points @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])
    placed = np.concatenate(placed)
    assert np.allclose(drawn[0][1].min((0, 1)), placed.min(0), atol=1e-6) and np.allclose(drawn[0][1].max((0, 1)), placed.max(0), atol=1e-6)


def test_a_printed_picture_survives_long_triangles():
    from pipeline.training.local_props import _split
    triangles, uv = np.array([[(0, 0, 0), (.1, 0, 0), (0, .1, 0)]], float), np.array([[(0, 0), (1, 0), (0, 1)]], float)
    cut, at = _split(triangles, uv, .02)
    area = lambda t: np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
    assert area(cut) == pytest.approx(.005) and np.linalg.norm(cut - np.roll(cut, -1, 1), axis=2).max() <= .02
    assert np.allclose(cut[..., :2] * 10, at)            # the picture stays where it was


def test_a_thing_that_fills_the_view_is_refused_with_the_reason():
    record = furnished()
    where = room_manipulation.workplace(record)
    assert not room_manipulation._looks_too_big(where, next(o for o in where.items if o["category"] == "book"))
    large = next(o for o in where.items if o["category"] == "book") | dict(dimensions=(.16, .22, .0324))
    assert room_manipulation._looks_too_big(where, large)


def test_a_door_run_can_be_recorded():
    record = furnished()
    door, task = room_manipulation.named_door(record, "open the fridge door")
    place = room_manipulation.door_place(record, door)
    b = ManipulationBench(kitchen_manipulation.parse_task(task)[0], place.variation())
    data = b.reset()[0]
    frame = room_manipulation.replay([b.frame(data, 0, 1, "control", 0.)], place, room_manipulation.workplace(record).area)[0]
    assert frame["objects"] == [] and frame["door"]


@pytest.mark.parametrize("text", ["Open the fridge door and put the mug on the book", "Put the mug on the book, then open the fridge door"])
def test_a_door_does_not_mix_with_other_steps(text):
    """The counter and the door are two simulations; nothing done in one is there in the other."""
    with pytest.raises(room_manipulation.NoDoor, match="only on its own"):
        room_manipulation.named_door(furnished(), text)


def test_an_oval_thing_outside_the_work_area_is_drawn_and_solid():
    def beside_the_edge(data):
        mug = next(o for o in data["objects"] if o["label"] == "tin")
        mug.update(shape="cylinder", dimensions=[.074, .108, .085], position=[.80, .95, .9425])
    where = place("galley", beside_the_edge)
    assert [o.name for o in where.area.fixed] == ["tin"] and len(where.standing) == 1
    b = bench(where)
    data, _ = b.reset()
    geom = b.model.geom("env_object_" + where.area.fixed[0].ident)
    corners = where.standing[0][1].reshape(-1, 3)
    assert np.allclose((corners.min(axis=0) + corners.max(axis=0)) / 2, data.geom_xpos[geom.id], atol=.002) and geom.contype[0]
    assert where.sensor(b).capture(data, step=0, phase="x").rgb.any()


def handled(kind="cylinder"):
    """A round body, 7 cm wide, with a loop on one side: what a mug model looks like."""
    from pipeline.training import scan_room
    body = scan_room.prism_triangles((.07, .07, .085))
    boxes = [((.010, .030, .010), (0, .045, .025)), ((.010, .030, .010), (0, .045, -.025)), ((.010, .010, .060), (0, .065, 0))]
    corners = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    faces = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    triangles = np.concatenate([body, *((corners * size + at)[faces] for size, at in boxes)]) - (0, .0175, 0)
    return dict(shape=kind, dimensions=[.07, .105, .085], assetId="mug", triangles=triangles)


def as_models(monkeypatch, item):
    """Let the item's triangles be the model that its `assetId` names."""
    look = item["triangles"] / np.ptp(item["triangles"], axis=(0, 1)), None
    monkeypatch.setattr(room_shapes, "model", lambda ident: look if ident == item["assetId"] else None)
    room_shapes._slices.cache_clear()


@pytest.fixture(autouse=True)
def _fresh_slices():
    yield
    room_shapes._slices.cache_clear()


def test_a_mug_is_solid_only_where_its_model_is(monkeypatch):
    item = handled()
    as_models(monkeypatch, item)
    slices = room_shapes.solid_slices(item)
    points = np.concatenate(slices)
    assert np.allclose(np.ptp(points, axis=0), item["dimensions"], atol=.001)       # still the measured size
    beside = [s for s in slices if s[:, 1].min() > .025]                            # past the body there is only the handle
    assert beside and all(np.ptp(s[:, 0]) < .011 for s in beside)
    outside = points[points[:, 1] < .015]
    assert np.linalg.norm(outside[:, :2] - (0, -.0175), axis=1).max() < .0355       # no solid beside the body where nothing is seen


def test_only_a_round_thing_with_a_handle_is_cut(monkeypatch):
    as_models(monkeypatch, handled())
    assert room_shapes.solid_slices(handled("box")) is None
    assert room_shapes.solid_slices(dict(handled(), assetId="gone")) is None
    assert room_shapes.solid_slices(dict(handled(), assetId=None)) is None
    assert room_shapes.solid_slices(dict(handled(), dimensions=[.07, .07, .085])) is None


def test_checks_pushes_lifts_and_the_page_use_one_solid(monkeypatch):
    """The same slices everywhere, and they count as one object."""
    from pipeline import room_physics
    from pipeline.training import discovery_physics, scan_room
    as_models(monkeypatch, handled())
    def with_mug(data):
        tin = next(o for o in data["objects"] if o["label"] == "tin")
        tin.update(shape="cylinder", assetId="mug", dimensions=[.07, .105, .085], position=[*tin["position"][:2], tin["position"][2] - .0075])
    where = place("galley", with_mug)
    ident = next(o["id"] for o in where.record["objects"] if o["label"] == "tin")
    slices = room_shapes.solid_slices(handled())

    def corners(model, name):
        geom = model.geom(name)
        return np.ptp(room_physics.solid_triangles(model, [geom.id]).reshape(-1, 3), axis=0)

    checked = room_physics.compile_scene(where.record)
    pushed = discovery_physics.Bench(where.area, (), {"tin"}, ())
    lifted = bench(where)
    prop = next(i for i, o in enumerate(where.items) if o["category"] == "tin")
    for i, wanted in enumerate(slices):
        more = f"/{i}" if i else ""
        for model, name in ((checked, f"object_{ident}{more}"), (pushed.model, f"object_tin{more}"), (lifted.model, f"prop_{prop}_{i}")):
            assert np.allclose(corners(model, name), np.ptp(wanted, axis=0), atol=1e-4)
    assert np.allclose(room_physics.collider_dimensions(checked, ident), [.07, .105, .085], atol=.001)
    assert sum(g == pushed.model.geom("object_tin").id for g in pushed.whole) == len(slices)
    assert [len(s) for s in scan_room.solids(where.area)[ident]] == [len(s) for s in slices]
    assert room_physics.check(where.record)["measurements"]["settledM"][ident] < .002


def test_every_contact_of_a_measured_object_can_stop_it_rolling():
    """The approved rolling friction also has to hold between two objects, as when a mug is put on a book."""
    place = room_manipulation.workplace(furnished())
    b = ManipulationBench(semantic_lift.goals("mug"), place.variation(), wrist_yaw=True)
    names = [b.model.geom(int(g)).name for g in (*b.model.pair_geom1, *b.model.pair_geom2)]
    assert any(n.startswith("prop_1_") for n in names) and set(b.model.pair_dim.tolist()) == {6}


def test_measured_rooms_roll_no_easier_than_the_kitchen_and_the_saved_room_stays_as_it_is():
    record = furnished()
    next(s for s in record["statics"] if s["id"] == "counter")["friction"] = [.8, .005, .004]       # a higher value that the room lists is kept
    before = json.dumps(record, sort_keys=True)
    door, task = room_manipulation.named_door(record, "open the fridge door")
    door_place = room_manipulation.door_place(record, door)
    for place, goals in ((room_manipulation.workplace(record), semantic_lift.goals("mug")), (door_place, kitchen_manipulation.parse_task(task)[0])):
        b = ManipulationBench(goals, place.variation())
        geoms = {b.model.geom(g).name: b.model.geom_friction[g, 2] for g in range(b.model.ngeom)}
        assert min(geoms.values()) == pytest.approx(.001) and max(geoms.values()) == pytest.approx(.004)
    b = ManipulationBench(semantic_lift.goals("mug"), room_manipulation.workplace(record).variation())
    assert b.materials["rolling_friction_m"] == pytest.approx(.001)
    assert json.dumps(record, sort_keys=True) == before
    kitchen = ManipulationBench(semantic_lift.goals("fish"), dict(semantic_objects=semantic_scene.scene(64902000), object={}, hinge={}))
    assert kitchen.materials == {}                                          # the built-in kitchen reports nothing new


def test_a_push_is_suggested_only_where_its_tool_has_room_and_can_hold_the_thing():
    import sys
    sys.path.insert(0, str(FIXTURES.parents[2] / "scripts"))
    import measured_room_actions
    from pipeline.training import scan_room
    store, record = measured_room_actions.store_with("galley")
    room = store.cell(record)
    every = scan_room.examples(room, limit=None, distances=(.06, .08, .10), every=True)
    assert "Push the mug 8 cm forward" in every
    assert not any("mug" in text and "back" in text for text in every)      # the tool would start inside the bread bin
    assert not any("book" in text for text in every)                        # too flat for the tool's ball
    from dataclasses import replace
    clear = replace(room, obstacles=())
    assert any("mug" in text and "back" in text for text in scan_room.examples(clear, limit=None, every=True))


def test_only_things_like_those_that_were_handled_are_suggested():
    import sys
    sys.path.insert(0, str(FIXTURES.parents[2] / "scripts"))
    import measured_room_actions
    from pipeline.training import scan_room
    for name, thing in (("galley", "mug"), ("reading-room", "cup")):
        store, record = measured_room_actions.store_with(name)
        scan = store.scan(record["source"]["sha256"])
        ready = [r for r in room_manipulation.workplace(record, scan).actions() if r["ready"]]
        assert {"lift", "move", "on", "beside"} <= {r["action"] for r in ready} and all(r["tried"] for r in ready)
        tall = dict(record, objects=[dict(o, dimensions=[*o["dimensions"][:2], .15]) if o["label"] == thing else o for o in record["objects"]])
        rows = [r for r in room_manipulation.workplace(tall, scan).actions() if r["target"] == thing and r["action"] == "lift"]
        assert [r["tried"] for r in rows] == [False]
        assert not any("cup" in text for text in scan_room.examples(store.cell(record), limit=None))      # taller than anything pushed so far
