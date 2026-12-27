"""Acceptance checks for issue 34: a measured scan, its reviewed objects, and refusing to train on a room that is not ready."""
import copy
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from pipeline import calibrated_room as rooms, room_physics, room_scan

FOLDER = Path(__file__).parent / "fixtures/rooms"
NAMES = ("galley", "reading-room")


def draft(name):
    return json.loads((FOLDER / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def scans():
    return {name: room_scan.read(FOLDER / f"{name}.spz") for name in NAMES}


@pytest.fixture(params=NAMES)
def room(request, scans):
    return rooms.create(draft(request.param), scan=scans[request.param])


@pytest.fixture
def galley(scans):
    return rooms.create(draft("galley"), scan=scans["galley"])


def codes(report):
    return {p["code"] for p in report["problems"]}


# --- metric fit -------------------------------------------------------------------------------------------------------

def test_fit_recovers_the_true_scale_and_reports_its_error(room):
    truth = next(d["truth"] for d in map(draft, NAMES) if d["source"]["sha256"] == room["source"]["sha256"])
    fit = room["calibration"]
    assert fit["status"] == "measured"
    assert abs(fit["scale"] / truth["metresPerUnit"] - 1) < .005
    assert 0 < fit["residual"]["rmsM"] <= fit["residual"]["maxM"] < rooms.FIT_TOLERANCE_M
    assert len(fit["residual"]["perReferenceM"]) == len(fit["references"])
    assert 0 < fit["uncertainty"]["scaleRelative"] < .005
    assert fit["checkResult"]["passed"] and abs(fit["checkResult"]["errorM"]) <= fit["checkResult"]["toleranceM"]


def test_ready_rooms_pass_every_check(room, scans):
    scan = next(s for s in scans.values() if s.sha256 == room["source"]["sha256"])
    report = room_physics.check(room, scan)
    assert report["ready"], report["problems"]
    assert report["digest"] == room["digest"] == rooms.revision_digest(room)


def test_unknown_scale_is_refused(galley):
    unmeasured = draft("galley")
    unmeasured["calibration"] = {"base": unmeasured["calibration"]["base"]}
    report = room_physics.check(rooms.create(unmeasured))
    assert not report["ready"] and "unknown_scale" in codes(report)


def test_a_missing_or_reused_check_distance_is_refused():
    data = draft("galley")
    data["calibration"]["check"] = None
    assert "check_missing" in codes(room_physics.check(rooms.create(data)))
    data = draft("galley")
    data["calibration"]["check"] = copy.deepcopy(data["calibration"]["references"][0])
    with pytest.raises(ValueError, match="same"):
        rooms.create(data)


def test_a_bad_independent_distance_is_refused():
    data = draft("reading-room")
    data["calibration"]["check"]["metres"] *= 1.05
    report = room_physics.check(rooms.create(data))
    assert "check_failed" in codes(report)
    problem = next(p for p in report["problems"] if p["code"] == "check_failed")
    assert "Bookcase width" in problem["message"] and problem["fix"]


def test_a_check_distance_never_changes_the_fit():
    one, two = draft("galley"), draft("galley")
    two["calibration"]["check"]["metres"] *= 1.3
    assert rooms.create(one)["calibration"]["matrix"] == rooms.create(two)["calibration"]["matrix"]


def test_one_wrong_reference_is_refused():
    data = draft("galley")
    data["calibration"]["references"][1]["metres"] *= 1.08
    assert "poor_fit" in codes(room_physics.check(rooms.create(data)))


@pytest.mark.parametrize("change", ["matrix", "scale", "reference", "scan", "residual"])
def test_stale_transform_is_refused(galley, scans, change):
    fit = galley["calibration"]
    scan = scans["galley"]
    if change == "matrix":
        fit["matrix"][12] += .05
    elif change == "scale":
        fit["scale"] *= 1.01
    elif change == "reference":
        fit["references"][0]["metres"] += .01
    elif change == "residual":
        fit["residual"]["rmsM"] = 0.
    else:
        scan = scans["reading-room"]
    assert "stale_transform" in codes(room_physics.check(galley, scan))


def test_measuring_again_makes_older_shapes_stale(galley):
    again = copy.deepcopy(galley["calibration"])
    again["references"][0]["metres"] += .004
    moved = rooms.update(galley, calibration={k: again[k] for k in ("base", "references", "check")})
    assert moved["digest"] != galley["digest"]
    assert "stale_transform" in codes(room_physics.check(moved))


# --- collision geometry -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("missing", ["everything", "floor", "shape"])
def test_missing_collision_geometry_is_refused(missing):
    data = draft("galley")
    boxes = data["environment"]["colliders"]
    if missing == "everything":
        data["environment"]["colliders"] = []
    elif missing == "floor":
        data["environment"]["colliders"] = [b for b in boxes if b["role"] != "floor"]
    else:
        data["objects"][0]["shape"] = None
    assert "missing_collision" in codes(room_physics.check(rooms.create(data)))


def test_replaced_things_lose_their_old_static_shape(room):
    """The proposals wrapped a tall block around each small thing. Nothing of it may stay beside or above the new object."""
    model = room_physics.compile_scene(room)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert {r["action"] for r in room["removals"]} >= {"trimmed", "removed"}
    for item in room["objects"]:
        body = model.body("object_" + item["id"]).id
        half = np.array(item["dimensions"]) / 2
        for offset in ((half[0] + .02, 0), (-half[0] - .02, 0), (0, half[1] + .02), (0, -half[1] - .02)):
            hit = np.zeros(1, np.int32)
            start = np.array(item["position"]) + [*offset, .30]
            down = mj.mj_ray(model, data, start, np.array([0., 0, -1]), None, 1, body, hit)
            assert down == pytest.approx(.30 + half[2], abs=.002), (item["id"], offset, model.geom(int(hit[0])).name)


def test_a_leftover_duplicate_collider_is_refused(galley):
    box = next(b for b in galley["environment"]["colliders"] if b["id"] == "column_tin")
    galley["statics"] = [s for s in galley["statics"] if s["id"] != "column_tin"] + [copy.deepcopy(box)]
    report = room_physics.check(galley)
    assert "leftover_collider" in codes(report)
    assert any(p.get("object") == "tin" for p in report["problems"])


def test_a_real_thing_beside_the_site_is_kept(scans):
    """Cutting must not open a hole in something the scan really shows."""
    data = draft("galley")
    data["objects"][0]["replaces"]["size"][1] = .50       # a careless box that reaches into the bread bin
    data["objects"][0]["replaces"]["size"][0] = .30
    data["objects"][0]["replaces"]["position"][1] = 1.02
    cut = rooms.create(data, scan=scans["galley"])
    assert any(s["id"].startswith("bread_bin") for s in cut["statics"])


# --- physics before training --------------------------------------------------------------------------------------------

def test_penetration_is_refused_and_says_how_far(galley):
    item = galley["objects"][0]
    lowered = rooms.update(galley, objects=[dict(item, position=[*item["position"][:2], item["position"][2] - .012]), galley["objects"][1]])
    report = room_physics.check(lowered)
    problem = next(p for p in report["problems"] if p["code"] == "penetration")
    assert problem["object"] == "tin" and "12 mm" in problem["message"] and problem["fix"]


def test_unstable_or_missing_support_is_refused(galley):
    tin, tea = galley["objects"]
    floating = rooms.update(galley, objects=[dict(tin, position=[*tin["position"][:2], tin["position"][2] + .06]), tea])
    assert "unsupported" in codes(room_physics.check(floating))
    edge = rooms.update(galley, objects=[dict(tin, position=[tin["position"][0], .69, tin["position"][2]], replaces=None), tea])
    assert "unstable" in codes(room_physics.check(edge))


def test_unreviewed_estimates_are_refused(galley):
    tin, tea = galley["objects"]
    assert "inertia" in tin["estimates"] and "friction" in tin["estimates"]
    report = room_physics.check(rooms.update(galley, objects=[dict(tin, reviewed=False), tea]))
    assert "unreviewed" in codes(report)


def test_mujoco_gets_the_recorded_mass_inertia_friction_and_pose(room):
    model = room_physics.compile_scene(room)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for item in room["objects"]:
        body = model.body("object_" + item["id"])
        geom = model.geom("object_" + item["id"])
        assert body.mass[0] == pytest.approx(item["massKg"])
        assert sorted(body.inertia) == pytest.approx(sorted(item["inertia"]))
        assert geom.friction == pytest.approx(item["friction"])
        assert data.xpos[body.id] == pytest.approx(item["position"])


# --- one axis at a time, saved and opened again --------------------------------------------------------------------------

@pytest.mark.parametrize("axis", [0, 1, 2])
def test_one_edited_axis_leaves_everything_else_alone(room, axis):
    before = copy.deepcopy(room)
    target = room["objects"][1]
    size = round(target["dimensions"][axis] * 1.4, 4)
    after = rooms.normalise(json.loads(json.dumps(rooms.resize(room, target["id"], axis, size))))
    assert room == before
    changed = after["objects"][1]
    assert changed["dimensions"][axis] == size
    assert [v for i, v in enumerate(changed["dimensions"]) if i != axis] == [v for i, v in enumerate(target["dimensions"]) if i != axis]
    assert after["objects"][0] == room["objects"][0]
    for key in ("source", "calibration", "environment", "statics"):
        assert after[key] == room[key]
    assert {k for k in changed if changed[k] != target[k]} <= {"dimensions", "inertia", "position"}
    underside = lambda o: o["position"][2] - o["dimensions"][2] / 2
    assert underside(changed) == pytest.approx(underside(target), abs=1e-9)
    assert changed["position"][:2] == target["position"][:2]
    assert after["digest"] != room["digest"]
    model = room_physics.compile_scene(after)
    np.testing.assert_allclose(room_physics.collider_dimensions(model, target["id"]), changed["dimensions"], atol=rooms.DIMENSION_TOLERANCE_M)
    assert room_physics.check(after)["ready"], room_physics.check(after)["problems"]


def test_an_unequal_cylinder_keeps_both_diameters(room):
    target = next(o for o in room["objects"] if o["shape"] == "cylinder")
    oval = rooms.resize(room, target["id"], 0, .11)
    dimensions = room_physics.collider_dimensions(room_physics.compile_scene(oval), target["id"])
    np.testing.assert_allclose(dimensions, [.11, target["dimensions"][1], target["dimensions"][2]], atol=1e-6)


def test_digest_ignores_names_and_number_spelling_and_returns_after_undo(galley):
    renamed = dict(galley, name="Another name", revision=99)
    assert rooms.revision_digest(renamed) == galley["digest"]
    text = json.dumps(galley).replace("1.0,", "1,")
    assert rooms.revision_digest(json.loads(text)) == galley["digest"]
    size = galley["objects"][1]["dimensions"][0]
    there = rooms.resize(galley, "tea-box", 0, .09)
    assert rooms.resize(there, "tea-box", 0, size)["digest"] == galley["digest"]


def test_a_changed_digest_is_a_stale_revision(galley):
    edited = rooms.resize(galley, "tea-box", 0, .09)
    report = room_physics.check(edited, expected_digest=galley["digest"])
    assert "stale_revision" in codes(report)


# --- contact, and free motion -------------------------------------------------------------------------------------------

def test_contact_works_and_free_motion_meets_nothing(room):
    """A ball pushed sideways at an object must move it. The same ball swept beside every object must touch nothing."""
    for item in room["objects"]:
        push = room_physics.probe(room, item["id"], miss=False)
        clear = room_physics.probe(room, item["id"], miss=True)
        assert push["contacts"] > 0 and push["objectMovedM"] > .01, (item["id"], push)
        assert clear["contacts"] == 0 and clear["touched"] == [] and clear["objectMovedM"] < .001, (item["id"], clear)


# --- files people already have ------------------------------------------------------------------------------------------

def test_saved_replacements_from_before_still_convert():
    saved = json.loads((Path(__file__).parents[1] / "output/simready/scene.json").read_text())
    objects = rooms.objects_from_replacements(saved["replacements"])
    first, asset = saved["replacements"][0], saved["replacements"][0]["asset"]
    assert objects[0]["dimensions"] == pytest.approx([d * first["scale"] for d in asset["dimensions"]])
    assert objects[0]["reviewed"] is False and "massKg" in objects[0]["estimates"]
    own = dict(first, dimensions=[.2, .3, .1])
    assert rooms.objects_from_replacements([own])[0]["dimensions"] == [.2, .3, .1]
    assert rooms.objects_from_replacements([dict(first, scale=[1, 2, 3])])[0]["dimensions"] == pytest.approx([d * s for d, s in zip(asset["dimensions"], (1, 2, 3))])


@pytest.mark.parametrize("bad", [
    lambda d: d["objects"][0].update(dimensions=[.1, 0, .1]), lambda d: d["objects"][0].update(massKg=-1),
    lambda d: d["objects"][0].update(massKg=math.nan), lambda d: d["objects"][0].update(label="Tin 7!"),
    lambda d: d["objects"][1].update(label="tin"), lambda d: d["objects"][0].update(inertia=[1, 1, 9], estimates=[]),
    lambda d: d["calibration"]["base"].__setitem__(0, 2.), lambda d: d["calibration"]["references"][0].update(metres=0),
    lambda d: d["source"].update(sha256="abc"), lambda d: d["source"]["axes"].update(up="w"),
    lambda d: d["source"]["axes"].update(up="x"),
])
def test_nonsense_is_rejected_with_a_sentence(bad):
    data = draft("galley")
    bad(data)
    with pytest.raises(ValueError) as error:
        rooms.create(data)
    assert len(str(error.value)) > 12


def test_fixtures_are_the_generated_ones(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fixtures_script", Path(__file__).parents[1] / "scripts/make-room-fixtures.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for name in NAMES:
        script.make(name, tmp_path)
        new, old = room_scan.read(tmp_path / f"{name}.spz"), room_scan.read(FOLDER / f"{name}.spz")
        np.testing.assert_array_equal(new.points, old.points)
        assert (FOLDER / f"{name}.spz").stat().st_size < 400_000


def test_a_table_cut_into_pieces_is_still_one_surface():
    from pipeline.training import scan_room
    piece = lambda x0, x1, y0, y1, top: dict(role="obstacle", position=[(x0 + x1) / 2, (y0 + y1) / 2, top / 2], size=[x1 - x0, y1 - y0, top], quaternion=[1., 0., 0., 0.])
    pieces = [piece(0, .3, 0, 1, .5), piece(.3, .7, 0, .4, .5), piece(.3, .7, .4, 1, .5)]
    (joined,) = scan_room._joined(pieces, 0.)
    assert np.allclose(joined["size"][:2], [.7, 1.]) and np.isclose(joined["position"][2] + joined["size"][2] / 2, .5)
    # Saved edges differ in the last digit. That is not a gap.
    (joined,) = scan_room._joined([piece(0, .3, 0, 1, .5), piece(.300001, .7, 0, .4, .5), piece(.300001, .7, .400001, 1, .5)], 0.)
    assert np.allclose(joined["size"][:2], [.7, 1.], atol=1e-5)
    # A bigger, taller sofa beside the table is not part of it. A second table is a surface of its own.
    sofa, other = piece(-2, -1, 0, 2, .8), [piece(3, 3.5, 0, 1, .5), piece(3.5, 4, 0, 1, .5)]
    sizes = sorted(tuple(np.round(j["size"][:2], 6)) for j in scan_room._joined([sofa, *pieces, *other], 0.))
    assert sizes == [(.7, 1.), (1., 1.)]
    # A gap is never bridged, and one whole table needs no joining.
    (joined,) = scan_room._joined([pieces[0], piece(.4, .7, 0, 1, .5), piece(.7, .8, 0, 1, .5)], 0.)
    assert np.allclose(joined["size"][:2], [.4, 1.])
    assert not list(scan_room._joined(pieces[:1], 0.))


def test_cutting_out_an_object_leaves_no_step_in_a_table_made_of_pieces():
    piece = lambda ident, x0, x1, top: dict(id=ident, type="box", role="obstacle", position=[(x0 + x1) / 2, 0., top / 2], size=[x1 - x0, 1., top], quaternion=[1., 0., 0., 0.])
    site = dict(position=[.1, 0., .49], size=[.07, .07, .06], surfaceZ=.460)
    kept, removals = rooms.resolve_statics([piece("a", 0, .2, .518), piece("b", .2, .7, .457)], [dict(id="candle", replaces=site)], np.zeros((0, 3)))
    assert {round(c["position"][2] + c["size"][2] / 2, 6) for c in kept} == {.457}
    assert removals and not any(rooms.blocks_site(c, site) for c in kept)


def test_a_swapped_object_is_set_down_on_the_surface_the_scan_shows():
    rng = np.random.default_rng(64000003)
    table = np.c_[rng.uniform(-.35, .35, 4000), rng.uniform(-.5, .5, 4000), rng.normal(.46, .001, 4000)]
    thing = np.c_[rng.uniform(-.03, .03, 400), rng.uniform(-.03, .03, 400), rng.uniform(.46, .52, 400)]
    item = dict(position=[0., 0., .50], quaternion=[1., 0., 0., 0.], dimensions=[.08, .08, .125], replaces=dict(position=[0., 0., .50], size=[.09, .09, .12]))
    seated = rooms.seat(item, np.r_[table, thing])
    assert abs(seated["replaces"]["surfaceZ"] - .46) < .001 and abs(seated["position"][2] - .0625 - .46) < .001
    assert rooms.seat(item, thing) == item, "without a surface around it the object stays where the person put it"


def test_both_materials_count_in_every_contact_of_a_measured_object(room):
    model = room_physics.compile_scene(room)
    data = mj.MjData(model)
    for _ in range(100):
        mj.mj_step(model, data)
    grip = {"object_" + o["id"]: o["friction"][0] for o in room["objects"]} | {"env_" + s["id"]: s.get("friction", [.8])[0] for s in room["statics"]}
    assert data.ncon
    for contact in data.contact:
        a, b = (model.geom(int(g)).name for g in contact.geom)
        assert contact.friction[0] == pytest.approx(math.sqrt(grip[a] * grip[b]))


@pytest.mark.parametrize("shape,size", [("box", ".03 .03 .05"), ("cylinder", ".03 .05"), ("ellipsoid", ".03 .03 .05")])
@pytest.mark.parametrize("grip", (.3, .9))
def test_two_fingers_hold_an_object_just_above_the_grip_it_needs_and_drop_it_just_below(shape, size, grip):
    """With the cone settings of the manipulation bench, the shared grip is what decides, not the finger's alone."""
    import mujoco as mj
    from xml.etree import ElementTree as ET
    from pipeline import room_physics

    def sinks(share):
        finger = f'<geom name="{{}}_pad" type="box" size=".02 .01 .02" mass=".05" friction="1.6 .008 .001"/>'
        root = ET.fromstring(f'''<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
            <default><geom condim="4" solref=".008 1"/></default><worldbody>
            <body pos="0 -.045 1"><joint name="l" type="slide" axis="0 1 0" damping="5"/>{finger.format("left")}</body>
            <body pos="0 .045 1"><joint name="r" type="slide" axis="0 -1 0" damping="5"/>{finger.format("right")}</body>
            <body name="o" pos="0 0 1"><freejoint/><geom name="prop_0_0" type="{shape}" size="{size}" mass=".2" friction="{grip} .005 .0001"/></body>
            </worldbody><actuator><motor joint="l"/><motor joint="r"/></actuator></mujoco>''')
        room_physics.share_grip(root)
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mj.MjData(model)
        data.ctrl[:] = share * .2 * 9.81 / (2 * (1.6 * grip) ** .5)
        model.opt.gravity[2] = 0
        mj.mj_step(model, data, 400)
        model.opt.gravity[2], start = -9.81, data.body("o").xpos[2]
        mj.mj_step(model, data, 500)
        return start - data.body("o").xpos[2]
    assert sinks(1.05) < .005 and sinks(.95) > .05
