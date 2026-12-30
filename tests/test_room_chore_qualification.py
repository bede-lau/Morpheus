"""The chore qualification harness: its truth grader, its probe and its smoke run."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

import mujoco as mj
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
H = runpy.run_path(str(ROOT / "scripts/qualify-room-chore.py"))
AREAS = dict(sink=[[.5, 0.], [.1, .1]], table=[[-.5, 0.], [.12, .12]])


def chore(order=("blue mug", "sponge")):
    """A good run: the mug to the sink, then the sponge to the table."""
    at = {"blue mug": [0., 0., .9], "sponge": [0., .3, .9], "soap": [0., -.3, .9]}
    samples = []

    def keep(moving=None, hand=False, rest=True, n=1):
        for _ in range(n):
            objects = {k: dict(pos=list(v), tilt=0., hand=k == moving and hand, rest=k != moving or rest)
                       for k, v in at.items()}
            if objects["sponge"]["rest"] and at["sponge"][0] == -.5:
                objects["sponge"].update(on_table=True, table_top=.88, half_height=.02)
            samples.append(dict(t=len(samples) * .1, objects=objects))

    keep(n=3)
    goals = {"blue mug": [.34, 0., .9], "sponge": [-.5, 0., .9]}
    for name, goal in ((n, goals[n]) for n in order):
        keep(name, hand=True)
        at[name][2] = 1.0
        keep(name, hand=True, rest=False)
        at[name][:2] = goal[:2]
        keep(name, hand=True, rest=False)
        at[name][2] = goal[2]
        keep(name, hand=True)
        keep(n=2)
    keep(n=15)
    return dict(areas=AREAS, samples=samples)


def spoil(change):
    trace = chore()
    change(trace["samples"])
    return H["grade"](trace)


def every(samples, name, **values):
    for s in samples:
        s["objects"][name].update(values)


def test_a_complete_chore_passes():
    assert H["grade"](chore()) == []


def test_nothing_recorded_never_passes():
    assert H["grade"](dict(areas=AREAS, samples=[])) == ["no_motion_recorded"]
    assert H["grade"](dict(chore(), areas={}))[0].startswith("no_truth_for")


def test_sliding_without_a_lift_is_not_a_carry():
    def flat(samples):
        for s in samples:
            s["objects"]["blue mug"]["pos"][2] = .9

    assert "blue mug:not_grasped_and_lifted" in spoil(flat)


@pytest.mark.parametrize("samples_in_the_air,failures", [(1, []), (3, ["blue mug:left_the_hand_in_the_air"])])
def test_only_a_flicker_of_contact_is_forgiven(samples_in_the_air, failures):
    def let_go(samples):
        for s in samples[5 : 5 + samples_in_the_air]:
            s["objects"]["blue mug"].update(hand=False, rest=False, pos=[.1, 0., 1.0])

    assert spoil(let_go) == failures


@pytest.mark.parametrize("values,failure", [(dict(hand=True), "not_released"), (dict(tilt=40.), "not_stable"),
                                             (dict(rest=False), "not_stable")])
def test_the_end_state_must_be_released_and_still(values, failure):
    assert f"sponge:{failure}" in spoil(lambda samples: samples[-1]["objects"]["sponge"].update(values))


@pytest.mark.parametrize("name,x,failure", [("blue mug", .5, "not_beside_sink"), ("blue mug", .1, "not_beside_sink"),
                                            ("sponge", -.7, "not_on_table")])
def test_the_goal_places_are_checked(name, x, failure):
    def move(samples):
        for s in samples[-12:]:
            s["objects"][name]["pos"][0] = x

    assert f"{name}:{failure}" in spoil(move)


def test_the_order_is_checked():
    assert H["grade"](chore(("sponge", "blue mug"))) == ["wrong_order"]


def test_lowered_mug_must_be_released_before_the_sponge_pickup():
    def overlap(samples):
        for sample in samples[6:12]:
            sample["objects"]["blue mug"].update(pos=[.34, 0., .93], hand=True, rest=False)
    assert "wrong_order" in spoil(overlap)


@pytest.mark.parametrize("change", [dict(on_table=False), dict(pos=[-.5, 0., .03])])
def test_sponge_needs_table_contact_at_the_correct_height(change):
    def misplaced(samples):
        for sample in samples[-12:]:
            sample["objects"]["sponge"].update(change)
    assert "sponge:not_on_table" in spoil(misplaced)


def test_every_start_has_to_pass():
    good = chore()["samples"]
    bad = chore(("sponge", "blue mug"))["samples"]
    def judge(episodes):
        return H["judge"](dict(areas=AREAS, episodes=episodes))
    assert judge([good] * 4) == []
    assert judge([good] * 3) == ["only_3_of_4_starts"]
    assert judge([good, bad, good, good]) == ["start1:wrong_order"]
    assert judge([]) == ["no_motion_recorded"]


@pytest.mark.parametrize("values", [dict(hand=True), dict(pos=[0., -.27, .9])])
def test_a_distractor_must_be_left_alone(values):
    assert "soap:disturbed" in spoil(lambda samples: samples[5]["objects"]["soap"].update(values))


def test_the_mug_is_preserved_after_its_release():
    def bump(samples):
        for s in samples[-8:]:
            s["objects"]["blue mug"]["pos"][1] = .05

    assert "blue mug:disturbed_after_release" in spoil(bump)


def test_probe_and_grader_agree_on_a_real_physics_carry():
    """A welded mocap hand stands in for the robot, so contacts and motion come from MuJoCo itself."""
    def body(name, x, y, mass):
        return (f'<body name="{name}" pos="{x} {y} .03"><freejoint/>'
                f'<geom type="box" size=".03 .03 .03" mass="{mass}"/></body>')

    model = mj.MjModel.from_xml_string(
        '<mujoco><option timestep=".002"/><worldbody><geom name="floor" type="plane" size="2 2 .1"/>'
        '<geom name="env_sink" type="box" pos=".5 0 .01" size=".1 .1 .01"/>'
        '<geom name="env_table" type="box" pos="-.5 0 .005" size=".12 .12 .005"/>'
        + body("prop_0", 0, 0, .17) + body("prop_1", 0, .3, .06) + body("prop_2", 0, -.3, .12)
        + '<body name="hand" mocap="true" pos="0 0 .5"><geom type="box" size=".02 .02 .005"/>'
        '</body><body name="motor" pos="2 2 2"><joint name="j"/><geom size=".01" mass=".1"/></body></worldbody>'
        '<equality><weld name="a" body1="hand" body2="prop_0" active="false"/>'
        '<weld name="b" body1="hand" body2="prop_1" active="false"/></equality><actuator><motor joint="j"/></actuator></mujoco>')
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    probe = H["Probe"](mj)
    hand = model.body("hand").mocapid[0]
    pad = model.geom_bodyid == model.body("hand").id

    def go(target, seconds):
        start = data.mocap_pos[hand].copy()
        steps = round(seconds / model.opt.timestep)
        for k in range(steps):
            data.mocap_pos[hand] = start + (k + 1) / steps * (target - start)
            mj.mj_step(model, data)

    try:
        probe.start()
        for weld, name, goal in ((0, "prop_0", (.34, 0., .03)), (1, "prop_1", (-.5, 0., .04))):
            at = data.body(name).xpos.copy()
            model.geom_contype[pad] = model.geom_conaffinity[pad] = 0
            data.mocap_pos[hand] = at + (0, 0, .032)
            data.eq_active[weld] = 1
            model.eq_data[weld, 3:10] = (0, 0, -.032, 1, 0, 0, 0)
            model.geom_contype[pad] = model.geom_conaffinity[pad] = 1
            go(at + (0, 0, .2), .6)
            go(np.add(goal, (0, 0, .2)), 1.)
            go(np.add(goal, (0, 0, .032)), 1.)
            data.eq_active[weld] = 0
            model.geom_contype[pad] = model.geom_conaffinity[pad] = 0
            go(np.add(goal, (0, 0, .3)), .5)
        go(data.mocap_pos[hand].copy(), 1.5)
    finally:
        probe.close()
    assert probe.areas["sink"] == [[.5, 0.], [.1, .1]]
    assert len(probe.episodes) == 1
    assert H["grade"](dict(areas=probe.areas, samples=probe.episodes[0])) == []
    assert mj.mj_step is probe.real


@pytest.mark.parametrize("status,message,steps,robot,verdict", [
    (400, "I could not read that as a list of moves.", 0, "g1", "unsupported"),
    (400, "I could not read that as a list of moves.", 0, "go2", "inconclusive"),
    (400, "In your own room only the Unitree G1 can do this.", 0, "go2", "passed"),
    (400, "In your own room only the Unitree G1 can do this.", 0, "so101", "unsupported"),
    (400, "The robot model is not installed on this computer.", 0, "g1", "error"),
    (400, "The blue mug is a plain shape, so the camera cannot tell what it is.", 0, "g1", "failed"),
    (500, "I could not read that", 0, "g1", "error"),
    (400, "In your own room only the Unitree G1 can do this.", 3, "go2", "failed"),
])
def test_refusals_are_classified(status, message, steps, robot, verdict):
    assert H["classify"](status, message, steps, robot=robot)[0] == verdict


@pytest.fixture(scope="module")
def measured_places(tmp_path_factory):
    if not (ROOT / ".morpheus/assets/g1/robot/g1_12dof.xml").is_file():
        pytest.skip("needs the G1 simulation model")
    from pipeline.training.room_service import RoomStore
    from pipeline.training.room_manipulation import workplace

    folder = tmp_path_factory.mktemp("chore")
    runpy.run_path(str(H["FIXTURES"] / "make.py"))["build"](folder)
    store = RoomStore(folder / "rooms")
    (store.folder / "scans").mkdir(parents=True, exist_ok=True)
    places = {}
    for name in H["ROOMS"]:
        scan = folder / f"{name}.spz"
        store.add_scan(scan, scan.name)
        saved = store.create(json.loads((folder / f"{name}.json").read_text()))
        record, area = store.ready_cell(saved["id"], saved["digest"])
        places[name] = workplace(record, area=area)
    return places


@pytest.mark.parametrize("room", H["ROOMS"])
@pytest.mark.parametrize("fault,code", [
    ("black_rgb", "blind"), ("no_depth", "blind"), ("half_nan_depth", "invalid_observation"),
    ("future_time", "stale_observation"), ("stale", "stale_observation"),
])
def test_chore_stops_before_motion_with_bad_camera(tmp_path, measured_places, room, fault, code):
    from pipeline.training import task_sequence
    from pipeline.training.task_world import SimulatedWorld
    from pipeline.training.vision_hooks import FAULTS

    place = measured_places[room]
    frames = []

    def corrupt(frame):
        if fault == "stale":
            frames.append(frame)
            return frames[0]
        return FAULTS[fault](frame, frame)

    world = SimulatedWorld(place.items, station=place, hook=corrupt)
    result = task_sequence.start(H["PROMPT"], world, tmp_path / "run.json").go()
    assert result["status"] == "refused" and result["stop"]["code"] == code
    assert result["commands"] == world.commands == 0


def test_smoke_run_through_the_api_and_a_fresh_process(tmp_path):
    if not all((ROOT / ".morpheus/assets" / name).exists() for name in ("g1/robot", "siglip2", "manipulation")):
        pytest.skip("needs the G1 model and vision assets: pipeline.training.prepare and prepare_vision.py")
    done = subprocess.run([sys.executable, str(ROOT / "scripts/qualify-room-chore.py"), "--out", str(tmp_path / "run")],
                          capture_output=True, text=True, timeout=1500)
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads((tmp_path / "run/scores.json").read_text())
    cells = [c for p in report["phases"].values() for c in p["cells"]]
    # These hold whether or not the runtime learns the request: no harness error, and no motion on a refusal.
    assert not report["counts"]["error"], [c for c in cells if c["status"] == "error"]
    assert not any(c.get("physics_steps") for c in cells if c.get("http") in (400, 409))
    assert all(c["status"] == "passed" for c in cells if c["check"] == "stale_room_version")
    assert all(c["physics_steps"] for c in cells if c.get("http") == 202)      # the probe sees the runtime's physics
    assert all(c["status"] == "passed" for c in cells if c.get("robot") == "go2")
    assert all(p["readiness"][room]["ready"] for p in report["phases"].values() for room in H["ROOMS"])
