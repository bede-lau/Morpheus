"""Property tests for saved kitchen manipulation skills.

They use the real engine: skills are saved once under a temporary folder and
evaluated in MuJoCo on randomised object and scene seeds. The independent checks
are the ones the browser harness and the audit script use, loaded from the
harness so all three verify one way. Nothing here skips when a skill cannot be
built or does not pass; that is a failure.

  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" -m pytest tests/test_manipulation_properties.py
"""
import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.training import kitchen_manipulation as manipulation  # noqa: E402
from pipeline.training import kitchen_manipulation_physics as physics  # noqa: E402

_spec = importlib.util.spec_from_file_location("manipulation_browser", ROOT / "scripts" / "manipulation-browser.py")
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
check, mode_of = harness.check, harness.mode_of

TASKS = manipulation.TASKS
RUN = dict(deadline=None, suppress_health_check=[HealthCheck.too_slow])
u32 = st.integers(min_value=0, max_value=2**32 - 1)
EVIDENCE_NUMBERS = ("door_angle_max_deg", "door_angle_final_deg", "handle_contact_s", "lift_height_max",
                    "lift_sustained_s", "bilateral_contact_s", "unsupported_s")


SKILLS, NOMINAL = {}, {}


@pytest.fixture(scope="session", autouse=True)
def _share(skills, nominal):
    """Expose the session records to the Hypothesis tests without passing them as arguments."""


@pytest.fixture(scope="session")
def skills(tmp_path_factory):
    """Real skills, discovered fresh from the engine and saved once under a temporary folder.

    The user's library is not read: the suite stands on what the current engine can learn."""
    library = tmp_path_factory.mktemp("manipulation-skills") / manipulation.LIBRARY_NAME
    built = {}
    for task in TASKS:
        skill = manipulation.discover(task)
        assert skill["status"] == "passed", ("Could not discover a skill for", task, skill.get("reason"))
        manipulation.save_skill(library, skill)
        loaded = manipulation.load_skill(library, task)
        assert loaded is not None and loaded["goals"] == skill["goals"], task
        built[task] = loaded
    SKILLS.update(built)
    return built


@pytest.fixture(scope="session")
def nominal(skills):
    """The frozen evaluation of each skill on the scene it was learned in."""
    NOMINAL.update({task: manipulation.evaluate(skill, record=True) for task, skill in skills.items()})
    return NOMINAL


def evaluate(skill, seed, object_seed):
    return manipulation.evaluate(skill, seed=seed, object_seed=object_seed, record=True)


def evidence_bookkeeping(result):
    """Invariants of the reported numbers, whether the run passed or missed."""
    e = result["evidence"]
    values = [e[k] for k in EVIDENCE_NUMBERS]
    assert all(math.isfinite(v) and v >= 0 for v in values), values
    assert e["door_angle_final_deg"] <= e["door_angle_max_deg"] + 1e-9, e
    for side in ("left", "right"):
        low, mean = e["finger_force"][side]["min"], e["finger_force"][side]["mean"]
        assert 0 <= low <= mean + 1e-6, (side, low, mean)
    # Time held with two fingers, or off support, cannot exceed time with any qualifying contact.
    assert e["lift_sustained_s"] <= e["bilateral_contact_s"] + 1e-6, e
    assert e["lift_sustained_s"] <= e["unsupported_s"] + 1e-6, e
    # Samples sit on the 20 Hz grid; the last one is the terminal frame, with progress exactly 1.
    frames = result["frames"]
    times = [f["time"] for f in frames]
    assert all(t == pytest.approx(i * .05, abs=1e-3) for i, t in enumerate(times[:-1])), times[:4]
    assert 0 < times[-1] - times[-2] <= .05 + 1e-3, times[-2:]
    assert frames[-1]["progress"] == 1.0 and all(f["progress"] < 1 for f in frames[:-1])


def forged(result, **changes):
    """A deep copy of a record's evidence and frames, with evidence fields replaced."""
    copy = json.loads(json.dumps(dict(evidence=result["evidence"], frames=result["frames"])))
    copy["evidence"].update(changes)
    return copy["evidence"], copy["frames"]


@settings(max_examples=25, **RUN)
@given(seed=u32, object_seed=u32)
def test_success_also_satisfies_the_independent_checks(seed, object_seed):
    """Whenever the engine reports success on fresh seeds, evidence and frames must prove it."""
    for task, skill in SKILLS.items():
        result = evaluate(skill, seed, object_seed)
        evidence_bookkeeping(result)
        if result["success"]:
            check(skill["goals"], result["evidence"], result["frames"], mode_of(task, "auto"))


@settings(max_examples=25, **RUN)
@given(seed=u32, object_seed=u32)
def test_evidence_bookkeeping_holds_for_every_run(seed, object_seed):
    """Passed or missed, the reported numbers obey the physical bookkeeping."""
    for skill in SKILLS.values():
        evidence_bookkeeping(evaluate(skill, seed, object_seed))


@settings(max_examples=6, **RUN)
@given(seed=u32, object_seed=u32)
def test_frozen_evaluation_is_deterministic(seed, object_seed):
    """The same program on the same seeds gives the same record twice."""
    for skill in SKILLS.values():
        first, second = evaluate(skill, seed, object_seed), evaluate(skill, seed, object_seed)
        assert first["success"] == second["success"] and first["steps"] == second["steps"]
        assert json.dumps(first["evidence"], sort_keys=True) == json.dumps(second["evidence"], sort_keys=True)
        assert len(first["frames"]) == len(second["frames"])
        assert first["frames"][-1]["bowl"] == second["frames"][-1]["bowl"]


@settings(max_examples=25, **RUN)
@given(object_seed=u32, other=u32)
def test_object_seed_sets_the_object_and_nothing_else(object_seed, other):
    """The object seed decides the unfamiliar object; the scene seed decides the hinge."""
    skill = next(s for s in SKILLS.values() if any(g["type"] == "lift" for g in s["goals"]))
    if other == object_seed:
        return
    a, b, c = evaluate(skill, 11, object_seed), evaluate(skill, 11, other), evaluate(skill, 12, object_seed)
    assert a["variation"]["object"] != b["variation"]["object"], "a different object seed gave the same object"
    assert a["variation"]["object"] == evaluate(skill, 11, object_seed)["variation"]["object"], "not repeatable"
    assert a["variation"]["hinge"] == b["variation"]["hinge"], "the object seed changed the hinge"
    assert c["variation"]["object"] == a["variation"]["object"], "the scene seed changed the object"


@pytest.mark.parametrize("task", TASKS)
def test_saved_skill_passes_its_own_nominal_scene(skills, nominal, task):
    """The saved program, frozen on the scene it was learned in, passes the engine and the checks."""
    result = NOMINAL[task]
    assert result["success"] and result["mode"] == "frozen", task
    evidence_bookkeeping(result)
    check(skills[task]["goals"], result["evidence"], result["frames"], mode_of(task, "auto"))


@settings(max_examples=30, **RUN)
@given(side=st.sampled_from(["left", "right"]), force=st.floats(0, .999, allow_nan=False))
def test_forged_finger_force_under_one_newton_is_rejected(side, force):
    """A lift with under a newton on either finger is not a hold, whatever else the evidence says."""
    task = next(t for t in TASKS if t.startswith("Pick up"))
    evidence, frames = forged(NOMINAL[task])
    evidence["finger_force"][side]["min"] = force
    assert evidence["finger_force"][side]["min"] < physics.PAD_FORCE
    with pytest.raises(AssertionError):
        check(manipulation.parse_task(task)[0], evidence, frames, "lift")


@settings(max_examples=30, **RUN)
@given(short=st.floats(0, .499, allow_nan=False))
def test_forged_hold_under_half_a_second_is_rejected(short):
    """The solver's own longest interval must cover the hold; anything under it is refused."""
    task = next(t for t in TASKS if t.startswith("Pick up"))
    evidence, frames = forged(NOMINAL[task], lift_sustained_s=short)
    with pytest.raises(AssertionError):
        check(manipulation.parse_task(task)[0], evidence, frames, "lift")


def test_solver_interval_of_0499_seconds_is_rejected(nominal):
    """Just under the half-second hold is refused on the evidence alone."""
    task = next(t for t in TASKS if t.startswith("Pick up"))
    with pytest.raises(AssertionError):
        check(manipulation.parse_task(task)[0], *forged(NOMINAL[task], lift_sustained_s=.499), "lift")


@settings(max_examples=40, **RUN)
@given(value=st.floats(0, .049999, allow_nan=False))
def test_forged_handle_contact_under_50ms_is_rejected(value):
    """The handle must be held for 50 ms as the engine requires; any shorter claim is refused."""
    task = next(t for t in TASKS if t == "Open the cupboard")
    evidence, frames = forged(NOMINAL[task], handle_contact_s=value)
    with pytest.raises(AssertionError):
        check(manipulation.parse_task(task)[0], evidence, frames, "open")


def test_handle_contact_floor_is_exactly_50ms():
    """The floor is 0.05 s: anything under it is refused, 0.05 s and above are taken."""
    task = next(t for t in TASKS if t == "Open the cupboard")
    goals = manipulation.parse_task(task)[0]
    for value in (0., .001, .025, .049, .0499999):
        with pytest.raises(AssertionError):
            check(goals, *forged(NOMINAL[task], handle_contact_s=value), "open")
    for value in (.05, .051, 1.):
        check(goals, *forged(NOMINAL[task], handle_contact_s=value), "open")


@settings(max_examples=30, **RUN)
@given(fraction=st.floats(0, .6, allow_nan=False))
def test_forged_lift_over_flat_frames_is_rejected(fraction):
    """Evidence of a lift over frames that show little or no rise is refused."""
    task = next(t for t in TASKS if t.startswith("Pick up"))
    evidence, frames = forged(NOMINAL[task])
    start = frames[0]["objects"][0]["pos"][2]
    for f in frames:
        for o in f["objects"]:
            o["pos"][2] = start + (o["pos"][2] - start) * fraction
    with pytest.raises(AssertionError):
        check(manipulation.parse_task(task)[0], evidence, frames, "lift")


@settings(max_examples=30, **RUN)
@given(below=st.floats(.5, .999, allow_nan=False), shut_again=st.booleans())
def test_forged_door_evidence_is_rejected(below, shut_again):
    """A door short of its goal angle, or closed again at the end, is refused."""
    task = next(t for t in TASKS if t == "Open the cupboard")
    goals = manipulation.parse_task(task)[0]
    minimum = next(g["min_angle_deg"] for g in goals if g["type"] == "open")
    changes = dict(door_angle_max_deg=minimum * below)
    if shut_again:
        changes["door_angle_final_deg"] = minimum * below
    with pytest.raises(AssertionError):
        check(goals, *forged(NOMINAL[task], **changes), "open")


def test_success_flag_does_not_outweigh_broken_frames(nominal):
    """The same evidence over frames that repeat a time, or drop the terminal frame, is refused."""
    task = next(t for t in TASKS if t == "Open the cupboard and pick up the unfamiliar object inside")
    goals, evidence = manipulation.parse_task(task)[0], NOMINAL[task]["evidence"]
    repeated = json.loads(json.dumps(NOMINAL[task]["frames"]))
    repeated[1]["time"] = repeated[0]["time"]
    with pytest.raises(AssertionError):
        check(goals, evidence, repeated, "both")
    with pytest.raises(AssertionError):
        check(goals, evidence, repeated[:-1] + [dict(repeated[-1], time=repeated[-1]["time"] + .05, door=dict(repeated[-1]["door"], angle=0.))], "both")


def test_parse_task_is_canonical():
    """Task text normalises to one goal list; order, case and punctuation do not matter."""
    combined = manipulation.parse_task("Open the cupboard and pick up the unfamiliar object inside")
    for text in ("open the cupboard and pick up the unfamiliar object inside",
                 "Open the cupboard  and pick up the unfamiliar object inside.",
                 "pick up the unfamiliar object inside and open the cupboard"):
        assert manipulation.parse_task(text)[0] == combined[0], text
    lift = dict(type="lift", object="unfamiliar", min_height=physics.HEIGHT, hold_s=physics.HOLD, bilateral=True, unsupported=True)
    assert manipulation.parse_task("Pick up unfamiliar object 314") == ([lift], 314)
    assert manipulation.parse_task("Open the cupboard to 55 degrees")[0] == [dict(type="open", joint="cupboard_hinge", min_angle_deg=55.)]
    for bad in ("open the cupboard to 19 degrees", "open the cupboard to 81 degrees", "pick up the unfamiliar object inside",
                "open the cupboard and open the cupboard", "pick up the cup", "", "x" * 501, "open the cupboardé"):
        with pytest.raises(ValueError):
            manipulation.parse_task(bad)
    # Not manipulation tasks at all: None, so another handler may take them.
    for other in ("push the puck into the bin", "shut the cupboard", "close the cupboard and pick up the cup"):
        assert manipulation.parse_task(other) is None, other
