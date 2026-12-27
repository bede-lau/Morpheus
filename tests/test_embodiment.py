"""Training checks use small native MuJoCo models, no GPU or downloads."""

import json
import sys

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training import embodiment as e


def arm(kind="slide", actuator='<motor joint="axis" ctrlrange="-.25 .25"/>'):
    return f"""<mujoco><worldbody><body><joint type="{kind}" name="axis"/>
        <geom type="sphere" size=".1" mass=".3"/></body></worldbody>
        <actuator>{actuator}</actuator></mujoco>"""


def test_full_catalog_has_no_invented_physics(tmp_path):
    rows = e.audit(tmp_path)
    assert len(rows) == len({r["id"] for r in rows}) == 94
    assert all(
        r["status"] == "blocked" and "MJCF" in r["reason"] and not r["joints"]
        for r in rows
    )
    assert {r["task"] for r in rows} == {None, "pick-place", "go2", "g1", "stretch"}


@pytest.mark.parametrize("kind, unit", [("slide", "m"), ("hinge", "rad")])
def test_cem_learns_disjoint_native_targets_and_beats_zero_policy(tmp_path, kind, unit):
    path = tmp_path / "robot.xml"
    path.write_text(arm(kind))
    result = e.train(path, "axis")
    assert result["status"] == "verified"
    assert result["axis"]["unit"] == unit
    assert result["history"][-1] > result["history"][0]
    assert len(result["tests"]) == 6 and all(row["passed"] for row in result["tests"])
    assert not any(row["passed"] for row in result["baseline"])
    assert set(e.HELD_OUT).isdisjoint([*e.VALIDATION, 0.55, 0.95])
    assert json.loads(json.dumps(result, allow_nan=False)) == e.train(path)
    with pytest.raises(ValueError, match="motion"):
        e.train(path, "missing")


@given(st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False))
def test_bounded_commands_and_independent_resets(value):
    b = e.Bench(e.mj.MjModel.from_xml_string(arm()))
    first = b.measure(0, 0, (value, -value))
    assert abs(b.d.ctrl[0]) <= 0.25
    quiet, speed = b.measure(0, 0, (0.0, 0.0))
    assert not quiet.any() and speed == 0
    second = b.measure(0, 0, (value, -value))
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_sensor_and_locked_actuator_do_not_receive_fabricated_pass(tmp_path):
    path = tmp_path / "robot.xml"
    path.write_text(arm(actuator=""))
    with pytest.raises(ValueError, match="Passive"):
        e.train(path)
    path.write_text(arm(actuator='<motor gear="0" joint="axis" ctrlrange="-.25 .25"/>'))
    with pytest.raises(ValueError, match="motion"):
        e.train(path)


def test_replay_checks_policy_and_model_compatibility(tmp_path):
    path = tmp_path / "robot.xml"
    path.write_text(arm())
    policy = json.loads(json.dumps(e.train(path)))
    assert e.replay(path, policy, e.HELD_OUT[0]) == policy["tests"][0]
    with pytest.raises(ValueError, match="parameters"):
        e.replay(path, {**policy, "gains": [float("nan"), 1]}, 0.7)
    with pytest.raises(ValueError, match="fraction"):
        e.replay(path, policy, 0.4)
    with pytest.raises(ValueError, match="verified"):
        e.replay(path, {**policy, "status": "failed"}, 0.75)
    path.write_text(arm().replace('mass=".3"', 'mass=".31"'))
    with pytest.raises(ValueError, match="response differs"):
        e.replay(path, policy, 0.75)


def test_import_custom_mjcf_and_bad_catalog_id(monkeypatch, tmp_path):
    source = tmp_path / "arm.xml"
    report = tmp_path / "report.json"
    source.write_text(arm())
    monkeypatch.setattr(
        sys, "argv", ["bench", "import", str(source), "--output", str(report)]
    )
    e.main()
    data = json.loads(report.read_text())
    assert data["models"][0]["id"] == "custom"
    assert data["models"][0]["status"] == "verified"
    monkeypatch.setattr(sys, "argv", ["bench", "train", "../untrusted"])
    with pytest.raises(SystemExit) as error:
        e.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "model",
    [
        "franka-emika-panda-hand",
        "bitcraze-crazyflie-2-cf2",
        "unitree-go2-go2",
        "trs-so-arm100-so-arm100",
    ],
)
def test_optional_source_models(model):
    if not e.model_path(e.MODELS[model]).is_file():
        pytest.skip(
            "Install the corresponding pinned Menagerie model to test its native physics"
        )
    result = next(e.sweep(model=model))
    assert result["status"] == "verified", result
