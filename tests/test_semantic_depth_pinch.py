from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pipeline.training import semantic_lift as lift, semantic_model, semantic_owl
from pipeline.training.semantic_pinch import depth_pinch
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Command, Observation


def narrow_cloud():
    return np.array(np.meshgrid(np.linspace(-.06, .06, 31), np.linspace(-.008, .008, 9),
                                np.linspace(.01, .05, 7))).reshape(3, -1).T


@settings(max_examples=20, deadline=None)
@given(angle=st.floats(-np.pi, np.pi), support=st.floats(-.3, .1))
def test_narrow_grasp_tracks_surface_orientation_and_support(angle, support):
    cloud = narrow_cloud()
    axis = np.array([np.cos(angle), np.sin(angle)])
    center = np.array([.61, -.04])
    cloud[:, :2] = cloud[:, :2] @ [axis, [-axis[1], axis[0]]] + center
    cloud[:, 2] += support
    x, y, z, yaw = depth_pinch(cloud, support)
    heading = np.array([np.cos(yaw), np.sin(yaw)])
    assert abs(heading @ axis) == pytest.approx(1)
    np.testing.assert_allclose([x, y] + .011 * heading, center, atol=1e-8)
    assert z == pytest.approx(support + .017)


def test_narrow_grasp_rejects_missing_edges_or_unsupported_contact():
    cloud = narrow_cloud()
    for invalid in (cloud[:20], cloud * [1, 0, 1], cloud[abs(cloud[:, 0]) > .021],
                    cloud + [0, 0, .07], cloud[cloud[:, 1] > .001]):
        assert depth_pinch(invalid, 0.) is None


@pytest.mark.parametrize("stop", [None, "budget", "blind", "grip_only", "frozen"])
def test_depth_pinch_requires_observed_failed_replay_and_respects_gates(monkeypatch, stop):
    model = SimpleNamespace(score=None, embed=None)
    monkeypatch.setattr(semantic_model, "load", lambda: model)
    monkeypatch.setattr(semantic_owl, "load", lambda: model)
    monkeypatch.setattr(lift.semantic_scene, "scene", lambda *a, **k: [{"category": "fish"}])
    bench = SimpleNamespace(model=None, visuals=(), control_steps=lambda ticks: ticks)
    monkeypatch.setattr(lift, "ManipulationBench", lambda *a, **k: bench)
    monkeypatch.setattr(lift, "HeadCamera", lambda *a, **k: None)
    monkeypatch.setattr(lift, "_yaw_recoveries", lambda *_: ())
    monkeypatch.setattr(lift, "MAX_STEPS", 400 if stop == "budget" else 2000)
    monkeypatch.setattr(lift, "learn", lambda initial, *a, **k: ([], [initial.score]))
    estimate = Estimate(lift.LABEL, pos_base=(.55, .01, -.13), extent=(.12, .07, .06), state="tracked")
    depths = np.ones((2, 2))
    commands = (Command((.55, .01, -.13), .053), Command((.55, .01, -.03), .053))
    view = Observation(None, depths, {}, commands, (estimate,))
    cloud = np.column_stack([a.ravel() for a in np.meshgrid(
        np.linspace(.49, .61, 18), np.linspace(-.02, .04, 16), np.linspace(-.16, -.105, 16))])
    original = [("grip", "", 0., 0., 0., .053, 79)]
    if stop != "grip_only":
        original.append(("retreat", "", 0., 0., .1, .053, 116))
    calls = []

    def trial(bench, plan, *, capture_cloud, **kwargs):
        calls.append(plan)
        if not plan:
            capture_cloud((cloud, -.177))
        is_pinch = bool(plan and len(plan[0]) == 8)
        passed = is_pinch or stop == "frozen"
        camera = Observation(None, np.zeros_like(depths), {}, (), ()) if is_pinch and stop == "blind" else view
        return dict(success=passed and stop != "blind", score=float(passed), failure_code="lift_short",
                    reason=None, perception={"blind": is_pinch and stop == "blind"},
                    evidence={"selected_object": "prop_0"}), camera, []

    monkeypatch.setattr(lift, "_trial", trial)
    plan, result, _ = lift._run("fish", 0, program=original, reference=[1.], record=False, clock=lambda: 0.)
    assert calls[:1] == [original]
    if stop in (None, "blind"):
        assert calls == [original, [], plan]
        assert len(plan) == 6 and all(lift._valid_plan_action(action) for action in plan)
        assert result["success"] is (stop is None)
        if stop is None:
            assert result["grasp_recovery"] == "depth_pinch"
            assert result["evidence"]["identity_verified"] is True
    elif stop == "frozen":
        assert calls == [original]
        assert result["mode"] == "frozen"
    else:
        assert calls == [original, []]
        assert not result["success"]
