"""Fairness and native SO-101 adapter tests, without any model or API downloads."""
import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

pytest.importorskip("torch")
pytest.importorskip("mujoco")
from pipeline.training import benchmark_rl as bench
from pipeline.training.prepare import ASSETS


@given(st.integers(min_value=1, max_value=64))
def test_balanced_panel(count):
    cases = bench.trials(count)
    assert len(set(cases)) == len(cases) == count * 4
    assert cases == bench.trials(count)
    for seed in {s for s, _ in cases}:
        assert seed != 7
        assert {c for s, c in cases if seed == s} == {"clean", "physical", "text", "combined"}


@given(st.integers(max_value=0))
def test_empty_panel_rejected(count):
    with pytest.raises(ValueError):
        bench.trials(count)


def test_validation_and_heldout_seeds_disjoint():
    arm = bench.so101_ppo
    seeds = list(range(arm.UPDATES * arm.BATCH)) + list(arm.PROBES) + list(arm.HOLDOUT)
    assert len(seeds) == len(set(seeds))


def test_selection_prioritizes_placement_before_lift_or_distance():
    placed = dict(placed=True, lifted=True, error=.02)
    lifted = dict(placed=False, lifted=True, error=.01)
    missed = dict(placed=False, lifted=False, error=0.)
    assert bench.arm_score([placed, missed]) > bench.arm_score([lifted, lifted])
    assert bench.arm_score([lifted]) > bench.arm_score([missed])


def native_env():
    pytest.importorskip("gymnasium")
    if not (ASSETS / "so101" / "so101.xml").exists():
        pytest.skip("Install SO-101 assets to exercise native dynamics.")
    return bench.arm_environment()


@settings(max_examples=10, deadline=None)
@given(st.lists(st.floats(-1., 1., width=32), min_size=3, max_size=3))
def test_adapter_preserves_native_physics_and_terminates_after_three_actions(actions):
    env = native_env()
    table = bench.so101_ppo.Table()
    for index in range(2):
        np.testing.assert_array_equal(env.reset()[0], table.reset(index))
        for phase, action in enumerate(actions):
            obs, reward, terminal, truncated, _ = env.step(np.array([action], np.float32))
            direct, score = table.step(phase, action)
            np.testing.assert_array_equal(obs, direct)
            assert math.isfinite(reward) and reward == score
            assert terminal == (phase == 2) and not truncated
        assert env.episodes == index + 1 and env.table.result() == table.result()
        with pytest.raises(RuntimeError):
            env.step(np.zeros(1, np.float32))


@pytest.mark.parametrize("action", [np.nan, np.inf, -1.01, 1.01])
def test_invalid_actions_never_advance_physics(action):
    env = native_env()
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.array([action], np.float32))
    assert env.table.d.time == 0. and env.phase == env.episodes == 0
