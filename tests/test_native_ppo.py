import json
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pipeline.training import native_ppo


class EvaluationTest(unittest.TestCase):
    def test_evaluation_caps_ticks_and_sanitizes_nonfinite_error(self):
        counter = 0

        class RunningTrial:
            status, reason, completed, error = "running", "", [], float("inf")

            def __init__(self, *_):
                self.ticks = 0

            def tick(self):
                self.ticks += 1

        def check():
            nonlocal counter
            counter += 1

        result = native_ppo._evaluate(RunningTrial, None, None, None, ("approach",), 8, 3, check)
        self.assertEqual(result, dict(seed=8, status="truncated", reason="", completed=0, ticks=3, error=None))
        self.assertEqual(counter, 4)
        json.dumps(result, allow_nan=False)

    def test_detects_outcome_progress_time_and_distance_regressions(self):
        passed = dict(status="passed", reason="", completed=2, ticks=80, error=.03)
        timeout = dict(status="failed", reason="Step timed out before stable completion.",
                       completed=1, ticks=1051, error=.20)
        self.assertTrue(native_ppo._regressed(passed, timeout))
        self.assertTrue(native_ppo._regressed(passed, dict(passed, ticks=81)))
        self.assertTrue(native_ppo._regressed(timeout, dict(timeout, completed=0, error=.10)))
        self.assertTrue(native_ppo._regressed(timeout, dict(timeout, error=.21)))
        self.assertTrue(native_ppo._regressed(timeout, dict(timeout, error=None)))
        self.assertTrue(native_ppo._regressed(timeout, dict(timeout, reason="The robot lost balance.", error=.10)))
        self.assertFalse(native_ppo._regressed(timeout, dict(timeout, error=.19)))
        self.assertFalse(native_ppo._regressed(passed, passed))


_HAS_PHYSICS = all(find_spec(name) is not None for name in ("mujoco", "numpy", "torch"))
if _HAS_PHYSICS:
    import mujoco as mj
    import numpy as np
    import torch

    from pipeline.training.learning import Program


class SyntheticWorld:
    room, prop = None, "bowl"

    def __init__(self, robot):
        self.robot = robot
        self.resets = self.physics_ticks = 0
        self.max_motion = 0.
        self.m = mj.MjModel.from_xml_string("""
            <mujoco>
              <option timestep=".002" gravity="0 0 0"/>
              <worldbody>
                <body name="base">
                  <joint name="x" type="slide" axis="1 0 0"/>
                  <joint name="y" type="slide" axis="0 1 0"/>
                  <joint name="yaw" type="hinge" axis="0 0 1" armature=".01"/>
                  <geom type="sphere" size=".03" mass=".1" contype="0" conaffinity="0"/>
                </body>
                <body name="target">
                  <joint name="tx" type="slide" axis="1 0 0" damping="1"/>
                  <joint name="ty" type="slide" axis="0 1 0" damping="1"/>
                  <geom type="sphere" size=".025" mass=".1"/>
                </body>
                <body pos="0 -.17 0">
                  <joint name="push" type="slide" axis="0 -1 0" damping="2"/>
                  <geom type="sphere" size=".035" mass=".1"/>
                </body>
              </worldbody>
              <actuator>
                <velocity joint="x" kv="10"/>
                <velocity joint="yaw" kv="1"/>
                <position joint="push" kp="100"/>
              </actuator>
            </mujoco>
        """)
        self.d = mj.MjData(self.m)
        self.object_id = self.m.body("target").id

    @property
    def obj(self):
        return self.d.xpos[self.object_id]

    def reset(self, distance, lateral, yaw):
        mj.mj_resetData(self.m, self.d)
        self.resets += 1
        self.episode_ticks = 0
        self.command = np.zeros(3)
        self.impulse = 0
        self.touched = False
        self.d.qpos[2] = yaw
        self.d.qpos[3:5] = (lateral, -distance) if self.robot == "stretch" else (distance, lateral)
        mj.mj_forward(self.m, self.d)
        self.start = self.obj[:2].copy()

    def step(self, speed=0., turn=0., extension=0., lateral=0.):
        self.d.ctrl[:] = [speed, turn, extension]
        for _ in range(10):
            mj.mj_step(self.m, self.d)
            self.touched |= self.d.ncon > 0
        self.episode_ticks += 1
        self.physics_ticks += 1
        motion = np.linalg.norm(self.obj[:2] - self.start) if self.robot == "stretch" else abs(self.d.qpos[0])
        self.max_motion = max(self.max_motion, motion)


@unittest.skipUnless(_HAS_PHYSICS, "MuJoCo, numpy and PyTorch are required for native rollouts")
class NativeRefineTest(unittest.TestCase):
    def make_case(self, robot, updates=1):
        arm = robot == "stretch"
        actor = torch.nn.Linear(3, 1 if arm else 2)
        with torch.no_grad():
            actor.weight.zero_()
            actor.bias[:] = torch.tensor([.85] if arm else [.65, 0.])
        program = Program(.29 if arm else .90, .6, .02, 8, updates, .001,
                          dict(progress=4., distance=-.2, effort=-.01, settled=.1))
        return SyntheticWorld(robot), actor, program, ("push6" if arm else "approach",)

    def test_real_trial_ppo_updates_for_all_robots(self):
        for robot in ("g1", "go2", "stretch"):
            with self.subTest(robot=robot):
                world, actor, program, steps = self.make_case(robot, updates=10_000)
                initial = {key: value.clone() for key, value in actor.state_dict().items()}
                with patch.object(native_ppo, "_ROLLOUT_TICKS", 128), patch.object(
                    native_ppo._PPO, "update", autospec=True, side_effect=native_ppo._PPO.update
                ) as update:
                    selected, metrics = native_ppo.refine(world, actor, program, steps, 3, lambda _: None, lambda: None)
                self.assertEqual(metrics["training_ticks"], 128 * native_ppo._MAX_UPDATES)
                self.assertEqual(update.call_count, native_ppo._MAX_UPDATES)
                self.assertGreater(metrics["samples"], 0)
                self.assertGreater(world.max_motion, .01)
                self.assertEqual(sum(world.d.warning.number), 0)
                self.assertEqual([row["seed"] for row in metrics["baseline"]],
                                 [row["seed"] for row in metrics["candidate"]])
                self.assertEqual(selected is actor, not metrics["accepted"])
                for key, value in actor.state_dict().items():
                    torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
                json.dumps(metrics, allow_nan=False)

    def test_rolls_back_a_worse_candidate(self):
        world, actor, program, steps = self.make_case("go2")
        # A constant drive command overshoots the goal without ever settling.
        with torch.no_grad():
            actor.weight[0, 0] = 4.
            actor.bias.zero_()

        def stop_moving(ppo, *_):
            with torch.no_grad():
                ppo.actor.weight.zero_()
                ppo.actor.bias.zero_()

        with patch.object(native_ppo, "_ROLLOUT_TICKS", 80), patch.object(native_ppo._PPO, "update", stop_moving):
            selected, metrics = native_ppo.refine(world, actor, program, steps, 5, lambda _: None, lambda: None)
        self.assertIs(selected, actor)
        self.assertEqual(metrics["reason"], "regressed")
        self.assertEqual([row["status"] for row in metrics["baseline"]], ["passed", "passed"])
        self.assertEqual([row["status"] for row in metrics["candidate"]], ["failed", "failed"])
        self.assertTrue(metrics["regressed_seeds"])

    def test_cancellation_during_training_restores_thread_setting(self):
        world, actor, program, steps = self.make_case("g1")
        previous = torch.get_num_threads()

        class Cancelled(Exception):
            pass

        def check():
            if world.resets > native_ppo._EVAL_TRIALS:
                self.assertEqual(torch.get_num_threads(), 1)
                if world.episode_ticks == 5:
                    raise Cancelled

        with self.assertRaises(Cancelled):
            native_ppo.refine(world, actor, program, steps, 1, lambda _: None, check)
        self.assertEqual(world.episode_ticks, 5)
        self.assertEqual(torch.get_num_threads(), previous)


if __name__ == "__main__":
    unittest.main()
