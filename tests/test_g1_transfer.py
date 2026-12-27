import json
import math
import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from pipeline.training import g1_transfer as rig
from pipeline.training.skill_search import maximize


TARGETS = (rig.OVEN, *product((2.31, 2.67), (2.76, 3.06)), (2.58, 2.84), (2.42, 3.02, .85))
OFFSETS = (*product((-.02, .02), repeat=2), (-.016, .008), (.009, -.017))


class G1TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.searches = {}
        for target in TARGETS:
            training = []

            def evaluate(params):
                result = rig.run(target, params)
                training.append(result)
                return result["score"]

            best, history = maximize(evaluate, rig.BOUNDS, seed=0, budget=24, initial=rig.INITIAL)
            cls.searches[target] = best, history, training
        cls.best, cls.history, cls.training = cls.searches[rig.OVEN]

    def assert_transfer(self, result):
        self.assertTrue(result["success"], result["metrics"])
        metrics = result["metrics"]
        for name in ("grasped", "lifted", "carried", "released", "resting"):
            self.assertTrue(metrics[name], metrics)
        self.assertGreater(metrics["peak_lift"], .09)
        self.assertGreaterEqual(metrics["stable_seconds"], .25)
        self.assertLessEqual(metrics["xy_error"], .045)
        self.assertLessEqual(metrics["z_error"], .009)
        self.assertGreaterEqual(metrics["upright"], math.cos(math.radians(8)))
        self.assertAlmostEqual(metrics["expected_center_z"], .88)
        self.assertAlmostEqual(metrics["final_center_z"], .88, delta=.009)
        self.assertTrue(metrics["carry_grip_sustained"])
        self.assertEqual(metrics["carry_force_threshold"], 2.)
        self.assertGreaterEqual(metrics["carry_min_force"], 2.)
        self.assertGreaterEqual(metrics["carry_mean_force"], metrics["carry_min_force"])
        self.assertLessEqual(metrics["carry_max_slip"], .008)
        self.assertLessEqual(metrics["carry_max_rotation_deg"], 8.)
        self.assertTrue(metrics["release_clear"])
        self.assertFalse(metrics["post_release_contact"])
        self.assertEqual(metrics["post_release_max_force"], 0.)
        self.assertTrue(math.isfinite(result["score"]))

    def test_bowl_and_gripper_are_physical(self):
        model = rig._build()
        bowl = model.body("bowl")
        cylinder = model.geom("bowl_geom")
        self.assertEqual(model.neq, 0)
        self.assertEqual(model.nmocap, 0)
        np.testing.assert_allclose(model.opt.gravity, [0., 0., -9.81])
        self.assertEqual(bowl.parentid[0], 0)
        self.assertEqual(bowl.jntnum[0], 1)
        self.assertEqual(model.joint("bowl_free").type[0], mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(cylinder.type[0], mj.mjtGeom.mjGEOM_CYLINDER)
        np.testing.assert_allclose(cylinder.size[:2], [.065, .03])
        self.assertAlmostEqual(bowl.mass[0], .2)
        self.assertGreater(cylinder.friction[0], 0.)
        np.testing.assert_allclose(model.qpos0[:3], [1.238, .472, .645])
        for name, z in (("counter", .615), ("receiver", .85)):
            geom = model.geom(name)
            self.assertAlmostEqual(geom.pos[2] + geom.size[2], z)
        for joint, actuator in (("left_jaw", "clamp_left"), ("right_jaw", "clamp_right")):
            jaw = model.joint(joint)
            servo = model.actuator(actuator)
            self.assertEqual(jaw.type[0], mj.mjtJoint.mjJNT_SLIDE)
            self.assertEqual(jaw.id, servo.trnid[0])
            self.assertTrue(servo.forcelimited[0])
            np.testing.assert_allclose(servo.forcerange, [-20., 20.])
        self.assertNotIn(model.joint("bowl_free").id, model.actuator_trnid[:, 0])

    def test_requires_the_attached_g1_and_keeps_its_articulation(self):
        root = ET.parse(rig._G1_XML).getroot()
        source = root.find("./worldbody/body[@name='pelvis']")
        model = rig._build()
        self.assertEqual(model.nmesh, 0)
        self.assertEqual(model.body("pelvis").parentid[0], model.body("robot_base").id)
        self.assertEqual(model.body("wrist").parentid[0], model.body("pelvis").id)
        self.assertEqual(model.body("pelvis").jntnum[0], 0)
        self.assertEqual(model.nu - len(rig._TOOL_JOINTS), 12)
        masses = []
        for body in source.iter("body"):
            compiled = model.body(body.get("name"))
            inertial = body.find("inertial")
            self.assertAlmostEqual(compiled.mass[0], float(inertial.get("mass")))
            np.testing.assert_allclose(compiled.inertia, np.fromstring(inertial.get("diaginertia"), sep=" "))
            masses.append(float(compiled.mass[0]))
            if body is not source:
                name = body.find("joint").get("name")
                joint, actuator = model.joint(name), model.actuator(name)
                self.assertEqual(joint.type[0], mj.mjtJoint.mjJNT_HINGE)
                self.assertEqual(actuator.trnid[0], joint.id)
                self.assertTrue(actuator.forcelimited[0])
        self.assertAlmostEqual(sum(masses), 32.1069)
        with patch.object(rig, "_G1_XML", rig._G1_XML.with_name("absent.xml")), self.assertRaisesRegex(
            FileNotFoundError, "Required Unitree G1 MJCF"
        ):
            rig.run(None, rig.INITIAL)

    def test_fixed_slab_and_target_validation(self):
        fixtures = []
        build = rig._build

        def capture():
            model = build()
            fixtures.append((model.geom_pos.copy(), model.geom_size.copy()))
            np.testing.assert_allclose(model.geom("receiver").pos[:2], [2.49, 2.91])
            return model

        with patch.object(rig, "_build", side_effect=capture):
            for target in (None, (2.31, 2.76), (2.67, 3.06, .85)):
                self.assertTrue(rig.run(target, rig.INITIAL, check=lambda: False)["metrics"]["cancelled"])
            for target in ((2.309, 2.91), (2.671, 2.91), (2.49, 2.759),
                           (2.49, 3.061), (2.49, 2.91, .88), (float("nan"), 2.91)):
                with self.subTest(target=target), self.assertRaises(ValueError):
                    rig.run(target, rig.INITIAL)
        self.assertEqual(len(fixtures), 3)
        for before, after in zip(fixtures, fixtures[1:]):
            np.testing.assert_array_equal(before[0], after[0])
            np.testing.assert_array_equal(before[1], after[1])

    def test_learns_from_failed_initial_within_24_trials(self):
        for target, (best, history, training) in self.searches.items():
            with self.subTest(target=target):
                self.assertEqual(len(history), 24)
                self.assertEqual(history[0]["params"], rig.INITIAL)
                self.assertFalse(training[0]["success"])
                winner = max(range(len(history)), key=lambda i: history[i]["score"])
                self.assertEqual(best, history[winner]["params"])
                self.assert_transfer(training[winner])
                self.assertEqual(training[winner]["frames"], [])
                json.dumps(history, allow_nan=False)

    def test_generalizes_without_reoptimization(self):
        self.__class__.held_out = []
        for target, (best, _, _) in self.searches.items():
            for offset in OFFSETS:
                with self.subTest(target=target, offset=offset):
                    result = rig.run(target, best, offset=offset)
                    self.held_out.append((target, offset, result))
                    self.assert_transfer(result)

    def test_open_gripper_negative_control(self):
        result = rig.run(None, dict(self.best, grip_stroke=0.))
        self.__class__.negative = result
        self.assertFalse(result["success"])
        self.assertFalse(result["metrics"]["grasped"])
        self.assertFalse(result["metrics"]["lifted"])
        self.assertFalse(result["metrics"]["carry_grip_sustained"])
        self.assertEqual(result["metrics"]["carry_min_force"], 0.)
        self.assertLess(result["metrics"]["peak_lift"], .01)
        self.assertLess(result["score"], max(row["score"] for row in self.history))

    def test_rejects_loss_of_grasp_and_regripping_after_release(self):
        _, phases = rig._schedule(rig._target(None), self.best["grip_stroke"],
                                  self.best["grasp_height"], self.best["clearance"])
        starts = {}
        time = 0.
        for phase, seconds, _ in phases:
            starts[phase] = time
            time += seconds
        real_step = mj.mj_step
        model = rig._build()
        jaws = [model.actuator(name).id for name in ("clamp_left", "clamp_right")]

        def override(start, duration, stroke):
            def step(model, data):
                if start <= data.time < start + duration:
                    data.ctrl[jaws] = stroke
                real_step(model, data)
            with patch.object(mj, "mj_step", step):
                return rig.run(None, self.best)

        dropped = override(starts["carry"] + .20, .25, 0.)
        self.assertFalse(dropped["success"])
        self.assertFalse(dropped["metrics"]["carry_grip_sustained"])
        self.assertEqual(dropped["metrics"]["carry_min_force"], 0.)
        regripped = override(starts["release"], .18, self.best["grip_stroke"])
        self.assertFalse(regripped["success"])
        self.assertTrue(regripped["metrics"]["carry_grip_sustained"])
        self.assertFalse(regripped["metrics"]["release_clear"])
        self.assertTrue(regripped["metrics"]["post_release_contact"])
        self.assertGreater(regripped["metrics"]["post_release_max_force"], 0.)

    def test_base_stays_in_aisle_without_kitchen_overlap(self):
        self.__class__.layouts = {}
        real_step = mj.mj_step
        model = rig._build()
        root = model.body("robot_base").id
        robot_geoms = [i for i in range(model.ngeom) if model.body_rootid[model.geom_bodyid[i]] == root]
        fixtures = [model.geom(name).id for name in ("floor", "counter", "oven_base", "receiver")]
        leg_geoms = [i for i in robot_geoms if model.body(model.geom_bodyid[i]).name in rig._G1_BODIES[1:]]
        half_x, half_y = model.geom("base_shell").size[:2]
        xadr, yadr = (model.joint(name).qposadr[0] for name in ("base_x", "base_y"))

        def verify_aisle(x, y):
            self.assertTrue(1.68 <= x - half_x and x + half_x <= 2.65 and y + half_y <= 2.45, (x, y))

        for target, (best, _, _) in self.searches.items():
            with self.subTest(target=target):
                shadow = None
                step = 0
                min_gap = .5

                def verify_geometry(model, data):
                    nonlocal min_gap
                    shadow.qpos[:] = data.qpos
                    mj.mj_kinematics(model, shadow)
                    for geom in leg_geoms:
                        pos = shadow.geom_xpos[geom]
                        axes = np.abs(shadow.geom_xmat[geom].reshape(3, 3))
                        size = model.geom_size[geom]
                        kind = model.geom_type[geom]
                        if kind == mj.mjtGeom.mjGEOM_BOX:
                            extent = axes @ size
                        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
                            extent = axes[:, 2] * size[1] + size[0]
                        else:
                            self.assertEqual(kind, mj.mjtGeom.mjGEOM_SPHERE)
                            extent = np.repeat(size[0], 3)
                        self.assertTrue(1.68 <= pos[0] - extent[0] and pos[0] + extent[0] <= 2.65, pos)
                        self.assertLessEqual(pos[1] + extent[1], 2.45)
                    for fixture in fixtures:
                        for geom in robot_geoms:
                            gap = mj.mj_geomDistance(model, shadow, geom, fixture, .5, None)
                            min_gap = min(min_gap, gap)
                            self.assertGreater(gap, 0., (step, geom, fixture))

                def guard(model, data):
                    nonlocal shadow, step
                    if shadow is None:
                        shadow = mj.MjData(model)
                        verify_geometry(model, data)
                    real_step(model, data)
                    step += 1
                    verify_aisle(data.qpos[xadr], data.qpos[yadr])
                    if step % rig._FRAME_STEPS == 0:
                        verify_geometry(model, data)

                with patch.object(mj, "mj_step", guard):
                    result = rig.run(target, best, offset=(.02, -.02), record=True)
                self.assert_transfer(result)
                pickup, placement, overall, yaw = [], [], [], []
                for frame in result["frames"]:
                    pelvis = frame["geoms"][0]
                    self.assertEqual(pelvis["mesh"], "pelvis")
                    x, y, _ = pelvis["pos"]
                    verify_aisle(x, y)
                    overall.append((x, y))
                    if frame["phase"] in ("approach", "grasp", "lift"):
                        pickup.append((x, y))
                    elif frame["phase"] in ("place", "unclamp", "release"):
                        placement.append((x, y))
                        palm = next(g for g in frame["geoms"] if g.get("name") == "tool_palm")
                        self.assertGreater(palm["pos"][1] - y, .30)
                        w, qx, qy, qz = pelvis["quat"]
                        yaw.append(math.degrees(math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))))
                self.layouts[target] = dict(pickup=pickup, placement=placement, overall=overall, yaw=yaw, gap=min_gap)

    def test_recording_and_only_actuator_commands_after_reset(self):
        previous = None
        real_step = mj.mj_step
        model = rig._build()
        bodies = [model.body(name).id for name in rig._G1_BODIES]
        knee = model.actuator("left_knee_joint").id
        shadow = mj.MjData(model)
        measured, effort = [], []
        step = 0

        def snapshot(data):
            shadow.qpos[:] = data.qpos
            mj.mj_kinematics(model, shadow)
            measured.append((shadow.xpos[bodies].copy(), shadow.xquat[bodies].copy()))

        def guard(model, data):
            nonlocal previous, step
            if previous is not None:
                np.testing.assert_array_equal(data.qpos, previous[0])
                np.testing.assert_array_equal(data.qvel, previous[1])
            else:
                snapshot(data)
            self.assertFalse(data.qfrc_applied.any())
            self.assertFalse(data.xfrc_applied.any())
            real_step(model, data)
            step += 1
            if step % rig._FRAME_STEPS == 0:
                snapshot(data)
                effort.append(abs(float(data.actuator_force[knee])))
            previous = data.qpos.copy(), data.qvel.copy()

        with patch.object(mj, "mj_step", guard):
            result = rig.run(None, self.best, offset=(.02, -.02), record=True)
        self.assert_transfer(result)
        frames = result["frames"]
        json.dumps(result, allow_nan=False)
        np.testing.assert_allclose(frames[0]["bowl"], [1.258, .452, .645])
        np.testing.assert_allclose(frames[0]["quat"], [1., 0., 0., 0.])
        np.testing.assert_allclose([f["time"] for f in frames], np.arange(len(frames)) / 20)
        self.assertEqual(set(f["phase"] for f in frames),
                         {"approach", "grasp", "lift", "carry", "place", "unclamp", "release", "retreat", "settle"})
        self.assertEqual(len(frames), len(measured))
        self.assertGreater(max(effort), .1)
        self.assertGreater(np.ptp([q[4, 2] for _, q in measured]), 1e-4)

        def sides(geom):
            direction = np.empty(3)
            mj.mju_rotVecQuat(direction, np.array([0., 0., geom["size"][1]]), np.array(geom["quat"]))
            return geom["pos"] - direction, geom["pos"] + direction

        gaps, lengths = [], []
        self.assertGreater(len(frames[0]["geoms"]), 10)
        for frame, (positions, rotations) in zip(frames, measured):
            self.assertEqual(set(frame), {"time", "phase", "bowl", "quat", "geoms"})
            meshes = [g for g in frame["geoms"] if g["type"] == "mesh"]
            tools = [g for g in frame["geoms"] if g["type"] != "mesh"]
            self.assertEqual(tuple(g["mesh"] for g in meshes), rig._G1_BODIES)
            np.testing.assert_allclose([g["pos"] for g in meshes], positions, atol=1e-12)
            np.testing.assert_allclose([g["quat"] for g in meshes], rotations, atol=1e-12)
            self.assertEqual(len(tools), 8)
            sleeve, inner = tools[-2:]
            shell_start, shell_end = sides(sleeve)
            inner_start, inner_end = sides(inner)
            palm_center = next(g["pos"] for g in tools if g["name"] == "tool_palm")
            gaps.append(float(np.linalg.norm(inner_end - palm_center)))
            socket = model.site("arm_socket").pos + positions[0]
            self.assertLess(np.linalg.norm(shell_start - socket), .002)
            self.assertLess(np.dot(inner_start - shell_end, shell_end - shell_start), 0.)
            lengths.append(float(np.linalg.norm(inner_end - shell_start)))
            for geom in tools:
                self.assertEqual(set(geom), {"type", "name", "pos", "quat", "size", "rgba"})
                self.assertIn(geom["type"], {"box", "capsule", "ellipsoid"})
                self.assertEqual(tuple(len(geom[key]) for key in ("pos", "quat", "size", "rgba")), (3, 4, 3, 4))
                self.assertAlmostEqual(float(np.linalg.norm(geom["quat"])), 1.)
        self.__class__.max_arm_gap = max(gaps)
        self.assertLess(self.max_arm_gap, .002)
        self.assertGreater(max(lengths) - min(lengths), .15)
        self.assertTrue(self.browser_checker().sustained_carry(frames, frames[0]["bowl"], frames[-1]["bowl"], .08))

    @staticmethod
    def browser_checker():
        path = Path(__file__).resolve().parents[1] / "scripts/g1-skill-browser.py"
        spec = spec_from_file_location("g1_skill_browser", path)
        module = module_from_spec(spec)
        pil = ModuleType("PIL")
        pil.Image = None
        sync_api = ModuleType("playwright.sync_api")
        sync_api.sync_playwright = None
        with patch.dict(sys.modules, {"PIL": pil, "playwright.sync_api": sync_api}):
            spec.loader.exec_module(module)
        return module

    def test_browser_accepts_a_precarry_peak_but_not_a_midway_spike(self):
        checker = self.browser_checker()
        start, end = [0., 0., .645], [1., 0., .88]
        frames = [dict(time=i / 20, bowl=[x, 0., z])
                  for i, (x, z) in enumerate([(0., .645), (0., 1.1), *[(i * .05, 1.) for i in range(1, 20)],
                                               (1., .88)])]
        self.assertEqual(max(frames, key=lambda f: f["bowl"][2])["bowl"][0], 0.)
        self.assertTrue(checker.sustained_carry(frames, start, end, .08))
        spike = [dict(f, bowl=[f["bowl"][0], 0., 1. if i == 10 else .645]) for i, f in enumerate(frames)]
        self.assertFalse(checker.sustained_carry(spike, start, end, .08))

    def test_cancellation_returns_partial_frames_or_propagates_exception(self):
        checks = iter((None, None, False))
        result = rig.run(None, self.best, record=True, check=lambda: next(checks))
        self.assertFalse(result["success"])
        self.assertTrue(result["metrics"]["cancelled"])
        self.assertEqual([frame["time"] for frame in result["frames"]], [0., .05, .1])
        self.assertTrue(math.isfinite(result["score"]))

        def abort():
            raise RuntimeError("stopped")

        with self.assertRaisesRegex(RuntimeError, "stopped"):
            rig.run(None, self.best, check=abort)


if __name__ == "__main__":
    unittest.main()
