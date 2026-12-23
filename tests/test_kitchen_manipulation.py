import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.training import kitchen_manipulation as m
from pipeline.training.kitchen_manipulation_physics import ManipulationBench, X_FRONT, mj
from pipeline.training.vision_hooks import blackout


class KitchenManipulationTest(unittest.TestCase):
    def assert_blind_recording(self, plan, blackout_after, *, end, stationary):
        task = m.TASKS[1]
        goals,_ = m.parse_task(task)
        bench = ManipulationBench(goals,m.scene_variation(goals,0,96516))
        steps = 0
        states = {}
        step,forward = mj.mj_step,mj.mj_forward

        def count(model,data):
            nonlocal steps
            steps += 1
            step(model,data)

        def sample(model,data):
            forward(model,data)
            states[round(data.time,4)] = (data.geom_xpos[bench.obj].tolist(),data.xpos[bench.hand].tolist(),
                                          data.ctrl.tolist())

        with (patch.object(mj,"mj_step",side_effect=count), patch.object(mj,"mj_forward",side_effect=sample)):
            result,_ = m._camera_trial(bench,plan,phase="search",record=True,check=None,
                                       frame_hook=blackout(after_s=blackout_after))
        self.assertFalse(result["success"])
        self.assertEqual(result["failure_code"],"blind")
        self.assertTrue(result["perception"]["blind"])
        self.assertEqual(result["steps"],steps)
        self.assertAlmostEqual(steps*bench.dt,end)
        times = [frame["time"] for frame in result["frames"]]
        self.assertEqual(times[-1],end)
        self.assertLess(times[-2],times[-1])
        grid = [round(i*.05,4) for i in range(math.floor((end+1e-9)/.05)+1)]
        self.assertEqual(times,grid if end==grid[-1] else [*grid,end])
        self.assertEqual(max(states),end)
        for frame in result["frames"]:
            self.assertEqual(frame["objects"][0]["pos"],states[frame["time"]][0])
            self.assertAlmostEqual(frame["progress"],frame["time"]/end)
        evidence = result["evidence"]
        self.assertTrue(evidence["partial"])
        self.assertEqual(evidence["lift_terminal_hold_s"],0.)
        self.assertEqual(evidence["object_final_pos"],result["frames"][-1]["objects"][0]["pos"])
        if stationary:
            self.assertTrue(all(ctrl==states[0.][2] for _,_,ctrl in states.values()))
        else:
            self.assertNotEqual(states[end][2],states[0.][2])
            self.assertGreater(math.dist(states[end][1],states[0.][1]),.02)

    def test_blind_trial_reports_measured_partial_evidence_for_object_seed_96516(self):
        self.assert_blind_recording([],0.,end=.30,stationary=True)

    def test_blind_mid_motion_and_off_grid_terminal_preserve_actual_recording(self):
        for ticks,end in ((120,.45),(87,.435)):
            with self.subTest(ticks=ticks):
                self.assert_blind_recording([("retreat","",.12,0.,.06,0.,ticks)],.12,end=end,
                                            stationary=False)

    def assert_recording_evidence(self,result):
        first,*_,last = result["frames"]
        evidence = result["evidence"]
        if last["objects"]:
            self.assertEqual(last["objects"][0]["pos"],evidence["object_final_pos"])
            rest = first["objects"][0]["pos"][2]
            for frame in result["frames"]:
                self.assertGreaterEqual(evidence["lift_height_max"],frame["objects"][0]["pos"][2]-rest)
            self.assertGreaterEqual(evidence["lift_terminal_hold_s"]+1e-12,.56)
            self.assertGreaterEqual(m.lift_replay_span(result["frames"])+1e-12,.5)
        if "door" in last:
            self.assertEqual(math.degrees(last["door"]["angle"]),evidence["door_angle_final_deg"])

    def test_parser_and_independent_procedural_objects(self):
        goals, seed = m.parse_task("Open the cupboard to 55 degrees and pick up unfamiliar object 314 inside")
        self.assertEqual([g["type"] for g in goals],["open","lift"])
        self.assertEqual(goals[0]["min_angle_deg"],55)
        self.assertEqual(seed,314)
        self.assertEqual(m.scene_variation(goals,0,seed)["object"],m.scene_variation(goals,4,seed)["object"])
        self.assertNotEqual(m.scene_variation(goals,0,seed)["object"],m.scene_variation(goals,seed)["object"])
        for text in ("Open the cupboard to 81 degrees","Pick up unfamiliar object 4294967296",
                     "Pick up unfamiliar object inside","Open the cupboard and pour water"):
            with self.subTest(text=text),self.assertRaises(ValueError):
                m.parse_task(text)
        with self.assertRaises(ValueError):
            m.scene_variation(goals,0,variation={"object":{"pos":[1.3,.85]}})

    def test_panel_blocks_a_closed_door_grasp_and_panel_bumping_does_not_open(self):
        goals,_ = m.parse_task(m.TASKS[2])
        bench = ManipulationBench(goals,m.scene_variation(goals,0))
        result = m._simulate(bench,[("object",0.,0.,0.,0.,100),("object",0.,0.,0.,m.GRIP,70),
                                    ("object",0.,0.,.16,m.GRIP,120)])
        self.assertFalse(result["success"])
        self.assertGreater(result["observation"]["hand"][0],X_FRONT)
        self.assertLess(result["evidence"]["lift_height_max"],.02)
        self.assertEqual(result["evidence"]["handle_contact_s"],0)
        self.assertLess(result["evidence"]["door_angle_max_deg"],3.)

    def test_open_jaws_and_supported_object_cannot_pass_and_cancellation_fails_closed(self):
        goal,_ = m.parse_task(m.TASKS[1])
        scene = m.scene_variation(goal,0,314)
        bench = ManipulationBench(goal,scene)
        result = m._simulate(bench,[("object",0.,0.,0.,m.GRIP,120),("hand",0.,0.,0.,m.GRIP,120)])
        self.assertFalse(result["success"])
        self.assertEqual(result["evidence"]["lift_sustained_s"],0.)
        skill = m.discover(m.TASKS[1],object_seed=314,record=False,observation="state")
        self.assertEqual(skill["status"],"passed")
        plan = [(ref,x,y,z,0.,ticks) for ref,x,y,z,_,ticks in skill["segments"]]
        disarmed = m._simulate(bench,plan)
        self.assertFalse(disarmed["success"])
        self.assertEqual(disarmed["evidence"]["bilateral_contact_s"],0.)
        cancelled = m.discover(m.TASKS[1],check=lambda:False,observation="state")
        self.assertEqual(cancelled,dict(status="failed",reason="cancelled",frames=[]))

    def test_saved_program_resimulates_actuator_only_on_new_shape(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/m.LIBRARY_NAME
            skill = m.discover(m.TASKS[1],seed=0,record=False,observation="state")
            self.assertEqual(skill["status"],"passed")
            m.save_skill(path,skill)
            skill = m.load_skill(path,m.TASKS[1],observation="state")
            self.assertNotIn("frames",skill)
            previous = None
            step = mj.mj_step

            def guard(model,data):
                nonlocal previous
                if previous is not None:
                    np.testing.assert_array_equal(data.qpos,previous[0])
                    np.testing.assert_array_equal(data.qvel,previous[1])
                self.assertEqual((model.neq,model.nmocap,model.nmesh),(0,0,0))
                step(model,data)
                previous = data.qpos.copy(),data.qvel.copy()

            with patch.object(mj,"mj_step",side_effect=guard):
                result = m.evaluate(skill,seed=712,object_seed=314,record=True)
            self.assertTrue(result["success"],result["evidence"])
            self.assertEqual(result["mode"],"frozen")
            self.assertEqual(result["frames"][1]["time"],.05)
            self.assert_recording_evidence(result)
            self.assertTrue(any(g.get("name")=="left_pad" for g in result["frames"][-1]["geoms"]))
            evidence = result["evidence"]
            self.assertGreater(evidence["lift_height_max"],.08)
            self.assertGreaterEqual(evidence["lift_sustained_s"],.5)
            self.assertTrue(all(side["min"]>=1 for side in evidence["finger_force"].values()))
            entries = json.loads(path.read_text())
            next(iter(entries.values()))["provenance"]["schema"] = 1
            path.write_text(json.dumps(entries))
            self.assertIsNone(m.load_skill(path,m.TASKS[1],observation="state"))
            m.save_skill(path,skill)
            self.assertIsNotNone(m.load_skill(path,m.TASKS[1],observation="state"))

    def test_open_lift_and_custom_goals_across_seeds(self):
        for task in (m.TASKS[0],m.TASKS[1],"Open the cupboard to 55 degrees","Pick up unfamiliar object 314"):
            for seed in range(5):
                with self.subTest(task=task,seed=seed):
                    skill = m.discover(task,seed=seed,record=False,observation="state")
                    self.assertEqual(skill["status"],"passed",skill.get("evidence"))
                    held = m.revalidate(skill)
                    self.assertEqual(held["passed"],3,held)
                    self.assertEqual(held["as_is"]+held["replanned"],3)
                    result = m.evaluate(skill,record=True)
                    self.assert_recording_evidence(result)
                    if skill["goals"][0]["type"]=="open":
                        self.assertTrue(result["success"])
                        self.assertGreaterEqual(math.degrees(result["frames"][-1]["door"]["angle"]),
                                                skill["goals"][0]["min_angle_deg"])
                        self.assertGreaterEqual(result["open_hold"],.25)
                        self.assertGreater(result["evidence"]["handle_contact_s"],0.)
                        last = result["frames"][-1]
                        self.assertEqual(last["progress"],1.)
                        self.assertAlmostEqual(last["time"],result["steps"]*.005)
                        self.assertAlmostEqual(math.degrees(last["door"]["angle"]),
                                               result["evidence"]["door_angle_final_deg"])

    def test_combined_policy_uses_one_closed_scene_through_bilateral_lift(self):
        skill = m.discover(m.TASKS[2],seed=0,record=True,observation="state")
        self.assertEqual(skill["status"],"passed",skill.get("evidence"))
        resets = []
        reset = ManipulationBench.reset

        def count(bench):
            d,target = reset(bench)
            resets.append(bench.obs(d)["angle"])
            return d,target

        with patch.object(ManipulationBench,"reset",count):
            result = m.evaluate(skill,record=True)
        self.assertEqual(resets,[0.])
        self.assertTrue(result["success"])
        self.assertEqual(result["frames"],skill["frames"])
        self.assertEqual(result["evidence"],skill["evidence"])
        self.assert_recording_evidence(result)
        first,*_,last = result["frames"]
        self.assertEqual(first["door"]["angle"],0.)
        self.assertLess(first["objects"][0]["pos"][0],X_FRONT)
        self.assertGreater(math.degrees(last["door"]["angle"]),45)
        self.assertGreater(last["objects"][0]["pos"][2]-first["objects"][0]["pos"][2],.08)
        self.assertGreaterEqual(result["evidence"]["lift_sustained_s"],.5)
        self.assertEqual(last["progress"],1.)
        self.assertEqual(last["objects"][0]["pos"],result["evidence"]["object_final_pos"])
        self.assertAlmostEqual(math.degrees(last["door"]["angle"]),result["evidence"]["door_angle_final_deg"])

    def test_combined_frozen_or_replanned_on_blind_shape_and_hinge_pairs(self):
        task = m.TASKS[2]
        skill = m.discover(task,record=False,observation="state")
        self.assertEqual(skill["status"],"passed")
        rng = np.random.default_rng(0x4b4d4452)
        pairs = {}
        for _ in range(512):
            seed,object_seed = map(int,rng.integers(0,2**32,size=2))
            scene = m.scene_variation(skill["goals"],seed,object_seed)
            shape,side = scene["object"]["shape"],scene["hinge"]["side"]
            group = pairs.setdefault((shape,side),[])
            if len(group)<(2 if shape in ("capsule","ellipsoid") else 1):
                group.append((seed,object_seed))
            if sum(map(len,pairs.values()))==12:
                break
        self.assertEqual(len(pairs),8)
        self.assertEqual(sum(map(len,pairs.values())),12)
        for (shape,side),seeds in pairs.items():
            for seed,object_seed in seeds:
                with self.subTest(shape=shape,side=side,seed=seed,object_seed=object_seed):
                    result = m.evaluate(skill,seed=seed,object_seed=object_seed,allow_replan=True,record=True)
                    self.assertTrue(result["success"],result["evidence"])
                    self.assert_recording_evidence(result)
                    self.assertGreater(result["evidence"]["lift_height_max"],.08)
                    self.assertGreaterEqual(result["evidence"]["lift_sustained_s"],.5)

    def test_cap_recovery_replays_and_extends_a_real_partial_lift(self):
        skill = m.discover(m.TASKS[2],record=False,observation="state")
        self.assertEqual(skill["status"],"passed")
        bench = ManipulationBench(skill["goals"],skill["variation"])
        prefix = skill["segments"][:-1]
        partial = m._simulate(bench,prefix)
        self.assertTrue(partial["opened"])
        self.assertGreater(partial["lift_hold"],0.)
        self.assertLess(partial["lift_hold"],m.REPLAY_HOLD)
        with patch.object(m,"MAX_SEGMENTS",len(prefix)),patch.object(m,"MAX_STEPS",partial["steps"]):
            recovered = m.discover(skill["task"],variation=skill["variation"],budget=2,warm=prefix,observation="state")
            self.assertEqual(recovered["status"],"passed",recovered["evidence"])
            self.assertEqual(recovered["search_source"],"recovery")
            self.assertEqual(recovered["segments"][:-1],prefix)
            self.assertEqual(len(recovered["segments"]),len(prefix)+1)
            self.assertEqual(recovered["trials"],2)
            self.assertLessEqual(recovered["steps"],partial["steps"]+m.RECOVERY_STEPS)
            result = m.evaluate(recovered,record=True)
            self.assertTrue(result["success"])
            self.assertEqual(result["frames"],recovered["frames"])
            self.assertEqual(result["evidence"],recovered["evidence"])
            self.assert_recording_evidence(result)
