import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.training import discovery, kitchen_manipulation as manip, vision_camera, vision_policy
from pipeline.training.kitchen_manipulation_physics import ManipulationBench
from pipeline.training.vision_hooks import blackout, shift
from pipeline.training.vision_perception import Estimate, Tracker, WORK_VOLUMES
from pipeline.training.vision_verifier import MAX_BYTES, MAX_FRAMES


class VisionDiscoveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lift = manip.discover(manip.TASKS[1])
        cls.goals = [dict(kind="at",obj="red",xy=[.9,-.33],tol=.042)]
        cls.push = discovery.discover("kitchen",cls.goals)

    def test_learning_changes_parameters_with_visible_object_and_improves_reward(self):
        moved = manip.discover(manip.TASKS[1],variation={"object":{"pos":[1.19,.81]}},record=False)
        self.assertEqual(self.lift["status"],"passed")
        self.assertEqual(moved["status"],"passed",moved["reason"])
        self.assertNotEqual(moved["segments"],self.lift["segments"])
        for skill in (self.lift,moved):
            trace = skill["reward_trace"]
            self.assertEqual(trace,sorted(trace))
            self.assertGreater(trace[-1],trace[0])

    def test_push_lands_on_visible_approach_side_of_large_region(self):
        origin = (1.7,.45)
        puck = Estimate("puck",(.76,.10,-.05),(.06,.06,.04),24,1.,"tracked")
        observation = vision_policy.Observation(None,None,{},
            (vision_policy.Command((.35,0.,0.),0.,origin),),(puck,))
        goal = dict(kind="in_region",obj="puck",rect=[.67,.49,1.04,.71])
        options = vision_policy.proposals(observation,(goal,),False,np.random.default_rng(813))
        _,first = options[0]
        self.assertEqual(first[:2],("move","puck"))
        self.assertAlmostEqual(first[2],0.)
        self.assertGreater(first[3],0.)

    def test_backdrop_cache_reuses_submillimeter_cell_but_geometry_updates(self):
        goals,_ = manip.parse_task(manip.TASKS[0])
        bench = ManipulationBench(goals,manip.scene_variation(goals,0))
        data,_ = bench.reset()
        camera = vision_camera.HeadCamera(bench.model,kitchen=True,manipulating=True)
        dims = vision_camera.HEIGHT,vision_camera.WIDTH
        scan = np.zeros((*dims,3),np.uint8),np.full(dims,2.3,np.float32)
        with patch.object(vision_camera,"kitchen_background",return_value=scan) as backdrop:
            baseline = camera.capture(data,step=0,phase="search")
            data.xpos[camera.mount,0] += .0002
            jittered = camera.capture(data,step=1,phase="search")
            backdrop.assert_called_once()
            door = np.all(baseline.rgb==(176,115,64),axis=2) & np.all(jittered.rgb==(176,115,64),axis=2)
            self.assertTrue(np.any(door))
            self.assertGreater(np.max(np.abs(jittered.depth[door]-baseline.depth[door])),1e-5)
            data.xpos[camera.mount,0] += .001
            camera.capture(data,step=2,phase="search")
            self.assertEqual(backdrop.call_count,2)

    def test_visual_perturbation_uses_replanning_or_stops_blind(self):
        offset = shift(15,0)
        def perturb(frame):
            return offset(frame) if frame.t>=.15 else frame
        frozen = manip.evaluate(self.lift,frame_hook=perturb)
        self.assertFalse(frozen["success"])
        result = manip.evaluate(self.lift,frame_hook=perturb,allow_replan=True)
        self.assertTrue(result["mode"]=="replanned" or result["perception"]["blind"])
        if result["success"]:
            self.assertGreaterEqual(result["lift_hold"],.56)

    def test_closed_door_occludes_object(self):
        goals,_ = manip.parse_task(manip.TASKS[2])
        bench = ManipulationBench(goals,manip.scene_variation(goals,0))
        camera = vision_camera.HeadCamera(bench.model)
        calibration = dict(vision_camera.calibration(),work_volume=WORK_VOLUMES["manipulation"])
        data,_ = bench.reset()
        track = Tracker(("unfamiliar",),calibration)
        closed = camera.capture(data,step=0,phase="search")
        e, = track.update(closed.rgb,closed.depth,0.)
        self.assertEqual(e.state,"unseen")
        self.assertEqual(e.visible_px,0)
        data.qpos[bench.hinge] = 1.60
        vision_camera.mj.mj_forward(bench.model,data)
        opened = camera.capture(data,step=0,phase="search")
        e, = track.update(opened.rgb,opened.depth,.05)
        self.assertEqual(e.state,"tracked")
        self.assertGreater(e.visible_px,4)

    def test_counterfactual_shift_moves_pixels_and_estimate(self):
        seen = []
        ordinary = manip.evaluate(self.lift,record=True,frame_hook=lambda frame: seen.append(frame) or frame)
        offset = manip.evaluate(self.lift,record=True,frame_hook=shift(5,0))
        cold = manip.discover(manip.TASKS[1],frame_hook=shift(5,0))
        a = ordinary["camera"]["frames"][0]["estimates"][0]["pos_base"]
        b = offset["camera"]["frames"][0]["estimates"][0]["pos_base"]
        self.assertGreater(abs(a[1]-b[1]),.02)
        self.assertEqual(cold["camera"]["frames"][0]["estimates"][0]["pos_base"],b)
        self.assertNotEqual(ordinary["camera_images"][0]["rgb"],offset["camera_images"][0]["rgb"])
        self.assertEqual(seen[0].phase,"reuse")
        np.testing.assert_allclose([frame.t for frame in seen[:6]],np.arange(6)*.05,atol=1e-12)

    def test_combined_tracks_object_through_the_doorway_on_both_hinges(self):
        for side in ("left","right"):
            with self.subTest(side=side):
                skill = manip.discover(manip.TASKS[2],observation="camera",variation={"hinge":{"side":side}})
                self.assertEqual(skill["status"],"passed",skill["reason"])
                self.assertEqual(skill["frames"][0]["door"]["angle"],0.)
                self.assertEqual(skill["frames"][-1]["progress"],1.)
                self.assertGreater(skill["perception"]["first_seen_s"]["unfamiliar"],0.)
                self.assertFalse(skill["perception"]["blind"])
                self.assertEqual(skill["perception"]["max_coast_frames"],6)
                self.assertGreaterEqual(skill["evidence"]["lift_terminal_hold_s"],.56)
                self.assertGreaterEqual(manip.lift_replay_span(skill["frames"]),.5)

    def test_blind_fails_cold_and_on_reuse_for_both_engines(self):
        self.assertEqual(self.lift["status"],"passed")
        self.assertEqual(self.push["status"],"passed")
        for cold in (
            manip.discover(manip.TASKS[1],frame_hook=blackout()),
            discovery.discover("kitchen",self.goals,frame_hook=blackout()),
        ):
            self.assertEqual(cold["status"],"failed")
            self.assertTrue(cold["perception"]["blind"])
            self.assertIn("lost for 7 frames",cold["reason"])
        for reuse in (
            manip.evaluate(self.lift,frame_hook=blackout(after_s=.2),allow_replan=True),
            discovery.replay("kitchen",self.push,frame_hook=blackout(after_s=.2)),
        ):
            self.assertFalse(reuse["success"])
            self.assertTrue(reuse["perception"]["blind"])

    def test_camera_payload_deterministic_and_bounded(self):
        replay = manip.evaluate(self.lift,record=True)
        repeated = manip.evaluate(self.lift,record=True)
        self.assertEqual(replay["camera"],repeated["camera"])
        self.assertEqual(replay["camera_images"],repeated["camera_images"])
        self.assertLessEqual(replay["camera"]["stored"],MAX_FRAMES)
        size = sum(len(image) for pair in replay["camera_images"].values() for image in pair.values())
        self.assertLessEqual(size,MAX_BYTES)
        self.assertGreater(size,0)
        self.assertEqual(self.lift["provenance"]["schema"],8)
        self.assertGreaterEqual(self.lift["evidence"]["lift_terminal_hold_s"],.56)

    def test_target_coloured_backdrop_outside_work_volume(self):
        goals,_ = manip.parse_task(manip.TASKS[0])
        bench = ManipulationBench(goals,manip.scene_variation(goals,0))
        data,_ = bench.reset()
        camera = vision_camera.HeadCamera(bench.model,kitchen=True,manipulating=True)
        color = np.array([59,122,191],np.uint8)
        def background(**kwargs):
            self.assertTrue(kwargs["manipulating"])
            dims = kwargs["height"],kwargs["width"]
            return np.broadcast_to(color,(*dims,3)), np.full(dims,3.5,np.float32)
        with patch.object(vision_camera,"kitchen_background",background):
            visible = camera.capture(data,step=0,phase="search")
        self.assertTrue(np.any(np.all(visible.rgb==color,axis=2)))
        calibration = dict(vision_camera.calibration(),work_volume=WORK_VOLUMES["manipulation"])
        e, = Tracker(("unfamiliar",),calibration).update(visible.rgb,visible.depth,0.)
        self.assertEqual(e.state,"unseen")

    def test_backdrop_depth_test_and_fixed_head_pose(self):
        goals,_ = manip.parse_task(manip.TASKS[0])
        bench = ManipulationBench(goals,manip.scene_variation(goals,0))
        data,_ = bench.reset()
        camera = vision_camera.HeadCamera(bench.model,kitchen=True,manipulating=True)
        color = np.array((5,135,223),np.uint8)
        seen = []
        def backdrop(**kwargs):
            seen.append(kwargs)
            dims = kwargs["height"],kwargs["width"]
            return np.broadcast_to(color,(*dims,3)),np.full(dims,2.3,np.float32)
        with patch.object(vision_camera,"kitchen_background",None):
            baseline = camera.capture(data,step=0,phase="search")
        with patch.object(vision_camera,"kitchen_background",backdrop):
            output = camera.capture(data,step=0,phase="search")
        replaced = np.all(output.rgb==color,axis=2)
        self.assertGreater(replaced.mean(),.20)
        self.assertTrue(np.any(replaced & (baseline.depth>2.3)))
        self.assertTrue(np.all((baseline.depth[replaced]==0.) | (baseline.depth[replaced]>2.3)))
        door = np.all(baseline.rgb==(176,115,64),axis=2)
        self.assertTrue(np.any(door))
        self.assertFalse(np.any(door & replaced))
        np.testing.assert_array_equal(output.depth[door],baseline.depth[door])
        view, = seen
        axes = np.stack((view["right"],view["down"],view["forward"]))
        np.testing.assert_allclose(axes@axes.T,np.eye(3),atol=1e-12)
        self.assertGreater(view["eye"][2],1.2)
        self.assertLess(view["forward"][0],-.6)
        self.assertLess(view["forward"][2],-.5)

    def test_policy_module_cannot_import_simulator_and_observation_is_narrow(self):
        tree = ast.parse(Path(vision_policy.__file__).read_text())
        imports = [node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)]
        imports.extend(alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names)
        self.assertEqual(set(imports),{"dataclasses","math","numpy","vision_perception"})
        self.assertEqual(set(vision_policy.Observation.__dataclass_fields__),
                         {"rgb","depth","calibration","commands","estimates"})
        definitions = {node.name for node in ast.walk(tree) if isinstance(node,ast.FunctionDef)}
        self.assertTrue(definitions.isdisjoint({"door_programs","lift_programs","push_programs","manipulation_programs"}))
        task_literals = {node.value for node in ast.walk(tree) if isinstance(node,ast.Constant) and isinstance(node.value,str)}
        self.assertTrue(task_literals.isdisjoint(manip.TASKS))
