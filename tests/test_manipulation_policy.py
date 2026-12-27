"""Properties of the robot-neutral manipulation policy that need no model weights."""
import ast
from dataclasses import fields, replace
from functools import partial
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from pipeline.training import grasp_model, policy_runner, semantic_scene, train_grasp, vision_manipulation as V
from pipeline.training.carry_monitor import LOST
from pipeline.training.discovery_service import RETRY_WITHOUT_SKILL
from pipeline.training.grasp_policy import GraspPolicy
from pipeline.training.kitchen_manipulation_physics import BASE, STATIONS, ManipulationBench
from pipeline.training.policy_interface import InvalidObservation, PolicyInput, Setpoint, Target, check_frame, limit
from pipeline.training.policy_perception import visibility
from pipeline.training.policy_rig import G1, command, to_base
from pipeline.training.semantic_perception import LABEL, SelectionError, SemanticTracker, discover_candidates
from pipeline.training.semantic_request import UnsupportedRequest
from pipeline.training.vision_camera import Frame, HeadCamera, calibration, mount
from pipeline.training.vision_hooks import FAULTS, CameraFault
from pipeline.training.vision_verifier import CameraRun

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (120,160)


class Centered:
    """Stand-in scorer: prefer a grasp over the middle of the visible surface with the wrist pointing forward."""
    digest = "test"

    def score(self, target, grasps):
        middle = np.median(target.points[:,:2],axis=0)
        along = np.stack((np.cos(grasps[:,3]),np.sin(grasps[:,3])),axis=1)
        gap = np.linalg.norm(grasps[:,:2]-.011*along-middle,axis=1)
        return .95-6*gap-.05*np.abs(grasps[:,3])


def episode(*, hook=None, disturb=None, place=None, station="kitchen", policy=None, on_step=None):
    """Pick a cup beside a lemon with a real camera, real physics and a given target surface."""
    items = semantic_scene.scene(82000000,categories=("cup","lemon","avocado"))
    at = next(i["xy"] for i in items if i["category"]=="cup")

    class Given(SemanticTracker):
        def recognize(self, rgb, depth, t, camera):
            if self.selection is None and self.error is None:
                found = discover_candidates(rgb,depth,camera)
                pick = min(found,key=lambda c:math.dist(to_base((*at,0))[:2],c.estimate.pos_base[:2]))
                self.selection,self.grasp_cloud = dict(status="selected",query="cup"),pick.grasp_cloud
                self.selected_views,self.estimates[LABEL] = (pick.crop,),pick.estimate

    info = STATIONS[station]
    pose = None if info.camera is None else mount(*info.camera)
    bench = ManipulationBench([dict(type="lift")],dict(semantic_objects=items,object={},hinge={},station=station),wrist_yaw=True)
    sensor = HeadCamera(bench.model,kitchen=info.kitchen,manipulating=True,visuals=bench.visuals,scale=4,pose=pose)
    tracker = partial(Given,query="cup",score=None,cache={},confirm=None,embed=None,reference=None)
    camera = CameraRun(bench.model,(LABEL,),"policy",hook,scene="manipulation",tracker=tracker,visuals=bench.visuals,
                       recognition_sensor=sensor,pose=pose,backdrop=info.kitchen)
    policy = policy or GraspPolicy(Centered(),place=place)
    return policy_runner.run_episode(bench,policy,camera,G1,disturb=disturb,on_control_step=on_step),policy


class RigTests(unittest.TestCase):
    def test_rig_boxes_match_the_physical_hand_at_every_wrist_angle(self):
        import mujoco as mj
        from pipeline.training.kitchen_manipulation_physics import ManipulationBench

        bench = ManipulationBench([dict(type="lift")],dict(semantic_objects=train_grasp.scene(train_grasp.SEEDS),
                                                           object={},hinge={}),wrist_yaw=True)
        data,_ = bench.reset()
        for yaw in (0.,.6,1.9,-2.6):
            tool = Setpoint((.6,.05,.1),yaw,0.)
            data.qpos[bench.q] = bench.signals(command(tool))
            mj.mj_forward(bench.model,data)
            c,s = np.cos(yaw),np.sin(yaw)
            for name,(center,half) in zip(("palm","left_pad","right_pad"),G1.boxes,strict=True):
                geom = bench.model.geom(name)
                dx,dy,dz = np.subtract(to_base(data.geom_xpos[geom.id]),tool.tool)
                np.testing.assert_allclose((c*dx+s*dy,-s*dx+c*dy,dz),center,atol=1e-6,err_msg=name)
                np.testing.assert_allclose(geom.size,half,atol=1e-6,err_msg=name)


PHASES = ("travel","descend","grasp","lift","hold","carry","place","retreat")


class CameraFaultTests(unittest.TestCase):
    def broken(self, fault, phase, stream="both", station="kitchen", once=False):
        """Run a placement whose camera fails in ``phase``. Return the hook, the result and the steps commanded."""
        now = dict(phase="start",steps=0)
        hook = CameraFault(fault,lambda:now["phase"]==phase,lambda:now["steps"],stream=stream,once=once)

        def step():
            now["steps"] += 1

        result,_ = episode(hook=hook,disturb=lambda bench,data,name:now.update(phase=name),on_step=step,
                           place="right",station=station)
        return hook,result,now["steps"]

    def assert_stopped(self, hook, result, steps):
        self.assertIsNotNone(hook.at,"the fault never reached the camera")
        self.assertEqual(steps-hook.at,0)
        self.assertFalse(result["success"])
        self.assertIn(result["stop"].code,("blind","stale_observation","invalid_observation"))

    def test_reported_faults_stop_the_arm_at_both_stations(self):
        for station in STATIONS:
            for fault in ("black_rgb","zero_time","half_nan_depth"):
                with self.subTest(station=station,fault=fault):
                    self.assert_stopped(*self.broken(fault,"travel",station=station))

    def test_a_healthy_camera_still_places_at_both_stations(self):
        for station in STATIONS:
            with self.subTest(station=station):
                result,_ = episode(place="right",station=station)
                self.assertTrue(V.placement_verdict(result,"right",.005)[0],result["stop"])

    def test_every_fault_on_either_stream_stops_the_arm(self):
        # The policy looks in detail after a lift, after a hold and after letting go.
        looks = ("lift","hold","retreat")
        for i,fault in enumerate(FAULTS):
            for stream,phases in (("tracking",PHASES),("detail",looks)):
                phase,station = phases[i%len(phases)],list(STATIONS)[i%2]
                with self.subTest(fault=fault,stream=stream,phase=phase,station=station):
                    self.assert_stopped(*self.broken(fault,phase,stream,station))

    def test_one_bad_detailed_frame_is_enough_to_stop(self):
        for fault in ("black_rgb","half_nan_depth","frozen_pixels"):
            with self.subTest(fault=fault):
                self.assert_stopped(*self.broken(fault,"hold","detail",once=True))

    def test_a_camera_that_is_bad_from_the_start_never_moves_the_arm(self):
        for stream in (120,480):
            for fault in ("black_rgb","half_nan_depth","no_depth","wrong_shape","wrong_dtype","future_time"):
                with self.subTest(fault=fault,stream=stream):
                    steps = []
                    hook = lambda frame:FAULTS[fault](frame,frame) if frame.depth.shape[0]==stream else frame
                    result,_ = episode(hook=hook,on_step=lambda:steps.append(1))
                    self.assertEqual(len(steps),0)
                    self.assertFalse(result["success"])

    def test_a_hand_out_of_view_does_not_make_the_picture_frozen(self):
        """After a slip the hand draws back below the picture. It still counts as soon as it should show again."""
        for info in STATIONS.values():
            cal = calibration(pose=None if info.camera is None else mount(*info.camera))
            seen = lambda x,z:policy_runner._in_view(Setpoint((x,0.,z),0.,0.),G1,cal)
            self.assertTrue(all(seen(x,z) for x in (.45,.6,.7) for z in (-.1,0.,.1)))
            self.assertTrue(seen(G1.home[0],G1.home[2]))
        self.assertFalse(policy_runner._in_view(Setpoint((.14,.24,-.005),0.,0.),G1,calibration()))
        # The box around the hand reaches the last rows here, but the hand itself does not.
        self.assertFalse(policy_runner._in_view(Setpoint((.164,-.004,.0162),-.314,0.),G1,calibration()))

    def test_a_view_that_comes_to_rest_is_not_called_frozen(self):
        home = Setpoint(G1.home,0.,0.)
        held,raised = replace(home,jaw=.05),replace(home,tool=(.4,.1,.2),jaw=.05)
        below,lower = (replace(home,tool=(x,.24,-.005)) for x in (.158,.14))
        for before,now,changes,frozen in (
                (below,lower,(.7,0.),False),            # the hand moves below the picture
                (home,below,(.7,0.),True),              # the hand leaves the picture and nothing changes
                (held,held,(1e-4,1e-6,0.,0.),False),    # an object settling in a still hand
                (home,home,(.4,0.,0.),False),           # something covers the open, waiting hand
                (held,held,(1e-4,0.),True),             # the creep of a held object ends at once
                (held,raised,(1e-4,1e-6,0.),True),      # the hand moves and nothing changes
                (home,replace(home,yaw=.1),(.1,0.),True)):
            with self.subTest(changes=changes,moving=now!=before):
                depth,t = np.ones(SHAPE,np.float32),0.
                rgb = np.zeros((*SHAPE,3),np.uint8)
                rgb[0] = 90
                camera = SimpleNamespace(calibration=calibration(),capture=lambda *_:eyes.check(frame,frame))
                eyes = policy_runner._Eyes(camera,G1)
                frame = Frame(rgb,depth,t,0,"policy")
                eyes.check(frame,frame)
                eyes.live = True
                camera.current = frame

                def run():
                    nonlocal frame
                    for change in changes:
                        moved = frame.depth.copy()
                        moved[60,80] += change
                        frame = replace(frame,depth=moved,t=frame.t+.05)
                        eyes.frame(None,[before,now],0)

                if frozen:
                    with self.assertRaisesRegex(InvalidObservation,"frozen"):
                        run()
                else:
                    run()

    def test_the_source_timestamp_reaches_the_policy_and_the_recording(self):
        seen = []

        class Watched(GraspPolicy):
            def act(self, observation):
                seen.append(observation.t)
                return super().act(observation)

        result,_ = episode(policy=Watched(Centered()),hook=lambda frame:replace(frame,t=frame.t+.003))
        self.assertTrue(result["success"],result["stop"])
        self.assertAlmostEqual(seen[0],.003)
        self.assertAlmostEqual(seen[-1]%.05,.003)


class ContractTests(unittest.TestCase):
    def test_interface_names_no_simulator_object_or_robot(self):
        tree = ast.parse((ROOT/"pipeline/training/policy_interface.py").read_text())
        names = {n.name.split(".")[0] for node in ast.walk(tree) if isinstance(node,ast.Import) for n in node.names}
        names |= {node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)}
        self.assertEqual(names,{"dataclasses","math","typing","numpy"})
        self.assertEqual({f.name for f in fields(PolicyInput)},
                         {"t","rgb","depth","calibration","commands","position","detail"})
        self.assertEqual({f.name for f in fields(Target)},{"points","support","position","clutter","surface"})

    def test_the_policy_reads_no_simulator_module(self):
        for name in ("grasp_policy","grasp_model","policy_perception"):
            source = (ROOT/f"pipeline/training/{name}.py").read_text()
            for banned in ("mujoco","kitchen_manipulation","semantic_scene","semantic_evaluator","vision_verifier"):
                self.assertNotIn(banned,source,name)

    def test_untrusted_frames_raise(self):
        rgb,depth = np.zeros((*SHAPE,3),np.uint8),np.ones(SHAPE,np.float32)
        check_frame(rgb,depth,.1,shape=SHAPE,previous_t=.05)
        bad = depth.copy(); bad[3,4] = np.nan
        negative = depth.copy(); negative[0,0] = -1
        for args,previous in (((rgb,bad,.1),None),((rgb,negative,.1),None),((rgb,depth*0,.1),None),
                              ((rgb[:60],depth,.1),None),((rgb.astype(float),depth,.1),None),((None,depth,.1),None),
                              ((rgb,depth.astype(float),.1),None),((rgb,depth,None),None),((rgb,depth,.1),.1),((rgb,depth,.1),.2),((rgb,depth,math.nan),None)):
            with self.assertRaises(InvalidObservation):
                check_frame(*args,shape=SHAPE,previous_t=previous)
        limits = dict(shape=SHAPE,limits=(.1,4.))
        check_frame(rgb,depth,.1,now=.1,**limits)
        check_frame(rgb,depth*0,.1,dark=True,**limits)
        for value in (np.inf,.01,9.):
            bad[3,4] = value
            with self.assertRaises(InvalidObservation):
                check_frame(rgb,bad,.1,**limits)
        for now in (.05,.2,5.):
            with self.assertRaises(InvalidObservation):
                check_frame(rgb,depth,.1,now=now,**limits)

    def test_any_requested_motion_is_clamped_to_reach_and_speed(self):
        rng = np.random.default_rng(0)
        now = Setpoint(G1.home,0.,0.)
        for _ in range(300):
            goal = Setpoint(tuple(rng.uniform(-3,3,3)),rng.uniform(-9,9),rng.uniform(-1,1))
            after = limit(G1,now,goal,.05)
            self.assertLessEqual(math.dist(after.tool,now.tool),G1.speed*.05+1e-9)
            self.assertLessEqual(abs(after.yaw-now.yaw),G1.yaw_speed*.05+1e-9)
            self.assertLessEqual(abs(after.jaw-now.jaw),G1.jaw_speed*.05+1e-9)
            self.assertTrue(np.all(np.asarray(after.tool)>=np.asarray(G1.low)-1e-9))
            self.assertTrue(np.all(np.asarray(after.tool)<=np.asarray(G1.high)+1e-9))
            now = after
        with self.assertRaises(InvalidObservation):
            limit(G1,now,Setpoint((math.nan,0,0),0,0),.05)

    def test_only_seeing_past_a_surface_counts_as_moved(self):
        camera = calibration()
        t = np.asarray(camera["T_mount_camera"]).reshape(4,4)
        z = 1.
        points = np.array([[(u-camera["cx"])/camera["fx"]*z,(v-camera["cy"])/camera["fy"]*z,z]
                           for u in range(60,80) for v in range(50,60)])@t[:3,:3].T+t[:3,3]
        for depth,expected in ((1.,(1.,0.,0)),(1.3,(0.,1.,0)),(.5,(0.,0.,200)),(0.,(0.,0.,0))):
            present,gone,cover = visibility(points,np.full(SHAPE,depth),camera)
            self.assertEqual((present,gone,len(cover)),expected)

    def test_clearance_covers_the_palm_side(self):
        target = Target(np.zeros((30,3)),0.,(0,0,0),np.array([[-.067,.05,.05]]),np.empty((0,3)))
        self.assertFalse(grasp_model.clear(np.array([[0.,0.,0.,0.]]),target,G1)[0])
        self.assertTrue(grasp_model.clear(np.array([[0.,0.,0.,math.pi]]),target,G1)[0])


class EpisodeTests(unittest.TestCase):
    def test_lift_passes_the_unchanged_physical_check_on_both_stations(self):
        for station in STATIONS:
            with self.subTest(station):
                result,policy = episode(station=station)
                self.assertTrue(result["success"],(result["stop"],result["evidence"]))
                self.assertGreaterEqual(result["evidence"]["lift_height_max"],.08)
                self.assertFalse(result["evidence"]["distractor_contact"])

    def test_no_command_follows_an_invalid_frame(self):
        for phase in ("travel","descend","grasp","lift"):
            for fault in ("dark","nan"):
                with self.subTest(phase=phase,fault=fault):
                    seen = dict(phase="start",steps=0,at=None)

                    def disturb(bench, data, now):
                        seen["phase"] = now

                    def step():
                        seen["steps"] += 1

                    def hook(frame):
                        if seen["phase"]!=phase and seen["at"] is None:
                            return frame
                        if seen["at"] is None:
                            seen["at"] = seen["steps"]
                        value = 0. if fault=="dark" else np.nan
                        return replace(frame,depth=np.full_like(frame.depth,value))

                    result,_ = episode(hook=hook,disturb=disturb,on_step=step)
                    self.assertFalse(result["success"])
                    self.assertEqual(result["stop"].code,"blind")
                    self.assertEqual(seen["steps"],seen["at"])

    def test_dark_start_waits_without_commanding(self):
        count = dict(frames=0,steps=0,first=None)

        def hook(frame):
            count["frames"] += 1
            if count["frames"]<=4:
                self.assertEqual(count["steps"],0)
                return None
            return frame

        def step():
            count["steps"] += 1

        self.assertTrue(episode(hook=hook,on_step=step)[0]["success"])

    def test_a_frozen_picture_with_a_running_clock_stops_the_arm(self):
        first = {}

        def hook(frame):
            kept = first.setdefault(frame.depth.shape,frame)
            return replace(frame,rgb=kept.rgb,depth=kept.depth)

        result,_ = episode(hook=hook)
        self.assertEqual(result["stop"].code,"stale_observation")
        self.assertFalse(result["success"])

    def test_policy_receives_only_the_contract(self):
        seen = []

        class Watched(GraspPolicy):
            def act(self, observation):
                seen.append(observation)
                return super().act(observation)

        episode(policy=Watched(Centered()))
        self.assertTrue(all(type(o) is PolicyInput and all(type(c) is Setpoint for c in o.commands) for o in seen))
        self.assertTrue(any(o.detail is not None for o in seen))
        self.assertTrue(all(b.t>a.t or b.detail is not None for a,b in zip(seen,seen[1:])))

    def test_an_object_held_back_in_the_test_lift_is_picked_again(self):
        class Forward(Centered):
            """The third grasp comes from this stand-in alone. A sideways wrist does not hold the cup steadily."""
            def score(self, target, grasps):
                return super().score(target,grasps)-.1*np.abs(grasps[:,3])

        pulled = dict(steps=0)

        def disturb(bench, data, phase):
            data.xfrc_applied[bench.props[0]] = 0.
            if policy.phase=="test" and pulled["steps"]<100:
                pulled["steps"] += 1
                data.xfrc_applied[bench.props[0],2] = -60.

        policy = GraspPolicy(Forward())
        result,_ = episode(disturb=disturb,policy=policy)
        self.assertTrue(result["success"],result["stop"])
        self.assertGreater(len(policy.episode.attempts),1)
        self.assertIn(policy.episode.recoveries[0]["kind"],("loose","missed"))

    def test_placement_is_graded_by_physics(self):
        result,_ = episode(place="right")
        passed,evidence = V.placement_verdict(result,"right",.005)
        self.assertTrue(passed,(result["stop"],evidence))
        self.assertFalse(V.placement_verdict(result,"left",.005)[0])
        self.assertFalse(V.placement_verdict(dict(result,evidence=dict(result["evidence"],distractor_contact=True)),"right",.005)[0])

    def test_a_placed_object_hidden_by_the_hand_gets_a_second_look(self):
        class Hidden(GraspPolicy):
            hidden_looks,looks,jaws = 1,0,()

            def _after_retreat(self, seen, now):
                self.looks += 1
                self.blocked = self.looks<=self.hidden_looks
                return super()._after_retreat(seen,now)

            def _find(self, *args, **kwargs):
                return [] if getattr(self,"blocked",False) else super()._find(*args,**kwargs)

            def _step_aside(self, seen, now):
                self.jaws += (now.jaw,)
                return super()._step_aside(seen,now)

        for hidden,code in ((1,None),(2,"placement_unverified")):
            with self.subTest(hidden=hidden):
                policy = Hidden(Centered(),place="right")
                policy.hidden_looks = hidden
                result,_ = episode(policy=policy)
                self.assertEqual(result["stop"].code if result["stop"] else None,code)
                self.assertEqual(policy.looks,2)
                self.assertLess(max(policy.jaws),.002)       # never closes on the way out


class TaskTests(unittest.TestCase):
    def test_requests(self):
        for text,expected in (("Pick up the red cup",("red cup",None)),("Move the cup to the left",("cup","left")),
                              ("Put the avocado on the right side.",("avocado","right")),
                              ("Move the lemon forward",("lemon","forward")),
                              ("Pick up the cup and put it to the left",("cup","left")),("Open the cupboard",None),(3,None)):
            self.assertEqual(V.parse(text),expected,text)
        for text in ("Move the cup and the lemon to the left","Move anything but the cup to the left"):
            with self.assertRaises((UnsupportedRequest,ValueError)):
                V.parse(text)

    def test_a_snag_ends_revalidation_even_without_recorded_damage(self):
        result = dict(success=False,failure_code="release_uncertain",commanded_control_steps=50,
                      evidence=dict(distractor_contact=False,distractor_max_motion_m=0.))
        with mock.patch.object(V,"run",return_value=result) as run:
            held = V.revalidate(dict(task="Pick up the cup"),starts=3)
        run.assert_called_once()
        self.assertEqual((held["passed"],held["total"],held["unsafe"]),(0,1,None))
        self.assertEqual(held["cases"][0]["failure_code"],"release_uncertain")

    def test_only_fully_verified_skills_are_saved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/V.LIBRARY_NAME
            for skill,held in ((dict(success=False),dict(passed=3,total=3)),(dict(success=True),dict(passed=2,total=3)),
                               (dict(success=True),dict(passed=0,total=0))):
                with self.assertRaises(ValueError):
                    V.save_skill(path,skill,held)
            self.assertFalse(path.exists())

    def test_a_skill_must_still_pass_when_run_from_its_saved_form(self):
        skill = dict(success=True,task="Pick up the cup",seed=1,layout="tabletop",categories=None,station="kitchen",
                     provenance={},grasp_memory={},visual_reference=[])
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
                V,"run",return_value=dict(success=False,failure_code="slip")):
            path = Path(folder)/V.LIBRARY_NAME
            with self.assertRaises(ValueError):
                V.save_skill(path,skill,dict(passed=3,total=3))
            self.assertFalse(path.exists())

    def test_altered_or_outdated_skills_are_refused(self):
        current = dict(schema=1)
        reference = [1.]+[0.]*(V.semantic_model.EMBEDDING_SIZE-1)
        good = dict(task="Pick up the cup",provenance=current,grasp_memory=dict(rise=.5,yaw=0.,elongation=2.),
                    visual_reference=reference)
        self.assertEqual(V._check_skill(good,"Lift the cup","cup",current)[1],good["grasp_memory"])
        V._check_skill(dict(good,shown=[reference]),"Pick up the cup","cup",current)       # a person once pointed it out
        for change in (dict(provenance=dict(schema=0)),dict(task="Pick up the lemon"),dict(visual_reference=[2.]+reference[1:]),
                       dict(grasp_memory=dict(rise=math.nan,yaw=0.,elongation=2.)),dict(grasp_memory=dict(rise=.5,yaw=9.,elongation=2.)),
                       dict(grasp_memory=dict(rise=.5)),dict(task="Move the cup to the left"),dict(shown=[[1.,2.]]),dict(shown="cup")):
            with self.assertRaises(ValueError,msg=change):
                V._check_skill(dict(good,**change),"Pick up the cup","cup",current)


class SplitTests(unittest.TestCase):
    def test_held_out_objects_and_seeds_are_separate(self):
        split = json.loads((ROOT/"scripts/manipulation-split.json").read_text())
        dev = {n for g in split["development"]["objects"] for n in g}
        held = {n for g in split["held_out"]["objects"] for n in g}
        self.assertFalse(dev&held)
        self.assertGreater(split["held_out"]["first_seed"],split["development"]["first_seed"]+1000)
        source = (ROOT/"pipeline/training/train_grasp.py").read_text()
        for name in dev|held:
            self.assertNotIn(f'"{name}"',source)


class NeighbourTests(unittest.TestCase):
    """Everything around the target stays where it was."""
    def arranged(self, **places):
        """The usual cup scene with objects put at chosen places, in base coordinates."""
        catalogue = semantic_scene.scene

        def scene(seed, **options):
            items = catalogue(seed,categories=("cup",*(n for n in places if n!="cup")))
            for item in items:
                x,y,item["yaw"] = places[item["category"]]
                item["xy"] = BASE[0]-x,BASE[1]-y
            return items

        return mock.patch.object(semantic_scene,"scene",scene)

    def test_a_neighbour_hidden_by_the_parked_hand_is_seen_before_descending(self):
        with self.arranged(cup=(.56,.04,0.),sponge=(.455,.04,1.57)):
            result,policy = episode()
        evidence = result["evidence"]
        self.assertFalse(evidence["distractor_contact"],policy.episode)
        self.assertLess(evidence["distractor_max_motion_m"],.002)
        self.assertTrue(result["success"],result["stop"])

    def test_nonfinite_scores_stop_before_the_first_grasp(self):
        class Invalid(Centered):
            def score(self, target, grasps):
                return np.full(len(grasps),np.nan)

        result,policy = episode(policy=GraspPolicy(Invalid()))
        self.assertEqual(result["stop"].code,"no_grasp")
        self.assertFalse(policy.episode.attempts)

    def test_a_slightly_better_score_does_not_justify_a_high_grip(self):
        """A grip near the narrow top of an avocado scored .05 more than one at its middle, and slid off in the hold."""
        class High(Centered):
            def score(self, target, grasps):
                return super().score(target,grasps)+.05*(grasps[:,2]>grasps[:,2].max()-.001)

        result,policy = episode(policy=GraspPolicy(High()))
        self.assertTrue(result["success"],result["stop"])
        levels = np.unique(np.round(grasp_model.candidates(policy.target,G1)[:,2],4))
        self.assertLess(policy.plan[2],levels[-1]-.001)

    def test_a_neighbour_that_moved_stops_the_policy(self):
        """The object is held back in the test lift, and a neighbour is pushed aside while the hand opens."""
        seen = dict(lifts=0,moved=False)

        def disturb(bench, data, phase):
            data.xfrc_applied[bench.props[0]] = 0.
            if policy.phase=="test" and seen["lifts"]<100:
                seen["lifts"] += 1
                data.xfrc_applied[bench.props[0],2] = -60.
            if phase=="release" and not seen["moved"]:
                seen["moved"] = True
                data.qpos[bench.model.jnt_qposadr[bench.model.body_jntadr[bench.props[1]]]] -= .06

        policy = GraspPolicy(Centered())
        result,_ = episode(disturb=disturb,policy=policy)
        self.assertEqual(result["stop"].code,"neighbour_moved")
        self.assertEqual(len(policy.episode.attempts),1)

    def test_room_is_left_for_the_unseen_back_of_a_neighbour(self):
        class Eager:
            def score(self, target, grasps):
                return np.where((np.abs(grasps[:,3])<.01)&(grasps[:,0]<.6),.95,.3)

        side = np.linspace(-.02,.02,12)
        block = np.stack(np.meshgrid(side,side,np.linspace(-.17,-.13,5)),axis=-1).reshape(-1,3)+(.6,0.,0.)
        policy = GraspPolicy(Eager())
        for gap,forward in ((.010,False),(.040,True)):          # from the visible neighbour to the palm
            edge = .6-.002-.067-.013-gap
            wall = np.stack(np.meshgrid((edge,edge-.01),np.linspace(-.08,.08,30),(-.15,-.14)),axis=-1).reshape(-1,3)
            policy.reset(Target(block,-.18,(.6,0,-.15),wall,np.empty((0,3))),G1)
            self.assertIsNone(policy._replan())
            self.assertEqual(policy.score>.9,forward,(gap,policy.plan))

    def test_a_finger_does_not_come_down_on_the_target(self):
        line = np.stack((np.zeros(200),np.linspace(-.06,.06,200),np.full(200,.03)),axis=1)
        target = Target(line,0.,(0,0,0),np.empty((0,3)),np.empty((0,3)))
        across,along = grasp_model.lands(np.array([[0.,0.,.02,0.],[0.,0.,.02,math.pi/2]]),target,G1)
        self.assertGreater(across,.05)
        self.assertEqual(along,0.)

    def test_a_long_target_may_not_be_squeezed_into_a_neighbour(self):
        grid = lambda x,y: np.stack(np.meshgrid(x,y,(.03,)),axis=-1).reshape(-1,3)
        bar,none = grid(np.linspace(-.07,.07,60),np.linspace(-.015,.015,14)),np.empty((0,3))
        block = grid(np.linspace(-.02,.02,10),np.linspace(.055,.09,10))
        grasps = np.array([[0.,0.,.02,0.],[0.,.03,.02,0.],[0.,0.,.02,1.]])
        # Held along its length, dragged sideways to the middle of the hand, and turned to line up with the fingers.
        self.assertEqual(grasp_model.squeezes_clear(grasps,Target(bar,0.,(0,0,0),block,none),G1).tolist(),[True,False,False])
        self.assertTrue(grasp_model.squeezes_clear(grasps,Target(bar,0.,(0,0,0),none,none),G1).all())

    def test_a_loose_hold_is_set_down_and_not_dropped(self):
        class Loose(GraspPolicy):
            opened = None

            def _climbed(self, held):
                return .03 if self.count==1 else super()._climbed(held)

            def _release(self, seen, now):
                self.opened = now.tool[2]-self.plan[2] if self.opened is None else self.opened
                return super()._release(seen,now)

        result,policy = episode(policy=Loose(Centered()))
        self.assertEqual([r["kind"] for r in policy.episode.recoveries],["loose"])
        self.assertLess(policy.opened,.005)
        self.assertTrue(result["success"],result["stop"])

    def test_a_failed_grasp_is_let_go_slowly(self):
        """Opening or rising fast after a failed grasp flicked round objects into their neighbours."""
        class Loose(GraspPolicy):
            opening = rising = 0.

            def _climbed(self, held):
                return .03 if self.count==1 else super()._climbed(held)

            def act(self, seen):
                now,phase,action = seen.commands[-1],self.phase,super().act(seen)
                if isinstance(action,Setpoint) and self.episode.recoveries and self.count==1:
                    if phase=="lower_loose":
                        self.opening = max(self.opening,now.jaw-action.jaw)
                    elif phase=="withdraw" and now.tool[2]<self.plan[2]+.045:
                        self.rising = max(self.rising,action.tool[2]-now.tool[2])
                return action

        result,policy = episode(policy=Loose(Centered()))
        self.assertTrue(result["success"],result["stop"])
        self.assertTrue(0<policy.opening<.0011,policy.opening)      # .8 mm a frame; the last millimeter goes in one
        self.assertTrue(0<policy.rising<.0031,policy.rising)

    def test_open_fingers_must_not_drag_a_snagged_object_sideways(self):
        class Snagged(GraspPolicy):
            def _after_open_hand(self, seen, now):
                with mock.patch("pipeline.training.grasp_policy.visibility",return_value=(0.,1.,0.)):
                    return super()._after_open_hand(seen,now)

            def _between(self, seen):
                # A visible surface followed the opening fingers up by the height of a test lift and more.
                z = seen.commands[-1].tool[2]
                return np.zeros(3),np.max(self.target.points[:,2])+.03-z,z

        result,policy = episode(policy=Snagged(Centered()))
        self.assertFalse(result["success"])
        self.assertEqual(result["stop"].code,"release_uncertain")
        self.assertNotIn("release_uncertain",RETRY_WITHOUT_SKILL)
        self.assertEqual([r["kind"] for r in policy.episode.recoveries],["knocked"])
        self.assertLess(result["evidence"]["distractor_max_motion_m"],.002)

    def test_a_second_knock_ends_the_request_for_good(self):
        """Trying a third time pushed the object into a neighbour (63000097, 63002047)."""
        class Clumsy(GraspPolicy):
            def _after_open_hand(self, seen, now):
                with mock.patch("pipeline.training.grasp_policy.visibility",return_value=(0.,1.,0.)):
                    return super()._after_open_hand(seen,now)

        result,policy = episode(policy=Clumsy(Centered()))
        self.assertEqual([r["kind"] for r in policy.episode.recoveries],["knocked","knocked"])
        self.assertEqual(result["stop"].code,"knocked")
        self.assertFalse(result["success"])
        self.assertNotIn("knocked",RETRY_WITHOUT_SKILL)     # the service may not start over either
        self.assertLess(result["evidence"]["distractor_max_motion_m"],.002)

    def test_a_lift_ends_at_once_when_the_object_stays_behind(self):
        tops = [0.]

        def disturb(bench, data, phase):
            data.xfrc_applied[bench.props[0]] = 0.
            if phase=="lift" and len(policy.episode.attempts)==1:
                data.xfrc_applied[bench.props[0],2] = -60.
                now = policy.plan[2]
                tops.append(to_base(data.xpos[bench.hand])[2]-now)

        policy = GraspPolicy(Centered())
        result,_ = episode(disturb=disturb,policy=policy)
        self.assertIn(result["stop"].code,LOST)
        self.assertEqual(len(policy.episode.attempts),1)
        self.assertLess(max(tops),.065)
        self.assertLess(result["evidence"]["distractor_max_motion_m"],.002)


class PlacementRoomTests(unittest.TestCase):
    """A carried object is only set down, or carried past, where neighbours have room for the parts nobody has seen."""
    def ready(self, wall, place="right"):
        """A policy holding a small block at (.6, .1), with a block-shaped neighbour and an otherwise clear surface."""
        grid = lambda x,y,z: np.stack(np.meshgrid(x,y,z),axis=-1).reshape(-1,3)
        side = np.linspace(-.02,.02,12)
        policy = GraspPolicy(Centered(),place=place)
        policy.reset(Target(grid(.6+side,.1+side,np.linspace(-.17,-.13,5)),-.18,(.6,.1,-.15),
                            grid(*wall),np.empty((0,3))),G1)
        self.assertIsNone(policy._replan())
        policy.plan = np.array((.6,.1,-.155,0.))
        return policy,grid(np.arange(.3,.9,.005),np.arange(-.4,.4,.005),(-.18,))

    def test_placing_leaves_room_for_the_unseen_backs_of_neighbours(self):
        """A wall across the lane, ever further away. Too near for the parts nobody has seen means no space."""
        found = []
        for edge in (-.10,-.12,-.14,-.16,-.18):
            policy,surface = self.ready((np.arange(.40,.80,.01),np.arange(edge-.03,edge+.001,.005),(-.15,-.14)))
            spot = policy._spot(surface)
            found.append(spot is not None)
            if spot is not None:
                self.assertTrue(grasp_model.clear(spot[None],policy.target,G1,margin=.031)[0],edge)
                moved = policy.target.points[:,:2]+spot[:2]-policy.plan[:2]
                self.assertGreater(min(np.min(np.linalg.norm(policy.clutter[:,:2]-p,axis=1)) for p in moved),.031)
        self.assertEqual(found,[False,False,True,True,True])

    def test_the_carried_object_passes_above_a_tall_neighbour(self):
        policy,_ = self.ready((np.arange(.58,.62,.01),np.arange(-.10,-.06,.01),(-.10,-.02)))
        policy.plan[2] = -.10       # held .08 above its base
        policy.goal_spot = policy.plan+(0.,-.3,0.,0.)
        now = Setpoint(tuple(policy.plan[:3]+(0.,0.,.125)),0.,G1.jaw_max)
        for _ in range(60):
            step = policy._carry(None,now)
            if math.dist(step.tool[:2],policy.plan[:2])>.05:
                break
            now = limit(G1,now,step,.05)
        self.assertGreater(now.tool[2]-.08,-.02+.02)

    def test_an_object_that_creeps_is_not_carried_over_a_neighbour(self):
        across,clear = (np.arange(.3,.9,.01),np.arange(.03,.04,.005),(-.15,-.14)),(np.arange(.58,.62,.01),np.arange(.30,.34,.01),(-.15,-.14))
        for wall,allowed in ((across,False),(clear,True)):
            policy,surface = self.ready(wall)
            usual = policy._spot(surface)
            self.assertIsNotNone(usual)
            policy.creeping = True
            spot = policy._spot(surface)
            self.assertEqual(spot is not None,allowed)
            if allowed:                     # with a clear way nothing changes
                np.testing.assert_allclose(spot,usual)

    def test_a_creeping_object_with_no_clear_way_is_put_back_and_the_reason_says_so(self):
        with mock.patch("pipeline.training.grasp_policy.CREEP",-1.),mock.patch.object(GraspPolicy,"_passes_over",lambda *_:True):
            policy = GraspPolicy(Centered(),place="right")
            result,_ = episode(policy=policy)
        self.assertEqual(result["stop"].code,"no_space")
        self.assertIn("slipping",result["stop"].reason)
        last,first = result["telemetry"].samples[-1][1][0],result["telemetry"].starts[0]
        self.assertLess(math.dist(last[:2],first[:2]),.03)
        self.assertFalse(result["evidence"]["distractor_contact"])

    def test_without_room_the_object_goes_straight_back_down(self):
        class Full(GraspPolicy):
            _spot = lambda self,surface: None
            path = ()

            def act(self, seen):
                if self.phase in ("lower","open","retreat") and self.goal_spot is not None:
                    self.path += (seen.commands[-1].tool,)
                return super().act(seen)

        policy = Full(Centered(),place="right")
        result,_ = episode(policy=policy)
        self.assertEqual(result["stop"].code,"no_space")
        self.assertLess(max(p[2] for p in policy.path)-policy.plan[2],.127)
        self.assertLess(max(math.dist(p[:2],policy.plan[:2]) for p in policy.path),.005)
        last,first = result["telemetry"].samples[-1][1][0],result["telemetry"].starts[0]
        self.assertLess(math.dist(last[:2],first[:2]),.03)
        self.assertFalse(result["evidence"]["distractor_contact"])


if __name__=="__main__":
    unittest.main()
