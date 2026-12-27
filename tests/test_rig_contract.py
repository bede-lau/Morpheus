"""What every robot in pipeline.training.robots must do before a policy may drive it. A new robot is tested by being listed."""
import math
import unittest

import mujoco as mj
import numpy as np

from pipeline.training import robots
from pipeline.training.grasp_policy import GraspPolicy
from pipeline.training.kitchen_manipulation_physics import STATIONS
from pipeline.training.policy_interface import InvalidObservation, Look, Setpoint, Target, limit
from pipeline.training.vision_hooks import CameraFault
from tests.rig_episode import episode, variation

DT = .05
STOPS = ("blind","stale_observation","invalid_observation")


def poses(rig, rng, count):
    """Random grasps that the rig says it can make."""
    rows = np.empty((0,4))
    while len(rows)<count:
        tool = rng.uniform(rig.low,rig.high,(400,3))
        some = np.column_stack((tool,rng.uniform(-math.pi,math.pi,400)))
        rows = np.concatenate((rows,some[rig.reaches(some)]))
    return rows[:count]


class RigContract:
    """One test case per robot is made from this at the end of the file."""
    name = None

    def setUp(self):
        self.robot = robots.get(self.name)

    def test_limits_hold_for_every_step_and_every_goal(self):
        robot = self.robot
        rig,rng = robot.rig,np.random.default_rng(1)
        now = Setpoint(rig.home,0.,0.)
        for _ in range(300):
            goal = Setpoint(tuple(rng.uniform(-2,2,3)),rng.uniform(-6,6),rng.uniform(-1,1))
            step = limit(rig,now,goal,DT)
            self.assertLessEqual(math.dist(step.tool,now.tool),rig.speed*DT+1e-9)
            self.assertLessEqual(abs(step.yaw-now.yaw),rig.yaw_speed*DT+1e-9)
            self.assertLessEqual(abs(step.jaw-now.jaw),rig.jaw_speed*DT+1e-9)
            self.assertTrue(-1e-9<=step.jaw<=rig.jaw_max+1e-9)
            np.testing.assert_allclose(rig.nearest(step.tool),step.tool,atol=1e-6)
            now = step

    def test_a_goal_that_is_not_a_number_is_refused(self):
        robot = self.robot
        home = Setpoint(robot.rig.home,0.,0.)
        for bad in (Setpoint((math.nan,0.,0.),0.,0.),Setpoint(robot.rig.home,math.inf,0.),Setpoint(robot.rig.home,0.,math.nan)):
            with self.assertRaises(InvalidObservation):
                limit(robot.rig,home,bad,DT)

    def test_every_grasp_it_accepts_can_be_driven_to(self):
        robot = self.robot
        rig = robot.rig
        for row in poses(rig,np.random.default_rng(2),12):
            yaw,now = rig.wind(row),Setpoint(rig.home,0.,0.)
            self.assertAlmostEqual(math.remainder(yaw-row[3],2*math.pi),0.,places=6)
            for goal in (Setpoint((*row[:2],rig.high[2]),yaw,0.),Setpoint(tuple(row[:3]),yaw,0.)):
                for _ in range(200):
                    now = limit(rig,now,goal,DT)
                self.assertLess(math.dist(now.tool,goal.tool),.003,row)
                self.assertLess(abs(now.yaw-goal.yaw),.02,row)

    def test_it_can_draw_back_from_every_grasp_and_go_on_to_the_next(self):
        rig,now = self.robot.rig,None
        for row in poses(rig,np.random.default_rng(4),40):
            yaw = rig.wind(row)
            above = Setpoint((*row[:2],rig.high[2]),yaw,0.)
            goals = [above,Setpoint(tuple(row[:3]),yaw,0.),above,Setpoint((*rig.aside(row[:3]),rig.high[2]),yaw,0.)]
            now = now or Setpoint(rig.home,0.,0.)
            for goal in goals:
                for _ in range(200):
                    now = limit(rig,now,goal,DT)
                self.assertLess(math.dist(now.tool,goal.tool),.003,(row,goal))
                self.assertLess(abs(now.yaw-goal.yaw),.02,(row,goal))

    def carrier(self, plan, spot, support):
        """A policy that has just lifted something at ``plan`` and is about to put it down at ``spot``."""
        policy = GraspPolicy(None,place="left")
        policy.rig,policy.plan,policy.goal_spot = self.robot.rig,plan,spot
        policy.target = Target(np.array((plan[:3],plan[:3])),support,tuple(plan[:3]),np.empty((0,3)),np.empty((0,3)))
        policy.clutter,policy.travel,policy.wait = policy.target.clutter,self.robot.rig.high[2]-.02,0
        policy.shift,policy.creeping = None,False
        return policy

    def test_a_carry_and_the_way_back_reach_their_end(self):
        rig,rng = self.robot.rig,np.random.default_rng(6)
        rows = poses(rig,rng,60)
        done = 0
        for plan in rows:
            plan = np.array((*plan[:3],rig.wind(plan)))
            if plan[2]+rig.rise>rig.high[2]:      # stepping aside does not cap its height yet, see issue 33
                continue
            for other in rows:
                spot = np.array((*other[:2],plan[2],plan[3]))
                if (not .10<math.dist(plan[:2],spot[:2])<.30 or not rig.reaches(spot[None])[0]
                        or abs(rig.wind(spot)-spot[3])>1e-6):
                    continue
                policy = self.carrier(plan,spot,plan[2]-.03)
                now = Setpoint((*plan[:2],plan[2]+rig.rise),plan[3],rig.jaw_max)
                for phase,end in (("carry",spot),("step_aside",plan)):
                    policy.phase = phase
                    for _ in range(200):
                        action = getattr(policy,"_"+phase)(None,now)
                        if isinstance(action,Look) or policy.phase!=phase:
                            break
                        now = limit(rig,now,action,DT)
                    self.assertTrue(isinstance(action,Look) or policy.phase!=phase,(phase,plan,spot,now))
                    self.assertLess(math.dist(now.tool[:2],end[:2]),.02)
                done += 1
                break
        self.assertGreater(done,10)

    def test_the_simulated_hand_is_where_the_rig_says(self):
        robot = self.robot
        rig,bench = robot.rig,robot.bench(variation())
        data,_ = bench.reset()
        for x,y,z,yaw in poses(rig,np.random.default_rng(3),20):
            yaw = rig.wind((x,y,z,yaw))
            data.qpos[bench.q] = bench.signals(bench.command(Setpoint((x,y,z),yaw,0.)))
            mj.mj_forward(bench.model,data)
            c,s = np.cos(yaw),np.sin(yaw)
            solids = rig.hand((x,y,z),yaw)
            across = {0:[],1:[]}
            for geom,side in bench.sides.items():
                dx,dy,dz = np.subtract(robot.to_base(data.geom_xpos[geom]),(x,y,z))
                at = np.array((c*dx+s*dy,-s*dx+c*dy,dz))
                across[side].append(at[1])
                gaps = [np.max(np.abs(at-center)-half) for center,half in solids]
                self.assertLess(min(gaps),.012,"a finger is outside the solids that the policy avoids obstacles with")
            # The tool point lies between the two fingers.
            self.assertLess(np.mean(across[0])*np.mean(across[1]),0.)

    def test_it_can_step_aside_when_it_already_travels_at_its_highest(self):
        """Tall things on the counter set the travel height. The hand then waited for a height it could never reach."""
        rig = self.robot.rig
        for row in poses(rig,np.random.default_rng(7),10):
            policy = GraspPolicy(None,place="left")
            policy.rig,policy.travel = rig,rig.high[2]
            policy.plan = policy.goal_spot = np.array((*row[:3],rig.wind(row)))
            now = Setpoint((*row[:2],rig.high[2]-.03),policy.plan[3],0.)
            for _ in range(60):
                action = policy._step_aside(None,now)
                if isinstance(action,Look):
                    break
                now = limit(rig,now,action,DT)
            self.assertIsInstance(action,Look,(row,now))

    def test_after_a_slip_the_hand_goes_straight_up_and_then_back(self):
        rig = self.robot.rig
        for row in poses(rig,np.random.default_rng(5),25):
            now = Setpoint(tuple(map(float,row[:3])),float(rig.wind(row)),0.)
            clear = float(min(rig.high[2],row[2]+.10))
            policy = GraspPolicy(None)
            policy.rig = rig
            policy._withdraw_for("release",clear)
            policy._between = lambda seen:None
            checked = False
            for _ in range(200):
                goal = getattr(policy,"_"+policy.phase)(None,now)
                if isinstance(goal,Look):
                    if policy.pending=="clearance":
                        self.assertFalse(checked)
                        self.assertGreaterEqual(now.tool[2],clear-.004)
                        self.assertIsNone(policy._after_clearance(None,now))
                        checked = True
                        continue
                    self.assertEqual(policy.pending,"release")
                    break
                if not checked or now.tool[2]<clear-.004:
                    np.testing.assert_allclose(goal.tool[:2],now.tool[:2],atol=1e-9)
                if now.tool[2]<min(row[2]+.05,clear)-.001:      # a round object may still lean on a finger
                    self.assertLessEqual(goal.tool[2]-now.tool[2],.0031)
                now = limit(rig,now,goal,DT)
            self.assertTrue(checked)
            self.assertIsInstance(goal,Look,"the hand never got back")
            self.assertEqual(policy.pending,"release")

    def test_the_trainer_can_label_a_good_grasp(self):
        # The arm once moved at a fifth of its speed in training only, so every grasp was labelled a failure.
        from pipeline.training import train_grasp

        robot = train_grasp.ROBOTS[self.name]()
        self.assertIs(robot.rig,self.robot.rig)
        scenes = [train_grasp.examples(seed,robot) for seed in range(62100000,62100005)]
        held = np.concatenate([s[2][:,1] for s in scenes if s is not None])
        self.assertEqual(set(held.tolist()),{True,False})

    def test_it_starts_clear_of_objects_with_all_of_them_in_view(self):
        from pipeline.training.semantic_perception import discover_candidates
        from pipeline.training.vision_camera import HeadCamera

        robot = self.robot
        for station,place in STATIONS.items():
            scene = variation(station=station)
            bench = robot.bench(scene)
            data,_ = bench.reset()
            self.assertFalse({int(g) for pair in data.contact.geom for g in pair}&(set(bench.sides)|set(bench.body_geoms)))
            sensor = HeadCamera(bench.model,kitchen=place.kitchen,manipulating=True,visuals=bench.visuals,scale=4,
                                pose=robot.pose(place))
            if robot.replaced is not None:
                sensor.replaced = robot.replaced
            frame = sensor.capture(data,step=0,phase="test")
            calibration = dict(sensor.calibration,pixel_scale=4)
            if robot.volume is not None:
                calibration["work_volume"] = robot.volume
            else:
                from pipeline.training.vision_perception import WORK_VOLUMES
                calibration["work_volume"] = WORK_VOLUMES["manipulation"]
            found = discover_candidates(frame.rgb,frame.depth,calibration)
            for item in scene["semantic_objects"]:
                at = robot.to_base((*item["xy"],0.))[:2]
                self.assertLess(min(math.dist(at,c.estimate.pos_base[:2]) for c in found),.035,item["category"])


class CameraLoss:
    name = None

    """No robot may receive a command after its camera fails."""
    def stopped(self, fault, phase, stream):
        now = dict(phase="start",steps=0)
        hook = CameraFault(fault,lambda:now["phase"]==phase,lambda:now["steps"],stream=stream)

        def step():
            now["steps"] += 1

        result,_ = episode(self.name,hook=hook,disturb=lambda bench,data,phase:now.update(phase=phase),on_step=step)
        self.assertIsNotNone(hook.at,"the fault never reached the camera")
        self.assertEqual(now["steps"]-hook.at,0)
        self.assertFalse(result["success"])
        self.assertIn(result["stop"].code,STOPS)

    def test_no_command_follows_a_lost_or_stale_camera(self):
        for fault,phase,stream in (("black_rgb","travel","both"),("zero_time","descend","both"),
                                   ("half_nan_depth","lift","tracking"),("black_rgb","lift","detail")):
            with self.subTest(fault=fault,phase=phase,stream=stream):
                self.stopped(fault,phase,stream)

    def test_a_healthy_camera_ends_in_a_verified_lift(self):
        result,_ = episode(self.name)
        self.assertTrue(result["success"],(result["stop"],result["evidence"]))


class Library(unittest.TestCase):
    def test_a_robot_never_runs_a_skill_of_another(self):
        from pipeline.training import vision_manipulation as V
        keys = {V._key("Pick up the lemon",name) for name in robots.NAMES}
        self.assertEqual(len(keys),len(robots.NAMES))

    def test_an_unknown_robot_is_refused(self):
        with self.assertRaises(ValueError):
            robots.get("roomba")


for _name in robots.NAMES:
    for _case in (RigContract,CameraLoss):
        _title = f"{_case.__name__}_{_name}"
        globals()[_title] = type(_title,(_case,unittest.TestCase),dict(name=_name,__doc__=_case.__doc__))


if __name__=="__main__":
    unittest.main()
