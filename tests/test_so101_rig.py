"""The SO-101's hand-written geometry against its pinned model, and the grading of its one-sided jaw."""
import ast
import math
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from pipeline.training import robots, so101_bench as B, so101_rig as R
from pipeline.training.grasp_policy import GraspPolicy
from pipeline.training.policy_interface import Setpoint, Target, limit
from pipeline.training.semantic_evaluator import LiftTelemetry
from tests.rig_episode import variation

FILES = Path(R.__file__).parent


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = B.So101Bench(variation())
        cls.data,_ = cls.bench.reset()

    def tip(self, side):
        """The innermost contact bead of one finger, in the base frame."""
        geom = self.bench.model.geom(("fixed","moving")[side]+"_jaw_sph_tip1").id
        return np.array(B.to_base(self.data.geom_xpos[geom]))

    def put(self, tool, yaw, jaw):
        self.data.qpos[self.bench.q] = self.bench.signals(self.bench.command(Setpoint(tool,yaw,jaw)))
        mj.mj_forward(self.bench.model,self.data)

    def test_the_point_between_the_pads_stays_put_while_one_jaw_closes(self):
        for tool,yaw in (((.22,.05,-.06),.4),((.30,-.10,0.),-1.2),((.18,.12,.05),-2.)):
            yaw = R.SO101.wind((*tool,yaw))
            middles = []
            for jaw in (0.,.02,.035):
                self.put(tool,yaw,jaw)
                pan = -R.solve(tool,yaw,R.width(jaw))[0][0]
                tilt = R.lean(math.hypot(tool[0]-R.PAN_X,tool[1]))
                level = -math.sin(yaw),math.cos(yaw)
                across = np.array(R._hand(0.,0.,0.,pan,math.sin(tilt),math.cos(tilt),level,0.)[1])     # the jaw's own axis
                a,b = self.tip(0),self.tip(1)
                middles.append((a+b)@across/2)
                self.assertLess(abs((b-a)@across-R.width(jaw)),.0025)
                self.assertGreater((b-a)@across,0.)
            self.assertLess(np.ptp(middles),.002)
            self.assertLess(abs(np.mean(middles)-np.array(tool)@across),.003)

    def test_a_straight_lift_keeps_the_lean_and_respects_the_joints(self):
        rng = np.random.default_rng(5)
        for _ in range(40):
            now = Setpoint(R.SO101.home,0.,0.)
            for _ in range(10):
                goal = Setpoint(tuple(rng.uniform(R.SO101.low,R.SO101.high)),rng.uniform(-3,3),rng.uniform(0,.042))
                after = limit(R.SO101,now,goal,.05)
                self.assertLessEqual(np.max(np.abs(R.pose(after)-R.pose(now))),R.JOINT_SPEED*.05+1e-6)
                self.assertTrue(R.within(R.pose(after)[:5]))
                now = after

    def test_no_wrist_angle_is_out_of_range_where_the_hand_travels(self):
        # At the old ceiling some were, and the arm stalled on its way to a grasp that it had accepted.
        for radius in np.linspace(*R.REACH,8):
            for yaw in np.linspace(-math.pi,math.pi,12,endpoint=False):
                joints,miss = R.solve((R.PAN_X+radius,0.,R.CEILING),yaw,2*R.JAW_MAX)
                self.assertLessEqual(miss,0.)
                # The roll joint has an end stop, so it alone cannot make every angle. ``wind`` and ``reaches`` handle that.
                self.assertTrue(np.all((joints>=R.LOW[:5]+R.MARGIN)[:4]&(joints<=R.HIGH[:5]-R.MARGIN)[:4]),(radius,yaw))

    def test_it_never_accepts_a_grasp_that_it_could_not_lift_from(self):
        rng = np.random.default_rng(6)
        rows = np.column_stack((rng.uniform(R.SO101.low,R.SO101.high,(600,3)),rng.uniform(-3.1,3.1,600)))
        for x,y,z,yaw in rows[R.SO101.reaches(rows)]:
            top = z+R.SO101.rise
            self.assertLessEqual(top,R.CEILING+1e-9)
            joints,miss = R.solve((x,y,top),yaw,.02)
            self.assertLessEqual(miss,0.)
            self.assertTrue(R.within(joints))


    def test_a_held_object_is_turned_when_the_wrist_cannot_keep_its_angle(self):
        """Grasps from development scenes on an empty counter, so only the wrist can stand in the way."""
        rig = R.SO101
        side = np.linspace(-.02,.02,9)
        x,y = (v.ravel() for v in np.meshgrid(np.arange(-.05,.42,.005),np.arange(-.33,.27,.005)))
        counter = np.column_stack((x,y,np.full(len(x),-R.MOUNT)))
        for place,plan,turns in (("back",(.221,.189,-.077,-3.491),True),("forward",(.179,.255,-.036,2.094),True),
                                 ("forward",(.225,-.232,-.078,-1.885),False),
                                 # Two that were carried toward a spot past the wrist's end stop until time ran out.
                                 ("right",(.211,.024,-.036,1.047),None),("left",(.21,.006,-.079,-4.189),None)):
            plan = np.array(plan)
            self.assertTrue(rig.reaches(plan[None])[0])
            block = np.stack(np.meshgrid(plan[0]+side,plan[1]+side,np.linspace(-.09,-.05,5)),axis=-1).reshape(-1,3)
            policy = GraspPolicy(None,place=place)
            policy.rig,policy.plan,policy.clutter,policy.creeping = rig,plan,np.empty((0,3)),False
            policy.target = Target(block,-R.MOUNT,tuple(plan[:3]),policy.clutter,counter)
            spot = policy._spot(counter)
            self.assertIsNotNone(spot,plan)
            self.assertTrue(rig.reaches(spot[None])[0])
            self.assertAlmostEqual(rig.wind(spot),spot[3],places=6)
            turn = spot[3]-plan[3]
            if turns is not None:
                self.assertEqual(abs(turn)>.2,turns)
            self.assertLessEqual(abs(turn),math.pi/2+1e-9)
            # The object goes where the policy will look for it, and the hand keeps its place on it.
            arm = plan[:2]-np.median(block[:,:2],axis=0)
            arm = np.array((math.cos(turn)*arm[0]-math.sin(turn)*arm[1],math.sin(turn)*arm[0]+math.cos(turn)*arm[1]))
            np.testing.assert_allclose(spot[:2]-arm,policy.landing,atol=1e-9)

    def test_it_sets_down_where_the_camera_can_see_the_object_if_it_can(self):
        """The view starts just before the arm's own block. An object put down closer than that was reported as lost."""
        low = robots.get("so101").volume[0][0]
        self.assertGreater(low,.012+.055)               # the block's front, from so101_bench.build
        side = np.linspace(-.02,.02,9)
        x,y = (v.ravel() for v in np.meshgrid(np.arange(-.05,.42,.005),np.arange(-.33,.27,.005)))
        counter = np.column_stack((x,y,np.full(len(x),-R.MOUNT)))
        plan = np.array((.21,.223,-.03,1.571))          # the bottle of development scene 62700011
        block = np.stack(np.meshgrid(plan[0]+side,plan[1]+side,np.linspace(-.09,-.01,7)),axis=-1).reshape(-1,3)
        policy = GraspPolicy(None,place="back")
        policy.rig,policy.plan,policy.clutter,policy.creeping = R.SO101,plan,np.empty((0,3)),False
        policy.target = Target(block,-R.MOUNT,tuple(plan[:3]),policy.clutter,counter)
        self.assertIsNotNone(policy._spot(counter))
        self.assertGreater(policy.landing[0]-.02,low)

    def test_the_outline_follows_the_fingers_as_the_jaw_closes(self):
        """What the camera sees of the fingers counts as hand, and what lies between the pads does not."""
        m,d = self.bench.model,self.data
        fingers = [i for i in self.bench.sides if m.geom_type[i]==mj.mjtGeom.mjGEOM_BOX]
        corners = np.array(np.meshgrid(*[(-1.,0.,1.)]*3)).reshape(3,-1).T
        for tool in ((.20,.05,-.05),(.27,-.12,0.),(.33,.04,-.02)):
            for turn in (0.,1.,-1.2):
                yaw = R.SO101.wind((*tool,turn+math.atan2(tool[1],tool[0]-R.PAN_X)))
                self.assertTrue(R.within(R.solve(tool,yaw,R.width(0.))[0]))      # else the model stops short of the pose
                c,s = math.cos(yaw),math.sin(yaw)
                for jaw in (0.,.02,.035):
                    self.put(tool,yaw,jaw)
                    for i in fingers:
                        points = d.geom_xpos[i]+(corners*m.geom_size[i])@d.geom_xmat[i].reshape(3,3).T
                        q = np.array([B.to_base(p) for p in points])-tool
                        q = np.column_stack((c*q[:,0]+s*q[:,1],c*q[:,1]-s*q[:,0],q[:,2]))
                        self.assertTrue(R.SO101.on_hand(q,tool,yaw,jaw,.005).all(),(m.geom(i).name,tool,turn,jaw))
                    if jaw<.03:
                        self.assertFalse(R.SO101.on_hand([(-R.AHEAD,0.,0.)],tool,yaw,jaw,.003).any())

    def test_the_hand_trails_its_command_by_what_the_rig_says(self):
        """Lifting at full speed, one command per camera frame. A wrong value reads as an object that slides."""
        frame,z = .05,-.07
        ticks = round(frame/self.bench.dt)
        data,_ = self.bench.reset()
        at = lambda height: self.bench.command(Setpoint((.24,.03,height),R.SO101.wind((.24,.03,height,.3)),.02))
        data.qpos[self.bench.q] = data.ctrl[self.bench.ctrl] = self.bench.signals(at(z))
        mj.mj_forward(self.bench.model,data)
        tip = self.bench.model.geom("fixed_jaw_sph_tip1").id
        start,step = data.geom_xpos[tip][2],R.SO101.speed*frame
        behind = []
        for k in range(8):
            for i in range(1,ticks+1):
                self.bench.drive(data,at(z+step*(k+i/ticks)))
                mj.mj_step(self.bench.model,data)
            behind.append((step*(k+1)-(data.geom_xpos[tip][2]-start))/step)
        self.assertLess(abs(np.mean(behind[3:])-R.SO101.trail),.25,behind)


class Boundaries(unittest.TestCase):
    def test_the_rig_knows_nothing_of_the_simulator(self):
        tree = ast.parse((FILES/"so101_rig.py").read_text())
        names = {n.module or "" for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)}
        names |= {a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names}
        self.assertEqual(names,{"dataclasses","math","numpy","policy_interface"})

    def test_shared_policy_code_names_no_robot(self):
        for name in ("grasp_policy.py","grasp_model.py","policy_perception.py","policy_interface.py"):
            text = (FILES/name).read_text().lower()
            self.assertNotIn("so101",text,name)


class Grading(unittest.TestCase):
    """The mapping may name the contacts. It may not change a rule."""
    def test_the_rules_are_inherited(self):
        self.assertIs(B.RobotContacts.evaluate,LiftTelemetry.evaluate)

    def test_every_solid_of_the_arm_is_a_finger_or_a_body(self):
        bench = B.So101Bench(variation())
        m = bench.model
        arm = {i for i in range(m.ngeom) if m.body_rootid[m.geom_bodyid[i]]==bench.base and (m.geom_contype[i] or m.geom_conaffinity[i])}
        self.assertEqual(arm|{m.geom("arm_block").id},set(bench.sides)|set(bench.body_geoms))
        self.assertFalse(set(bench.sides)&set(bench.body_geoms))
        self.assertEqual({m.body(m.geom_bodyid[i]).name for i,s in bench.sides.items() if s==1},{B.FINGERS[1]})

    def test_positions_survive_the_turn_into_the_grading_frame(self):
        bench = B.So101Bench(variation())
        data,_ = bench.reset()
        seen = bench.telemetry(data)
        seen.sample(data,1)
        for body,point in zip(bench.props,seen.samples[-1][1],strict=True):
            np.testing.assert_allclose(seen.world(point),data.xpos[body],atol=1e-12)


class Rolling(unittest.TestCase):
    def test_a_round_object_that_is_pushed_comes_to_rest(self):
        """A lemon and an apple are set rolling at 0.2 m/s. Without rolling friction neither ever stops."""
        for name in ("lemon","apple"):
            with self.subTest(name=name):
                bench = B.So101Bench(variation(categories=(name,)))
                model,(data,home) = bench.model,bench.reset()
                prop = bench.props[0]
                joint = model.body_jntadr[prop]
                at,to = model.jnt_qposadr[joint],model.jnt_dofadr[joint]
                data.qpos[at:at+2] = 1.10,.72
                speeds = []
                for i in range(900):
                    if i==100:
                        height = data.xipos[prop][2]-bench.place.counter
                        data.qvel[to+1] = .2
                        data.qvel[to+3:to+6] = data.xmat[prop].reshape(3,3).T@np.array((-.2/height,0.,0.))
                    bench.drive(data,home)
                    mj.mj_step(model,data)
                    speeds.append(np.linalg.norm(data.cvel[prop][3:]))
                self.assertGreater(max(speeds[100:]),.1)
                self.assertLess(max(speeds[-100:]),.003)
                self.assertGreater(data.xipos[prop][2],bench.place.counter)


if __name__=="__main__":
    unittest.main()
