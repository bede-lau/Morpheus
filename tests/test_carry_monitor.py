"""Issue 33: a carry ends on the first fresh frame that no longer shows the chosen object in the hand."""
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from pipeline.training import carry_monitor as C, grasp_model, semantic_model, semantic_owl, vision_manipulation as V
from pipeline.training.discovery_service import RETRY_WITHOUT_SKILL, DiscoveryJobs
from pipeline.training.grasp_policy import GraspPolicy
from pipeline.training.kitchen_manipulation_physics import STATIONS
from pipeline.training.policy_interface import Detail, PolicyInput, Setpoint, Target
from pipeline.training.policy_rig import G1, to_base
from pipeline.training.semantic_lift import ControlCounter
from pipeline.training.vision_camera import calibration
from pipeline.training.vision_hooks import CameraFault
from tests.test_manipulation_faults import SCENE, TASK, Lowest
from tests.test_manipulation_policy import Centered, episode

SUPPORT = -.18
RED,GREEN,GREY,HAND = (200,60,50),(60,190,70),(125,125,125),(69,87,107)
CAMERA = calibration(2)
_T = np.asarray(CAMERA["T_mount_camera"]).reshape(4,4)
_V,_U = np.mgrid[0:CAMERA["height"],0:CAMERA["width"]]
RAYS = np.stack(((_U-CAMERA["cx"])/CAMERA["fx"],(_V-CAMERA["cy"])/CAMERA["fy"],np.ones(_U.shape)),axis=-1)@_T[:3,:3].T


def draw(tool, jaw, held=None, others=()):
    """RGB-D picture of a flat surface, the open or closed hand and some boxes, by casting the camera's own rays."""
    depth,rgb = np.full(_U.shape,np.inf),np.zeros((*_U.shape,3),np.uint8)
    solids = [((.6,0.,SUPPORT-.02),(.5,.6,.02),GREY)]
    for i,(center,half) in enumerate(G1.boxes):
        center = np.array(center)-(0.,np.sign(center[1])*jaw if i else 0.,0.)
        solids.append((center+tool,half,HAND))
    solids += [(np.add(tool,held[0]),held[1],held[2])] if held else []
    for center,half,color in (*solids,*others):
        with np.errstate(divide="ignore",invalid="ignore"):
            a,b = (np.subtract(center,half)-_T[:3,3])/RAYS,(np.add(center,half)-_T[:3,3])/RAYS
        near,far = np.minimum(a,b).max(axis=-1),np.maximum(a,b).min(axis=-1)
        hit = (near<far)&(near>0)&(near<depth)
        depth[hit],rgb[hit] = near[hit],color
    return rgb,np.where(np.isfinite(depth),depth,0.).astype(np.float32)


class Bench:
    """A hand that closes on a red block, lifts it and moves on, one frame at a time."""
    start = np.array((.6,0.,-.155))
    block = (.025,.022,.025)

    def __init__(self):
        self.t,self.tool,self.jaw = 0.,self.start+(0.,0.,.2),0.
        self.others = [((.6,.2,-.15),(.03,.03,.03),GREEN)]
        self.offset,self.color = np.zeros(3),RED
        self.there = True
        self.intruder = None        # (offset, color) of another block of the same size
        self.turned = 0.            # share of the block that shows its other, green side
        rgb,depth = draw((.3,-.2,.1),0.,others=[*self.others,(self.start,self.block,RED)])
        self.monitor = C.CarryMonitor(G1)
        grid = lambda c,h: np.stack(np.meshgrid(*[np.linspace(a-b,a+b,31) for a,b in zip(c,h)]),axis=-1).reshape(-1,3)
        top = lambda c,h: grid(c,h)[np.isclose(grid(c,h)[:,2],c[2]+h[2])]
        clutter = np.concatenate([top(c,h) for c,h,_ in self.others])
        self.monitor.reset(Target(top(self.start,self.block),SUPPORT,tuple(self.start),clutter,np.empty((0,3))),
                           Detail(rgb,depth,CAMERA))

    def frame(self, tool=None, jaw=None):
        before = Setpoint(tuple(self.tool),0.,self.jaw)
        self.tool,self.jaw = self.tool if tool is None else np.asarray(tool,float),self.jaw if jaw is None else jaw
        now = Setpoint(tuple(self.tool),0.,self.jaw)
        self.t += .05
        at,_,grip = C.hand_pose((before,now),G1)
        rgb,depth = draw(at,grip,held=((-.011,0.,0.)+self.offset,self.block,self.color) if self.jaw and self.there else None,
                         others=[*self.others,*([(at+(-.011,0.,0.)+self.intruder[0],self.block,self.intruder[1])] if self.intruder else [])])
        side = np.argwhere((rgb==RED).all(axis=-1))
        rgb[tuple(side[np.argsort(side[:,1])][:round(self.turned*len(side))].T)] = GREEN
        return self.monitor.observe(PolicyInput(self.t,rgb,depth,CAMERA,(before,now),None))

    def carry(self, frames=12):
        """Up to ``frames`` frames of a normal carry. Returns the first stop."""
        for tool,jaw in ((self.start+(0.,0.,.2),0.),(self.start,0.),(self.start,.05),(self.start,.05)):
            stop = self.frame(tool,jaw)
            if stop is not None:
                return stop
        return self.go(frames)

    def go(self, frames):
        for _ in range(frames):
            step = (0.,0.,.012) if self.tool[2]<-.03 else (0.,-.012,0.)
            stop = self.frame(self.tool+step)
            if stop is not None:
                return stop
        return None


def cover(bench):
    """Something comes between the camera and the hand, away from both."""
    bench.others.append((bench.tool+.4*(_T[:3,3]-bench.tool),(.07,.07,.07),GREY))


EVENTS = dict(
    loss=(lambda b:setattr(b,"there",False),"carry_lost"),
    identity=(lambda b:setattr(b,"color",GREEN),"identity_conflict"),
    slip=(lambda b:setattr(b,"offset",np.array((0.,0.,.035))),"carry_slipping"),
    cover=(cover,"carry_unseen"),
    neighbour=(lambda b:b.others.clear(),"neighbour_moved"),
)


class MonitorTests(unittest.TestCase):
    def test_open_hand_clearance_uses_the_visible_surface_above_the_counter(self):
        bench = Bench()
        tool = bench.start+(0.,0.,.1)
        now = Setpoint(tuple(tool),0.,0.)
        for snag in (False,True):
            policy = GraspPolicy(None)
            policy.reset(bench.monitor.target,G1)
            policy.skin = np.array([HAND])
            held = ((-.011,0.,0.),bench.block,RED) if snag else None
            others = bench.others if snag else [*bench.others,(bench.start,bench.block,RED)]
            rgb,depth = draw(tool,0.,held,others)
            seen = PolicyInput(.05,rgb,depth,CAMERA,(now,now),None,Detail(rgb,depth,CAMERA))
            stop = policy._after_clearance(seen,now)
            if snag:
                self.assertEqual(stop.code,"release_uncertain")
            else:
                self.assertIsNone(stop)
                self.assertEqual(policy.phase,"draw_back")

    def test_a_healthy_carry_and_set_down_never_stops(self):
        bench = Bench()
        self.assertIsNone(bench.carry(30))
        down = (*bench.tool[:2],Bench.start[2])
        while bench.tool[2]>Bench.start[2]+.001:
            self.assertIsNone(bench.frame((*down[:2],max(down[2],bench.tool[2]-.012))))
        self.assertIsNone(bench.frame(jaw=.03))
        record = bench.monitor.record.report()
        self.assertIsNone(record["stop"])
        self.assertIsNotNone(record["released_t"])
        self.assertGreater(record["frames"],20)
        self.assertGreater(record["least_alike"],.8)

    def test_each_event_stops_within_two_frames_and_says_why(self):
        for name,(happen,code) in EVENTS.items():
            for wait in (4,16):         # while lifting and while moving sideways
                with self.subTest(event=name,wait=wait):
                    bench = Bench()
                    self.assertIsNone(bench.carry(wait))
                    happen(bench)
                    at = bench.t
                    stop = bench.go(6)
                    self.assertIsNotNone(stop)
                    self.assertEqual(stop.code,code)
                    self.assertLessEqual(bench.t-at,.1001)
                    self.assertEqual(bench.monitor.record.stop["code"],code)
                    self.assertIn(code,C.LOST)
                    self.assertTrue(stop.reason.endswith("again."),stop.reason)    # tells a person what to do

    def test_a_clear_loss_stops_on_the_first_frame_that_shows_it(self):
        bench = Bench()
        self.assertIsNone(bench.carry(10))
        bench.there = False
        self.assertEqual(bench.go(1).code,"carry_lost")

    def test_the_first_event_decides_in_every_order(self):
        """Later events cannot hide, replace or undo the first one."""
        for order in permutations(EVENTS,3):
            with self.subTest(order=order):
                bench = Bench()
                self.assertIsNone(bench.carry(6))
                stops = []
                for name in order:
                    EVENTS[name][0](bench)
                    stops.append(bench.go(3))
                self.assertEqual(stops[0].code,EVENTS[order[0]][1])
                self.assertTrue(all(s is not None and s.code==stops[0].code for s in stops))

    def test_a_loss_is_not_undone_when_the_object_comes_back(self):
        bench = Bench()
        self.assertIsNone(bench.carry(6))
        bench.there = False
        first = bench.go(4)
        bench.there = True
        self.assertIsNotNone(first)
        self.assertIs(bench.go(4),first)

    def test_a_grip_that_fails_before_the_object_leaves_its_place_is_not_a_carry(self):
        bench = Bench()
        self.assertIsNone(bench.carry(1))
        bench.there = False
        self.assertIsNone(bench.frame(Bench.start+(0.,0.,.015)))
        self.assertIsNone(bench.monitor.record.armed_t)

    def test_a_slow_exchange_or_drift_onto_a_neighbour_is_noticed(self):
        """The chosen object leaves the fingers little by little while another one takes its place."""
        for way in ("pushed","sideways","looks"):
            for pace in (.03,.06,.12,.25):
                with self.subTest(way=way,pace=pace):
                    bench = Bench()
                    self.assertIsNone(bench.carry())
                    found = None
                    for i in range(1,41):
                        done = min(1.,i*pace)
                        if way=="looks":        # it comes to look like the other one without moving
                            bench.turned = done
                        else:
                            aside = np.array((0.,0.,-.07) if way=="pushed" else (-.07,0.,0.))
                            bench.offset,bench.intruder = aside*done,(-aside*(1-done),GREEN)
                        found = bench.go(1)
                        if found is not None:
                            break
                    self.assertIsNotNone(found)
                    self.assertIn(found.code,C.LOST)
                    self.assertLessEqual(i,round(1/pace)+2)

    def test_the_object_found_again_must_look_like_the_chosen_one(self):
        for color,code in ((RED,None),(GREEN,"identity_conflict")):
            bench = Bench()
            rgb,depth = draw((.3,-.2,.1),0.,others=[(Bench.start,Bench.block,color)])
            target = replace(bench.monitor.target)
            stop = bench.monitor.follow(target,Detail(rgb,depth,CAMERA))
            self.assertEqual(stop and stop.code,code)

    def test_an_object_of_the_same_color_but_another_shape_is_not_the_chosen_one(self):
        for half,code in ((Bench.block,None),((.025,.022,.035),"identity_conflict"),((.070,.012,.025),"identity_conflict")):
            bench = Bench()
            at = (.6,.03,SUPPORT+half[2])
            grid = np.stack(np.meshgrid(*[np.linspace(a-b,a+b,31) for a,b in zip(at,half)]),axis=-1).reshape(-1,3)
            target = replace(bench.monitor.target,points=grid[np.isclose(grid[:,2],at[2]+half[2])])
            stop = bench.monitor.follow(target,Detail(*draw((.3,-.2,.1),0.,others=[(at,half,RED)]),CAMERA))
            self.assertEqual(stop and stop.code,code,half)

    def test_the_fingers_do_not_close_on_another_object(self):
        """Exchanged after the last look with the hand away: color or height gives it away between the open fingers."""
        for half,color,code in ((Bench.block,RED,None),(Bench.block,GREEN,"identity_conflict"),((.025,.022,.040),RED,"identity_conflict")):
            bench = Bench()
            commands = (Setpoint(tuple(Bench.start),0.,0.,"descend"),)*2
            rgb,depth = draw(Bench.start,0.,others=[*bench.others,((*Bench.start[:2],SUPPORT+half[2]),half,color)])
            stop = bench.monitor.follow(bench.monitor.target,Detail(rgb,depth,CAMERA),commands,Setpoint(tuple(Bench.start),0.,.004,"grasp"))
            self.assertEqual(stop and stop.code,code,(half,color))

    def test_another_hand_brings_its_own_motion_and_outline(self):
        now,before = Setpoint((.6,0.,.1),0.,.05),Setpoint((.6,0.,.0),0.,.05)
        self.assertAlmostEqual(C.hand_pose((before,now),G1)[0][2],.03)
        self.assertAlmostEqual(C.hand_pose((before,now),replace(G1,trail=0.))[0][2],.1)

        class Everything(type(G1)):
            def on_hand(self, points, tool, yaw, jaw, margin):
                return np.ones(len(points),bool)

        bench = Bench()
        rgb,depth = draw(bench.start,.05,held=((-.011,0.,0.),bench.block,RED))
        commands = (Setpoint(tuple(bench.start),0.,.05),)*2
        for rig,shows in ((G1,True),(Everything(**vars(G1)),False)):
            points,_ = C.in_hand(rgb,depth,CAMERA,commands,SUPPORT,rig)
            self.assertEqual(len(points)>0,shows)

    def test_a_part_of_the_hand_in_another_color_is_not_the_object(self):
        """The SO-101 is yellow with black motors, which once made a lemon between its fingers look 10 cm too tall."""
        def painted(tool, **scene):
            rgb,depth = draw(tool,0.,**scene)
            at = C.in_tool_frame(C.point_image(depth,CAMERA).reshape(-1,3),tool,0.).reshape(*depth.shape,3)
            rgb[(at[...,0]<-.05)&(np.abs(at[...,1])<.012)&np.all(rgb==HAND,axis=2)] = (26,26,26)     # a motor in the palm
            return rgb,depth

        up = (.6,0.,.1)
        rgb,depth = painted(up)
        skin = C.hand_color(SimpleNamespace(rgb=rgb,depth=depth,calibration=CAMERA,commands=(Setpoint(up,0.,0.),)*2),G1,SUPPORT)
        self.assertEqual(sorted(map(tuple,np.atleast_2d(skin))),[(26,26,26),HAND])
        rgb,depth = painted(Bench.start,others=[(Bench.start,Bench.block,RED)])
        points,colors = C.in_hand(rgb,depth,CAMERA,(Setpoint(tuple(Bench.start),0.,0.),)*2,SUPPORT,G1,skin)
        self.assertGreater(len(points),60)
        self.assertEqual({tuple(c) for c in colors},{RED})


class Stubborn(GraspPolicy):
    """Notices nothing by itself: it carries on whatever the camera shows."""
    def _judge(self, seen, now, following):
        self._enter(following)


class Watch:
    """Runs a real episode, does something to the carried cup once, and counts commands and attempts."""
    def __init__(self, event, phase, after=12, place="right", station="kitchen", policy=None, hook=None):
        self.steps,self.at,self.ticks = 0,None,0
        self.policy = policy or Stubborn(Centered(),place=place)

        def disturb(bench, data, name):
            data.xfrc_applied[bench.props[0]] = 0.
            self.name = name
            if name==phase:
                self.ticks += 1
            if self.at is None and self.ticks>after*10:
                self.at = self.steps
                self.lift = to_base(data.xpos[bench.hand])[2]
            if self.at is not None and self.steps-self.at<400:
                event(bench,data,self.steps-self.at)

        self.name = "start"
        self.result,_ = episode(place=place,station=station,policy=self.policy,disturb=disturb,hook=hook and hook(self),
                                on_step=lambda:setattr(self,"steps",self.steps+1))


def pull(bench, data, since):
    data.xfrc_applied[bench.props[0],2] = -60.


def swap(bench, data, since):
    """Someone exchanges the carried cup and the lemon."""
    if since==0:
        a,b = (bench.model.jnt_qposadr[bench.model.body_jntadr[p]] for p in bench.props[:2])
        data.qpos[[*range(a,a+3),*range(b,b+3)]] = data.qpos[[*range(b,b+3),*range(a,a+3)]]


class EpisodeTests(unittest.TestCase):
    def assert_ended(self, run, codes, within=3):
        stop = run.result["stop"]
        self.assertIsNotNone(run.at)
        self.assertIsNotNone(stop)
        self.assertIn(stop.code,codes)
        carry = run.result["carry"]
        self.assertEqual(carry["stop"]["code"],stop.code)
        # No command answers the frame that showed the loss, or anything after it.
        self.assertLess(carry["last_command_t"],carry["stop"]["t"])
        self.assertLessEqual(run.steps-run.at,(within+6)*10)
        self.assertEqual(len(run.policy.episode.attempts),1)
        self.assertFalse(run.result["success"])

    def test_a_drop_in_every_carry_phase_ends_the_request_at_both_stations(self):
        for station in STATIONS:
            for phase,after in (("lift",6),("hold",3),("carry",6)):
                with self.subTest(station=station,phase=phase):
                    self.assert_ended(Watch(pull,phase,after,station=station),{"carry_lost","carry_slipping","carry_unseen"})

    def test_a_swapped_object_ends_the_request(self):
        for station in STATIONS:
            with self.subTest(station=station):
                self.assert_ended(Watch(swap,"carry",6,station=station),{"carry_lost","carry_slipping","carry_unseen","identity_conflict","neighbour_moved"})

    def test_a_swap_before_the_grasp_ends_the_request_before_the_fingers_close(self):
        for station in STATIONS:
            for phase,after in (("travel",3),("descend",6)):
                with self.subTest(station=station,phase=phase):
                    run = Watch(swap,phase,after,station=station)
                    self.assertIn(run.result["stop"].code,{"identity_conflict","neighbour_moved","target_lost","target_ambiguous"})
                    self.assertIsNone(run.result["carry"]["armed_t"])
                    self.assertFalse(run.result["evidence"]["distractor_contact"])

    def test_a_dropped_object_leaves_the_neighbours_alone(self):
        for station in STATIONS:
            with self.subTest(station=station):
                evidence = Watch(pull,"carry",6,station=station).result["evidence"]
                self.assertFalse(evidence["distractor_contact"])
                self.assertLess(evidence["distractor_max_motion_m"],.015)

    def test_a_stale_frame_and_a_loss_each_win_when_they_come_first(self):
        def stale(phase):
            return lambda run:CameraFault("repeated_time",lambda:run.name==phase,lambda:run.steps)

        run = Watch(pull,"carry",12,hook=stale("lift"))
        self.assertEqual(run.result["stop"].code,"stale_observation")
        self.assertIsNone(run.at)
        run = Watch(pull,"lift",6,hook=stale("place"))
        self.assert_ended(run,{"carry_lost","carry_slipping","carry_unseen"})

    def test_the_arm_waits_on_a_frame_without_evidence(self):
        real,calls,asked = C.in_hand,[0],[]

        def blink(*a, **k):
            calls[0] += 1
            points,colors = real(*a,**k)
            return (points[:0],colors[:0]) if calls[0]==8 else (points,colors)

        class Asked(GraspPolicy):
            def act(self, observation):
                asked.append(observation.t)
                return super().act(observation)

        with patch.object(C,"in_hand",blink):
            result,_ = episode(place="right",policy=Asked(Centered(),place="right"))
        self.assertIsNone(result["stop"])
        self.assertEqual(int((np.diff(asked)>.075).sum()),1)        # one frame was not the policy's to answer
        self.assertTrue(V.placement_verdict(result,"right",.005)[0])

    def test_a_healthy_carry_is_still_verified_at_both_stations(self):
        for station in STATIONS:
            with self.subTest(station=station):
                result,_ = episode(place="right",station=station)
                self.assertTrue(V.placement_verdict(result,"right",.005)[0],result["stop"])
                self.assertIsNone(result["carry"]["stop"])
                self.assertIsNotNone(result["carry"]["released_t"])


class ServiceTests(unittest.TestCase):
    """A lost carry through Discover Skills, with the wrong object in the hand or the right one."""
    def setUp(self):
        def embed(crops):
            values = np.zeros((len(crops),semantic_model.EMBEDDING_SIZE))
            values[:,0] = 1.
            return values

        score = lambda crops,query:np.full(len(crops),.7)
        for module,value in ((semantic_model,SimpleNamespace(score=score,embed=embed)),
                             (semantic_owl,SimpleNamespace(score=score)),(grasp_model,Centered())):
            patcher = patch.object(module,"load",return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.jobs = DiscoveryJobs(Path(temp.name))
        self.library = self.jobs.storage/V.LIBRARY_NAME

    def vision(self, drop=None, task=TASK):
        """One service request in which the object is pulled away in episode ``drop``."""
        real,calls,counter = V.run,[],ControlCounter()

        def run(name, **options):
            index,ticks = len(calls),[0]
            calls.append(None)

            def disturb(bench, data, phase):
                data.xfrc_applied[bench.props[0]] = 0.
                ticks[0] += phase=="lift"
                if index==drop and ticks[0]>70:
                    data.xfrc_applied[bench.props[0],2] = -60.

            calls[index] = real(name,tracker_factory=Lowest,disturb=disturb,**options)
            return calls[index]

        request = dict(SCENE,task=task,props=SCENE["categories"],station="kitchen",progress={})
        result = dict(status="failed",error=None)
        with patch.object(V,"run",side_effect=run):
            self.jobs._vision(request,result,check=lambda:True,set_progress=lambda p:None,control_counter=counter)
        return result,calls

    def test_no_loss_code_may_be_retried(self):
        self.assertFalse(RETRY_WITHOUT_SKILL&(C.LOST|{"slipped","slip","lift_short"}))

    def test_a_lost_object_is_neither_retried_nor_saved(self):
        result,calls = self.vision()
        self.assertEqual((result["status"],len(calls)),("passed",5),(result.get("failure_code"),result["error"]))
        saved = self.library.read_bytes()
        result,calls = self.vision(0)               # with the saved skill
        self.assertEqual((result["status"],result["source"],len(calls)),("failed","saved_policy",1))
        self.assertIn(result["failure_code"],C.LOST)
        self.assertEqual(result["carry"]["stop"]["code"],result["failure_code"])
        self.assertEqual(self.library.read_bytes(),saved)
        self.library.unlink()
        for drop,runs in ((0,1),(2,3)):             # a fresh request, then one of its unseen starts
            result,calls = self.vision(drop)
            self.assertEqual((result["status"],len(calls)),("failed",runs))
            self.assertFalse(self.library.exists())


if __name__=="__main__":
    unittest.main()
