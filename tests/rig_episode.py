"""One request on any robot with a given target surface and a scorer that needs no weights. Shared by the rig tests."""
from functools import partial
import math

import numpy as np

from pipeline.training import grasp_model, policy_runner, robots, semantic_scene
from pipeline.training.grasp_policy import GraspPolicy
from pipeline.training.kitchen_manipulation_physics import STATIONS
from pipeline.training.semantic_perception import LABEL, SemanticTracker, discover_candidates


class Centered:
    """Prefer a grasp at half height with the pads over the middle of the visible surface and the wrist turned little."""
    digest = "test"

    def __init__(self, rig):
        self.ahead = .011*grasp_model.unit(rig)     # the pads sit this far behind the tool point

    def score(self, target, grasps):
        middle = np.median(target.points[:,:2],axis=0)
        along = np.stack((np.cos(grasps[:,3]),np.sin(grasps[:,3])),axis=1)
        gap = np.linalg.norm(grasps[:,:2]-self.ahead*along-middle,axis=1)
        height = target.support+.5*(np.max(target.points[:,2])-target.support)
        return .95-6*gap-6*np.abs(grasps[:,2]-height)-.05*np.abs(grasps[:,3])


def variation(seed=62000200, station="kitchen", categories=("lemon","avocado","cup")):
    return dict(semantic_objects=semantic_scene.scene(seed,categories=categories),object={},hinge={},station=station)


def episode(name, *, target="lemon", hook=None, disturb=None, on_step=None, station="kitchen", policy=None, **scene):
    robot,scene = robots.get(name),variation(station=station,**scene)
    at = robot.to_base((*next(i["xy"] for i in scene["semantic_objects"] if i["category"]==target),0.))

    class Given(SemanticTracker):
        def recognize(self, rgb, depth, t, camera):
            if self.selection is None and self.error is None:
                found = discover_candidates(rgb,depth,camera)
                pick = min(found,key=lambda c:math.dist(at[:2],c.estimate.pos_base[:2]))
                self.selection,self.grasp_cloud = dict(status="selected",query=target),pick.grasp_cloud
                self.selected_views,self.estimates[LABEL] = (pick.crop,),pick.estimate

    bench = robot.bench(scene)
    tracker = partial(Given,query=target,score=None,cache={},confirm=None,embed=None,reference=None)
    camera = robots.cameras(robot,bench,STATIONS[station],tracker=tracker,hook=hook)
    policy = policy or GraspPolicy(Centered(robot.rig))
    return policy_runner.run_episode(bench,policy,camera,robot.rig,disturb=disturb,on_control_step=on_step),policy
