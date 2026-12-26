"""The step runner in the real simulator with a real camera. Only the names are given, so no model weights are needed."""
import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from pipeline.training import grasp_model, semantic_scene, task_placement as places, task_sequence as S
from pipeline.training.kitchen_manipulation_physics import BASE
from pipeline.training.task_world import SimulatedWorld
from pipeline.training.vision_hooks import FAULTS

from test_manipulation_policy import Centered


class World(SimulatedWorld):
    """Knows which visible surface a name means. Everything after that is the real thing."""
    def _name(self, name, frame, found):
        index = self.grader.index(name)
        if index is None:
            return None,"absent","Not in the scene."
        at = self.data.xpos[self.bench.props[index]]
        gaps = [math.hypot(BASE[0]-c.estimate.pos_base[0]-at[0],BASE[1]-c.estimate.pos_base[1]-at[1]) for c in found]
        return (found[int(np.argmin(gaps))].grasp_cloud,"seen",None) if gaps and min(gaps)<.05 else (None,"absent","Not visible.")

    def _embed(self, crop):
        return [1.,0.]


def world(station="kitchen", spots=None, cls=World, **options):
    items = semantic_scene.scene(82000000,categories=("cup","sponge","water bottle"))
    for item,spot in zip(items,spots or ((1.15,.62),(1.15,.86),(1.15,1.05))):
        item["xy"] = spot
    with mock.patch.object(grasp_model,"load",Centered):
        return cls(items,station=station,**options)


@pytest.mark.parametrize("station",["kitchen","workshop"])
def test_two_steps_run_without_a_reset_between_them(tmp_path, station):
    room = world(station)
    task = S.start("put the cup beside the sponge, then move the water bottle forward",room,tmp_path/"c.json")
    assert task.status=="ready" and room.commands==0, task.record["stop"]
    final = task.go()
    assert final["status"]=="done",(final["stop"],room.attempts)
    assert all(room.grader.finished(task.plan,room.data)) and final["commands"]==room.commands


@pytest.mark.parametrize("text,code",[
    ("put the cup beside the lamp","absent"),
    ("put the lamp beside the cup, then move the cup to the left","absent"),
    ("put the cup beside the sponge, then put the water bottle on the vase","absent")])
def test_a_missing_object_in_any_step_means_no_motion(tmp_path, text, code):
    room = world()
    task = S.start(text,room,tmp_path/"c.json")
    assert task.record["stop"]["code"]==code and task.go()["commands"]==room.commands==0


@pytest.mark.parametrize("fault",["black_rgb","half_nan_depth","no_depth","future_time"])
def test_a_bad_first_picture_means_no_motion(tmp_path, fault):
    room = world(hook=lambda frame:FAULTS[fault](frame,frame))
    task = S.start("put the cup beside the sponge",room,tmp_path/"c.json")
    assert task.status=="refused" and task.record["stop"]["code"] in S.NEVER_RESUMED and room.commands==0


def test_a_picture_that_does_not_advance_is_refused(tmp_path):
    kept = []
    room = world(hook=lambda frame:(kept.append(frame),kept[0])[1])
    task = S.start("put the cup beside the sponge",room,tmp_path/"c.json")
    assert task.record["stop"]["code"]=="stale_observation" and room.commands==0


def test_killed_in_the_carry_and_picked_up_by_another_world(tmp_path):
    room,phases = world(),[]
    room.disturb = lambda bench,data,phase:phases.append(phase)
    room.stop_check = lambda:not ("retreat" in phases)
    path = tmp_path/"c.json"
    final = S.start("put the cup beside the sponge, then move the water bottle forward",room,path).go()
    assert final["status"]=="interrupted" and final["steps"][0]["state"]=="running"
    room.snapshot(tmp_path/"room.npz")
    again = world()
    again.restore(tmp_path/"room.npz")
    final = S.resume(path,again).go()
    assert final["status"]=="done",(final["stop"],again.attempts)
    assert [a["step"] for a in again.attempts]==[2], "the cup was already there and must not be moved again"
    assert final["steps"][0]["tries"]==1


def test_killed_before_touching_anything_carries_on(tmp_path):
    room,phases = world(),[]
    room.disturb = lambda bench,data,phase:phases.append(phase)
    room.stop_check = lambda:"travel" not in phases
    path = tmp_path/"c.json"
    assert S.start("put the sponge beside the cup",room,path).go()["status"]=="interrupted"
    room.snapshot(tmp_path/"room.npz")
    again = world()
    again.restore(tmp_path/"room.npz")
    kept = S.load(path)["objects"]["sponge"]
    assert kept["size"]>1.6*len(kept["points"]), "the checkpoint keeps a thinned surface, and it must not look like a smaller object"
    final = S.resume(path,again).go()
    assert final["status"]=="done" and final["steps"][0]["tries"]==2,(final["stop"],again.attempts)


def test_killed_while_holding_does_not_open_the_hand(tmp_path):
    room,phases = world(),[]
    room.disturb = lambda bench,data,phase:phases.append(phase)
    room.stop_check = lambda:"hold" not in phases
    path = tmp_path/"c.json"
    S.start("put the cup beside the sponge",room,path).go()
    room.snapshot(tmp_path/"room.npz")
    again = world()
    again.restore(tmp_path/"room.npz")
    final = S.resume(path,again).go()
    assert final["stop"]["code"]=="hand_not_empty" and again.commands==0


def test_a_finished_step_that_someone_undid_is_not_redone(tmp_path):
    room = world()
    state = dict(done=False)
    def someone(bench, data, phase):
        if phase not in ("wait","park") and len(room.attempts)==1 and not state["done"]:    # step 2 is setting off
            state["done"] = True
            at = bench.model.joint("prop_free_0").qposadr[0]+1
            shift = .25 if data.qpos[at]<.8 else -.25
            data.qpos[at] += shift
            room.grader.someone_moved(0,(0.,shift,0.))
    room.disturb = someone
    final = S.start("put the cup beside the sponge, then move the water bottle forward",room,tmp_path/"c.json").go()
    assert state["done"] and final["status"]=="stopped", (final["stop"],room.attempts)
    assert all(a["step"]!=1 for a in room.attempts[1:]), "step 1 must not be done again"


def test_checkpoint_holds_no_simulator_names(tmp_path):
    room = world()
    record = S.start("put the cup beside the sponge",room,tmp_path/"c.json").record
    text = json.dumps(record)
    assert "prop_" not in text and set(record["objects"])=={"cup","sponge"}


def test_a_stack_does_not_take_the_place_of_what_stands_on_it():
    """The camera sees two stacked objects as one surface. The watched one keeps its own points."""
    block = TestRelations().block
    sponge,book = block(.6,0,-.12,.035),block(.6,0,-.15,.05,.02)
    room = SimulatedWorld.__new__(SimulatedWorld)
    room.expected,room.camera,room.mine = {},{},{"sponge":(sponge,-.13),"book":(book,-.15)}
    joined = mock.Mock(grasp_cloud=(np.concatenate((sponge,book[::2])),-.15))
    alone = mock.Mock(grasp_cloud=(sponge+.001,-.13))
    frame = mock.Mock(depth=None)
    with mock.patch("pipeline.training.task_world.visibility",return_value=(1.,0.,np.empty((0,3)))):
        assert room._again("sponge",None,frame,[joined],None)[0] is sponge
        assert room._again("sponge",None,frame,[alone],None)[0] is not sponge
    cover = sponge[::3]
    with mock.patch("pipeline.training.task_world.visibility",return_value=(.3,.0,cover)):
        assert room._again("book",None,frame,[joined],None)[0] is book, "hidden by what stands on it, but still there"
    with mock.patch("pipeline.training.task_world.visibility",return_value=(.3,.0,cover+(.0,.09,0))):
        assert room._again("book",None,frame,[],None) is None, "hidden by something that does not stand on it"
    with mock.patch("pipeline.training.task_world.visibility",return_value=(.3,.3,cover)):
        assert room._again("book",None,frame,[joined],None) is None, "the camera sees past where it was"


def test_a_grasp_that_cannot_reach_the_destination_gives_way_to_one_that_can(tmp_path):
    room = world()
    fits = places.PlacePolicy._spot
    first = []
    def spot(policy, surface):          # nothing fits at the angle of the first choice
        first.append(float(policy.plan[3])) if not first else None
        return None if abs(policy.plan[3]-first[0])<.2 else fits(policy,surface)
    with mock.patch.object(places.PlacePolicy,"_spot",spot):
        final = S.start("put the cup beside the sponge",room,tmp_path/"c.json").go()
    assert final["status"]=="done",(final["stop"],room.attempts)


class TestRelations:
    def block(self, x, y, z, size=.04, height=.03):
        g = np.stack(np.meshgrid(np.arange(-size,size+1e-9,.004),np.arange(-size,size+1e-9,.004)),axis=-1).reshape(-1,2)
        return np.c_[g+(x,y),np.full(len(g),z+height)]

    def test_on(self):
        book = self.block(.6,0,-.15,.05,.02)
        assert places.holds("on",None,self.block(.6,.01,-.13,.02,.02),book)
        assert not places.holds("on",None,self.block(.6,.07,-.13,.02,.02),book)      # its middle is past the edge
        assert not places.holds("on",None,self.block(.6,.0,-.02,.02),book)       # held above it
        assert not places.holds("on",None,self.block(.6,.12,-.15,.02),book)

    def test_beside_and_its_sides(self):
        cup = self.block(.6,0,-.15)
        for side,(x,y) in dict(left=(0,.13),right=(0,-.13),front=(-.13,0),behind=(.13,0)).items():
            there = self.block(.6+x,y,-.15)
            assert places.holds("beside",None,there,cup,support=-.15,reference_support=-.15)
            for other in places.SIDES:
                assert places.holds("beside",other,there,cup)==(other==side)
        assert not places.holds("beside",None,self.block(.6,.25,-.15),cup)
        assert not places.holds("beside",None,self.block(.6,.13,-.15),cup,support=-.10,reference_support=-.15)
        assert places.holds("beside",None,self.block(.6,.13,-.15),cup,support=-.15,reference_support=-.12), "the cup stands on a tray"

    def test_direction(self):
        assert places.holds("direction","left",self.block(.6,.1,0),start=(.6,0,0))
        assert not places.holds("direction","right",self.block(.6,.1,0),start=(.6,0,0))
        assert not places.holds("direction","left",self.block(.6,.05,0),start=(.6,0,0))
        assert not places.holds("direction","left",self.block(.6,.1,0))
