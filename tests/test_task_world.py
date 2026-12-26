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
    items = semantic_scene.scene(82000000,categories=("cup","sponge","avocado"))
    for item,spot in zip(items,spots or ((1.15,.62),(1.15,.86),(1.15,1.05))):
        item["xy"] = spot
    with mock.patch.object(grasp_model,"load",Centered):
        return cls(items,station=station,**options)


@pytest.mark.parametrize("station",["kitchen","workshop"])
def test_two_steps_run_without_a_reset_between_them(tmp_path, station):
    room = world(station)
    task = S.start("put the cup beside the sponge, then move the avocado forward",room,tmp_path/"c.json")
    assert task.status=="ready" and room.commands==0, task.record["stop"]
    final = task.go()
    assert final["status"]=="done",(final["stop"],room.attempts)
    assert all(room.grader.finished(task.plan,room.data)) and final["commands"]==room.commands


@pytest.mark.parametrize("text,code",[
    ("put the cup beside the lamp","absent"),
    ("put the lamp beside the cup, then move the cup to the left","absent"),
    ("put the cup beside the sponge, then put the avocado on the vase","absent")])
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
    final = S.start("put the cup beside the sponge, then move the avocado forward",room,path).go()
    assert final["status"]=="interrupted" and final["steps"][0]["state"]=="running"
    room.snapshot(tmp_path/"room.npz")
    again = world()
    again.restore(tmp_path/"room.npz")
    final = S.resume(path,again).go()
    assert final["status"]=="done",(final["stop"],again.attempts)
    assert [a["step"] for a in again.attempts]==[2], "the cup was already there and must not be moved again"
    assert final["steps"][0]["tries"]==1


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
        if phase=="wait" and len(room.attempts)==1 and not state["done"]:
            state["done"] = True
            data.qpos[bench.model.joint("prop_free_0").qposadr[0]+1] += .30 if data.qpos[bench.model.joint("prop_free_0").qposadr[0]+1]<.8 else -.30
    room.disturb = someone
    final = S.start("put the cup beside the sponge, then move the avocado forward",room,tmp_path/"c.json").go()
    assert state["done"] and final["stop"]["code"] in ("completed_step_undone",*S.NEVER_RESUMED) and len(room.attempts)==1


def test_checkpoint_holds_no_simulator_names(tmp_path):
    room = world()
    record = S.start("put the cup beside the sponge",room,tmp_path/"c.json").record
    text = json.dumps(record)
    assert "prop_" not in text and set(record["objects"])=={"cup","sponge"}


class TestRelations:
    def block(self, x, y, z, size=.04, height=.03):
        g = np.stack(np.meshgrid(np.arange(-size,size+1e-9,.004),np.arange(-size,size+1e-9,.004)),axis=-1).reshape(-1,2)
        return np.c_[g+(x,y),np.full(len(g),z+height)]

    def test_on(self):
        book = self.block(.6,0,-.15,.05,.02)
        assert places.holds("on",None,self.block(.6,.01,-.12,.02),book)
        assert not places.holds("on",None,self.block(.6,.07,-.12,.02),book)      # its middle is past the edge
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

    def test_direction(self):
        assert places.holds("direction","left",self.block(.6,.1,0),start=(.6,0,0))
        assert not places.holds("direction","right",self.block(.6,.1,0),start=(.6,0,0))
        assert not places.holds("direction","left",self.block(.6,.05,0),start=(.6,0,0))
        assert not places.holds("direction","left",self.block(.6,.1,0))
