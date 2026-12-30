"""The step runner in the real simulator with a real camera. Only the names are given, so no model weights are needed."""
from dataclasses import replace
import json
import math
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from pipeline.training import grasp_model, semantic_scene, task_placement as places, task_sequence as S
from pipeline.training.kitchen_manipulation_physics import BASE
from pipeline.training import task_world as world_module
from pipeline.training.task_push import PushPolicy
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
            at = bench.model.joint("prop_free_0").qposadr[0]
            shift = np.array((1.15,.62))-data.qpos[at:at+2]        # back to where it stood before step 1
            data.qpos[at:at+2] += shift
            room.grader.someone_moved(0,(*shift,0.))
    room.disturb = someone
    final = S.start("put the cup beside the sponge, then move the water bottle forward",room,tmp_path/"c.json").go()
    assert state["done"] and final["status"]=="stopped", (final["stop"],room.attempts)
    assert final["stop"]["code"]=="completed_step_undone", final["stop"]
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
        assert not places.holds("direction","left",self.block(.6,.1,0),start=(.6,0,0),doubt=.04)       # a tipped fish: 7 cm, seen as 10
        assert places.holds("direction","left",self.block(.6,.13,0),start=(.6,0,0),doubt=.04)


@pytest.mark.parametrize("side",["left","right","forward","back"])
def test_a_push_slides_the_object_and_never_lifts_it(tmp_path, side, monkeypatch):
    # The occlusion check considers every catalog object, even those outside this scene.
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS", str(tmp_path))
    room = world(spots=((1.15,.86),(.98,.62),(.98,1.10)))
    start = room.data.xpos[room.bench.props[0]].copy()
    final = S.start(f"push the cup {side}",room,tmp_path/"c.json").go()
    assert final["status"]=="done",(final["stop"],room.attempts)
    evidence = room.attempts[-1]["evidence"]
    assert evidence["pushed"] and evidence["lift_height_max"]<.01 and not evidence["touched"]
    assert np.linalg.norm(room.data.xpos[room.bench.props[0]]-start)>=places.MOVED


@pytest.mark.parametrize("side",["forward","back"])
def test_cup_push_refused_when_a_thin_catalog_object_could_hide(tmp_path, side, monkeypatch):
    from scripts import recognition_props

    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS", str(tmp_path))
    token = recognition_props.box((.075,.025,.0125), recognition_props.WHITE, (0,0,.00625))
    recognition_props.write([token], tmp_path/"token.glb")
    assert "local-token" in semantic_scene.catalogue()
    room = world(spots=((1.15,.86),(.98,.62),(.98,1.10)))
    final = S.start(f"push the cup {side}",room,tmp_path/"c.json").go()
    assert final["status"]=="refused" and final["stop"]["code"]=="no_space"
    assert room.commands==0 and not room.attempts


def test_a_push_and_a_placement_work_in_one_task(tmp_path):
    room = world(spots=((1.15,.80),(.98,.62),(.98,1.10)))
    task = S.start("push the cup to the right, then put the sponge beside it",room,tmp_path/"c.json")
    final = task.go()
    assert final["status"]=="done",(final["stop"],room.attempts)
    assert all(room.grader.finished(task.plan,room.data))


def test_a_push_without_a_clear_way_does_not_start(tmp_path):
    room = world(spots=((1.15,.80),(1.15,.96),(1.15,1.20)))         # the sponge stands to the right of the cup
    task = S.start("push the cup to the right",room,tmp_path/"c.json")
    assert task.status=="refused" and task.record["stop"]["code"] in ("no_space","no_grasp") and room.commands==0


def test_only_the_robots_own_hand_excuses_hidden_surface():
    room = world(spots=((1.15,.86),(.98,.62),(.98,1.10)))
    seen = room.observe(["cup"],{})
    frame,support = seen.detail[0],room.mine["cup"][1]
    home = world_module.Setpoint(world_module.G1.home,0.,0.)
    hidden = world_module.behind_hand(frame.depth,room.camera,support,home)
    assert 20<len(hidden)<900
    away = world_module.replace(home,tool=(home.tool[0],home.tool[1]+.6,home.tool[2]))       # as if something else stood there
    assert len(world_module.behind_hand(frame.depth,room.camera,support,away))<.1*len(hidden)


def behind(room, side):
    """The spot in the push's way with the most room behind the waiting hand, for something 1.4 cm high. World coordinates."""
    seen = room.observe(["cup"],{})
    points,support = room.mine["cup"]
    home = world_module.Setpoint(world_module.G1.home,0.,0.)
    grid = np.stack(np.meshgrid(np.arange(.3,.95,.005),np.arange(-.3,.35,.005)),axis=-1).reshape(-1,2)
    inside = np.ones(len(grid),bool)
    for height in (0.,.007,.014):
        hidden = world_module.behind_hand(seen.detail[0].depth,room.camera,support+height,home)[:,:2]
        inside &= np.min(np.linalg.norm(grid[:,None]-hidden[None],axis=2),axis=1)<.008
    space = np.min(np.linalg.norm(grid[:,None]-grid[~inside][None],axis=2),axis=1)
    middle,way = np.median(points[:,:2],axis=0),np.array(places.DIRECTIONS[side])
    ahead,across = (grid-middle)@way,np.abs((grid-middle)@way[::-1])
    path = (ahead>.05)&(ahead<.17)&(across<.07)
    spot = grid[np.argmax(np.where(path,space,-1.))]
    return BASE[0]-spot[0],BASE[1]-spot[1]


def stops_before_touching(room, task):
    final = task.go()
    assert final["status"]=="stopped" and final["stop"]["code"]=="no_space", (final["stop"],room.attempts)
    assert final["commands"]>0 and all(a["tries"]==0 for a in room.attempts)        # it drew back, but never went down
    assert not room.attempts[-1]["evidence"]["touched"] and max(room.attempts[-1]["evidence"]["moved_m"])<.001


@pytest.mark.parametrize("station",["kitchen","workshop"])
@pytest.mark.parametrize("side",["left","right"])
def test_a_second_look_finds_what_the_hand_was_hiding(tmp_path, station, side):
    spots = ((1.15,.86),(.98,.62),(.98,1.10))
    task = S.start(f"push the cup to the {side}",world(station,spots=spots),tmp_path/"free.json")
    assert task.go()["status"]=="done", task.record["stop"]         # the same push works when nothing is there
    items = semantic_scene.scene(82000000,categories=("cup","sponge","water bottle"))
    for item,spot in zip(items,(spots[0],behind(world(station,spots=spots),side),spots[2])):
        item["xy"] = spot
    items[1]["scale"] = .38
    with mock.patch.object(grasp_model,"load",Centered):
        room = World(items,station=station)
    task = S.start(f"push the cup to the {side}",room,tmp_path/"c.json")
    assert task.status=="ready" and room.commands==0, task.record["stop"]           # nothing in the first picture shows it
    stops_before_touching(room,task)


@pytest.mark.parametrize("station",["kitchen","workshop"])
def test_a_second_look_that_misses_part_of_the_way_is_a_no(tmp_path, station):
    room = world(station,spots=((1.15,.86),(.98,.62),(.98,1.10)))
    room.observe(["cup"],{})
    points,support = room.mine["cup"]
    spot = np.array((*(np.median(points[:,:2],axis=0)+(0.,.09)),support))
    def patch(frame):
        if not room.commands:
            return frame
        c,(h,w) = room.camera,frame.depth.shape
        t = np.asarray(c["T_mount_camera"]).reshape(4,4)
        x,y,z = (spot-t[:3,3])@t[:3,:3]
        k = h/480.
        u,v = (int(k*(c["fx"]*x/z+c["cx"])),int(k*(c["fy"]*y/z+c["cy"])))
        depth,r = frame.depth.copy(),int(18*k)
        depth[v-r:v+r,u-r:u+r] = 0.
        return replace(frame,depth=depth)
    task = S.start("push the cup to the left",room,tmp_path/"c.json")
    assert task.status=="ready" and room.commands==0, task.record["stop"]
    room.hook = patch
    stops_before_touching(room,task)


def test_placement_scores_once_per_look_even_when_the_first_grasp_does_not_fit():
    points = np.stack(np.meshgrid(*[np.arange(-.02,.021,.004)]*2,np.arange(.01,.06,.004)),axis=-1).reshape(-1,3)+(.6,0.,0.)
    policy = places.PlacePolicy(Centered(),places.Destination("beside"))
    policy.reset(world_module.Target(points,0.,(.6,0.,.03),np.empty((0,3)),np.empty((0,3))),
                 replace(world_module.G1,low=(.14,-.41,-.1)))
    with mock.patch.object(policy.model,"score",wraps=policy.model.score) as score, \
            mock.patch.object(policy,"_spot",side_effect=[None,True,True]) as spot:
        assert policy._replan() is None
        assert spot.call_count==2 and score.call_count==1
        assert policy._replan() is None
        assert score.call_count==2 and not policy.failed


def test_every_unseen_spot_on_the_way_counts():
    grid = np.stack(np.meshgrid(np.arange(.2,.95,.006),np.arange(-.4,.4,.006)),axis=-1).reshape(-1,2)
    surface = np.column_stack((grid,np.zeros(len(grid))))
    cube = np.stack(np.meshgrid(*[np.arange(-.02,.021,.004)]*2,np.arange(.01,.05,.004)),axis=-1).reshape(-1,3)+(.6,0.,0.)
    def ask(surface, only=None):
        policy = PushPolicy(None,"left")
        policy.reset(world_module.Target(cube,0.,(.6,0.,.03),np.empty((0,3)),surface),replace(world_module.G1,low=(.14,-.41,-.1)))
        if only is not None:
            policy._rows = lambda:only[None].copy()
        return policy._replan(),policy
    stop,free = ask(surface)
    assert stop is None
    row = free.plan
    along = np.array((np.cos(row[3]),np.sin(row[3])))
    palm = row[:2]+world_module.G1.boxes[0][0][0]*along+(0.,.08)     # passed by the palm only, half way
    for spot in ((.6,.06),(.6,.13),palm):
        stop,_ = ask(surface[np.linalg.norm(surface[:,:2]-spot,axis=1)>.022],row)
        assert stop is not None and stop.code=="no_space" and "see" in stop.reason, spot


def test_a_refused_push_offers_a_lift_only_when_that_would_work(tmp_path):
    task = S.start("push the water bottle forward",world(spots=((.98,.62),(.98,1.10),(1.15,.86))),tmp_path/"c.json")
    assert task.status=="refused" and "move the water bottle forward" in task.record["stop"]["reason"], task.record["stop"]
    never = type("NeverLifts",(World,),{"_could_lift":lambda *_:False})
    task = S.start("push the water bottle forward",world(spots=((.98,.62),(.98,1.10),(1.15,.86)),cls=never),tmp_path/"d.json")
    assert task.status=="refused" and "lift" not in task.record["stop"]["reason"]


def test_what_counts_as_seen_is_too_small_to_hide_a_catalogue_object():
    from pipeline.training import task_push
    narrowest = min(np.ptp(np.concatenate([np.array(p["xyz"])[:2]+k*np.array((p["size"][0],p["size"][0] if p["shape"]=="cylinder" else p["size"][1]))
                                           for p in item["parts"] for k in (-1,1)]).reshape(-1,2),axis=0).min()
                    for name in semantic_scene._props() for item in [semantic_scene.scene(1,categories=(name,))[0]])
    from pipeline.training.semantic_assets import visual
    for name,(asset,_,_) in semantic_scene.ASSETS.items():
        item = semantic_scene.scene(1,categories=(name,))[0]
        narrowest = min(narrowest,min(np.array(visual(asset)[3])[:2])*item["asset_scale"])
    assert task_push.SEEN < .91*narrowest/2          # .91 is the smallest scale that a scene draws


def test_a_move_is_a_lift_unless_only_a_push_is_possible(tmp_path):
    spots = ((1.15,.86),(.98,.62),(.98,1.10))
    room = world(spots=spots)
    task = S.start("move the cup to the left",room,tmp_path/"lift.json")
    assert task.status=="ready" and not room.pushes and task.record["steps"][0]["how"] is None
    with mock.patch.object(places.PlacePolicy,"_replan",lambda self:world_module.Stop("No safe grasp.","no_grasp")):
        room = world(spots=spots)
        task = S.start("move the cup to the left",room,tmp_path/"push.json")
        assert task.status=="ready" and task.record["steps"][0]["how"]=="pushed"        # said before anything moves
        final = task.go()
    assert final["status"]=="done", final["stop"]
    assert room.attempts[-1]["how"]=="pushed" and room.attempts[-1]["evidence"]["lift_height_max"]<.04


@pytest.mark.parametrize("station",["kitchen","workshop"])
@pytest.mark.parametrize("told",["the grader speaks","only the camera"])
def test_a_fish_that_tips_over_never_ends_as_done(tmp_path, station, told):
    """It lies down on its side while the hand leaves, wherever the push has brought it by then."""
    import mujoco as mj
    items = semantic_scene.scene(66410048,categories=("fish",))
    up = []
    def tip(bench, data, phase):
        body = bench.props[0]
        upright = data.xmat[body].reshape(3,3)[2,2]
        up.append(upright)
        data.xfrc_applied[body] = 0.
        if phase in ("retreat","leave","wait","park") and room.commands>0 and min(up)>.5:
            along = data.xmat[body].reshape(3,3)[:,int(np.argmax(np.ptp(shape,axis=0)[:2]))]
            data.xfrc_applied[body,3:] = .06*along
    with mock.patch.object(grasp_model,"load",Centered):
        room = World(items,station=station,disturb=tip)
    from pipeline.training.semantic_assets import visual
    shape = np.asarray(visual(items[0]["asset"])[0]).reshape(-1,3)
    if told=="only the camera":
        graded = room.grader.grade
        room.grader.grade = lambda step,data:(True,None,graded(step,data)[2])
    task = S.start("push the fish to the left",room,tmp_path/"c.json")
    assert task.status=="ready", task.record["stop"]
    final = task.go()
    assert min(up)<.5, "the fish did not tip, so this shows nothing"
    assert final["status"]!="done" and final["steps"][0]["state"]!="verified", room.attempts
    print(station,told,final["stop"]["code"],room.attempts[-1]["evidence"]["moved_m"],"upright",round(min(up),2))


def test_no_object_that_fell_over_can_look_as_if_it_had_moved():
    """Common kinds fall from many poses. What the camera then misjudges stays below the extra distance it asks for.
    The camera never found the avocado again afterwards, so nothing is measured for it."""
    import mujoco as mj
    rng,rows = np.random.default_rng(3601),[]
    for kind in ("cup","sponge","water bottle","avocado","fish","apple","lemon"):
        items = semantic_scene.scene(82000000,categories=(kind,))
        items[0].update(xy=(1.15,.86))
        with mock.patch.object(grasp_model,"load",Centered):
            room = World(items)
        m,d,body = room.bench.model,room.data,room.bench.props[0]
        at = m.jnt_qposadr[m.body_jntadr[body]]
        first = room.observe([kind],{}).objects[kind]
        points,support = room.mine[kind]
        shape,start,stood,home = points-(0.,0.,support),first["position"][:2],d.xpos[body].copy(),d.qpos.copy()
        margin = places.tipping_shift(shape)
        for turn in range(12):
            d.qpos[:],d.qvel[:] = home,0.
            axis,quarter,q = rng.normal(size=3),np.zeros(4),np.zeros(4)
            mj.mju_axisAngle2Quat(quarter,axis/np.linalg.norm(axis),rng.uniform(.5,math.pi))
            mj.mju_mulQuat(q,quarter,home[at+3:at+7])
            d.qpos[at+3:at+7] = q
            d.qpos[at+2] += .07
            for _ in range(round(2./room.bench.dt)):
                mj.mj_step(m,d)
            room.mine.clear(),room.expected.clear()
            try:
                seen = room.observe([kind],{}).objects[kind]
            except S.Fault:
                continue
            if seen["status"]!="seen":
                continue
            now = room.mine[kind][0]
            true = world_module.to_base(d.xpos[body])[:2]-np.array(world_module.to_base(stood)[:2])
            looks = np.median(now[:,:2],axis=0)-np.asarray(start)
            rows.append((kind,float(np.linalg.norm(looks-true)),margin,bool(places.changed_shape(shape,now-(0.,0.,room.mine[kind][1])))))
            for side,way in places.DIRECTIONS.items():
                if places.holds("direction",side,now,start=start,doubt=margin):
                    assert true@np.asarray(way)>=places.MOVED-.001, (kind,turn,side,looks,true)
    for kind in dict.fromkeys(r[0] for r in rows):
        part = [r for r in rows if r[0]==kind]
        print(kind,len(part),"misjudged by up to",round(max(r[1] for r in part),3),"asks for",round(part[0][2],3),"called changed",sum(r[3] for r in part))
    assert len(rows)>=50 and all(off<=margin+.001 for _,off,margin,_ in rows)


def test_shape_tells_a_moved_object_from_a_tipped_one():
    """The hand waits above the counter and hides much of the object on both sides."""
    import mujoco as mj
    moved,tipped = [],[]
    for kind in ("cup","sponge","water bottle","avocado","fish","apple","lemon"):
        first = None
        for lie,(x,y,turn) in ((False,(1.15,.86,0.)),(False,(1.15,.74,.2)),(False,(1.15,.98,-.2)),(False,(1.04,.86,.1)),
                               (True,(1.04,.86,.1)),(True,(1.15,.74,0.))):
            if lie and kind in ("avocado","apple","lemon"):         # these roll on, and have no side to lie on
                continue
            items = semantic_scene.scene(82000000,categories=(kind,))
            items[0].update(xy=(x,y),yaw=items[0]["yaw"]+turn)
            with mock.patch.object(grasp_model,"load",Centered):
                room = World(items)
            m,d,body = room.bench.model,room.data,room.bench.props[0]
            at = m.jnt_qposadr[m.body_jntadr[body]]
            if lie:
                quarter,q = np.zeros(4),np.zeros(4)
                mj.mju_axisAngle2Quat(quarter,np.array((0.,1.,0.)) if kind!="fish" else np.array((1.,0.,0.)),math.pi/2)
                mj.mju_mulQuat(q,quarter,d.qpos[at+3:at+7])
                d.qpos[at+3:at+7] = q
                d.qpos[at+2] += .06
                for _ in range(round(1.5/room.bench.dt)):
                    mj.mj_step(m,d)
                if abs(d.xmat[body].reshape(3,3)[2,2])>.7:
                    continue
            try:
                seen = room.observe([kind],{})
            except S.Fault:
                continue
            if seen.objects[kind]["status"]!="seen":
                continue
            points,support = room.mine[kind]
            now = points-(0.,0.,support)
            if first is None:
                first = now
                continue
            (tipped if lie else moved).append((kind,places.changed_shape(first,now)))
    print("moved, called changed",[k for k,c in moved if c],"of",len(moved),"| tipped, not noticed",[k for k,c in tipped if not c],"of",len(tipped))
    assert len(moved)>=18 and len(tipped)>=4
    assert all(c for _,c in tipped)                         # the one that matters: none may pass
    # A fish moved to one side is called changed although it still stands, probably because the hand hides its top.
    # That ends as "not confirmed", never as a wrong "done", so the limits stay as they are.
    assert {k for k,c in moved if c}<={"fish"}


@pytest.mark.parametrize("station",["kitchen","workshop"])
def test_an_unsure_name_gets_a_closer_picture_without_any_motion(tmp_path, station):
    """The first picture settles nothing. The second look must be of the same moment, twice as fine, and for all names at once."""
    asked = []
    def locate(found, names, rgb, depth, camera, model, *, closer=None, examples=None, albums=None):
        asked.append((tuple(names),None if closer is None else closer[0].shape))
        return {n:(None,dict(status="absent",query=n,look_again=True)) if closer is None else (None,dict(status="unsure",query=n)) for n in names}
    items = semantic_scene.scene(82000000,categories=("cup","sponge"))
    with mock.patch.object(grasp_model,"load",Centered):
        room = SimulatedWorld(items,station=station)
    kind = world_module.semantic_model.Siglip
    model = kind.__new__(kind)          # the joint selector works only with this model; its weights are never asked
    with (mock.patch.object(world_module.semantic_ranking,"locate",locate),mock.patch.object(world_module.semantic_ranking,"explain",lambda *a:"Not sure."),
          mock.patch.object(world_module.semantic_model,"load",lambda:model)):
        before,told = room.data.qpos.copy(),room.data.ctrl.copy()
        task = S.start("move the cup to the left, then move the sponge forward",room,tmp_path/"c.json")
    assert task.status=="refused" and task.record["stop"]["code"]=="unsure" and room.commands==0
    height,width = room.camera["height"],room.camera["width"]
    assert asked==[(("cup","sponge","cup"),None),(("cup","sponge","cup"),(2*height,2*width,3))]
    # The arm sinks up to 1.3 cm into its resting pose when a scene starts, whatever is asked. Nothing is told to move.
    assert np.array_equal(told,room.data.ctrl)
    assert np.allclose(before[:7*len(items)],room.data.qpos[:7*len(items)],atol=.002)       # the objects


def test_a_dark_closer_picture_leaves_the_first_answer(tmp_path):
    with mock.patch.object(grasp_model,"load",Centered):
        room = SimulatedWorld(semantic_scene.scene(82000000,categories=("cup",)))
    first = room._still()
    shot = room._closer(first)
    assert shot is not None and shot[2]["width"]==2*room.camera["width"]
    twin = room.sensor.closer()
    dark = lambda *a,**k:replace(type(twin).capture(twin,*a,**k),depth=np.zeros((2*room.camera["height"],2*room.camera["width"]),np.float32))
    with mock.patch.object(twin,"capture",dark):
        assert room._closer(first) is None
