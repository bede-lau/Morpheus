from types import SimpleNamespace
import math

import mujoco as mj
import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training import detour_sensor
from pipeline.training.detour_clearance import SWEEP_DIRECTIONS
from pipeline.training.detour_sensor import CameraMount, SurveyAnchor, assess_bound_increment, collision_interior, collision_projections, mask_robot_depth, mounted_views
from pipeline.training.vision import DEPTH_SIZE, MAX_AGE, camera_rays


CAMERA = dict(eye=(0.,0.,.38), look=(0.,1.,0.), right=(1.,0.,0.), fov=70.)
PLANE = (0.,0.,0.)
STAMP = dict(run="fixture", room_revision="room-a", scene_version=1)


def world_at_pose():
    model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="plane" size="5 5 .1"/>
      <body pos=".8 0 .38"><freejoint/><geom type="box" size=".13 .12 .14"/></body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_forward(model,data)
    return SimpleNamespace(m=model,d=data,room=SimpleNamespace(origin=(0.,0.)))


@given(st.floats(-math.pi,math.pi),st.floats(-1.,1.),st.floats(-.12,.12))
def test_articulated_camera_mount_follows_the_registered_link(yaw,joint,slope):
    model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
      <body name="base" pos=".8 0 .38"><freejoint/><geom type="box" size=".13 .12 .14"/>
        <body name="link" pos=".15 .05 -.1">
          <joint axis="0 0 1"/><geom type="sphere" size=".04"/>
        </body>
      </body>
    </worldbody></mujoco>""")
    data = mj.MjData(model)
    data.qpos[3:7] = [math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    data.qpos[7] = joint
    data.qvel[6] = .17
    world = SimpleNamespace(m=model,d=data,room=SimpleNamespace(origin=(2.,-.9)))
    before = data.qpos.copy(),data.qvel.copy(),data.time
    [view] = mounted_views(world,[slope,-.02,.08],[CameraMount("flank","link",(.1,0.,.04),0.,30.,100.)])
    pose = view["pose"]
    heading = yaw+joint
    native_x = .8+.15*math.cos(yaw)-.05*math.sin(yaw)+.1*math.cos(heading)
    native_y = .15*math.sin(yaw)+.05*math.cos(yaw)+.1*math.sin(heading)
    x,y = 2.-native_y,-.9+native_x
    assert pose["eye"] == pytest.approx([x,y,.32+x*slope-.02*y+.08])
    assert pose["look"] == pytest.approx([-math.sin(heading)*math.sqrt(.75),math.cos(heading)*math.sqrt(.75),-.5])
    assert pose["right"] == pytest.approx([math.cos(heading),math.sin(heading),0.])
    assert pose["fov"] == 100. and view["name"]=="flank"
    assert np.array_equal(data.qpos,before[0]) and np.array_equal(data.qvel,before[1]) and data.time==before[2]
    with pytest.raises(ValueError,match="robot body"):
        mounted_views(world,PLANE,[CameraMount("unbound","world",(0.,0.,0.),0.,30.,90.)])


def test_body_mask_removes_hidden_background_and_keeps_nearer_measured_objects():
    world = world_at_pose()
    image = np.full((DEPTH_SIZE,DEPTH_SIZE), 1800, dtype=np.uint16)
    center = DEPTH_SIZE//2
    image[center,center] = 500
    pose_before = world.d.qpos.copy()
    ((_,masked),), counts = mask_robot_depth(world,[(CAMERA,image)],PLANE)
    assert counts[0] > 100
    assert masked[center,center] == 500
    assert masked[center,center+2] == 0
    assert masked[0,0] == 1800
    assert image[center,center+2] == 1800
    assert np.array_equal(world.d.qpos,pose_before) and world.d.time == 0.


@given(st.floats(-math.pi, math.pi), st.floats(-.02,.02), st.floats(-.02,.02))
def test_collision_interior_uses_the_posed_convex_hull(yaw,dx,dy):
    model = mj.MjModel.from_xml_string("""<mujoco>
      <asset><mesh name="tetra" vertex="0 0 0 .4 0 0 0 .4 0 0 0 .4"/></asset>
      <worldbody>
        <body name="robot" pos="0 0 .1"><freejoint/>
          <geom type="mesh" mesh="tetra"/>
          <geom type="box" pos="0 0 -.1" size="1 1 .08" contype="0" conaffinity="0"/>
        </body>
        <geom type="box" pos="0 0 -.1" size="1 1 .08"/>
      </worldbody>
    </mujoco>""")
    data = mj.MjData(model)
    data.qpos[:2] = dx,dy
    data.qpos[3:7] = math.cos(yaw/2),0.,0.,math.sin(yaw/2)
    world = SimpleNamespace(m=model,d=data,room=SimpleNamespace(origin=(.3,-.15)))
    before = data.qpos.copy(),data.geom_xpos.copy(),data.time
    cells = np.indices((16,16,10)).reshape(3,-1).T+[-2,-10,-2]
    inside = collision_interior(world,cells)
    corners = (cells[:,None,:]+np.indices((2,2,2)).reshape(3,-1).T)*.05
    x,y,z = corners.transpose(2,0,1)
    ux,uy = y+.15-dx,.3-x-dy
    c,s = math.cos(yaw),math.sin(yaw)
    coords = np.stack((c*ux+s*uy,-s*ux+c*uy,z-.1),axis=-1)
    expected = ((coords > .001).all(axis=2) & (coords.sum(axis=2) < .4-.001*math.sqrt(3))).all(axis=1)
    assert inside.any() and np.array_equal(inside,expected)
    assert np.array_equal(data.qpos,before[0]) and np.array_equal(data.geom_xpos,before[1]) and data.time==before[2]
    mj.mj_kinematics(model,data)
    mesh = np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_MESH)
    projected = collision_projections(model,mesh,data.geom_xpos[None,mesh],data.geom_xmat[None,mesh].reshape(1,1,3,3))
    tetra = np.array([[0.,0.,0.],[.4*c,.4*s,0.],[-.4*s,.4*c,0.],[0.,0.,.4]])+[dx,dy,.1]
    assert projected[0,0] == pytest.approx((tetra@SWEEP_DIRECTIONS.T).max(axis=0),abs=1e-7)


@pytest.mark.parametrize("kind,size,edge",[("sphere",".09",(1,0,1)), ("cylinder",".09 .09",(1,1,0))])
def test_curved_collision_boundary_is_not_equivalent_to_its_box(kind,size,edge):
    model = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
      <body><freejoint/><geom type="{kind}" size="{size}"/></body>
    </worldbody></mujoco>""")
    world = SimpleNamespace(m=model,d=mj.MjData(model),room=SimpleNamespace(origin=(.02,.02)))
    # Both cells lie within the bounding box, but only one fits in the solid.
    world.d.qpos[2] = .02
    central, outside = collision_interior(world,np.array([(0,0,0),edge]))
    assert central and not outside


@pytest.mark.parametrize("change", ["pose", "velocity", "simulation", "room_revision", "scene_version", "run"])
def test_a_packet_cannot_clear_motion_after_its_pose_or_scene_changes(change, monkeypatch):
    world = world_at_pose()
    captured = SurveyAnchor.capture(world,**STAMP)
    current = dict(STAMP)
    if change == "pose":
        world.d.qpos[0] += .005
    elif change == "velocity":
        world.d.qvel[0] = .02
    elif change == "simulation":
        world.d.time += .02
    else:
        current[change] = 2 if change == "scene_version" else "changed"
    def forbidden(*_):
        raise AssertionError("An outdated survey must not reach the camera gate.")
    monkeypatch.setattr(detour_sensor,"mask_robot_depth",forbidden)
    result, masked = assess_bound_increment(world,np.array([[0,20,7]]),np.array([[0,20]]),PLANE,[],
                                             captured=captured,age=.01,**current)
    assert not masked and result.state == "unverified"
    assert not result.volume.free.any() and not result.floor.free.any()


def test_time_used_to_mask_the_body_counts_against_the_camera_deadline(monkeypatch):
    world = world_at_pose()
    captured = SurveyAnchor.capture(world,**STAMP)
    tick = [10.]
    def delayed_mask(*_):
        tick[0] += MAX_AGE
        return [],[12]
    monkeypatch.setattr(detour_sensor,"time",SimpleNamespace(perf_counter=lambda: tick[0]))
    monkeypatch.setattr(detour_sensor,"mask_robot_depth",delayed_mask)
    raw = [(CAMERA,np.full((DEPTH_SIZE,DEPTH_SIZE),d,dtype=np.uint16)) for d in (1400,1800)]
    report, counts = assess_bound_increment(world,np.array([[0,20,7]]),np.array([[0,20]]),PLANE,raw,
                                             captured=captured,age=.02,**STAMP)
    assert report.state == "stale" and counts == [12]
    assert not report.volume.free.any() and not report.floor.free.any()


def test_raw_duplicates_stop_before_masking_but_occluded_eyes_add_no_votes(monkeypatch):
    world = world_at_pose()
    captured = SurveyAnchor.capture(world,**STAMP)
    cells, tiles = np.array([[0,20,7]]), np.array([[0,20]])
    raw = [(CAMERA,np.full((DEPTH_SIZE,DEPTH_SIZE),d,dtype=np.uint16)) for d in (1400,1600,1800,2000)]
    expected = raw[2:]
    def masked(*_):
        zero = np.zeros((DEPTH_SIZE,DEPTH_SIZE),dtype=np.uint16)
        return [(CAMERA,zero),(CAMERA,zero),*expected],[DEPTH_SIZE**2]*2+[0,0]
    def assess(_cells,_tiles,_plane,views,**_):
        assert len(views) == 2 and all(got[1] is want[1] for got,want in zip(views,expected,strict=True))
        return detour_sensor._no_coverage(cells,tiles,"unverified")
    monkeypatch.setattr(detour_sensor,"mask_robot_depth",masked)
    monkeypatch.setattr(detour_sensor,"assess_increment",assess)
    _,counts = assess_bound_increment(world,cells,tiles,PLANE,raw,captured=captured,age=.02,**STAMP)
    assert counts == [DEPTH_SIZE**2]*2+[0,0]
    _,counts = assess_bound_increment(world,cells,tiles,PLANE,[raw[0],raw[0]],captured=captured,age=.02,**STAMP)
    assert not counts


@given(st.floats(-.20,.20), st.floats(-.22,.22), st.floats(-.6,.6))
def test_enclosure_keeps_exact_occlusion_over_registered_floor_slopes(x_slope, y_slope, yaw):
    world = world_at_pose()
    origin = (2.1,-.9)
    world.room.origin = origin
    world.d.qpos[3:7] = [math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
    plane = (x_slope,y_slope,.11)
    pose = dict(CAMERA,eye=(*origin,.38+plane[0]*origin[0]+plane[1]*origin[1]+plane[2]))
    image = np.full((DEPTH_SIZE,DEPTH_SIZE),2400,dtype=np.uint16)
    exact, _ = mask_robot_depth(world,[(pose,image)],plane,exact=True)
    fast, _ = mask_robot_depth(world,[(pose,image)],plane)
    assert (exact[0][1] == 0).any()
    assert not ((exact[0][1] == 0) & (fast[0][1] != 0)).any()


def test_a_matching_survey_can_certify_visible_unobstructed_space():
    world = world_at_pose()
    world.d.qpos[0] = -.7
    raw = []
    rows, columns = np.indices((DEPTH_SIZE,DEPTH_SIZE)).reshape(2,-1)
    for x in (-.15,.15):
        pose = dict(CAMERA,eye=(x,0.,.38))
        eye, rays = camera_rays(pose,rows,columns)
        wall = (2.+.17*eye[0])/(rays[:,1]-.17*rays[:,0])
        floor = np.divide(-eye[2],rays[:,2],out=np.full(len(rays),np.inf),where=rays[:,2]<0)
        depth = np.rint(1000*np.minimum(wall,floor)).astype(np.uint16).reshape(DEPTH_SIZE,DEPTH_SIZE)
        raw.append((pose,depth))
    captured = SurveyAnchor.capture(world,**STAMP)
    result, counts = assess_bound_increment(world,np.array([[0,20,7]]),np.array([[0,20]]),PLANE,raw,
                                             captured=captured,age=.03,**STAMP)
    assert result.state == "clear" and counts == [0,0]
