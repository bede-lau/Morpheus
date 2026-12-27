"""The SO-101 at the same counter, with the same objects and the same camera as the G1. Simulation only.

The arm stands on a block at the far side of the counter and faces the camera. Contacts are graded by the unchanged
``LiftTelemetry``: this file only tells it which geoms are the two fingers and which way the robot faces.
"""
from functools import lru_cache
import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .kitchen_manipulation_physics import BASE as FACING_BASE, STATIONS, _geom, add_props, prop_visuals
from .grasp_model import ModelMissing
from .prepare import ASSETS
from .semantic_evaluator import LiftTelemetry
from .so101_rig import (
    HIGH, JAW_MAX, JOINT_SPEED, JOINTS, LOW, MOUNT, PAN_X, SO101, gap, jaw_angle, solve, width,
)
from .vision_camera import _MOUNT, mount

DT = .005
BASE = (.941,.86)           # world position of the arm's base. It faces +x, toward the camera.
G1_EYE = (1.78,.86,.848)    # the pelvis that carries the G1's head camera. The arm's camera is fixed at the same place.
GRIP_TORQUE = 1.47          # N m, half of the servo's stall torque
CAMERA_MOUNT = "camera_mount"
FINGERS = ("gripper","moving_jaw_so101_v1")
HOUSING = {"fixed_jaw_box1","fixed_jaw_box2","moving_jaw_box1"}     # solids on the finger bodies that are not a finger
CELL = .006                 # m, detail kept in the meshes that the camera sees


class MissingArm(ModelMissing):
    """The arm's pinned model is not installed."""


def to_base(xyz, surface=STATIONS["kitchen"].counter):
    return xyz[0]-BASE[0],xyz[1]-BASE[1],xyz[2]-surface-MOUNT


def to_world(xyz, surface=STATIONS["kitchen"].counter):
    return BASE[0]+xyz[0],BASE[1]+xyz[1],xyz[2]+surface+MOUNT


def camera_pose(place):
    """Base-to-camera transform for the camera position that the G1 uses at this station."""
    pose = np.array(_MOUNT if place.camera is None else mount(*place.camera))
    turn = np.diag((-1.,-1.,1.))        # the pelvis faces -x
    pose[:3,:3] = turn@pose[:3,:3]
    pose[:3,3] = to_base(turn@pose[:3,3]+G1_EYE,place.counter)
    pose.setflags(write=False)
    return pose


# The part of the room that the simulation replaces.
REPLACED = ((-.22,-.55,-.17),(.71,.55,.60))


def _decimate(vertices, faces):
    """Merge vertices on a grid. The camera needs the arm's outline, not its screw holes."""
    cells,first = np.unique(np.floor(vertices/CELL).astype(int),axis=0,return_inverse=True)
    first = first.ravel()
    merged = np.stack([np.bincount(first,vertices[:,k],len(cells)) for k in range(3)],axis=1)/np.bincount(first)[:,None]
    faces = np.sort(first[faces],axis=1)
    faces = faces[(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])]
    return merged[np.unique(faces,axis=0)]


@lru_cache(maxsize=1)
def _skin():
    """The arm's visible meshes by body name, simplified, in body coordinates with their colours."""
    path = _source()
    model = mj.MjModel.from_xml_path(str(path))
    skin = []
    for i in range(model.ngeom):
        if model.geom_type[i]!=mj.mjtGeom.mjGEOM_MESH or model.geom_contype[i]:
            continue
        body = model.body(model.geom_bodyid[i]).name
        if body==CAMERA_MOUNT:
            continue
        k = model.geom_dataid[i]
        vertices = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k]+model.mesh_vertnum[k]]
        faces = model.mesh_face[model.mesh_faceadr[k]:model.mesh_faceadr[k]+model.mesh_facenum[k]]
        turn = np.empty(9)
        mj.mju_quat2Mat(turn,model.geom_quat[i])
        triangles = _decimate(np.asarray(vertices,float),faces)@turn.reshape(3,3).T+model.geom_pos[i]
        rgba = model.mat_rgba[model.geom_matid[i]] if model.geom_matid[i]>=0 else model.geom_rgba[i]
        skin.append((body,triangles,np.rint(np.clip(rgba[:3],0,1)*255).astype(np.uint8)))
    return tuple(skin)


def _source():
    path = ASSETS/"so101"/"so101.xml"
    if not path.is_file():
        raise MissingArm("Run python -m pipeline.training.prepare --so101 to install the arm.")
    return path


def build(variation):
    path = _source()
    place = STATIONS[variation.get("station","kitchen")]
    root = ET.parse(path).getroot()
    root.set("model","SO-101 counter")
    root.find("compiler").set("meshdir",str(path.parent/"assets"))
    root.find("option").set("timestep",str(DT))
    friction = f"{place.friction} .008 .001"
    # condim 6 turns on the rolling friction (third value, metres). The fingertips have contact settings of their own.
    ET.SubElement(root.find("default"),"geom",condim="6",friction=friction,solref=".008 1")
    world = root.find("worldbody")
    arm = world.find("body")
    arm.set("pos","%f %f %f"%to_world((0.,0.,0.),place.counter))
    # The camera code calls the body that its calibration refers to the pelvis. Here that is the arm's base frame.
    ET.SubElement(world,"body",name="pelvis",pos="%f %f %f"%to_world((0.,0.,0.),place.counter))
    parent = next(b for b in arm.iter("body") if b.find(f"body[@name='{CAMERA_MOUNT}']") is not None)
    # A fixed camera replaces the wrist camera, whose board would sit where neighbours stand.
    parent.remove(parent.find(f"body[@name='{CAMERA_MOUNT}']"))
    grip = next(a for a in root.find("actuator") if a.get("name")=="gripper")
    grip.set("forcerange",f"{-GRIP_TORQUE} {GRIP_TORQUE}")
    _geom(world,"floor","plane",(0,0,0),(6,6,.1))
    look = {} if place.rgba is None else dict(rgba=place.rgba)
    _geom(world,"manip_counter","box",(1.07,.83,place.counter-.0175),(.35,.30,.0175),**look)
    _geom(world,"arm_block","box",(BASE[0]+.012,BASE[1],place.counter+MOUNT/2),(.055,.045,MOUNT/2),rgba=".30 .32 .35 1")
    add_props(root,world,variation,place.counter)
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    if model.neq or model.nmocap or model.nu!=len(JOINTS):
        raise ValueError("Expected actuator-only dynamics.")
    return model


def arrange(items, rng):
    """Put objects at random where the arm can reach them, without overlaps. Raises ValueError when they do not fit."""
    from .semantic_scene import _footprints

    placed = []
    for item,(low,high) in zip(items,_footprints(items)):
        for _ in range(200):
            radius,angle = rng.uniform(.15,.29),rng.uniform(-1.2,1.2)
            xy = np.array(to_world((PAN_X+radius*math.cos(angle),radius*math.sin(angle),0.))[:2])
            a,b = xy+low,xy+high
            if (a[0]>=BASE[0]+.10 and b[0]<=1.40 and a[1]>=.535 and b[1]<=1.125
                    and all(((b<=c)|(a>=d)).any() for c,d in placed)):
                break
        else:
            raise ValueError("These objects do not fit within the arm's reach.")
        item["xy"] = tuple(map(float,xy))
        placed.append((a,b))


def carry(x, y):
    """A 5 cm carry around the pan axis, toward the middle, which the arm can always make."""
    radius,angle = math.hypot(x-PAN_X,y),math.atan2(y,x-PAN_X)
    angle -= math.copysign(.05/radius,angle)
    return PAN_X+radius*math.cos(angle),radius*math.sin(angle)


class RobotContacts(LiftTelemetry):
    """``LiftTelemetry`` with its rules and thresholds untouched.

    Two facts about this robot are mapped onto it. Each finger is several solids, so all of them count as that finger.
    Any other part of the arm counts as the palm does on the G1: it supports an object and it can disturb one.
    Positions are recorded turned about the vertical into the frame the grading expects, where the robot faces -x.
    """
    def __init__(self, bench, data):
        super().__init__(bench,data)
        self.bench = bench
        self.jaws = dict(bench.sides)
        self.starts = self._turn(self.starts)

    def _turn(self, points):
        x,y,z = np.moveaxis(np.asarray(points,dtype=float),-1,0)
        return np.stack((FACING_BASE[0]-(x-BASE[0]),FACING_BASE[1]-(y-BASE[1]),z),axis=-1)

    @staticmethod
    def world(point):
        x,y,z = point
        return np.array((BASE[0]+FACING_BASE[0]-x,BASE[1]+FACING_BASE[1]-y,z))

    def sample(self, data, step):
        super().sample(data,step)
        step,poses,hand,interactions = self.samples[-1]
        for a,b in data.contact.geom:
            for geom,other in ((a,b),(b,a)):
                if geom in self.parts and other in self.bench.body_geoms:
                    interactions[self.parts[geom]][3] = True
        # Undo the turn with world() when reporting a position.
        self.samples[-1] = step,self._turn(poses),tuple(self._turn(hand)),interactions


class So101Bench:
    """What ``ManipulationBench`` offers the runner and the trainer, for the arm."""
    def __init__(self, variation):
        self.variation = variation
        self.materials = {}         # only a measured room has surfaces of its own to report
        self.place = STATIONS[variation.get("station","kitchen")]
        self.model = m = build(variation)
        self.dt = float(m.opt.timestep)
        self.frame_steps = round(.05/self.dt)
        self.props = tuple(m.body(f"prop_{i}").id for i in range(len(variation.get("semantic_objects",()))))
        self.parts = {i:tuple(np.flatnonzero(m.geom_bodyid==i)) for i in self.props}
        self.q = np.array([int(m.joint(n).qposadr[0]) for n in JOINTS])
        self.ctrl = np.array([m.actuator(n).id for n in JOINTS])
        self.hand = m.body(FINGERS[0]).id
        self.materials = {}         # measured friction, which only measured rooms have
        self.selected = None
        self.base = m.body("base").id
        robot = {i for i in range(m.nbody) if m.body_rootid[i]==self.base}
        solid = [i for i in range(m.ngeom) if m.geom_bodyid[i] in robot and (m.geom_contype[i] or m.geom_conaffinity[i])]
        ids = {m.body(name).id:side for side,name in enumerate(FINGERS)}
        self.sides = {i:ids[m.geom_bodyid[i]] for i in solid if m.geom_bodyid[i] in ids and self._finger(i)}
        self.body_geoms = frozenset(set(solid)-set(self.sides))|{m.geom("arm_block").id}
        self.jaws = tuple(next(i for i in self.sides if self.sides[i]==side and m.geom_type[i]==mj.mjtGeom.mjGEOM_BOX) for side in (0,1))
        self.palm = m.geom("fixed_jaw_box1").id
        for i in range(m.ngeom):
            if m.geom_bodyid[i] in robot:
                m.geom_rgba[i,3] = 0.       # the camera sees the simplified meshes instead
        self.skin = tuple((m.body(name).id,triangles,color) for name,triangles,color in _skin())
        self.skin_visuals = tuple((body,triangles,np.repeat(color[None],len(triangles),axis=0))
                                  for body,triangles,color in self.skin)
        self.visuals = (*prop_visuals(self.props,variation),*self.skin_visuals)

    def _finger(self, geom):
        name = self.model.geom(geom).name
        if name:
            return name not in HOUSING
        return self.model.geom_type[geom]==mj.mjtGeom.mjGEOM_MESH

    @staticmethod
    def command(setpoint):
        """Tool position in the base frame, jaw closure and yaw."""
        return np.array((*setpoint.tool,setpoint.jaw,setpoint.yaw))

    @staticmethod
    def signals(target):
        """Joint angles for a command when the jaw is where it was told to be."""
        opening = width(target[3])
        joints,_ = solve(target[:3],target[4],max(opening,0.))
        return np.clip((*joints,jaw_angle(opening)),LOW,HIGH)

    def drive(self, data, target):
        """Write one actuator command, moving no joint faster than its servo.

        The hand is centred with the measured jaw angle. When an object stops the jaw, the hand stops shifting too.
        """
        measured = gap(float(data.qpos[self.q[5]]))
        joints,_ = solve(target[:3],target[4],min(2*JAW_MAX,max(0.,measured)))
        goal = np.clip((*joints,jaw_angle(width(target[3]))),LOW,HIGH)
        now = data.ctrl[self.ctrl]
        data.ctrl[self.ctrl] = now+np.clip(goal-now,-JOINT_SPEED*self.dt,JOINT_SPEED*self.dt)

    def control_steps(self, ticks):
        return max(1,round(ticks*DT/self.dt))

    def telemetry(self, data):
        return RobotContacts(self,data)

    def reset(self):
        data = mj.MjData(self.model)
        target = np.array((*SO101.home,0.,0.))
        data.qpos[self.q] = data.ctrl[self.ctrl] = self.signals(target)
        mj.mj_forward(self.model,data)
        return data,target

    def frame(self, d, step, total, phase, time):
        """One recorded frame in the viewer's format."""
        m = self.model

        def geom(i, kind):
            q = np.empty(4)
            mj.mju_mat2Quat(q,d.geom_xmat[i])
            return dict(name=m.geom(i).name,type=kind,size=m.geom_size[i].tolist(),pos=d.geom_xpos[i].tolist(),
                        quat=q.tolist(),rgba=m.geom_rgba[i].tolist())

        geoms = [geom(m.geom(name).id,"box") for name in ("manip_counter","arm_block")]
        kinds = {int(mj.mjtGeom.mjGEOM_BOX):"box",int(mj.mjtGeom.mjGEOM_CYLINDER):"cylinder",
                 int(mj.mjtGeom.mjGEOM_ELLIPSOID):"ellipsoid"}
        objects = []
        for j,(body,prop) in enumerate(zip(self.props,self.variation["semantic_objects"])):
            item = dict(name=f"prop_{j}",pos=d.xpos[body].tolist(),quat=d.xquat[body].tolist())
            if "asset" in prop:
                item.update(asset=prop["asset"],asset_origin=prop["asset_origin"],asset_scale=prop["scale"]*prop["asset_scale"])
                if "asset_revision" in prop:
                    item["asset_revision"] = prop["asset_revision"]
            else:
                geoms.extend(geom(i,kinds[m.geom_type[i]]) for i in self.parts[body] if m.geom_rgba[i,3]>0.)
                item["rendered_in_geoms"] = True
            objects.append(item)
        primary = objects[self.props.index(self.selected)] if self.selected is not None else objects[0]
        base = dict(pos=d.xpos[self.base].tolist(),quat=d.xquat[self.base].tolist())
        frame = dict(time=round(time,4),phase=phase,progress=step/max(1,total),robot="so101",geoms=geoms,objects=objects,
                     joints={n:float(d.qpos[i]) for n,i in zip(JOINTS,self.q)},base=base,bowl=primary["pos"],quat=primary["quat"])
        if self.selected is not None:
            frame["selected_object"] = primary["name"]
        return frame
