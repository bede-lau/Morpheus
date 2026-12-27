"""Physical kitchen manipulation model and per-step evidence."""

from dataclasses import dataclass
import math
from xml.etree import ElementTree as ET

import numpy as np

from .. import room_physics
from .discovery_physics import DT, _LEG_NAMES, _STANCE, _box, _drive, _mount_g1, _vec, mj, poll
from .semantic_evaluator import LiftTelemetry


X_FRONT = 1.16
Y_LOW, Y_HIGH = .68, 1.04
SHELF = .81
COUNTER = .67
ROLLING = .001                  # metres; also the least rolling friction in a measured room, whatever lower value it lists
BASE = (1.78, .86)
ROOT_Z = 1.06
HOME = (1.43, .86, .99)


@dataclass(frozen=True)
class Station:
    """A place to work: its surface, and where the head camera sits on the pelvis."""
    name: str
    counter: float = COUNTER
    friction: float = .9
    rgba: str | None = None
    camera: tuple | None = None     # forward (m), up (m), downward pitch (degrees)
    kitchen: bool = True


STATIONS = {"kitchen":Station("kitchen"),
            "workshop":Station("workshop",counter=.715,friction=.6,rgba=".45 .47 .50 1",
                               camera=(.07,.50,47.),kitchen=False)}


def station(variation):
    """A built-in station by name, or a measured room, which brings its own shapes (``room_manipulation.Place``)."""
    place = variation.get("station","kitchen")
    return STATIONS[place] if isinstance(place,str) else place
GRIP = .053
WRIST = "semantic_wrist_yaw"
HEIGHT = .08
HOLD = .5
DOOR_HOLD = .25
PAD_FORCE = 1.
TARGET_MEASUREMENTS = ("lift_height_max","lift_terminal_hold_s","lift_sustained_s",
                       "bilateral_contact_s","unsupported_s","finger_force",
                       "distractor_max_motion_m","distractor_contact")
TOOL_MIN = np.array([.86, .38, .68])
TOOL_MAX = np.array([1.64, 1.27, 1.36])
_COMMANDS = ("manip_x", "manip_y", "manip_z", "jaw_left", "jaw_right")
_FINGER_RGBA = (.27, .34, .42, 1.)


def vertical_size(shape, size):
    if shape == "ellipsoid":
        return min(size)
    if shape == "capsule":
        return size[0]
    return size[-1]


def _geom(parent, name, kind, pos, size, **kwargs):
    return ET.SubElement(parent, "geom", name=name, type=kind, pos=_vec(pos), size=_vec(size), **kwargs)


def add_props(root, world, variation, surface, friction_scale=1.):
    """Put the scene's free objects on a surface. Every robot's bench uses the same ones."""
    mesh_assets = None
    for i,prop in enumerate(variation.get("semantic_objects",())):
        scale = prop["scale"]
        body = ET.SubElement(world,"body",name=f"prop_{i}",pos=_vec((*prop["xy"],surface+.0003)),
                             euler=_vec((0,0,prop["yaw"])))
        ET.SubElement(body,"freejoint",name=f"prop_free_{i}")
        if "local_mesh" in prop:
            from .local_props import DENSITY

            if mesh_assets is None:
                mesh_assets = ET.SubElement(root,"asset")
            mesh = f"local_collision_{i}"
            vertices = prop["local_mesh"].vertices * (scale*prop["asset_scale"])
            ET.SubElement(mesh_assets,"mesh",name=mesh,vertex=_vec(vertices.ravel()),
                          inertia="convex",maxhullvert="128")
            ET.SubElement(body,"geom",name=f"prop_{i}_0",type="mesh",mesh=mesh,
                          density=str(DENSITY),rgba="0 0 0 0",
                          friction=_vec((prop["friction"]*friction_scale,.01,.001)))
            continue
        for j,part in enumerate(prop["parts"]):
            color = (*[v*part["shade"] for v in prop["rgba"][:3]],1.)
            _geom(body,f"prop_{i}_{j}",part["shape"],np.asarray(part["xyz"])*scale,
                  np.asarray(part["size"])*scale,euler=_vec((0,0,part["yaw"])),
                  mass=str(prop["mass"]*part.get("mass_share",1/len(prop["parts"]))),
                  rgba=_vec((*color[:3],0.) if "asset" in prop or part.get("invisible") else color),
                  friction=_vec((prop["friction"]*friction_scale,.01,.001)))


def build(variation, *, cupboard, with_object, inside, timestep=DT, iterations=30, friction_scale=1.,
          wrist_yaw=False):
    root = ET.Element("mujoco", model="G1 kitchen cupboard")
    ET.SubElement(root, "compiler", angle="radian")
    # With the default pyramidal cone and impratio 1, a held object creeps out of a grip that is strong enough.
    # The SO-101 bench uses the same two settings.
    ET.SubElement(root, "option", timestep=str(timestep), integrator="implicitfast",
                  iterations=str(iterations), gravity="0 0 -9.81", cone="elliptic", impratio="10")
    default = ET.SubElement(root, "default")
    # condim 6 turns on the rolling friction (third value, metres). Without it a knocked round object never slows down.
    ET.SubElement(default, "geom", condim="6", friction=_vec((.9*friction_scale,.008,.001)),
                  solref=".008 1")
    world, actuators = ET.SubElement(root, "worldbody"), ET.SubElement(root, "actuator")
    ET.SubElement(world, "geom", name="floor", type="plane", size="6 6 .1")
    place = station(variation)
    measured = hasattr(place,"add_to")
    if cupboard and not measured and place.name!="kitchen":
        raise ValueError("The cupboard is only modelled in the kitchen.")
    if measured:
        place.add_to(root,world)
        place.add_items(root,world,variation.get("semantic_objects",()))
        if cupboard:
            place.add_door(world,variation["hinge"],friction_scale)
    else:
        look = {} if place.rgba is None else dict(rgba=place.rgba)
        if place.friction!=.9:
            look["friction"] = _vec((place.friction*friction_scale,.008,.001))
        _box(world, "manip_counter", (.72,.53,1.42,1.13), place.counter-.035, place.counter, **look)
    if cupboard and not measured:
        hinge = variation["hinge"]
        side = 1 if hinge["side"]=="left" else -1
        pivot_y = Y_LOW if side==1 else Y_HIGH
        width = Y_HIGH-Y_LOW
        for name,rect,low,high in (
            ("shelf",(.85,Y_LOW,X_FRONT,Y_HIGH),COUNTER,SHELF),
            ("cupboard_back",(.83,Y_LOW,.85,Y_HIGH),SHELF,1.24),
            ("cupboard_low",(.85,Y_LOW-.02,X_FRONT,Y_LOW),SHELF,1.24),
            ("cupboard_high",(.85,Y_HIGH,X_FRONT,Y_HIGH+.02),SHELF,1.24),
            ("cupboard_top",(.85,Y_LOW,X_FRONT,Y_HIGH),1.22,1.24),
        ):
            _box(world,name,rect,low,high,rgba=".58 .37 .20 1")
        door = ET.SubElement(world,"body",name="cupboard_door",pos=_vec((X_FRONT+.012,pivot_y,SHELF+.01)))
        ET.SubElement(door,"joint",name="cupboard_hinge",type="hinge",axis=_vec((0,0,-side)),
                      range="0 2.02", damping=str(hinge["damping"]), frictionloss=str(hinge["friction"]))
        _geom(door,"door_panel","box",(0,side*width/2,.195),(.012,width/2,.195),mass=".65",
              rgba=".69 .45 .25 1")
        _geom(door,"handle_stem","box",(.034,side*(width-.055),hinge["handle_height"]-SHELF-.01),
              (.024,.012,.012),mass=".016",rgba=".26 .24 .22 1")
        _geom(door,"cupboard_handle","sphere",(.073,side*(width-.055),hinge["handle_height"]-SHELF-.01),
              (.025,),mass=".028",friction=_vec((1.5*friction_scale,.01,.001)),rgba=".30 .32 .34 1")
    if not measured:            # a measured room brings its own objects
        add_props(root,world,variation,place.counter,friction_scale)
    if with_object and "semantic_objects" not in variation:
        obj = variation["object"]
        shape, size = obj["shape"], obj["size"]
        # Rounded objects start in a stable resting orientation on the support.
        short_axis = int(np.argmin(size)) if shape=="ellipsoid" else 1 if shape=="capsule" else 2
        half_turn = math.sqrt(.5)
        quat = ((half_turn,0.,half_turn,0.),(half_turn,half_turn,0.,0.),(1.,0.,0.,0.))[short_axis]
        body = ET.SubElement(world,"body",name="unfamiliar",pos=_vec((*obj["pos"],
                             (SHELF if inside else COUNTER)+vertical_size(shape,size)+.0003)),quat=_vec(quat))
        ET.SubElement(body,"freejoint",name="unfamiliar_free")
        _geom(body,"manip_object",shape,(0,0,0),size,mass=str(obj["mass"]),rgba=".23 .48 .75 1")
    base = ET.SubElement(world,"body",name="manip_base",pos=_vec((*BASE,0.)))
    pelvis,z = _mount_g1(base,actuators)
    hand = ET.SubElement(pelvis,"body",name="manip_hand",pos=_vec((0,0,ROOT_Z-z)))
    for ax,axis,sign,force in zip(range(3),("-1 0 0","0 -1 0","0 0 1"),(*BASE,ROOT_Z),(105,94,85)):
        _drive(hand,actuators,_COMMANDS[ax],(TOOL_MIN[ax]-sign,TOOL_MAX[ax]-sign),1850,55,force,axis=axis)
    if wrist_yaw:
        ET.SubElement(hand,"joint",name=WRIST,type="hinge",axis="0 0 1",range="-3.2 3.2",damping=".12")
        ET.SubElement(actuators,"position",name=WRIST,joint=WRIST,kp="18",kv=".9",forcerange="-4 4")
    _geom(hand,"palm","box",(-.067,0,0),(.013,.092,.013),mass=".20",rgba=_vec(_FINGER_RGBA))
    for i,side in enumerate(("left","right"),1):
        sign = 1 if i==1 else -1
        finger = ET.SubElement(hand,"body",name=f"{side}_finger",pos=_vec((0,sign*.062,0)))
        _drive(finger,actuators,f"jaw_{side}",(0.,GRIP),900,10,24,axis=_vec((0,-sign,0)))
        _geom(finger,f"{side}_pad","box",(-.011,0,0),(.043,.010,.014),
              mass=".045",friction=_vec((1.6*friction_scale,.014,.001)),rgba=_vec(_FINGER_RGBA))
    if measured:
        room_physics.least_rolling(root,ROLLING)
        room_physics.share_grip(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))
    if model.neq or model.nmocap or not measured and model.nmesh != sum(
            "local_mesh" in prop for prop in variation.get("semantic_objects",())):
        raise ValueError("Expected actuator-only dynamics and validated local collision hulls")
    return model


def prop_visuals(bodies, variation):
    """Textured meshes for the camera: (body, triangles, colours)."""
    visuals = []
    for body,prop in zip(bodies,variation.get("semantic_objects",())):
        if "triangles" in prop:         # a measured object brings its own look, in metres
            if prop["triangles"] is not None:
                visuals.append((body,prop["triangles"],prop["colours"]))
            continue
        if "asset" not in prop:
            continue
        if "local_mesh" in prop:
            triangles,colors = prop["local_mesh"].triangles,prop["local_mesh"].colors
        else:
            from .semantic_assets import visual
            triangles,colors,_,_ = visual(prop["asset"])
        visuals.append((body,triangles*prop["scale"]*prop["asset_scale"],colors))
    return tuple(visuals)


class ManipulationBench:
    def __init__(self, goals, variation, *, wrist_yaw=False, **physics):
        self.open_goal = next((g["min_angle_deg"] for g in goals if g["type"]=="open"),None)
        self.lift = any(g["type"]=="lift" for g in goals)
        self.inside = self.open_goal is not None and self.lift
        self.variation = variation
        self.model = m = build(variation,cupboard=self.open_goal is not None,with_object=self.lift,
                               inside=self.inside,wrist_yaw=wrist_yaw,**physics)
        self.dt = float(m.opt.timestep)
        # In a measured room: the least rolling friction of any contact a measured object can make, as simulated.
        self.materials = dict(rolling_friction_m=float(m.pair_friction[:,3].min())) if m.npair else {}
        self.frame_steps = round(.05/self.dt)
        self.door = m.body("cupboard_door").id if self.open_goal is not None else None
        self.handle = m.geom("cupboard_handle").id if self.door is not None else None
        self.hinge = int(m.joint("cupboard_hinge").qposadr[0]) if self.door is not None else None
        self.props = tuple(m.body(f"prop_{i}").id for i in range(len(variation.get("semantic_objects",()))))
        self.parts = {i:tuple(np.flatnonzero(m.geom_bodyid==i)) for i in self.props}
        self.visuals = prop_visuals(self.props,variation)
        place = station(variation)
        measured = hasattr(place,"add_to")
        self.place = place if measured else None
        self.visuals += getattr(place,"standing",())
        self.supports = {m.geom(n).id for n in (place.geoms[0] if measured else ("manip_counter",))}
        self.fixtures = {m.geom(n).id for n in place.geoms[1]} if measured else set()
        self.stance = place.stance if measured else _STANCE
        self.home = HOME if self.door is not None else getattr(place,"home",HOME)
        self.selected = None
        self.obj = m.geom("manip_object").id if self.lift and not self.props else None
        self.jaws = tuple(m.geom(f"{side}_pad").id for side in ("left","right"))
        self.hand = m.body("manip_hand").id
        self.palm = m.geom("palm").id
        self.sides = {geom:i for i,geom in enumerate(self.jaws)}    # which finger each geom belongs to
        self.body_geoms = frozenset((self.palm,))                   # the rest of the robot that can touch things
        self.links = tuple((m.body(i).name,i) for i in range(m.nbody)
                           if m.body(i).name=="pelvis" or m.body(i).name.endswith("_link"))
        self.geometry = [m.geom(n).id for n in ("manip_counter","shelf","cupboard_back","cupboard_low",
                         "cupboard_high","cupboard_top","door_panel","handle_stem","cupboard_handle",
                         "palm","left_pad","right_pad") if mj.mj_name2id(m,mj.mjtObj.mjOBJ_GEOM,n)>=0]
        self.door_panel = m.geom("door_panel").id if self.door is not None else None
        self.wrist = int(m.joint(WRIST).qposadr[0]) if wrist_yaw else None
        names = (*_COMMANDS,*_LEG_NAMES,*((WRIST,) if wrist_yaw else ()))
        self.q = np.array([int(m.joint(n).qposadr[0]) for n in names])
        self.ctrl = np.array([m.actuator(n).id for n in names])

    def signals(self, target):
        return (*np.subtract(target[:3],(*BASE,ROOT_Z)),target[3],target[3],*self.stance,*target[4:])

    @staticmethod
    def command(setpoint):
        """A policy setpoint as the target that ``signals`` and ``drive`` take."""
        from .policy_rig import command
        return command(setpoint)

    def drive(self, data, target):
        """Write one actuator command."""
        data.ctrl[self.ctrl] = self.signals(target)

    def telemetry(self, data):
        """The independent verifier's recorder for this robot."""
        return LiftTelemetry(self,data)

    def control_steps(self, ticks):
        return max(1,round(ticks*DT/self.dt))

    def reset(self):
        d = mj.MjData(self.model)
        target = np.array((*self.home,0.,*((0.,) if self.wrist is not None else ())))
        d.qpos[self.q] = self.signals(target)
        d.ctrl[self.ctrl] = self.signals(target)
        mj.mj_forward(self.model,d)
        return d,target

    def obs(self,d):
        angle = float(d.qpos[self.hinge]) if self.hinge is not None else 0.
        handle = tuple(d.geom_xpos[self.handle]) if self.handle is not None else None
        pivot = tuple(d.xpos[self.door]) if self.door is not None else None
        obj = tuple(d.xpos[self.selected]) if self.selected is not None else (
            tuple(d.geom_xpos[self.obj]) if self.obj is not None else None)
        return dict(angle=angle,handle=handle,pivot=pivot,object=obj,hand=tuple(d.xpos[self.hand]))

    def frame(self,d,step,total,phase,time):
        m = self.model
        geoms = [dict(type="mesh",mesh=name,pos=d.xpos[i].tolist(),quat=d.xquat[i].tolist()) for name,i in self.links]
        def geom(i,kind):
            q = np.empty(4)
            mj.mju_mat2Quat(q,d.geom_xmat[i])
            return dict(name=m.geom(i).name,type=kind,size=m.geom_size[i].tolist(),
                        pos=d.geom_xpos[i].tolist(),quat=q.tolist(),rgba=m.geom_rgba[i].tolist())
        geoms.extend(geom(i,"sphere" if i==self.handle else "box") for i in self.geometry)
        pelvis = m.body("pelvis").id
        shoulder = d.xpos[pelvis]+d.xmat[pelvis].reshape(3,3)@np.array([.07,0.,.20])
        hand = d.xpos[self.hand]
        boom, quat = hand-shoulder, np.empty(4)
        length = np.linalg.norm(boom)
        mj.mju_quatZ2Vec(quat,boom/max(length,1e-6))
        geoms.append(dict(name="manip_boom",type="capsule",pos=((hand+shoulder)/2).tolist(),
                          quat=quat.tolist(),size=[.015,max(0.,length/2-.015),0.],rgba=[.45,.50,.56,1.]))
        if self.props:
            kinds = {int(mj.mjtGeom.mjGEOM_BOX):"box",int(mj.mjtGeom.mjGEOM_CYLINDER):"cylinder",
                     int(mj.mjtGeom.mjGEOM_ELLIPSOID):"ellipsoid"}
            objects = []
            for j,(body,prop) in enumerate(zip(self.props,self.variation["semantic_objects"])):
                item = dict(name=f"prop_{j}",pos=d.xpos[body].tolist(),quat=d.xquat[body].tolist())
                if "dimensions" in prop:
                    item.update(type=prop["shape"],size=[v/2 for v in prop["dimensions"]],dimensions=list(prop["dimensions"]),
                                rgba=list(prop["rgba"]),id=prop["ident"],asset=prop["asset"],label=prop["category"])
                elif "asset" in prop:
                    item.update(asset=prop["asset"],asset_origin=prop["asset_origin"],
                                asset_scale=prop["scale"]*prop["asset_scale"])
                    if "asset_revision" in prop:
                        item["asset_revision"] = prop["asset_revision"]
                else:
                    geoms.extend(geom(i,kinds[m.geom_type[i]]) for i in self.parts[body] if m.geom_rgba[i,3]>0.)
                    item["rendered_in_geoms"] = True
                objects.append(item)
            primary = objects[self.props.index(self.selected)] if self.selected is not None else objects[0]
        else:
            shape = self.variation["object"].get("shape")       # in front of a measured door there is nothing to lift
            objects = [dict(geom(self.obj,shape),name="unfamiliar",shape=shape,
                            size=self.variation["object"]["size"])] if self.obj is not None else []
            primary = objects[0] if objects else geom(self.handle,"sphere")
        frame = dict(time=round(time,4),phase=phase,progress=step/max(1,total),geoms=geoms,objects=objects,
                     bowl=primary["pos"],quat=primary["quat"])
        if self.wrist is not None:
            frame["tool_yaw"] = float(d.qpos[self.wrist])
        if self.door is not None:
            frame["door"] = dict(angle=float(d.qpos[self.hinge]),pos=d.xpos[self.door].tolist(),
                                 quat=d.xquat[self.door].tolist())
        if self.selected is not None:
            frame["selected_object"] = primary["name"]
        return frame

    def execute(self, plan, *, record=False, check=None, resolve=None, camera=None, on_blind=None,
                on_control_step=None, before_control_step=None):
        poll(check)
        if self.props and camera is None:
            raise ValueError("Language-selected lifts require camera observations.")
        self.selected = None
        d,target = self.reset()
        initial = self.obs(d)
        z0 = initial["object"][2] if initial["object"] is not None else 0.
        total = sum(self.control_steps(seg[-1]) for seg in plan)
        frames = [self.frame(d,0,total,"control",0.)] if record else []
        step = open_ticks = open_best = lift_ticks = lift_best = contact_ticks = unsupported_ticks = bilateral_ticks = 0
        max_lift = max_angle = handle_peak = open_without_handle = 0.
        closest_obj = closest_handle = 1.
        door_ok = self.open_goal is None
        tainted = False
        interval, best_interval = [],[]
        wrench = np.empty(6)
        last = initial
        force = [0.,0.]
        has_handle = bilateral = False
        invalid = False
        history = []
        next_camera = 1
        distractor_max = 0.
        distractor_contact = False
        object_geoms = (self.obj,)
        camera_frames = []
        wait_angle = wait_lift = 0.
        telemetry = point = assessment = None
        frame_steps = [0] if record else []

        def frame_phase():
            return "lift" if lift_ticks else "grasp" if bilateral else "handle" if has_handle else "control"

        def physical_evidence():
            forces = np.array(best_interval or [[0.,0.]])
            evidence = dict(self.materials,door_angle_max_deg=max_angle,door_angle_final_deg=math.degrees(last["angle"]),
                            handle_contact_s=contact_ticks*self.dt,
                            lift_height_max=max_lift,lift_sustained_s=lift_best*self.dt,
                            lift_terminal_hold_s=lift_ticks*self.dt,bilateral_contact_s=bilateral_ticks*self.dt,
                            unsupported_s=unsupported_ticks*self.dt,
                            finger_force={s:dict(min=float(forces[:,i].min()),mean=float(forces[:,i].mean()))
                                          for i,s in enumerate(("left","right"))},
                            object=self.variation["object"],hinge=self.variation["hinge"])
            if self.lift and not invalid and last["object"] is not None:
                evidence["object_final_pos"] = list(last["object"])
            return evidence

        if camera is not None:
            from .vision_policy import Blind, Command, resolve as resolve_camera

            def record_camera_sample():
                sample = self.frame(d,step,step,frame_phase(),d.time)
                if camera_frames and camera_frames[-1]["time"]==sample["time"]:
                    camera_frames[-1] = sample
                else:
                    camera_frames.append(sample)

            def camera_check(callback, *args):
                try:
                    return callback(*args)
                except Blind:
                    if on_blind is not None:
                        evidence = physical_evidence()
                        if not invalid:
                            stopped = self.obs(d)
                            angle = math.degrees(stopped["angle"])
                            evidence.update(door_angle_final_deg=angle,
                                            door_angle_max_deg=max(max_angle,wait_angle,angle))
                            if self.lift and stopped["object"] is not None:
                                evidence["object_final_pos"] = list(stopped["object"])
                                evidence["lift_height_max"] = max(max_lift,wait_lift,stopped["object"][2]-z0)
                            if record:
                                record_camera_sample()
                        if camera_frames:
                            end = camera_frames[-1]["time"]
                            for frame in camera_frames:
                                frame["progress"] = frame["time"]/end if end else 0.
                        on_blind(dict(steps=step,frames=camera_frames,evidence=dict(evidence,partial=True)))
                    raise

            def capture(value):
                if on_blind is not None and record:
                    record_camera_sample()
                x,y,z,jaw,*yaw = map(float,value)
                issued = Command((BASE[0]-x,BASE[1]-y,z-.848),jaw,wrist_yaw=yaw[0] if yaw else 0.)
                camera_check(camera.capture,d,[*history[-5:],issued],step)

            capture(target)
            if self.props:
                from .semantic_perception import LABEL, SelectionError
                camera.require(LABEL)
                while camera.waiting() and camera.tracker.error is None:
                    poll(check)
                    while d.time+1e-9<next_camera*.05:
                        mj.mj_step(self.model,d)
                        step += 1
                    mj.mj_forward(self.model,d)
                    capture(target)
                    next_camera += 1
                if camera.tracker.error is not None:
                    raise camera.tracker.error
                estimate = camera.tracker.estimates[LABEL]
                if camera.tracker.selection is not None and estimate.state!="tracked":
                    raise Blind("No live target lock before the first action.")
                point = estimate.pos_base
                if point is None:
                    raise SelectionError("No camera-selected object to verify.",status="absent")
                if plan:
                    telemetry = LiftTelemetry(self,d)
                if record:
                    frames[0] = self.frame(d,step,total,"control",0.)
                    frame_steps[0] = step
            if plan:
                camera.require(plan[0][1] or None)
            while camera.waiting():
                poll(check)
                while d.time+1e-9<next_camera*.05:
                    mj.mj_step(self.model,d)
                    step += 1
                mj.mj_forward(self.model,d)
                if on_blind is not None:
                    observed = self.obs(d)
                    wait_angle = max(wait_angle,math.degrees(observed["angle"]))
                    if self.lift and observed["object"] is not None:
                        wait_lift = max(wait_lift,observed["object"][2]-z0)
                capture(target)
                next_camera += 1
        for index,segment in enumerate(plan):
            if camera is not None:
                label = segment[1]
                camera.require(label or None)
                if getattr(camera,"watch_approach",False):
                    camera.segment_index = index
                if getattr(camera,"fresh_approach",False):
                    if index:
                        capture(target)
                        if d.time+1e-9>=next_camera*.05:
                            next_camera += 1
                    camera_check(camera.before_segment)
                x,y,z,jaw,ticks = camera_check(resolve_camera,camera.current,(*segment[:6],segment[-1]))
                command = (*np.clip((BASE[0]-x,BASE[1]-y,.848+z),TOOL_MIN,TOOL_MAX),jaw)
                if self.wrist is not None:
                    command += (segment[6] if len(segment)==8 else 0.,)
                history.append(camera.current.commands[-1])
            else:
                *command,ticks = segment if resolve is None else resolve(segment,last)
            ticks = self.control_steps(ticks)
            finish = np.array(command)
            for i in range(1,ticks+1):
                if step%self.frame_steps==0:
                    poll(check)
                issued_target = target+(finish-target)*(i/ticks)
                if before_control_step is not None:
                    before_control_step()
                d.ctrl[self.ctrl] = self.signals(issued_target)
                if on_control_step is not None:
                    on_control_step()
                mj.mj_step(self.model,d)
                step += 1
                if d.warning.number.any() or not np.isfinite(d.qpos).all():
                    invalid = True
                    break
                # mj_step integrates qpos after computing transforms and forces.
                mj.mj_forward(self.model,d)
                if d.warning.number.any():
                    invalid = True
                    break
                camera_due = camera is not None and d.time+1e-9>=next_camera*.05
                if camera_due and on_blind is None:
                    capture(issued_target)
                    next_camera += 1
                if telemetry is not None:
                    telemetry.sample(d,step)
                    if camera_due and on_blind is not None:
                        capture(issued_target)
                        next_camera += 1
                    if record and step*self.dt+1e-9>=len(frames)*.05:
                        frames.append(self.frame(d,step,total,"control",len(frames)*.05))
                        frame_steps.append(step)
                    continue
                force = [0.,0.]
                has_handle = supported = bad_open_contact = False
                for j,(a,b) in enumerate(d.contact.geom):
                    if a in object_geoms or b in object_geoms:
                        other = b if a in object_geoms else a
                        if other in self.jaws:
                            mj.mj_contactForce(self.model,d,j,wrench)
                            force[self.jaws.index(other)] += max(0.,float(wrench[0]))
                        else:
                            supported = True
                    if self.handle is not None and (a==self.handle or b==self.handle):
                        other = b if a==self.handle else a
                        if other in self.jaws:
                            mj.mj_contactForce(self.model,d,j,wrench)
                            has_handle |= wrench[0]>=.15
                    if self.door_panel is not None and (a==self.door_panel or b==self.door_panel):
                        other = b if a==self.door_panel else a
                        if other in (*self.jaws,self.palm):
                            mj.mj_contactForce(self.model,d,j,wrench)
                            bad_open_contact |= wrench[0]>.5
                obs = self.obs(d)
                angle = max(0.,math.degrees(obs["angle"]))
                max_angle = max(max_angle,angle)
                contact_ticks += int(has_handle)
                if has_handle:
                    handle_peak = max(handle_peak,angle)
                if angle>math.degrees(last["angle"])+.025 and not has_handle and not door_ok:
                    open_without_handle += angle-max(0.,math.degrees(last["angle"]))
                tainted |= bad_open_contact and angle>2. and not door_ok
                if self.open_goal is not None:
                    closest_handle = min(closest_handle,math.dist(obs["hand"],obs["handle"]))
                    open_ticks = open_ticks+1 if angle>=self.open_goal and not tainted else 0
                    open_best = max(open_best,open_ticks)
                    door_ok |= (open_ticks*self.dt+1e-9>=DOOR_HOLD and contact_ticks*self.dt>=.05
                                and handle_peak>=self.open_goal and open_without_handle<=8.)
                bilateral = min(force)>=PAD_FORCE
                if self.lift:
                    height = obs["object"][2]-z0
                    max_lift = max(max_lift,height)
                    closest_obj = min(closest_obj,math.dist(obs["hand"],obs["object"]))
                    unsupported_ticks += int(not supported and height>HEIGHT)
                    bilateral_ticks += int(bilateral)
                    if height>HEIGHT and bilateral and not supported and door_ok:
                        lift_ticks += 1
                        interval.append(force)
                        if lift_ticks>lift_best:
                            lift_best = lift_ticks
                            best_interval = interval
                    else:
                        lift_ticks = 0
                        interval = []
                last = obs
                if camera_due and on_blind is not None:
                    capture(issued_target)
                    next_camera += 1
                if record and step*self.dt+1e-9>=len(frames)*.05:
                    frames.append(self.frame(d,step,total,frame_phase(),len(frames)*.05))
            target = finish
            if invalid:
                break
        if camera is not None:
            camera_check(camera.finish)
        if telemetry is not None:
            assessment = telemetry.evaluate(point,BASE,height=HEIGHT,pad_force=PAD_FORCE)
            if assessment is not None:
                self.selected = self.props[assessment["selected"]]
                last = self.obs(d)
                max_lift,closest_obj = assessment["max_lift"],assessment["closest"]
                distractor_contact,distractor_max = assessment["distractor_contact"],assessment["motion"]
                bilateral_ticks,unsupported_ticks = assessment["bilateral_ticks"],assessment["unsupported_ticks"]
                lift_ticks,lift_best = assessment["lift_ticks"],assessment["lift_best"]
                force,best_interval = assessment["force"],assessment["best_interval"]
                bilateral = min(force)>=PAD_FORCE
                for frame,at in zip(frames,frame_steps,strict=True):
                    primary = frame["objects"][assessment["selected"]]
                    frame.update(selected_object=primary["name"],bowl=primary["pos"],quat=primary["quat"],
                                 phase=assessment["phases"].get(at,"control"))
        final_angle = math.degrees(last["angle"])
        if record and not invalid and step:
            terminal = self.frame(d,step,step,frame_phase(),step*self.dt)
            if terminal["time"]==frames[-1]["time"]:
                frames[-1] = terminal
            else:
                frames.append(terminal)
        opened = door_ok and (self.open_goal is None or final_angle>=self.open_goal)
        success = not invalid and opened and (not self.lift or lift_ticks*self.dt+1e-9>=HOLD)
        success &= not distractor_contact and distractor_max<.015
        evidence = physical_evidence()
        if assessment is not None:
            selection = assessment["selected"]
            evidence.update(selected_object=f"prop_{selection}",
                            selected_fixture_category=self.variation["semantic_objects"][selection]["category"],
                            distractor_max_motion_m=distractor_max,distractor_contact=bool(distractor_contact))
        elif self.props and telemetry is None:
            evidence.update(distractor_max_motion_m=0.,distractor_contact=False)
        score = 0.
        if self.open_goal is not None:
            score += final_angle/90.+.25*min(.3,contact_ticks*self.dt)-.45*closest_handle
            score += float(opened)*2.-float(tainted)*2.
        if self.lift:
            score += (3.*max_lift+2.*min(.5,lift_best*self.dt)+.3*min(.5,bilateral_ticks*self.dt)
                      -.8*closest_obj)
        if invalid:
            score = -99.
        if distractor_contact or distractor_max>=.015:
            score = -10.
        if telemetry is not None and assessment is None:
            success,score = False,-99.
            evidence.update(dict.fromkeys(TARGET_MEASUREMENTS),association_unverified=True)
        return dict(success=bool(success),score=float(score),steps=step,frames=frames,evidence=evidence,
                    observation=last,target=target.tolist(),handle_grip=bool(has_handle),pinch=bool(min(force)>=PAD_FORCE),
                    opened=bool(opened),tainted=bool(tainted),open_hold=open_best*self.dt,
                    lift_hold=None if evidence.get("association_unverified") else lift_ticks*self.dt)
