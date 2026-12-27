"""MuJoCo discovery scene and actuator-only execution."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .. import room_physics
from .discovery_goals import inside, touches, violations, workspace

DT = .005
FRAME_STEPS = 10
SETTLE = 60
_ASSET = Path(__file__).resolve().parents[2] / ".morpheus/assets/g1/robot/g1_12dof.xml"
_LEG_NAMES = tuple(f"{side}_{leg}_joint" for side in ("left", "right") for leg in
                   ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"))
_CONTROLS = ("base_x", "base_y", "tool_x", "tool_y", "tool_z")
_STANCE = (-.10, 0., 0., .30, -.20, 0.) * 2
_PUSH_RADIUS = .018
_ROOT_Z = 1.04


def _vec(values):
    return " ".join(map(str, values))


def _box(parent, name, rect, low, high, **kwargs):
    x, y, xx, yy = rect
    ET.SubElement(parent, "geom", name=name, type="box",
                  pos=_vec(((x+xx)/2, (y+yy)/2, (low+high)/2)),
                  size=_vec(((xx-x)/2, (yy-y)/2, (high-low)/2)), **kwargs)


def _mount_g1(parent, actuator):
    try:
        asset = ET.parse(_ASSET).getroot()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required G1 12-DOF XML is missing: {_ASSET}") from exc
    pelvis = asset.find("./worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError("Expected the G1 pelvis")
    joints = {j.get("name"): j for j in pelvis.iter("joint")}
    if set(joints) != set(_LEG_NAMES) | {"floating_base_joint"}:
        raise ValueError("Expected the stock G1 12-DOF legs and fixed upper body")
    pelvis.remove(joints["floating_base_joint"])
    x, y, z = map(float, pelvis.get("pos").split())
    pelvis.set("pos", _vec((x, y, z+.055)))
    pelvis.set("quat", "0 0 0 1")
    world_z = z+.055
    for body in pelvis.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("mesh") or geom.get("type") == "mesh":
                body.remove(geom)
            else:
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
    for name in _LEG_NAMES:
        joint = joints[name]
        for key, value in asset.find("./default/joint").attrib.items():
            joint.attrib.setdefault(key, value)
        ET.SubElement(actuator, "position", name=name, joint=name, kp="160", kv="7",
                      forcerange=joint.get("actuatorfrcrange"))
    parent.append(pelvis)
    return pelvis, world_z


def _drive(parent, actuator, name, limits, kp, kv, force, axis=None):
    axis = axis or {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}[name[-1]]
    ET.SubElement(parent, "joint", name=name, type="slide", axis=axis, damping="4", range=_vec(limits))
    ET.SubElement(actuator, "position", name=name, joint=name, kp=str(kp), kv=str(kv),
                  forcerange=_vec((-force, force)))


def build(room):
    root = ET.Element("mujoco", model=f"G1 discovery: {room.name}")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep=str(DT), gravity="0 0 -9.81",
                  integrator="implicitfast", iterations="25")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction=f"{room.friction} .006 .002", condim="6", solref=".012 1")
    world, actuator = ET.SubElement(root, "worldbody"), ET.SubElement(root, "actuator")
    ET.SubElement(world, "geom", name="floor", type="plane", size="6 6 .1")
    custom = getattr(room, "add_to", None)      # a calibrated scan brings its own shapes
    if custom:
        custom(root, world)
    else:
        _box(world, "support", room.surface, room.support, room.height)
    if room.support:
        _box(world, "registered_counter", room.surface, 0., room.support)
    for index, (rect, height) in enumerate(() if custom else room.obstacles):
        _box(world, f"obstacle_{index}", rect, room.height, room.height+height)
    for obj in () if custom else room.objects:
        pos = (*obj.xy, room.height+obj.half_height)
        body = ET.SubElement(world, "body", name=obj.name, pos=_vec(pos))
        ET.SubElement(body, "freejoint", name=f"{obj.name}_free")
        size = ((obj.radius, obj.radius, obj.half_height) if obj.shape == "box"
                else (obj.radius, obj.half_height))
        ET.SubElement(body, "geom", name=f"object_{obj.name}", type=obj.shape, size=_vec(size),
                      mass=str(obj.mass), rgba=_vec(obj.rgba))
    x0, y0, x1, y1 = room.surface
    base = ET.SubElement(world, "body", name="discovery_base")
    # Mount travels in the aisle east of the tabletop. The arm alone reaches over it.
    _drive(base, actuator, "base_x", (x1+.35, x1+.49), 1500, 150, 240)
    _drive(base, actuator, "base_y", (y0+.10, y1-.10), 1500, 150, 240)
    ET.SubElement(base, "geom", name="base_support", type="box", pos="0 0 .037", size=".14 .16 .02",
                  mass="9", contype="0", conaffinity="0")
    pelvis, pelvis_z = _mount_g1(base, actuator)
    pusher = ET.SubElement(pelvis, "body", name="discovery_pusher", pos=_vec((0., 0., _ROOT_Z-pelvis_z)))
    _drive(pusher, actuator, "tool_x", (-1.45, -.20), 1400, 40, 35, axis="-1 0 0")
    _drive(pusher, actuator, "tool_y", (-.90, .90), 1400, 40, 35, axis="0 -1 0")
    _drive(pusher, actuator, "tool_z", (-.66, .12), 1600, 40, 38)
    ET.SubElement(pusher, "geom", name="tool_tip", type="sphere", size=str(_PUSH_RADIUS), mass=".28",
                  rgba=".24 .28 .34 1", friction=".32 .004 .0001")
    if custom:
        room_physics.share_grip(root)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if model.neq or model.nmocap or model.nmesh and not custom:
        raise ValueError("discovery scene must not contain equality constraints, mocap or dynamics meshes")
    return model


class Cancelled(Exception):
    pass


def poll(check):
    if check is not None and check() is False:
        raise Cancelled


class Bench:
    def __init__(self, room, goals, active, excluded):
        self.room, self.goals, self.active, self.excluded = room, goals, active, excluded
        self.model = model = build(room)
        self.objects = tuple((obj, model.body(obj.name).id, model.geom(f"object_{obj.name}").id,
                              int(model.joint(f"{obj.name}_free").qposadr[0]),
                              int(model.joint(f"{obj.name}_free").dofadr[0])) for obj in room.objects)
        self.actuators = np.array([model.actuator(n).id for n in (*_CONTROLS, *_LEG_NAMES)])
        self.joint_addrs = np.array([model.joint(n).qposadr[0] for n in (*_CONTROLS, *_LEG_NAMES)])
        self.tip = model.geom("tool_tip").id
        supports,fixtures = getattr(room,"geoms",(("support",),tuple(f"obstacle_{i}" for i in range(len(room.obstacles)))))
        self.supports = {model.geom(name).id for name in supports}
        self.base_id = model.body("discovery_base").id
        self.pelvis = model.body("pelvis").id
        self.links = tuple((model.body(i).name, i) for i in range(model.nbody)
                           if i == self.pelvis or model.body(i).name.endswith("_link"))
        self.whole = list(range(model.ngeom))       # a thing with a handle has several shapes: each counts as its first
        for _, body, geom, _, _ in self.objects:
            for part in range(model.body_geomadr[body], model.body_geomadr[body]+model.body_geomnum[body]):
                self.whole[part] = geom
        self.active_geoms = {geom for obj, _, geom, _, _ in self.objects if obj.name in active}
        self.obstacles = {model.geom(name).id for name in fixtures}
        self.ws = np.array(workspace(room)).reshape(2, 2)
        x0, y0, x1, y1 = room.surface
        self.base_min = np.array([x1+.36, y0+.11])
        self.base_max = np.array([x1+.48, y1-.11])
        self.home = np.array([x1+.09, (y0+y1)/2, room.height+getattr(room,"start",.035)])

    def _reset(self, start_seed):
        data = mj.MjData(self.model)
        rng = np.random.default_rng(start_seed)
        for obj, _, _, q, _ in self.objects:
            if start_seed is not None:
                data.qpos[q:q+2] += rng.uniform(-self.room.jitter, self.room.jitter, 2)
        base = (self.base_min+self.base_max)*.5
        target = self.home.copy()
        controls = self._signals(base, target)
        data.qpos[self.joint_addrs] = controls
        data.ctrl[self.actuators] = controls
        mj.mj_forward(self.model, data)
        return data, base, target

    def _signals(self, base, target):
        return [*base, *(target[:2]-base), target[2]-_ROOT_Z, *_STANCE]

    def _frame(self, data, step, phase, progress):
        mj.mj_kinematics(self.model, data)
        geoms = [dict(type="mesh", mesh=name, pos=data.xpos[i].tolist(), quat=data.xquat[i].tolist())
                 for name, i in self.links]
        tip = data.geom_xpos[self.tip].copy()
        shoulder = data.xpos[self.pelvis]+data.xmat[self.pelvis].reshape(3,3)@np.array([.07, 0., .20])
        vec = tip-shoulder
        length = float(np.linalg.norm(vec))
        quat = np.empty(4)
        mj.mju_quatZ2Vec(quat, vec/length)
        geoms.extend((
            dict(type="capsule", name="tool_boom", pos=((tip+shoulder)/2).tolist(),
                 quat=quat.tolist(), size=[.021, length/2, 0.], rgba=[.45,.50,.56,1.]),
            dict(type="sphere", name="tool_tip", pos=tip.tolist(),
                 quat=[1.,0.,0.,0.], size=[_PUSH_RADIUS,0.,0.], rgba=[.24,.28,.34,1.]),
        ))
        objects = [dict(name=obj.name, pos=data.qpos[q:q+3].tolist(), quat=data.qpos[q+3:q+7].tolist(),
                                 type=obj.shape, size=[obj.radius, obj.radius, obj.half_height] if obj.shape=="box"
                                 else [obj.radius, obj.half_height, 0.], rgba=list(obj.rgba))
                   for obj, _, _, q, _ in self.objects]
        for shown,(obj,*_) in zip(objects,self.objects):
            if getattr(obj,"dimensions",None):      # measured objects may differ in all three sizes
                shown.update(size=[v/2 for v in obj.dimensions],dimensions=list(obj.dimensions),id=obj.ident,asset=obj.asset)
        primary = next(obj for obj in objects if obj["name"] in self.active)
        return dict(time=round(step*DT, 3), phase=phase, progress=progress, objects=objects,
                    bowl=primary["pos"], quat=primary["quat"], geoms=geoms)

    def execute(self, plan, *, start_seed=None, record=False, check=None, camera=None):
        poll(check)
        data, base, target = self._reset(start_seed)
        initial = {obj.name: data.qpos[q:q+3].copy() for obj, _, _, q, _ in self.objects}
        positions = initial
        _, initial_error = violations(self.room, self.goals, initial)
        frames = [self._frame(data, 0, "control", 0.)] if record else []
        contacts, obstacle_hits, step, quiet = 0, 0, 0, 0
        proximity = float("inf")
        active_q = [q for obj, _, _, q, _ in self.objects if obj.name in self.active]
        any_avoid = False
        valid = True
        reason = "terminal_goal_not_met"
        expected_steps = sum(segment[-1] for segment in plan)+SETTLE
        control_end = None
        history = []
        if camera is not None:
            from .vision_policy import Command, resolve

            def capture(tool, origin):
                mj.mj_kinematics(self.model,data)
                command = Command((origin[0]-tool[0],origin[1]-tool[1],tool[2]-.848),0.,tuple(origin))
                camera.capture(data,[*history[-5:],command],step)

            capture(target,base)
        for i,segment in enumerate((*plan, (0., 0., 0., 0., 0., SETTLE))):
            if camera is None or i==len(plan):
                dx,dy,dz,bx,by,ticks = segment
            else:
                camera.require(segment[1] or None)
                x,y,z,_,ticks = resolve(camera.current,segment)
                dx,dy,dz = np.array((base[0]-x,base[1]-y,.848+z))-target
                bx = by = 0.
                history.append(camera.current.commands[-1])
            phase = "settle" if step == expected_steps-SETTLE else "control"
            if phase == "settle":
                control_end = dict(target=target.tolist(),
                                   objects={name: p.tolist() for name,p in positions.items()})
            next_base = np.clip(base+[bx, by], self.base_min, self.base_max)
            next_target = target+[dx, dy, dz]
            next_target[:2] = np.clip(next_target[:2], *self.ws)
            next_target[2] = np.clip(next_target[2], self.room.height+.023, self.room.height+.15)
            for t in range(1, ticks+1):
                if step % FRAME_STEPS == 0:
                    poll(check)
                mix = t/ticks
                issued_base,issued_tool = base+(next_base-base)*mix,target+(next_target-target)*mix
                data.ctrl[self.actuators] = self._signals(issued_base,issued_tool)
                mj.mj_step(self.model, data)
                step += 1
                if camera is not None and step%FRAME_STEPS==0:
                    capture(issued_tool,issued_base)
                positions = {obj.name: data.qpos[q:q+3] for obj, _, _, q, _ in self.objects}
                any_avoid |= any(touches(positions[obj.name], rect, obj.footprint)
                                 for obj, _, _, _, _ in self.objects if obj.name in self.active
                                 for rect in self.excluded)
                if data.warning.number.any() or any(not np.isfinite(p).all() for p in positions.values()):
                    valid, reason = False, "invalid_physics"
                    break
                if any(p[2] < self.room.height+.004 or not inside(p, self.room.surface)
                       for p in positions.values()):
                    valid, reason = False, "object_left_support"
                    break
                touching, support = set(), set()
                for a, b in data.contact.geom:
                    a, b = self.whole[a], self.whole[b]
                    if a == self.tip or b == self.tip:
                        other = b if a == self.tip else a
                        touching.add(other)
                    if a in self.supports or b in self.supports:
                        support.add(b if a in self.supports else a)
                contacts += bool(touching & self.active_geoms)
                if phase == "control" and step % FRAME_STEPS == 0:
                    tip = data.geom_xpos[self.tip]
                    proximity = min(proximity, float(min(np.linalg.norm(tip - data.qpos[q:q+3]) for q in active_q)))
                obstacle_hits += bool(touching & self.obstacles)
                stable = not touching and all(geom in support and
                    np.linalg.norm(data.qvel[d:d+3]) < .026 and np.linalg.norm(data.qvel[d+3:d+6]) < .30
                    for _, _, geom, _, d in self.objects)
                quiet = quiet+1 if stable else 0
                if record and step % FRAME_STEPS == 0:
                    frames.append(self._frame(data, step, phase, step/expected_steps))
            if not valid:
                break
            base, target = next_base, next_target
        if camera is not None:
            camera.finish()
        if record and step and reason!="invalid_physics":
            final_frame = self._frame(data,step,phase,1.)
            if final_frame["time"]==frames[-1]["time"]:
                frames[-1] = final_frame
            else:
                frames.append(final_frame)
        distances = {obj.name: float(np.linalg.norm(positions[obj.name][:2]-initial[obj.name][:2]))
                     for obj, _, _, _, _ in self.objects} if reason != "invalid_physics" else {}
        terminal, error = violations(self.room, self.goals, positions) if distances else (False, initial_error+1)
        improved = sum(not violations(self.room,[goal],initial)[0]
                       and violations(self.room,[goal],positions)[0] for goal in self.goals) if distances else 0
        moved = max((distances.get(name, 0.) for name in self.active), default=0.)
        if valid and any(not inside(positions[obj.name], self.room.surface, obj.footprint)
                         for obj, _, _, _, _ in self.objects):
            valid, reason = False, "object_at_support_edge"
        success = valid and not any_avoid and not obstacle_hits and terminal and quiet >= 30 and contacts > 0 and moved >= .018
        if success:
            reason = "passed"
        elif valid and any_avoid:
            reason = "avoid_region_entered"
        elif valid and obstacle_hits:
            reason = "tool_hit_fixture"
        elif valid and terminal:
            reason = "no_verified_contact_motion" if not contacts or moved < .018 else "not_settled"
        score = 2. if success else 0.
        score += (-error + min(contacts, 20)*.0005 - .05*min(proximity,.25)
                  - .4*(not valid) - .22*any_avoid - .12*bool(obstacle_hits))
        return dict(success=bool(success), score=float(score), frames=frames, metrics=dict(
            reason=reason, start_seed=start_seed, simulator=mj.__version__, steps=step, error=float(error),
            initial_error=float(initial_error), terminal=bool(terminal), contact_steps=int(contacts),
            tool_fixture_steps=int(obstacle_hits), avoided=not any_avoid, settled_seconds=quiet*DT,
            displacement=distances,
            conditions_improved=improved,
            control_end=control_end if valid and not any_avoid and not obstacle_hits else None,
            final={n: p.tolist() for n,p in positions.items()} if distances else {},
        ))
