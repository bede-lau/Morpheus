"""Headless MuJoCo kitchen transfer with the supported 12-DOF Unitree G1."""

import math
from pathlib import Path
from xml.etree import ElementTree as ET

try:
    import mujoco as mj
except ModuleNotFoundError as exc:
    if exc.name != "mujoco":
        raise
    raise ImportError("G1 transfer requires the official mujoco Python package") from exc
import numpy as np


START = (1.238, .472, .645)
OVEN = (2.49, 2.91, .85)
BOUNDS = {"grip_stroke": (0., .061), "grasp_height": (-.008, .014), "clearance": (.13, .25)}
INITIAL = {"grip_stroke": 0., "grasp_height": 0., "clearance": .19}

_DT = .0025
_FRAME_STEPS = 20
_OBSERVE_STEPS = 4
_PICKUP_BASE_X = 1.87
_PLACEMENT_BASE_MAX_X = 2.46
_PLACEMENT_BASE_Y = 2.26
_SHOULDER_Z = 1.04
_G1_XML = Path(__file__).resolve().parents[2] / ".morpheus/assets/g1/robot/g1_12dof.xml"
_LEG_LINKS = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_LEGS = tuple(f"{side}_{link}" for side in ("left", "right") for link in _LEG_LINKS)
_G1_BODIES = ("pelvis", *(f"{leg}_link" for leg in _LEGS))
_STANCE = (-.10, 0., 0., .30, -.20, 0.) * 2
_TOOL_JOINTS = ("base_x", "base_y", "reach_x", "reach_y", "height", "left_jaw", "right_jaw")
_BOWL_HALF_HEIGHT = .03
_XY_TOLERANCE = .045
_Z_TOLERANCE = .009
_UPRIGHT = math.cos(math.radians(8))
_CARRY_FORCE = 2.
_CARRY_SLIP = .008
_CARRY_ROTATION = math.radians(8)
_AFTER_RELEASE = ("release", "retreat", "settle")

_MJCF = """
<mujoco model="supported G1 transfer">
  <compiler angle="radian"/>
  <option timestep="{dt}" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" iterations="40"/>
  <default>
    <geom friction=".85 .006 .0002" condim="4" solref=".006 1"/>
    <default class="shell">
      <geom contype="0" conaffinity="0" rgba=".68 .72 .78 1"/>
    </default>
    <default class="pad">
      <geom type="box" size=".065 .009 .019" mass=".065" friction="1.3 .008 .0003"
            rgba=".13 .21 .24 1"/>
    </default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="7 7 .1" rgba=".36 .37 .38 1"/>
    <geom name="counter" type="box" pos="{sx} {sy} .3075" size=".33 .40 .3075"
          rgba=".62 .58 .51 1"/>
    <geom name="oven_base" type="box" pos="{tx} {ty} .39" size=".28 .25 .39"
          rgba=".26 .29 .32 1"/>
    <geom name="receiver" type="box" pos="{tx} {ty} {slab_z}" size=".29 .26 .035"
          rgba=".26 .29 .32 1"/>
    <body name="bowl" pos="{sx} {sy} {sz}">
      <freejoint name="bowl_free"/>
      <geom name="bowl_geom" type="cylinder" size=".065 .03" mass=".2" rgba=".86 .49 .21 1"/>
    </body>
    <body name="robot_base" pos="0 0 0">
      <joint name="base_x" type="slide" axis="1 0 0" damping="9" range="1.85 2.48"/>
      <joint name="base_y" type="slide" axis="0 1 0" damping="9" range="-1 2.28"/>
      <geom class="shell" name="base_shell" type="box" pos="0 0 .026" size=".17 .17 .015" mass="9"/>
      <body name="wrist">
        <joint name="reach_x" type="slide" axis="1 0 0" damping="2" range="-.68 .25"/>
        <joint name="reach_y" type="slide" axis="0 1 0" damping="2" range="-.12 .88"/>
        <joint name="height" type="slide" axis="0 0 1" damping="2"/>
        <geom class="shell" type="capsule" fromto=".33 0 .03 .10 0 .055" size=".031" mass=".28"/>
        <geom class="shell" name="palm" type="box" pos=".092 0 .043" size=".025 .122 .022" mass=".18"/>
        <site name="palm_socket" pos=".092 0 .043" size=".001"/>
        <body name="left_finger" pos="0 .108 0">
          <joint name="left_jaw" type="slide" axis="0 -1 0" range="0 .067"/>
          <geom class="shell" type="capsule" fromto=".084 0 .043 .061 0 .004" size=".011" mass=".027"/>
          <geom class="pad" name="left_pad"/>
        </body>
        <body name="right_finger" pos="0 -.108 0">
          <joint name="right_jaw" type="slide" axis="0 1 0" range="0 .067"/>
          <geom class="shell" type="capsule" fromto=".084 0 .043 .061 0 .004" size=".011" mass=".027"/>
          <geom class="pad" name="right_pad"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="drive_x" joint="base_x" kp="2200" kv="220" forcerange="-330 330"/>
    <position name="drive_y" joint="base_y" kp="2200" kv="220" forcerange="-330 330"/>
    <position name="extend_x" joint="reach_x" kp="2300" kv="55" forcerange="-75 75"/>
    <position name="extend_y" joint="reach_y" kp="2300" kv="55" forcerange="-75 75"/>
    <position name="elevate" joint="height" kp="2500" kv="55" forcerange="-85 85"/>
    <position name="clamp_left" joint="left_jaw" kp="950" kv="7" forcerange="-20 20" ctrlrange="0 .065"/>
    <position name="clamp_right" joint="right_jaw" kp="950" kv="7" forcerange="-20 20" ctrlrange="0 .065"/>
  </actuator>
</mujoco>
"""


def _build():
    sx, sy, sz = START
    tx, ty, top = OVEN
    scene = ET.fromstring(_MJCF.format(dt=_DT, sx=sx, sy=sy, sz=sz, tx=tx, ty=ty, slab_z=top - .035))
    try:
        asset = ET.parse(_G1_XML).getroot()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Required Unitree G1 MJCF not found: {_G1_XML}") from exc
    pelvis = asset.find("./worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError(f"Required pelvis body missing from {_G1_XML}")
    bodies = {body.get("name"): body for body in pelvis.iter("body")}
    joints = {joint.get("name"): joint for joint in pelvis.iter("joint")}
    if set(bodies) != set(_G1_BODIES) or set(joints) != {"floating_base_joint", *(f"{leg}_joint" for leg in _LEGS)}:
        raise ValueError(f"Expected the fixed-upper-body G1 and its 12 leg joints in {_G1_XML}")
    # Only the stock body tree is imported, so the mesh assets are never needed.
    for body in bodies.values():
        for geom in body.findall("geom"):
            if geom.get("mesh") is not None or geom.get("type") == "mesh":
                body.remove(geom)
    pelvis.remove(joints.pop("floating_base_joint"))
    x, y, z = map(float, pelvis.get("pos").split())
    mount_z = z + .055
    pelvis.set("pos", f"{x} {y} {mount_z}")
    base = scene.find("./worldbody/body[@name='robot_base']")
    wrist = base.find("./body[@name='wrist']")
    base.remove(wrist)
    base.append(pelvis)
    pelvis.append(wrist)
    tool_z = _SHOULDER_Z - mount_z
    wrist.set("pos", f"0 0 {tool_z}")
    ET.SubElement(pelvis, "site", name="arm_socket", pos=f"-.035 .115 {tool_z}", size=".001")

    # These invisible clearance envelopes leave the imported inertials and sole contacts intact.
    for side, y_arm in (("left", ".146"), ("right", "-.146")):
        for link, geom in (
            ("hip_yaw", {"type": "capsule", "fromto": "0 0 .025 -.075 0 -.17", "size": ".043"}),
            ("knee", {"type": "capsule", "fromto": "0 0 -.02 0 0 -.27", "size": ".037"}),
            ("ankle_roll", {"type": "box", "pos": ".035 0 -.016", "size": ".09 .037 .017"}),
        ):
            ET.SubElement(bodies[f"{side}_{link}_link"], "geom", {"class": "shell", "mass": "0", **geom})
        ET.SubElement(pelvis, "geom", {"class": "shell", "mass": "0", "type": "capsule",
                                      "fromto": f"0 {y_arm} .29 .03 {y_arm} .10", "size": ".042"})
    ET.SubElement(pelvis, "geom", {"class": "shell", "mass": "0", "type": "box",
                                  "pos": "0 0 .16", "size": ".10 .12 .16"})

    defaults = asset.find("./default/joint")
    actuators = scene.find("actuator")
    for leg in _LEGS:
        name = f"{leg}_joint"
        joint = joints[name]
        if defaults is not None:
            for key, value in defaults.attrib.items():
                joint.attrib.setdefault(key, value)
        kp, kv = (95, 4) if "ankle" in leg else (180, 8)
        ET.SubElement(actuators, "position", name=name, joint=name, kp=str(kp), kv=str(kv),
                      forcerange=joint.get("actuatorfrcrange"))
    return mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


def _reset(model, offset, home):
    data = mj.MjData(model)
    bowl = model.joint("bowl_free").qposadr[0]
    data.qpos[bowl:bowl + 2] += offset
    controls = (*home, *_STANCE)
    for name, value in zip((*_TOOL_JOINTS, *(f"{leg}_joint" for leg in _LEGS)), controls):
        data.qpos[model.joint(name).qposadr[0]] = value
    data.ctrl[:] = controls
    mj.mj_forward(model, data)
    return data, bowl


def _target(target):
    target = OVEN if target is None else tuple(map(float, target))
    if len(target) == 2:
        target = (*target, OVEN[2])
    if len(target) != 3 or not all(map(math.isfinite, target)):
        raise ValueError("target must be finite oven XY or XYZ")
    x, y, top = target
    if abs(x - OVEN[0]) > .18 + 1e-12 or abs(y - OVEN[1]) > .15 + 1e-12:
        raise ValueError("target is off the oven slab placement area")
    if not math.isclose(top, OVEN[2], rel_tol=0., abs_tol=1e-9):
        raise ValueError("target Z must equal the oven support height (.85 m)")
    return x, y, OVEN[2] + _BOWL_HALF_HEIGHT


def _schedule(target, grip, grasp_height, clearance):
    sx, sy, sz = START
    tx, ty, tz = target
    high = max(sz, tz) + clearance
    pickup_base = (_PICKUP_BASE_X, sy)
    placement_base = (min(tx, _PLACEMENT_BASE_MAX_X), _PLACEMENT_BASE_Y)

    def command(base, x, y, height, stroke=0.):
        bx, by = base
        return np.array([bx, by, x - bx, y - by, height - _SHOULDER_Z, stroke, stroke])

    home = command(pickup_base, sx + .15, sy, high)
    pickup_z = sz + grasp_height
    place_z = tz + .020 + grasp_height
    open_at_target = command(placement_base, tx, ty, place_z)
    phases = (
        ("approach", .90, command(pickup_base, sx, sy, pickup_z)),
        ("grasp", .65, command(pickup_base, sx, sy, pickup_z, grip)),
        ("lift", .95, command(pickup_base, sx, sy, high, grip)),
        ("carry", max(1.60, math.ceil(math.hypot(tx - sx, ty - sy) * 18) / 20 + .70),
         command(placement_base, tx, ty, high, grip)),
        ("place", .95, command(placement_base, tx, ty, place_z, grip)),
        ("unclamp", .55, open_at_target),
        ("release", .20, open_at_target),
        ("retreat", .75, command(placement_base, tx, ty, high)),
        ("settle", .65, command(placement_base, tx, ty - .15, high)),
    )
    return home, phases


def _frame(data, bowl, step, phase, g1_links, tool_geoms, arm_sites):
    geoms = [dict(type="mesh", mesh=name, pos=data.xpos[body].tolist(), quat=data.xquat[body].tolist())
             for name, body in g1_links]
    quat = np.empty(4)
    for geom, name, kind, size, color in tool_geoms:
        mj.mju_mat2Quat(quat, data.geom_xmat[geom])
        geoms.append(dict(type=kind, name=name, pos=data.geom_xpos[geom].tolist(), quat=quat.tolist(),
                          size=size, rgba=color))
    shoulder, palm = (data.site_xpos[site] for site in arm_sites)
    reach = palm - shoulder
    length = float(np.linalg.norm(reach))
    mj.mju_quatZ2Vec(quat, reach / length)
    # The sleeve and inner rail overlap; both are render-only capsules.
    for name, start, end, radius, color in (("tool_sleeve", 0., .65, .037, [.38, .46, .53, 1.]),
                                            ("tool_rail", .48, 1., .025, [.64, .70, .75, 1.])):
        midpoint = shoulder + ((start + end) / 2) * reach
        geoms.append(dict(type="capsule", name=name, pos=midpoint.tolist(), quat=quat.tolist(),
                          size=[radius, (end - start) * length / 2, 0.], rgba=color))
    return dict(time=round(step * _DT, 3), phase=phase,
                bowl=data.qpos[bowl:bowl + 3].tolist(), quat=data.qpos[bowl + 3:bowl + 7].tolist(),
                geoms=geoms)


def _pad_forces(model, data, bowl, left, right, wrench):
    left_force = right_force = 0.
    contact = False
    for i, (a, b) in enumerate(data.contact.geom):
        other = b if a == bowl else a if b == bowl else -1
        if other == left or other == right:
            contact = True
            mj.mj_contactForce(model, data, i, wrench)
            if other == left:
                left_force += max(0., float(wrench[0]))
            else:
                right_force += max(0., float(wrench[0]))
    return left_force, right_force, contact


def run(target, params, *, offset=(0., 0.), record=False, check=None):
    """Simulate one attempt on the fixed oven. XYZ target Z is the .85 m top.

    XY-only targets use the same top; placements are limited to +/- .18 m X
    and +/- .15 m Y from its center. A driven XY arm reaches west from the
    aisle at pickup and north from the aisle at placement, without base yaw.
    Base travel limits account for the full footprint, not just its center.
    Each carry substep requires at least 2 N
    normal force per jaw and no relative slip beyond 8 mm or 8 degrees.
    After unclamping, no jaw contact or force is allowed from release onward.
    The bowl must rest for 0.25 s within 4.5 cm XY, 9 mm of its .88 m center
    height and 8 degrees of upright. A check returning False stops the run;
    exceptions from check propagate.
    """
    target = _target(target)
    offset = tuple(map(float, offset))
    if len(offset) != 2 or not all(math.isfinite(p) and abs(p) <= .2 for p in offset):
        raise ValueError("offset must be a finite XY perturbation of at most 0.2 m per axis")
    values = {name: float(params.get(name, INITIAL[name])) for name in BOUNDS}
    if any(not BOUNDS[name][0] <= value <= BOUNDS[name][1] for name, value in values.items()):
        raise ValueError("skill parameter outside BOUNDS")
    home, phases = _schedule(target, values["grip_stroke"], values["grasp_height"], values["clearance"])
    model = _build()
    data, bowl = _reset(model, offset, home)
    dof = model.joint("bowl_free").dofadr[0]
    bowl_geom = model.geom("bowl_geom").id
    bowl_body = model.body("bowl").id
    wrist = model.body("wrist").id
    receiver = model.geom("receiver").id
    left, right = (model.geom(name).id for name in ("left_pad", "right_pad"))
    g1_links = [(name, model.body(name).id) for name in _G1_BODIES] if record else []
    arm_sites = tuple(model.site(name).id for name in ("arm_socket", "palm_socket"))
    tool_bodies = (wrist, model.body("left_finger").id, model.body("right_finger").id)
    tool_geoms = [
        (i, f"tool_{model.geom(i).name or i}", mj.mjtGeom(int(model.geom_type[i])).name.removeprefix("mjGEOM_").lower(),
         model.geom_size[i].tolist(), model.geom_rgba[i].tolist())
        for i in range(model.ngeom)
        if model.geom_bodyid[i] in tool_bodies
    ] if record else []
    destination = np.asarray(target)
    start = data.qpos[bowl:bowl + 3].copy()
    start_distance = max(.05, float(np.linalg.norm(start[:2] - destination[:2])))
    frames = [_frame(data, bowl, 0, phases[0][0], g1_links, tool_geoms, arm_sites)] if record else []
    step = held = hold_streak = stable = peak_stable = 0
    peak_lift, nearest = 0., start_distance
    grasp_gap = .068
    two_pads = lifted = carried = released = resting = cancelled = False
    xy_error, z_error = start_distance, abs(start[2] - target[2])
    upright = 1.
    carry_reference = None
    carry_steps = release_steps = 0
    carry_min_force = math.inf
    carry_force_sum = carry_max_slip = carry_max_rotation = 0.
    release_max_force = 0.
    release_contact = carry_complete = False
    wrench = np.empty(6)
    previous = home
    for phase, seconds, goal in phases:
        count = round(seconds / _DT)
        for index in range(count):
            if step % _FRAME_STEPS == 0 and check is not None and check() is False:
                cancelled = True
                break
            unit = (index + 1) / count
            smooth = unit ** 3 * (10 + unit * (-15 + 6 * unit))
            data.ctrl[:len(_TOOL_JOINTS)] = previous + smooth * (goal - previous)
            mj.mj_step(model, data)
            step += 1

            if phase == "carry" or phase in _AFTER_RELEASE:
                f_left, f_right, pad_contact = _pad_forces(model, data, bowl_geom, left, right, wrench)
                if phase == "carry":
                    displacement = data.xpos[bowl_body] - data.xpos[wrist]
                    orientation = data.xquat[bowl_body]
                    if carry_reference is None:
                        carry_reference = displacement, orientation.copy()
                    reference_point, reference_quat = carry_reference
                    force = min(f_left, f_right)
                    carry_steps += 1
                    carry_min_force = min(carry_min_force, force)
                    carry_force_sum += force
                    slip = float(np.linalg.norm(displacement - reference_point))
                    rotation = abs(float(np.dot(orientation, reference_quat)))
                    carry_max_slip = max(carry_max_slip, slip)
                    carry_max_rotation = max(carry_max_rotation, 2 * math.acos(min(1., rotation)))
                else:
                    release_steps += 1
                    release_contact |= pad_contact
                    release_max_force = max(release_max_force, f_left, f_right)

            if step % _OBSERVE_STEPS == 0:
                position = data.qpos[bowl:bowl + 3]
                quat = data.qpos[bowl + 3:bowl + 7]
                xy_error = float(np.linalg.norm(position[:2] - destination[:2]))
                z_error = abs(float(position[2] - target[2]))
                upright = float(1 - 2 * (quat[1] ** 2 + quat[2] ** 2))
                contacts = {int(b if a == bowl_geom else a) for a, b in data.contact.geom
                            if a == bowl_geom or b == bowl_geom}
                both = left in contacts and right in contacts
                two_pads |= both
                height = float(position[2] - start[2])
                peak_lift = max(peak_lift, height)
                nearest = min(nearest, xy_error)
                if phase == "grasp":
                    pad_y = data.geom_xpos[:, 1]
                    gap = (max(0., pad_y[left] - .009 - (position[1] + .065))
                           + max(0., position[1] - .065 - (pad_y[right] + .009)))
                    grasp_gap = min(grasp_gap, float(gap))
                if both and height >= .09:
                    held += 1
                    hold_streak += 1
                    lifted |= hold_streak >= 8
                    carried |= lifted and phase == "carry" and xy_error < .10
                else:
                    hold_streak = 0
                free = left not in contacts and right not in contacts
                released = carried and phase in _AFTER_RELEASE and free
                resting = receiver in contacts and upright >= _UPRIGHT and z_error <= _Z_TOLERANCE
                speed = data.qvel[dof:dof + 6]
                if (released and resting and xy_error <= _XY_TOLERANCE and
                        np.linalg.norm(speed[:3]) < .035 and np.linalg.norm(speed[3:]) < .20):
                    stable += 1
                    peak_stable = max(peak_stable, stable)
                else:
                    stable = 0
            if record and step % _FRAME_STEPS == 0:
                # Refresh Cartesian poses after integration for the recorded state.
                mj.mj_kinematics(model, data)
                frames.append(_frame(data, bowl, step, phase, g1_links, tool_geoms, arm_sites))
        if cancelled:
            break
        carry_complete |= phase == "carry"
        previous = goal

    carry_sustained = (carry_complete and carry_min_force >= _CARRY_FORCE
                       and carry_max_slip <= _CARRY_SLIP and carry_max_rotation <= _CARRY_ROTATION)
    release_clear = release_steps > 0 and not release_contact and release_max_force == 0.
    success = not cancelled and carry_sustained and release_clear and stable >= 25
    progress = max(0., 1 - nearest / start_distance)
    min_force = carry_min_force if carry_steps else 0.
    mean_force = carry_force_sum / carry_steps if carry_steps else 0.
    score = (.35 / (1 + 25 * grasp_gap)
             + 1.5 * min(1., peak_lift / .20) + 1.5 * progress + .65 * min(1., held / 60)
             + .45 * min(1., min_force / 12) + .35 * min(1., mean_force / 12)
             + .5 * float(carried) + .4 * min(1., peak_stable / 25)
             + .4 / (1 + 40 * xy_error + 20 * z_error) + (5. if success else 0.))
    metrics = dict(grasped=two_pads, lifted=lifted, carried=carried, released=released,
                   resting=resting, cancelled=cancelled, peak_lift=peak_lift, grasp_gap=grasp_gap,
                   held_seconds=round(held * _OBSERVE_STEPS * _DT, 3),
                   stable_seconds=round(stable * _OBSERVE_STEPS * _DT, 3),
                   xy_error=xy_error, z_error=z_error, upright=upright,
                   expected_center_z=target[2], final_center_z=float(data.qpos[bowl + 2]),
                   carry_grip_sustained=carry_sustained, carry_force_threshold=_CARRY_FORCE,
                   carry_min_force=min_force, carry_mean_force=mean_force,
                   carry_max_slip=carry_max_slip, carry_max_rotation_deg=math.degrees(carry_max_rotation),
                   release_clear=release_clear, post_release_contact=release_contact,
                   post_release_max_force=release_max_force,
                   final_bowl=data.qpos[bowl:bowl + 3].tolist())
    return dict(score=score, success=success, metrics=metrics, frames=frames)
