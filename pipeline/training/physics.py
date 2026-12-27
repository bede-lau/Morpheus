"""Native robot actuators and contact sensing for the local training workbench."""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / ".morpheus" / "assets"
PROPS = ROOT / "output" / "simready" / "prepared"
OBJECTS = {"bowl": "kitchenware_bowl_b01", "mug": "kitchenware_mug_a01"}
ROBOTS = {"g1": "robot/g1_12dof.xml", "go2": "go2.xml", "stretch": "stretch.xml"}
G1_HOME = np.array([-.1, 0, 0, .3, -.2, 0] * 2)
GO_HOME = np.array([-.1, .9, -1.8, .1, .9, -1.8] * 2)

DT = .02
TABLE = .67


def verified(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected controller checksum for {path.name}")
    return str(path)


class World:
    def __init__(self, robot, prop, friction=.6, *, room=None):
        self.room = room
        self.table = room.table if room else TABLE
        self.has_prop = not room or room.arm
        self.robot, self.prop = robot, prop
        folder = ASSETS / robot
        path = folder / ROBOTS[robot]
        root = ET.parse(path).getroot()
        for key in root.findall("keyframe"):
            root.remove(key)
        compiler = root.find("compiler")
        for attr in ("assetdir", "meshdir", "texturedir"):
            if attr in compiler.attrib:
                compiler.set(attr, str(path.parent / compiler.get(attr)))
        world = root.find("worldbody")
        ET.SubElement(world, "geom", name="floor", type="plane", size="4 4 .1", friction=".9")
        if room:
            room.add_geometry(world)
        if robot == "stretch":
            ET.SubElement(world, "geom", name="table", type="box", size=".4 .36 .025",
                          pos=f"0 -.76 {self.table - .025}", friction=str(friction))
        # Use the prepared NVIDIA mesh's convex hull for contact. Inertial and
        # friction parameters are explicit estimates, not transferred USD data.
        if self.has_prop:
            obj = PROPS / OBJECTS[prop] / "visual.obj"
            ET.SubElement(root.find("asset"), "mesh", name="targetMesh", file=str(obj), inertia="shell")
            body = ET.SubElement(world, "body", name="target")
            ET.SubElement(body, "freejoint", name="object_pose")
            ET.SubElement(body, "geom", name="prop", type="mesh", mesh="targetMesh",
                          mass=".20", friction=f"{friction} .003 .001", condim="4")
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.m.opt.timestep = .002
        self.d = mj.MjData(self.m)
        self.object_id = self.m.body("target").id if self.has_prop else -1
        self.gid = self.m.geom("prop").id if self.has_prop else -1
        self.table_id = self.m.geom("table").id if robot == "stretch" else -1
        self.room_geoms = {i for i in range(self.m.ngeom) if (self.m.geom(i).name or "").startswith(("kitchen_","room_"))}
        self.joints = {self.m.joint(i).name: int(self.m.jnt_qposadr[i])
                       for i in range(1, self.m.njnt - int(self.has_prop)) if self.m.joint(i).name}
        if robot == "go2":
            import onnxruntime as ort
            verified(folder / "policy.onnx.data", "40474dd235917877d657085f3f0a2d485d10e947e3599cad5328337e32222a74")
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = opt.inter_op_num_threads = 1
            self.actor = ort.InferenceSession(verified(folder / "policy.onnx",
                "fbb8b61b12f2cd44dfc889f33566a8be2438124efee88b60c700b9605a94187a"), opt,
                providers=["CPUExecutionProvider"])
            # Match the light joint damping of the mjlab velocity controller.
            self.m.dof_damping[6:18] = 0.
            self.m.dof_frictionloss[6:18] = .0
        elif robot == "g1":
            self.weights = verified(folder / "motion.pt",
                "cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d")

    def reset(self, distance=1.55, lateral=0., yaw=0.):
        d = self.d
        mj.mj_resetData(self.m, d)
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.previous = np.zeros(12)
        self.command = np.zeros(3)
        self.touched = False
        self.hit_table = False
        self.impulse = 0
        self.force = 0.
        if self.robot == "g1":
            self.actor = torch.jit.load(self.weights, map_location="cpu").eval()
            d.qpos[7:19] = self.target = G1_HOME.copy()
        elif self.robot == "go2":
            d.qpos[2] = .285
            d.qpos[7:19] = self.target = GO_HOME.copy()
        else:
            d.qpos[9] = d.ctrl[2] = .615 + self.table - TABLE
        z = .031 if self.prop == "bowl" else .033
        if self.has_prop:
            self.obj[:] = [-.021 + lateral, -distance, self.table + z] if self.robot == "stretch" else [distance, lateral, z]
        else:
            self.reference = np.array([distance,0.,0.])
        mj.mj_forward(self.m, d)

    @property
    def obj(self):
        return self.d.qpos[-7:-4] if self.has_prop else self.reference

    def nudge(self, direction=1):
        # Short force pulse. Never set position or velocity to get a recovery.
        self.impulse = 8 if self.robot == "stretch" else 25
        self.force = direction * {"stretch": 3.5, "go2": 34., "g1": 65.}[self.robot]

    def _infer(self):
        d = self.d
        g = -d.xmat[1, 6:9]
        q, v = d.qpos[7:19], d.qvel[6:18]
        if self.robot == "g1":
            phase = math.tau * (d.time + .002) / .8
            obs = np.concatenate([.25*d.qvel[3:6], g, self.command*[2, 2, .25],
                                  q-G1_HOME, .05*v, self.previous, [math.sin(phase), math.cos(phase)]])
            with torch.inference_mode():
                self.previous = self.actor(torch.from_numpy(obs.astype("f")[None])).numpy()[0]
            self.target = G1_HOME + .25*self.previous
        else:
            obs = np.concatenate([d.qvel[3:6], g, self.command, (q-GO_HOME), v, self.previous])
            self.previous = self.actor.run(None, {"obs": obs.astype("f")[None]})[0][0]
            self.target = GO_HOME + .5*self.previous

    def step(self, speed=0., turn=0., extension=0., lateral=0., *, substep_observer=None):
        d, m = self.d, self.m
        self.command += np.clip([speed, lateral, turn] - self.command, [-.014, -.012, -.04], [.014, .012, .04])
        arm = self.robot == "stretch"
        if arm:
            d.ctrl[3] = np.clip(extension, 0, .50)
        else:
            kp, kd = (([100,100,100,150,40,40]*2, [2,2,2,4,2,2]*2) if self.robot == "g1"
                      else ([20,20,40]*4, [1,1,2]*4))
        for i in range(10):
            if not arm:
                if i == (9 if self.robot == "g1" else 0):
                    self._infer()
                d.ctrl[:] = (self.target - d.qpos[7:19])*kp - d.qvel[6:18]*kd
            if self.impulse:
                d.xfrc_applied[self.object_id if arm else 1, 1] = self.force
                self.impulse -= 1
            else:
                d.xfrc_applied[:] = 0
            before = d.time
            mj.mj_step(m, d)
            if d.time <= before or not math.isfinite(d.time):
                raise RuntimeError("Physics time discontinuity")
            if substep_observer is not None:
                substep_observer(d)
            for a, b in d.contact.geom:
                if self.room_geoms and (a in self.room_geoms or b in self.room_geoms):
                    raise ValueError("The robot contacted a room obstacle." if getattr(self.room,"kind",None) in ("custom","scan")
                                     else "The robot contacted a kitchen obstacle.")
                if self.gid in (a, b):
                    other = b if a == self.gid else a
                    if m.geom_bodyid[other] != 0:
                        self.touched = True
                elif arm and self.table_id in (a, b):
                    self.hit_table = True
        if not np.isfinite(d.qpos).all() or d.xmat[1,8] < .7 or d.qpos[2] < {"g1":.45,"go2":.15,"stretch":-.05}[self.robot]:
            raise ValueError("The robot lost balance.")
        if self.has_prop and d.time > .1 and self.obj[2] < (self.table if arm else 0):
            raise ValueError("The object fell.")
        if self.hit_table:
            raise ValueError("The arm hit the table.")

    def frame(self):
        d = self.d
        return dict(time=round(d.time, 3), base=d.qpos[:7].tolist(), object=d.qpos[-7:].tolist() if self.has_prop else [],
                    joints={name: round(float(d.qpos[i]), 5) for name, i in self.joints.items()})
