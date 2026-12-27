"""SO-101 tabletop. The only interaction with the free cube is through MuJoCo contacts."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .prepare import ASSETS

EXAMPLE = "Pick up the cube and place it in the bowl."
STAGES = ("Reach", "Close", "Lift", "Carry", "Release", "Settle")
HALF = .018
RADIUS = .055
PIVOT = np.array([.0388353, -.000099])
LOW = np.array([0., 0., .473, 1.177, 1.58, .91])
HIGH = LOW + [0, -.57, .15, .38, 0, 0]


def accepts(text):
    text = " ".join(text.lower().split()).rstrip(".!?")
    cube = r"(?:(?:the|a|an) )?(?:orange )?(?:cube|block)"
    place = r"(?:place|placing|put|putting|drop|release|move)"
    return bool(re.fullmatch(
        r"(?:(?:please|can you|could you) )?"
        rf"(?:(?:pick(?:ing)?(?: up)?|grab|lift) {cube}(?: up)?,? (?:and then |and |then )?{place} (?:it )?"
        rf"|pick[ -]and[ -]place {cube} )"
        r"(?:in|into|inside) (?:the |a )?(?:blue )?bowl", text))


def rotate(xy, pan):
    c, s = math.cos(pan), math.sin(pan)
    return PIVOT + np.array([[c,s],[-s,c]]) @ (np.array(xy)-PIVOT)


def model_tree(configure=None):
    path = ASSETS / "so101" / "so101.xml"
    if not path.exists():
        raise ValueError("Run python -m pipeline.training.prepare --so101 to install the arm.")
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent / "assets"))
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="plane", size=".5 .5 .01")
    cube = ET.SubElement(world, "body", name="cube", pos=".213 .018 .018")
    ET.SubElement(cube, "freejoint")
    ET.SubElement(cube, "geom", name="cube", type="box", size="0.018 0.018 0.018",
                  mass=".035", friction="1 .005 .0005", solref=".01 1")
    bowl = ET.SubElement(world, "body", name="bowl", mocap="true", pos=".1 .12 0")
    ET.SubElement(bowl, "geom", name="bottom", type="cylinder", pos="0 0 .003", size=".061 .003")
    for i in range(24):
        a = 2 * math.pi * i / 24
        ET.SubElement(bowl, "geom", type="box", size=".003 .008 .021",
                      pos=f"{.058*math.cos(a)} {.058*math.sin(a)} .021",
                      quat=f"{math.cos(a/2)} 0 0 {math.sin(a/2)}")
    if configure is not None:
        configure(world)
    return root


def compile_model(configure=None):
    root = model_tree(configure)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert model.nq == 13 and model.nu == 6 and model.opt.timestep == .005
    return model


class Table:
    def __init__(self, stream=None, *, configure=None, model=None):
        self.stream = stream
        if model is not None and configure is not None:
            raise ValueError("Cannot reconfigure a compiled model.")
        self.m = compile_model(configure) if model is None else model
        self.d = mj.MjData(self.m)
        self.cube = self.m.geom("cube").id
        self.rest_z = float(self.m.geom_size[self.cube,2])
        self.bottom = self.m.geom("bottom").id
        self.jaws = {self.m.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}
        self.jaw_geoms = {i for i,b in enumerate(self.m.geom_bodyid) if b in self.jaws}

    def reset(self, seed, capture=False):
        rng = np.random.default_rng(seed)
        pan = rng.uniform(-.14, .14)
        drop = rng.uniform(-1.34, -.84)
        xy = rotate([.213+rng.uniform(-.002,.002),.018], pan)
        d = self.d
        mj.mj_resetData(self.m,d)
        d.qpos[:6] = d.ctrl[:] = HIGH
        d.qpos[6:] = [*xy, HALF, math.cos(pan/2), 0, 0, -math.sin(pan/2)]
        d.mocap_pos[0,:2] = rotate([.100,.115],drop+.95)
        mj.mj_forward(self.m,d)
        self.seed, self.capture, self.frames = seed, capture, []
        self.lifted = self.grasped = False
        self.peak = self.held = self.settled = 0
        self.stage = 0
        self.record()
        return self.observe(0)

    def observe(self, phase):
        d = self.d
        return np.array([*np.eye(3)[phase], (d.qpos[7]-.018)/.025, (d.qpos[6]-.213)/.006,
                         (d.mocap_pos[0,0]-.085)/.035, (d.qpos[8]-HALF)/.05,
                         d.qpos[0]/.2, d.qpos[5]-.5],dtype=np.float32)

    def record(self):
        if self.capture or self.stream:
            frame = [self.stage, *self.d.qpos.round(6).tolist()]
            self.frames.append(frame)
            if self.stream:
                self.stream(frame, self.result())

    def move(self, stage, target, ticks):
        d = self.d
        self.stage = stage
        start = d.ctrl.copy()
        for tick in range(0,ticks,4):
            t = min((tick+4)/(.83*ticks), 1.)
            d.ctrl[:] = start + (target-start)*t*t*(3-2*t)
            mj.mj_step(self.m,d,nstep=4)
            self.record()
            if stage < 1:
                continue
            others = set()
            for a,b in d.contact.geom:
                if a==self.cube: others.add(b)
                elif b==self.cube: others.add(a)
            touching = others & self.jaw_geoms
            held = len({self.m.geom_bodyid[g] for g in touching}) == 2
            self.grasped |= held
            z = float(d.qpos[8])
            self.peak = max(self.peak, z-self.rest_z)
            self.held = self.held+1 if held and z>self.rest_z+.032 else 0
            self.lifted |= self.held>=5
            if stage==5:
                self.settled = self.settled+1 if self.stable(z,touching,others) else 0

    def stable(self,z,touching,others):
        d = self.d
        extent = self.error() + math.sqrt(3)*HALF
        return (self.bottom in others and not touching and extent<RADIUS and
                .021<z<.027 and np.linalg.norm(d.qvel[6:9])<.025 and
                np.linalg.norm(d.qvel[9:])<.45)

    def error(self):
        return float(np.linalg.norm(self.d.qpos[6:8]-self.d.mocap_pos[0,:2]))

    def step(self, phase, action):
        a = float(np.clip(action,-1,1))
        if phase==0:
            self.low = LOW.copy()
            self.low[0] = .21*a
            self.move(0,self.low,132)
            gap = self.d.geom("fixed_jaw_sph_tip2").xpos[:2]-self.d.qpos[6:8]
            score = 1.-min(2.,abs(gap[1]+.026)/.014)
        elif phase==1:
            self.low[5] = .32 + .19*a
            self.move(1,self.low,88)
            self.high = HIGH.copy()
            self.high[[0,5]] = self.low[[0,5]]
            self.move(2,self.high,148)
            score = .4*self.grasped + 1.5*self.lifted + min(1.,max(0.,(self.d.qpos[8]-self.rest_z)/.05))
        else:
            self.high[0] = -1.09 + .48*a
            self.move(3,self.high,184)
            error = self.error()
            self.high[5] = 1.10
            self.move(4,self.high,88)
            self.move(5,self.high,100)
            score = (1.5-25*error if self.lifted else 0.) + 3.*self.success
        return self.observe(min(phase+1,2)), float(score)

    @property
    def success(self):
        return bool(self.grasped and self.lifted and self.settled>=15)

    def result(self):
        return dict(seed=self.seed, grasped=bool(self.grasped), lifted=bool(self.lifted),
                    placed=self.success, height=round(self.peak,5), error=round(self.error(),5),
                    settledMs=self.settled*20, bowl=self.d.mocap_pos[0,:2].round(6).tolist())
