"""Two independent driven obstacles. All actor data is for rendering and scoring."""
from collections import deque
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .crossing_world import CrossingWorld, PITCH
from .kitchen import Kitchen
from .physics import DT, World


# Width, depth, height in rendered kitchen coordinates. People have conservative
# torso + limb collision envelopes, not articulated physics or human dynamics.
# Match the cabinet's dimensions and path to the near walker. A height or
# trajectory heuristic cannot separate these two trials.
UPRIGHT = (.34, .39, 1.74)
SIZES = {"case": (.26, .24, .61), "basket": (.30, .30, .47), "person": UPRIGHT,
         "tower": UPRIGHT, "plant": (.34, .39, 1.45)}
SCENARIOS = ("case", "basket", "pair", "tower", "plant")
STATIONS = (.05, .94)
NEAR_SPEED, WALK_SPEED = .07, .34


class CrowdKitchen(Kitchen):
    def __init__(self, robot, side, scenario):
        super().__init__(robot)
        self.marker_y = 2.52
        self.mirror = 1 if side == "right" else -1
        self.kinds = ("person" if scenario == "pair" else scenario, "person")
        self.initial = (.36, -.335)

    def add_geometry(self, world):
        super().add_geometry(world)
        for index, kind in enumerate(self.kinds):
            w, d, h = SIZES[kind]
            # Local MuJoCo coordinates are forward, left, up.
            u, v = STATIONS[index] - self.origin[1], -self.mirror*self.initial[index]
            body = ET.SubElement(world, "body", name=f"mover{index}", mocap="true",
                                 pos=f"{u} {v} {h/2}")
            shape = (dict(type="cylinder", size=f"{w/2} {h/2}") if kind == "basket"
                     else dict(type="box", size=f"{d/2} {w/2} {h/2}"))
            ET.SubElement(body, "geom", name=f"kitchen_mover{index}", friction=".8", **shape)


class CrowdWorld(CrossingWorld):
    """Reuse the native walking policies, contact latch and integrated gyro."""
    def __init__(self, robot, side="right", scenario="case"):
        if robot not in ("g1", "go2") or side not in ("left", "right") or scenario not in SCENARIOS:
            raise ValueError("Choose G1 or Go2, left or right, and case, basket, pair, tower or plant.")
        self.robot, self.detour = robot, side
        self.room = CrowdKitchen(robot, side, scenario)
        self.plane = self.room.info()["plane"]
        self.world = World(robot, "route", room=self.room)
        self.mocap = [self.world.m.body(f"mover{i}").mocapid[0] for i in range(2)]
        self.bounds = (.29, .35) if scenario in ("pair", "tower", "plant") else (.20, .31)
        self.reset()

    def reset(self):
        self.world.reset()
        self.contact = False
        self.fault = None
        self.attitude = np.array([1., 0., 0., 0.])
        self.positions = list(self.room.initial)
        self.velocities = [0., 0.]
        self.strides = [0., 0.]
        self.direction = -1
        self.wait_until = .65
        self.walk = deque([(0., 1.2), (.34, 0.)])
        return self.state()

    def command(self, command):
        if command == "reverse":
            self.direction *= -1
            return
        routes = {"block": [(0., 0.)], "clear": [(.34, 0.)],
                  "cross": [(-.335, .3), (.34, 0.)]}
        if command not in routes:
            raise ValueError("Choose block, clear, cross or reverse.")
        self.wait_until = 0.
        self.walk = deque(routes[command])

    def _move_box(self):
        """Inherited advance calls here before every 20 ms of physics."""
        near, person = self.positions
        low, high = self.bounds
        # During the initial inbound trip a reversal can retrace to the start.
        far_limit = self.room.initial[0] if near > high else high
        near += self.direction * DT * NEAR_SPEED
        if near >= far_limit:
            near, self.direction = far_limit, -1
        elif near <= low:
            near, self.direction = low, 1
        if self.walk and self.world.d.time >= self.wait_until:
            goal, dwell = self.walk[0]
            if abs(goal-person) <= WALK_SPEED*DT:
                person = goal
                self.wait_until = self.world.d.time + DT + dwell
                self.walk.popleft()
            else:
                person += math.copysign(WALK_SPEED*DT, goal-person)

        for i, offset in enumerate((near, person)):
            dx = self.room.mirror*(offset-self.positions[i])
            self.positions[i] = offset
            self.velocities[i] = dx/DT
            self.strides[i] += abs(dx)
            self.world.d.mocap_pos[self.mocap[i], 1] = -self.room.mirror*offset

    def state(self):
        data = self.world.d
        x, y = self.room.xy(data.qpos)
        actors, gaps = [], []
        for i, kind in enumerate(self.room.kinds):
            width, depth, height = SIZES[kind]
            cx, cy = self.room.xy(data.mocap_pos[self.mocap[i]])
            if kind == "basket":
                gap = max(0., math.hypot(cx-x, cy-y)-width/2)
            else:
                gap = math.hypot(max(0., abs(x-cx)-width/2), max(0., abs(y-cy)-depth/2))
            gaps.append(gap)
            actors.append(dict(kind=kind, center=self._center(cx, cy, height/2),
                               size=list(SIZES[kind]), vx=self.velocities[i], stride=self.strides[i]))
        # Ground truth is needed by the renderer and the independent evaluator.
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, data.qpos[3:7])
        yaw = math.atan2(rot[3], rot[0])
        look = [-math.sin(yaw)*math.cos(PITCH), math.cos(yaw)*math.cos(PITCH), -math.sin(PITCH)]
        eye = self._center(x, y, 1.25 if self.robot == "g1" else .54)
        return dict(pose=dict(eye=eye, look=look, fov=96), actors=actors,
                    beacon=self._center(self.room.origin[0], self.room.marker_y, .68),
                    time=round(data.time, 6), contact=self.contact, fault=self.fault,
                    travel=float(data.qpos[0]), clearance=min(gaps))
