"""Kitchen simulation, render state and a gyro integrated independently of pose."""
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .kitchen import Kitchen
from .physics import DT, World


SIZE = (.26, .26, .66)
PARK = .58
CROSS_Y = .38
BEACON_Y = 1.90
PITCH = math.radians(24)
SLIDE_SECONDS = 1.5
HOLD_SECONDS = 1.3
ROLL_SPEED = .085
INNER, OUTER = .17, .31
SIDE_PARK = .47


class CrossingKitchen(Kitchen):
    def __init__(self, robot, detour=None):
        super().__init__(robot)
        self.cart_y = .23 if detour else CROSS_Y
        self.marker_y = 2.32 if detour else BEACON_Y
        self.initial_offset = (.46 if detour == "right" else -.46) if detour else PARK

    def add_geometry(self, world):
        super().add_geometry(world)
        # A driven obstacle welded to a mocap frame still produces normal
        # MuJoCo contacts with the walker. It never alters the walker's pose.
        body = ET.SubElement(world, "body", name="crossing", mocap="true",
                             pos=f"{self.cart_y-self.origin[1]} {-self.initial_offset} {SIZE[2]/2}")
        ET.SubElement(body, "geom", name="kitchen_crossing", type="box",
                      size=" ".join(str(v / 2) for v in SIZE), friction=".8")


class CrossingWorld:
    """Synchronized control ticks, first-person extrinsics and evaluator data.

    Local +X is forward and +Y is left. Only the renderer and independent
    evaluator use simulator positioning. The marker is a visual destination.
    """
    def __init__(self, robot, detour=None):
        if robot not in ("g1", "go2"):
            raise ValueError("Use G1 or Go2 in the crossing kitchen.")
        if detour not in (None, "left", "right"):
            raise ValueError("Choose a cart starting on the left or right.")
        self.robot = robot
        self.detour = detour
        self.room = CrossingKitchen(robot, detour)
        self.plane = self.room.info()["plane"]
        self.world = World(robot, "route", room=self.room)
        self.body = self.world.m.body("crossing").mocapid[0]
        self.reset()

    def reset(self):
        self.world.reset()
        self.contact = False
        self.fault = None
        self.mode = "cross"
        self.start_time = 1.6
        self.offset = self.start_offset = self.room.initial_offset
        self.direction = -1
        self.attitude = np.array([1., 0., 0., 0.])
        return self.state()

    def _gyro(self, data):
        # Integrate the local three-axis gyro on every 2 ms physics step.
        # The origin is the initial facing direction, with no pose correction.
        mj.mju_quatIntegrate(self.attitude, data.qvel[3:6], self.world.m.opt.timestep)

    @property
    def heading(self):
        w, x, y, z = self.attitude
        return math.atan2(2*(x*y + w*z), 1 - 2*(y*y + z*z))

    def command(self, command):
        if self.detour and command == "reverse":
            self.direction *= -1
            self.mode = "cross"
            return
        if command not in ("cross", "block", "clear"):
            raise ValueError("Choose cross, block or clear.")
        if self.detour:
            if command != "cross":
                self.direction = 1 if command == "clear" else -1
            elif self.mode != "cross":
                self.direction = 1 if abs(self.offset) <= INNER else -1
        self.mode = command
        self.start_time = self.world.d.time
        self.start_offset = self.offset

    def _roll(self):
        # Keep moving while occupying part of the route. Reversing during
        # the initial approach can take the cart back to its parking bay.
        distance = abs(self.offset)
        if self.mode == "block":
            distance = max(0., distance - DT * PARK / SLIDE_SECONDS)
        elif self.mode == "clear":
            distance = min(SIDE_PARK, distance + DT * PARK / SLIDE_SECONDS)
        else:
            bound = SIDE_PARK if distance > OUTER else OUTER
            low = 0. if distance < INNER else INNER
            distance += self.direction * DT * ROLL_SPEED
            if distance >= bound:
                self.direction, distance = -1, bound
            elif distance <= low:
                self.direction, distance = 1, low
        self.offset = math.copysign(distance, self.room.initial_offset)

    def _move_box(self):
        if self.detour:
            self._roll()
            self.world.d.mocap_pos[self.body, 1] = -self.offset
            return
        # Start each intervention at the current position, including reversals.
        elapsed = max(0., self.world.d.time + DT - self.start_time)
        speed = PARK / SLIDE_SECONDS
        returning = elapsed - SLIDE_SECONDS - HOLD_SECONDS
        if self.mode == "clear":
            self.offset = min(PARK, self.start_offset + speed * elapsed)
        elif self.mode == "cross" and returning > 0:
            self.offset = min(PARK, returning * speed)
        else:
            self.offset = max(0., self.start_offset - speed * elapsed)
        self.world.d.mocap_pos[self.body, 1] = -self.offset

    def advance(self, speed, turn, *, ticks=3, sidestep=0.):
        if self.fault:
            raise ValueError(self.fault)
        limit = .22 if self.detour else .065
        if (type(ticks) is not int or ticks < 1 or
                not math.isfinite(speed) or not math.isfinite(turn) or not -limit<=sidestep<=limit):
            raise ValueError("Expected finite commands and positive whole control ticks.")
        g1 = self.robot == "g1"
        # These low-level policies walk slowly even at zero command. Use fixed
        # no-load trims from standing tests. Bypass command slew when braking,
        # never set the body's position, velocity or actuator forces to stop it.
        if speed == 0 and turn == 0 and not (self.detour and sidestep):
            forward, lateral, yaw = (-.015, .027, .012) if g1 else (-.15, 0., -.08)
            self.world.command[:] = forward, lateral, yaw
        else:
            forward, lateral, yaw = speed, .027 if g1 else 0., turn + (.012 if g1 else 0.)
            lateral += sidestep
        for _ in range(ticks):
            self._move_box()
            try:
                self.world.step(forward, yaw, lateral=lateral,
                                substep_observer=self._gyro if self.detour else None)
            except (ValueError, RuntimeError) as exc:
                self.fault = str(exc)
                self.contact = any(int(g) in self.world.room_geoms
                                   for pair in self.world.d.contact.geom for g in pair)
                raise
        return self.state()

    def _center(self, x, y, height):
        a, b, c = self.plane
        return [x, y, a*x + b*y + c + height]

    def state(self):
        d = self.world.d
        x, y = self.room.xy(d.qpos)
        x0 = self.room.origin[0]
        box = self._center(x0 + self.offset, self.room.cart_y, SIZE[2] / 2)
        beacon = self._center(x0, self.room.marker_y, .68)
        # A stabilized camera ignores body roll and pitch. The heading is
        # needed only to project the simulated scene into the camera.
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, d.qpos[3:7])
        yaw = math.atan2(rot[3], rot[0])
        look = [-math.sin(yaw)*math.cos(PITCH), math.cos(yaw)*math.cos(PITCH),
                -math.sin(PITCH)]
        eye = self._center(x, y, 1.25 if self.robot == "g1" else .54)
        clearance = math.hypot(max(0., abs(x-box[0]) - SIZE[0]/2),
                               max(0., abs(y-box[1]) - SIZE[1]/2))
        return dict(pose=dict(eye=eye, look=look, fov=96), box=box,
                    size=list(SIZE), beacon=beacon, time=round(d.time, 6),
                    contact=self.contact, fault=self.fault, travel=float(d.qpos[0]),
                    clearance=clearance)
