"""Robot-neutral contract between perception, a manipulation policy and its executor.

Perception supplies a ``Target``. The executor supplies one ``PolicyInput`` per camera frame.
The policy answers with a ``Setpoint``, ``Look``, ``Done`` or ``Stop``. Every length is in meters
in the robot base frame: x forward, y left, z up. Nothing here names a simulator, object or robot.
"""
from dataclasses import dataclass, field
import math
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Rig:
    """What a policy may know about the hand it drives."""
    name: str
    low: tuple          # reachable tool position
    high: tuple
    jaw_max: float      # travel of each finger from open to closed
    speed: float        # tool speed limit, m/s
    yaw_speed: float    # rad/s
    jaw_speed: float    # m/s per finger
    opening: float      # clear width between open pads
    boxes: tuple        # gripper solids in the tool frame with the jaw open: (center, half extents)
    home: tuple         # tool position at reset
    trail: float = .7   # frames by which the hand trails its command

    def on_hand(self, points, tool, yaw, jaw, margin):
        """Boolean per point in the tool frame: is it on the hand's own solids, with the fingers at ``jaw``?
        Here the hand is level and both fingers slide to the middle. A hand that moves differently overrides this."""
        hit = np.zeros(len(points),bool)
        for i,(center,half) in enumerate(self.boxes):
            center = np.array(center,float)
            if i:
                center[1] -= math.copysign(jaw,center[1])
            hit |= np.all(np.abs(points-center)<np.add(half,margin),axis=1)
        return hit

    # What a hand may override in a subclass. These are the parts of the interface where hands really differ.
    mirrored = True     # both fingers move alike, so a grasp and its mirror image are the same grasp
    depth = math.inf    # how far an object may rise above the tool point before it meets the palm
    rise = .125         # how far a held object is lifted
    turns = ()          # turns of a held object to try when no spot can be reached with the wrist as it is, rad

    def hand(self, tool, yaw):
        """The hand's solids at one pose, in the tool frame turned by ``yaw``. The palm comes first."""
        return self.boxes

    def arm(self, tool, yaw):
        """Solids of the rest of the robot that its camera may see: (center, rotation, half extents) in the base frame."""
        return ()

    def reaches(self, grasps):
        """Boolean per row of x, y, z, yaw."""
        return np.all((grasps[:,:3]>=self.low)&(grasps[:,:3]<=self.high),axis=1)

    def nearest(self, tool):
        """The closest reachable tool position."""
        return np.clip(tool,self.low,self.high)

    def wind(self, grasp):
        """The yaw of a grasp, plus or minus whole turns, as this wrist can reach it."""
        return grasp[3]

    def aside(self, tool):
        """Where the hand draws back to, level, so that it hides as little as possible."""
        return self.low[0],tool[1]

    def detour(self, start, goal):
        """Meters of extra way worth taking rather than setting a held object down with the hand here."""
        return 0.

    def pace(self, current, following, dt):
        """Change a limited step that the robot still could not follow."""
        return following


@dataclass(frozen=True)
class Target:
    """Perception's answer for one frame: the chosen visible surface, its support and its surroundings."""
    points: np.ndarray      # visible points of the selected object
    support: float          # height of the surface it rests on
    position: tuple         # tracked position at selection
    clutter: np.ndarray     # other visible points above the support
    surface: np.ndarray     # visible points on the support


@dataclass(frozen=True)
class Detail:
    """A full-resolution camera frame captured on request."""
    rgb: np.ndarray
    depth: np.ndarray
    calibration: dict


@dataclass(frozen=True)
class Setpoint:
    tool: tuple
    yaw: float
    jaw: float
    phase: str = "move"


@dataclass(frozen=True)
class PolicyInput:
    t: float
    rgb: np.ndarray
    depth: np.ndarray
    calibration: dict
    commands: tuple             # recently issued Setpoints, newest last
    position: tuple | None      # live target position, None when not currently observed
    detail: Detail | None = None


@dataclass(frozen=True)
class Look:
    """Hold still and return a full-resolution frame."""


@dataclass(frozen=True)
class Done:
    pass


@dataclass(frozen=True)
class Stop:
    reason: str
    code: str


@dataclass
class Episode:
    """Policy-side record for reports and saved skills. Never an input to control."""
    attempts: list = field(default_factory=list)
    recoveries: list = field(default_factory=list)


class Policy(Protocol):
    episode: Episode

    def reset(self, target: Target, rig: Rig) -> None: ...
    def act(self, observation: PolicyInput): ...


class InvalidObservation(RuntimeError):
    def __init__(self, reason, code="invalid_observation"):
        super().__init__(reason)
        self.code = code


MAX_AGE = .025      # half a frame interval: an older frame predates the last command


def check_frame(rgb, depth, t, *, shape, previous_t=None, now=None, limits=None, dark=False):
    """Raise before any command is issued from a frame that cannot be trusted.

    Pass the source's own pixels and timestamp. ``now`` is the executor's clock, ``limits`` the sensor's depth
    range, and ``dark`` lets a camera without depth pass while the arm waits. Zero depth means no reading.
    """
    if (not isinstance(rgb,np.ndarray) or not isinstance(depth,np.ndarray)
            or rgb.shape!=(*shape,3) or depth.shape!=tuple(shape) or rgb.dtype!=np.uint8 or depth.dtype!=np.float32):
        raise InvalidObservation("Camera frame has the wrong shape or type.")
    if (not isinstance(t,(int,float,np.integer,np.floating)) or not math.isfinite(t)
            or previous_t is not None and t<=previous_t or now is not None and abs(t-now)>MAX_AGE):
        raise InvalidObservation("Camera frame is stale.","stale_observation")
    finite = np.isfinite(depth)
    if not dark and np.count_nonzero(finite&(depth>0.))<.05*depth.size:
        raise InvalidObservation("Camera depth is unavailable.","blind")
    low,high = (0.,math.inf) if limits is None else limits
    if not finite.all() or np.any((depth!=0.)&((depth<low*.999)|(depth>high*1.001))):
        raise InvalidObservation("Camera depth contains invalid values.")


def limit(rig, current, goal, dt):
    """Closest setpoint to ``goal`` that respects reach and speed from ``current``."""
    values = np.asarray((*goal.tool,goal.yaw,goal.jaw),dtype=float)
    if not np.isfinite(values).all():
        raise InvalidObservation("Policy produced a non-finite command.","invalid_action")
    start = np.asarray(current.tool)
    step = rig.nearest(values[:3])-start
    step *= min(1.,rig.speed*dt/max(np.linalg.norm(step),1e-9))
    turn = np.clip(values[3]-current.yaw,-rig.yaw_speed*dt,rig.yaw_speed*dt)
    grip = np.clip(np.clip(values[4],0.,rig.jaw_max)-current.jaw,-rig.jaw_speed*dt,rig.jaw_speed*dt)
    return rig.pace(current,Setpoint(tuple(map(float,start+step)),float(current.yaw+turn),float(current.jaw+grip),
                                     goal.phase),dt)
