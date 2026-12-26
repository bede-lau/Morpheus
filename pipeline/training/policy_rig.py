"""The supported G1 hand expressed in the robot-neutral interface."""
from dataclasses import replace
import math

import numpy as np

from .kitchen_manipulation_physics import BASE, GRIP, HOME, TOOL_MAX, TOOL_MIN
from .policy_interface import Rig

PELVIS_Z = .848


def to_base(xyz):
    return BASE[0]-xyz[0],BASE[1]-xyz[1],xyz[2]-PELVIS_Z


def to_world(xyz):
    return BASE[0]-xyz[0],BASE[1]-xyz[1],xyz[2]+PELVIS_Z


G1 = Rig(name="g1-supported-hand",
         low=(BASE[0]-TOOL_MAX[0],BASE[1]-TOOL_MAX[1],TOOL_MIN[2]-PELVIS_Z),
         high=(BASE[0]-TOOL_MIN[0],BASE[1]-TOOL_MIN[1],TOOL_MAX[2]-PELVIS_Z),
         jaw_max=GRIP,speed=.45,yaw_speed=2*math.pi,jaw_speed=.12,opening=.104,
         boxes=(((-.067,0.,0.),(.013,.092,.013)),((-.011,.062,0.),(.043,.010,.014)),((-.011,-.062,0.),(.043,.010,.014))),
         home=to_base(HOME))


def rig(bench):
    """The same hand, starting where this scene puts it."""
    return G1 if bench.home==HOME else replace(G1,home=to_base(bench.home))


def command(setpoint):
    """World tool target in the order ManipulationBench.signals expects."""
    return np.array((*to_world(setpoint.tool),setpoint.jaw,setpoint.yaw))
