"""Egocentric visual servo. Inputs are the two image planes and fixed calibration only."""
import base64
from collections import deque
import hashlib
import math
import time

import numpy as np

from .crossing_sensor import observe


MAX_AGE = .35
SIDE = 192


def _unpack(encoded, dtype, channels=1):
    size = SIDE*SIDE*channels*np.dtype(dtype).itemsize
    if not isinstance(encoded,str) or len(encoded)!=4*((size+2)//3):
        raise ValueError("Missing image")
    raw = base64.b64decode(encoded,validate=True)
    if len(raw)!=size:
        raise ValueError("Invalid image")
    shape = (SIDE,SIDE,channels) if channels>1 else (SIDE,SIDE)
    return np.frombuffer(raw,dtype).reshape(shape)


class Pilot:
    """Yield in a narrow aisle. Reacquire a clear lane before advancing."""
    def __init__(self, height):
        self.height = height
        self.recent = [deque(maxlen=24),deque(maxlen=24)]
        self.free = self.stable = 0
        self.previous = None
        self.blocked = False

    def stop(self, reason):
        self.free = self.stable = 0
        self.previous = None
        return dict(mode="stopped",reason=reason,goal=None,obstacle=None,speed=0.,turn=0.)

    def step(self, rgb, depth, age):
        started = time.monotonic()
        if not 0 <= age <= MAX_AGE:
            return self.stop("Camera frame expired. Waiting for a fresh view.")
        try:
            color = _unpack(rgb,"u1",3)
            ranges = _unpack(depth,"<u2")
        except (ValueError,TypeError):
            return self.stop("Camera unavailable. Waiting for both images.")
        for image,history in zip((color,ranges),self.recent):
            stamp = hashlib.blake2b(image,digest_size=16).digest()
            if stamp in history:
                return self.stop("Repeated camera data. Waiting for fresh images.")
            history.append(stamp)
        if np.count_nonzero(ranges)<SIDE*SIDE*.65 or color.max()<16:
            return self.stop("Insufficient camera coverage.")
        view = self.observe(color,ranges)
        if age + time.monotonic()-started > MAX_AGE:
            return self.stop("Camera processing exceeded the time limit.")
        return self.decide(view)

    def observe(self, color, ranges):
        return observe(color, ranges, self.height)

    def decide(self, view):
        goal, obstacle = view["goal"], view["obstacle"]
        if any(len(p)!=2 or not all(map(math.isfinite,p)) or p[0]<=0
               for p in (goal,obstacle) if p is not None):
            return self.stop("Unreliable depth estimate.")
        # The visible sign is itself a raised surface. Keep it in the raw
        # range results but don't label a matching depth as a separate hazard.
        if goal and obstacle and abs(obstacle[0]-goal[0])<.055 and abs(obstacle[1]-goal[1])<.14:
            obstacle = None
        ranges = dict(goal=round(float(goal[0]),3) if goal else None,
                      obstacle=round(float(obstacle[0]),3) if obstacle else None)
        if obstacle and obstacle[0] <= 1.32:
            self.blocked = True
            return {**self.stop("Obstacle in the aisle. Yielding."),**ranges,"mode":"yielding"}
        if not goal:
            return {**self.stop("Looking for the magenta marker."),**ranges}
        if (view["floor_start"] is None or not view["floor_support"] >= (.15 if goal[0]<=.83 else .30)
                or not view["floor_confidence"] >= .30):
            return {**self.stop("The floor ahead is unclear."),**ranges}
        if self.previous and math.dist(goal,self.previous)>.21:
            return self.stop("Unexpected marker movement. Checking again.")
        self.previous = goal
        self.free += 1
        if self.free < (6 if self.blocked else 3):
            return dict(mode="seeing",reason="Checking for a clear path.",speed=0.,turn=0.,**ranges)
        self.blocked = False
        forward,left = goal
        angle = math.atan2(left,forward)
        if abs(angle)>.38 or forward<.48:
            return self.stop("Marker outside the supported approach. Restart the run.")
        # The standing gait rocks the camera by a few centimetres. Once we
        # have braked, allow that sway without repeatedly commanding steps.
        if forward <= (.82 if self.stable else .78):
            self.stable += 1
            arrived = self.stable>=8
            return dict(mode="arrived" if arrived else "seeing",
                        reason="Reached the marker." if arrived else "Settling at the marker.",
                        speed=0.,turn=0.,**ranges)
        self.stable = 0
        speed = min(.25,.10+.8*(forward-.78))
        turn = max(-.35,min(.35,1.8*angle))
        lateral = 0.
        if view.get("margins"):
            west,east = view["margins"]
            # Ease toward the wider side only while the lane is already clear.
            # Limit side motion to a fraction of the measured spare width.
            spare = max(0.,max(west,east)-.47)
            limit = min(.065,spare*.6)
            lateral = max(-limit,min(limit,(west-east)*.45))
        return dict(mode="walking",reason="Clear aisle. Following the marker.",
                    speed=round(speed,4),turn=round(turn,4),lateral=round(lateral,4),**ranges)
