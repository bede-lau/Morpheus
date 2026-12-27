"""Predictive local detours using a leveled RGB-D camera and integrated gyro."""
from collections import deque
import hashlib
import math
from statistics import median

import numpy as np

from .cart_motion import Tracker
from .crossing_control import Pilot, _unpack
from .crossing_sensor import _FORWARD_RAY, _LEFT_RAY, _DOWN_RAY, _PIXEL, _goal


def clip(value, limit):
    return max(-limit, min(value, limit))


def beside(depth, height, yaw, sign, ahead, lateral):
    """Range to the facing side of the trolley as it leaves the front image."""
    z = depth.astype(np.float32)*.001
    c, s = math.cos(math.radians(48)), math.sin(math.radians(48))
    u = z*(c-s*_PIXEL[:,None])
    v = z*_LEFT_RAY
    h = height-z*(s+c*_PIXEL[:,None])
    angle = yaw-sign*math.pi/2
    f = math.cos(angle)*u - math.sin(angle)*v
    gap = -sign*(math.sin(angle)*u + math.cos(angle)*v)
    # Associate depth only within the observed longitudinal band.
    face = (abs(f-ahead)<.105) & (gap>.04) & (gap<.79) & (h>.12) & (h<.61)
    if face.sum()<20 or np.ptp(h[face])<.055:
        return None
    return -sign*(float(np.percentile(gap[face],10))+.125)-lateral


def project(rgb, depth, height, heading):
    """Rotate into the initial facing direction. Translation cancels against the sign."""
    z = depth.astype(np.float32) * .001
    c, s = math.cos(heading), math.sin(heading)
    forward = z * (c*_FORWARD_RAY - s*_LEFT_RAY)
    left = z * (s*_FORWARD_RAY + c*_LEFT_RAY)
    up = height - z*_DOWN_RAY
    raised = (z > 0) & (forward > 0) & (up > .07)
    goal = _goal(rgb, z, forward, left, up, raised)
    if not goal:
        return None
    distance, lateral = goal
    # The trolley has a red shell and a 24 cm wide front. Its nearer
    # vertical edge remains visible after the far edge leaves the image.
    across = left - lateral
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    paint = (red > 100) & (red > 1.85*green) & (red > 2.4*blue)
    mask = paint & raised & (up > .12) & (up < .61) & (abs(across)<.79) & (forward<distance-.16)
    cart = None
    if mask.sum() >= 20:
        front = float(np.percentile(forward[mask], 3))
        face = mask & (forward < front+.27)
        low, high = np.percentile(across[face], [3, 97])
        if high-low < .32 and np.ptp(up[face]) > .06:
            pos = (high-.12 if high < 0 else low+.12 if low > 0 else (low+high)/2)
            cart = (front+.12, float(pos))
    return goal, cart, forward, across, up, raised, height


def corridor(view, target):
    """Check projected floor continuity and the swept width of the approach."""
    (distance, lateral), _, forward, across, up, raised, height = view
    path = -lateral + (target+lateral)*np.clip(forward/.55, 0, 1)
    delta = across-path
    # The nearest fully observable ground row differs between camera mounts.
    ground = abs(up)<.06
    near = .45 if height>1. else .25
    for start in (near, near+.14):
        section = ground & (forward>=start) & (forward<start+.14)
        if any(np.count_nonzero(section & (abs(delta-center)<.06))<6 for center in (-.13,0,.13)):
            return "The floor on this route is unclear."
    swept = raised & (abs(delta)<.195) & (forward<min(1.25,distance-.15))
    if np.count_nonzero(swept)>=10:
        return "No clear passing corridor."
    return None


class DetourPilot(Pilot):
    def __init__(self, height):
        super().__init__(height)
        self.heading = 0.
        self.flank = None
        self.flank_history = deque(maxlen=24)
        self.tracker = Tracker()
        self.sign = 0
        self.station = deque(maxlen=12)
        self.committed = False

    def stop(self, reason):
        self.tracker.update(None)
        return super().stop(reason)

    def observe(self, color, ranges):
        if not math.isfinite(self.heading) or abs(self.heading)>.45:
            return None
        return project(color, ranges, self.height, self.heading)

    def decide(self, view):
        if view is None:
            return self.stop("Waiting for a clear marker and a stable heading.")
        goal, cart = view[:2]
        distance, lateral = goal
        if not .48 <= distance <= 6 or abs(lateral)>.55:
            return self.stop("Marker outside the supported approach.")
        if self.previous and math.dist(goal, self.previous)>.17:
            return self.stop("Unexpected marker movement. Checking again.")
        self.previous = goal
        self.free += 1
        info = dict(goal=round(distance,3), obstacle=round(cart[0],3) if cart else None,
                    speed=0.,turn=0.,lateral=0.)

        def reply(mode, reason, speed=0., target=None):
            if target is not None:
                fault = corridor(view,target)
                if fault:
                    return dict(info,mode="yielding",reason=fault)
                info.update(speed=round(speed,4),turn=round(clip(-1.2*self.heading,.35),4),
                            lateral=round(clip(1.45*(target+lateral),.20),4))
            return dict(info,mode=mode,reason=reason)

        # Learn the crossing's longitudinal position from the observed front
        # relative to the sign. Never infer progress from elapsed run time.
        ahead = distance-median(self.station) if self.station else None
        if self.sign and ahead is not None and -.34 < ahead < .50:
            try:
                side_depth = _unpack(self.flank, "<u2")
            except (TypeError, ValueError):
                return self.stop("Side view unavailable. Checking clearance.")
            stamp = hashlib.blake2b(side_depth,digest_size=16).digest()
            if stamp in self.flank_history or np.count_nonzero(side_depth)<side_depth.size*.55:
                return self.stop("Waiting for a fresh side view.")
            self.flank_history.append(stamp)
            side_x = beside(side_depth,self.height,self.heading,self.sign,ahead,lateral)
            if side_x is not None:
                cart = (ahead,side_x)
                info["obstacle"] = round(max(0.,ahead),3) if ahead>0 else None
            elif abs(ahead)<.24 and not cart:
                return self.stop("Cannot confirm cart clearance.")
        if cart and cart[0]>.6 and (ahead is None or abs(cart[0]-ahead)<.09):
            self.station.append(distance-cart[0])
            ahead = distance-median(self.station)
        estimate = self.tracker.update(cart[1] if cart else None)
        if estimate:
            x, velocity, forecast, sigma = estimate
            info.update(forecast=round(forecast,3),velocity=round(velocity,3),uncertainty=round(sigma,3),
                        cartOffset=round(x,3))
        info.update(offset=round(-lateral,3),crossing=round(distance-ahead,3) if ahead is not None else None)
        if self.free<3 or ahead is None or len(self.station)<4:
            return reply("tracking","Measuring cart motion.")
        if not self.committed:
            if not estimate:
                return reply("tracking","Reacquiring the moving cart.")
            # Check both candidate lanes against the swept prediction. A
            # reversal can close a lane. Do not cut across to switch sides.
            options = []
            for sign in (1,-1):
                if self.sign and self.sign != sign:
                    continue
                reach = max(sign*x, sign*forecast) + sigma
                required = .355 + reach
                if required > .31:
                    continue
                offset = max(.245, min(.30, required+.065))
                if not corridor(view, sign*offset):
                    options.append((required,sign,offset))
            if not options:
                return reply("yielding","Predicted path blocked. Checking both margins.")
            _, self.sign, offset = min(options)
            info["side"] = "left" if self.sign>0 else "right"
            if ahead>.57:
                speed = .16 if -self.sign*lateral < .18 else .23
                return reply("detouring","Steering clear of the predicted crossing.",speed,self.sign*offset)
            if -self.sign*lateral<.19:
                return reply("yielding","Insufficient passing clearance.")
            self.committed = True
        info["side"] = "left" if self.sign>0 else "right"
        if ahead>-.46:
            if cart and abs(cart[1]+lateral)<.34:
                return reply("yielding","Cart too close to pass.")
            if estimate and ahead>-.25 and self.sign*(forecast+lateral)>-.33:
                return reply("yielding","Cart moving into the passing lane.")
            return reply("passing","Holding the outside lane alongside the cart.",.23,self.sign*.28)
        if distance>(.82 if self.stable else .78):
            self.stable = 0
            return reply("rejoining","Returning to the marker.",min(.23,.1+.8*(distance-.78)),0.)
        if abs(lateral)>.14 or corridor(view,0.):
            return reply("yielding","Checking the final approach.")
        self.stable += 1
        if self.stable<8:
            return reply("seeing","Settling at the marker.")
        return reply("arrived","Detour complete. Reached the marker.")
