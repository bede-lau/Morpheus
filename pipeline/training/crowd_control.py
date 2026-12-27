"""Short-horizon avoidance with no access to the renderer or actor metadata."""
from collections import deque
import hashlib
import logging
import math

import numpy as np

from .crossing_control import Pilot, _unpack
from .crowd_sensor import forward_view, observe_movers
from .detour_control import corridor, clip
from .multi_tracks import Tracks
from .person_votes import Votes


def margin(track, sign, target=.28):
    """Available width after reserving the current and forecast footprints."""
    x = sign*track["x"]
    future = x + .60*sign*clip(track["vx"], .9)
    # Geometry independently protects tall unknowns and partially seen walkers.
    extra = track["kind"]=="person" or track.get("large",False)
    radius = max(track["r"], .18 if extra else .135)
    padding = .245 if extra else .215
    return target-max(x,future)-radius-padding-.012*track["missed"]


class CrowdPilot(Pilot):
    def __init__(self, height, detector=None):
        super().__init__(height)
        self.detector = detector
        self.votes = Votes()
        self.tracker = Tracks()
        self.tall = set()
        self.reference = None
        self.hidden = 0
        self.heading = 0.
        self.sign = 0
        self.flank = None
        self.side_frames = deque(maxlen=24)
        self.last_crossing = None
        self.clear_frames = 0

    def update_tracks(self, detections, evidence=None):
        tracks = self.tracker.update(detections)
        self.tall.intersection_update(t["id"] for t in tracks)
        scores = {}
        for t in tracks:
            measurement = self.tracker.observations.get(t["id"])
            box,score = (evidence or {}).get(measurement,(None,None))
            if box is not None:
                t["box"], t["personScore"] = box,score
            scores[t["id"]] = score
        confirmed = self.votes.update(scores)
        for t in tracks:
            t["kind"] = "person" if confirmed[t["id"]] else "unknown"
            if t["h"]>.85 or confirmed[t["id"]]:
                self.tall.add(t["id"])
            t["large"] = t["id"] in self.tall
        return tracks

    def step(self, rgb, depth, age):
        result = super().step(rgb,depth,age)
        result["semantic"] = "siglip2" if self.detector is not None else "offline"
        return result

    def stop(self, reason):
        self.clear_frames = 0
        return dict(super().stop(reason), tracks=self.update_tracks([]), lateral=0.)

    def observe(self, color, ranges):
        if not math.isfinite(self.heading) or abs(self.heading)>.45:
            return None
        front = forward_view(color,ranges,self.height,self.heading)
        flank = None
        if self.sign:
            try:
                flank = _unpack(self.flank,"<u2")
            except (TypeError,ValueError):
                return None
            stamp = hashlib.blake2b(flank,digest_size=16).digest()
            if stamp in self.side_frames or np.count_nonzero(flank)<flank.size*.55:
                return None
            self.side_frames.append(stamp)
        goal = front[0]
        if not goal and (self.reference is None or self.hidden>=36):
            return None
        detections = observe_movers(front,goal or self.reference,flank,self.height,self.heading,self.sign)
        evidence = {}
        if self.detector is not None:
            try:
                evidence = self.detector.detect(color,front,goal or self.reference,detections)
            except (RuntimeError,ValueError,OSError):
                logging.exception("Person classifier failed. Retaining depth avoidance.")
                self.detector = None
                self.votes = Votes()
        return front,detections,evidence

    def decide(self, observation):
        if observation is None:
            return self.stop("Waiting for fresh camera views and the marker.")
        (goal,f,l,h,raised),detections,evidence = observation
        if not goal:
            # Keep tracking briefly from the last stationary reference while
            # someone covers the marker. A hidden marker never allows motion.
            self.hidden += 1
            self.clear_frames = 0
            return dict(super().stop("Marker obscured. Holding position."),
                        mode="yielding",tracks=self.update_tracks(detections,evidence),lateral=0.)
        self.hidden = 0
        distance,lateral = goal
        if not .48<distance<6 or abs(lateral)>.55 or (self.previous and math.dist(self.previous,goal)>.18):
            return self.stop("Uncertain marker position.")
        self.previous = self.reference = goal
        self.free += 1
        tracks = self.update_tracks(detections,evidence)
        view = (goal,None,f,l-lateral,h,raised,self.height)
        active = [t for t in tracks if t["hits"]>=3 and distance-t["y"]>-.35]
        measured = [t for t in active if t["missed"]==0]
        # Keep the nearest-to-goal observed crossing until the rear clears it.
        for t in measured:
            if t["hits"]>=5 and distance-t["y"]>.55:
                self.last_crossing = min(self.last_crossing or distance,t["y"])
        passed = self.last_crossing is not None and distance < self.last_crossing-.34
        info = dict(goal=round(distance,3),offset=round(-lateral,3),tracks=tracks,
                    obstacle=min((round(distance-t["y"],3) for t in measured if t["y"]<distance),default=None),
                    speed=0.,turn=0.,lateral=0.)

        def reply(mode,reason,target=None,speed=0.):
            if self.sign:
                info["side"]="left" if self.sign>0 else "right"
            if target is not None:
                fault = corridor(view,target)
                if fault:
                    return dict(info,mode="yielding",reason=fault)
                info.update(speed=round(speed,4),turn=round(clip(-1.2*self.heading,.35),4),
                            lateral=round(clip(1.45*(target+lateral),.20),4))
            return dict(info,mode=mode,reason=reason)

        if self.free<4 or not self.sign and not measured:
            return reply("tracking","Locating moving obstacles.")
        if not passed:
            # Consider all obstacles, not just the first one along the route.
            # After starting a pass, never swerve across to the other side.
            options = []
            for sign in ((self.sign,) if self.sign else (1,-1)):
                reserve = min((margin(t,sign) for t in active),default=-1.)
                if reserve>=0 and not corridor(view,sign*.28):
                    options.append((reserve,sign))
            if not options or not measured:
                self.clear_frames = 0
                return reply("yielding","Waiting for a clear path around all obstacles.")
            self.clear_frames += 1
            if self.clear_frames<4 or not self.last_crossing:
                return reply("tracking","Confirming the gap.")
            _,self.sign = max(options)
            shifting = -lateral*self.sign<.19
            return reply("detouring" if shifting else "passing",
                         "Moving to the open side." if shifting else "Checking clearance as we pass.",
                         self.sign*.28,.15 if shifting else .23)
        if distance>(.82 if self.stable else .78):
            self.stable = 0
            speed = .145 if abs(lateral)>.10 else min(.23,.10+.8*(distance-.78))
            return reply("rejoining","Returning to the marker.",0.,speed)
        if abs(lateral)>.14 or corridor(view,0.):
            return reply("yielding","Checking the final approach.")
        self.stable += 1
        if self.stable<8:
            return reply("seeing","Settling at the marker.")
        return reply("arrived","Reached the marker.")
