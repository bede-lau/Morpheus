"""A measured, level floor plan. Coordinates in the upload are world metres."""
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

from .plan import MAX_STEPS, WAITS

FIELDS = {"version", "name", "units", "start", "headingDegrees", "bounds",
          "scaleConfirmed", "obstacles", "unknown", "stops"}
# Conservative envelope for the supported straight-line controllers, including
# reset jitter. Native contact and qualification checks remain mandatory.
CLEARANCE = .65
SCAN_RADIUS = .45


def vector(value, n):
    if (not isinstance(value, list) or len(value) != n or
            any(type(x) not in (int, float) or not -1000 <= x <= 1000 for x in value)):
        raise ValueError(f"Expected {n} finite coordinates in metres.")
    return value


def rectangle(raw):
    a, b, c, d = vector(raw, 4)
    if min(c-a, d-b) < .001:
        raise ValueError("Rectangles need increasing minimum and maximum coordinates.")
    return a, b, c, d


def overlaps(start, end, rect):
    """Slab intersection against an expanded box, including grazing paths."""
    low, high = 0., 1.
    for x, y, left, right in zip(start, end, rect[:2], rect[2:]):
        left -= CLEARANCE
        right += CLEARANCE
        if x == y:
            if not left <= x <= right:
                return False
            continue
        t, u = (left-x)/(y-x), (right-x)/(y-x)
        low, high = max(low, min(t,u)), min(high, max(t,u))
    return low <= high


class Environment:
    """Compile a data-only layout into the same local frame used by World and Trial."""
    arm = False
    table = 0.
    kind = "custom"

    def __init__(self, robot, data):
        if robot not in ("g1", "go2"):
            raise ValueError("Imported navigation currently supports G1 and Go2.")
        if (not isinstance(data, dict) or set(data) != FIELDS or
                type(data["version"]) is not int or data["version"] not in (1, 2) or
                data["units"] != "m" or data["scaleConfirmed"] is not True):
            raise ValueError("Use a version 1 or 2 room with confirmed scale in metres.")
        scan = data["version"] == 2
        if scan:
            self.kind = "scan"
        self.robot = robot
        self.name = data["name"]
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name)>64 or not self.name.isprintable():
            raise ValueError("Provide a short room name.")
        self.origin = vector(data["start"], 2)
        angle, = vector([data["headingDegrees"]], 1)
        self.yaw = math.radians(angle)
        self.c, self.s = math.cos(self.yaw), math.sin(self.yaw)
        a,b,c,d = self.bounds = rectangle(data["bounds"])
        if scan and max(c-a,d-b)>60:
            raise ValueError("Crop the scan to a room up to 60 metres across.")
        self.boxes = []
        blocked = []

        def add(rect, z, kind):
            x,y,u,v = rect
            px,py = self.local(((x+u)/2, (y+v)/2))
            self.boxes.append([px, py, u-x, v-y, z, -self.yaw, kind])

        for rect in [(a-.1,b,a,d), (c,b,c+.1,d), (a,b-.1,c,b), (a,d,c,d+.1)]:
            add(rect, 2., "wall")
        for key, size, kind in [("obstacles",5,"obstacle"), ("unknown",4,"unknown")]:
            if not isinstance(data[key],list) or len(data[key])>(1200-len(blocked) if scan else 128):
                raise ValueError("Use at most 1200 rectangles total." if scan else "Use at most 128 rectangles in each layer.")
            for entry in data[key]:
                row = vector(entry, size)
                x,y,u,v = rect = rectangle(row[:4])
                z = row[4] if size==5 else 2.
                if not (a<=x<u<=c and b<=y<v<=d and .005<=z<=20):
                    raise ValueError("Obstacle dimensions or bounds are invalid.")
                add(rect,z,kind)
                blocked.append(rect)

        stops = data["stops"]
        if not isinstance(stops,dict) or not 1<=len(stops)<=32:
            raise ValueError("Supply 1–32 named stops.")
        self.targets = {"home": 0.}
        self.goals = {"home": [0., 0.]}
        self.blocked = tuple(blocked)
        if scan:
            from .scan_planner import ClearanceMap
            self.maps = [ClearanceMap(self.bounds,self.blocked,r) for r in (.58,.51,SCAN_RADIUS)]
            self.maps[-1].build_index()
        self.paths = {}
        for label,point in stops.items():
            if (not isinstance(label,str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,31}",label) or
                    label.startswith(("wait","push")) or label in {"home","then","and","start","constructor"}):
                raise ValueError("Use unique lowercase stop names, with hyphens for spaces.")
            along, side = self.local(vector(point,2))
            if scan:
                if any(math.dist((along,side),p)<.3 for p in self.goals.values()):
                    raise ValueError("Separate distinct stop positions by at least 30 cm.")
                self.goals[label] = [along,side]
                path = self.route(self.goals["home"], label, initial=True)
                self.paths[label] = path
                self.targets[label] = sum(map(math.dist,path,path[1:]))
                continue
            if not .4 <= along <= 3.5 or abs(side)>1e-6:
                raise ValueError("Stops must lie 0.4–3.5 m forward on the selected heading. Turns are unsupported.")
            if any(abs(along-v)<.3 for v in self.targets.values()):
                raise ValueError("Separate distinct stop positions by at least 30 cm.")
            self.targets[label] = along
        encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
        self.revision = hashlib.sha256(encoded.encode()).hexdigest()
        self.first = min(stops,key=self.targets.get)
        self.example = f"Visit the {self.first}."
        if scan:
            return
        end = self.xy((max(self.targets.values()),0))
        for x,y in [self.origin,end]:
            if not (a+CLEARANCE<x<c-CLEARANCE and b+CLEARANCE<y<d-CLEARANCE):
                raise ValueError("The route is too close to a floor boundary.")
        if any(overlaps(self.origin,end,rect) for rect in blocked):
            raise ValueError("Route crosses an obstacle, unknown area or clearance margin.")
        self.example = f"Visit the {self.first}, wait 1 second, then return home."

    def clear(self, a, b):
        return self.maps[-1].clear(self.xy(a),self.xy(b))

    def route(self, start, label, *, initial=False):
        origin, end = self.xy(start), self.xy(self.goals[label])
        # Allow extra room for gait drift. Never relax the swept body clearance.
        # A disturbed body may already be outside the preferred planning band.
        # Only allow that exception on recovery, never on the requested map.
        recover = not initial and not self.maps[1].clear(origin,origin)
        for planner in (self.maps if recover else self.maps[:2]):
            try:
                points = planner.plan(origin,end,quick=planner is self.maps[0])
            except ValueError:
                continue
            return [list(self.local(p)) for p in points]
        raise ValueError(f"No clear route to {label}. Move the markers away from walls, obstacles and unscanned areas.")

    def local(self, point):
        x,y = point[0]-self.origin[0], point[1]-self.origin[1]
        return x*self.c+y*self.s, y*self.c-x*self.s

    def xy(self, point):
        x,y = map(float,point[:2])
        return [self.origin[0]+self.c*x-self.s*y, self.origin[1]+self.s*x+self.c*y]

    def info(self):
        scan = dict(goals=self.goals, path=self.paths[self.first], radius=SCAN_RADIUS) if self.kind=="scan" else {}
        return dict(name=self.name, revision=self.revision, example=self.example,
                    targets=self.targets, boxes=self.boxes, origin=self.origin, yaw=self.yaw, **scan)

    def add_geometry(self, world):
        for i,(x,y,w,d,h,yaw,kind) in enumerate(self.boxes):
            ET.SubElement(world, "geom", name=f"room_{kind}_{i}", type="box",
                          pos=f"{x} {y} {h/2}", size=f"{w/2} {d/2} {h/2}",
                          quat=f"{math.cos(yaw/2)} 0 0 {math.sin(yaw/2)}", friction=".8")

    def validate(self, request, steps):
        if not 1<=len(steps)<=MAX_STEPS:
            raise ValueError("Use 1–12 ordered steps.")
        last = "home"
        for i,step in enumerate(steps):
            if step in WAITS and i:
                continue
            if step not in self.targets or step==last:
                raise ValueError("Start with a named stop and change destination between visits.")
            if self.kind=="scan" and last!="home" and step!="home":
                self.route(self.goals[last],step,initial=True)
            last = step

    def plan(self, text):
        # The entire input must be understood. Do not silently drop clauses.
        steps = []
        clean = " ".join(text.lower().split()).removesuffix(".")
        for clause in re.split(r"\s*(?:[,;.]| and | then )\s*",clean):
            clause = re.sub(r"^(?:and then |then |and )", "", clause)
            wait = re.fullmatch(r"(?:pause|wait|hold)(?: for)? ([1-5]|one|two|three|four|five) seconds?", clause)
            visit = re.fullmatch(r"(?:visit|go to|walk to|move to|stop at) (?:the )?([a-z][a-z0-9-]*)",clause)
            if wait:
                value = wait[1]
                steps.append("wait"+(value if value.isdigit() else str("one two three four five".split().index(value)+1)))
            elif clause in ("return home","go home","return to the start","go back home"):
                steps.append("home")
            elif visit and visit[1] in self.targets:
                steps.append(visit[1])
            else:
                raise ValueError(f"Use a mapped stop, a 1–5 second wait or return home. Try “{self.example}”")
        self.validate(text, steps)
        return dict(task="plan", object="route", steps=steps, message="Local route " + " → ".join(steps))
