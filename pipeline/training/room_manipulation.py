"""Give the hand a measured room: the same surface, shapes and objects as the push tool gets, in the frame of the manipulation bench.

The robot, its reach, the policies and every threshold stay as they are. Only the room moves: its work surface ends where the
kitchen counter ends. The robot bends its knees in front of a low surface, so that its hip is as high above it as in the kitchen.
Nothing here is shown to a policy. It finds objects by name in the camera picture.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
import math
import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .. import calibrated_room as rooms, room_physics
from . import room_pictures, scan_room
from .kitchen_manipulation_physics import BASE, COUNTER
from .vision_camera import calibration

EDGE = 1.42                     # where the work surface ends in the bench, in front of the robot
CROUCH = .24                    # the most that the hip goes down
LEG = .30                       # thigh and shank, for drawing the bent legs
TURN = .20                      # how far a new start may turn an object, radians
FINEST = .006                   # m: longer triangles of a model are cut, so that a printed picture still shows
MODELS = Path(__file__).resolve().parents[2] / "output/simready/prepared"


def _models():
    return Path(os.environ.get("MORPHEUS_ROOM_MODELS", MODELS))


@lru_cache(maxsize=12)
def model(ident):
    """Triangles of a prepared model in a unit box about its centre, and their colours. None if it is not on this computer."""
    from .local_props import _chunks, _read_mesh
    path = _models() / ident / "model.glb"
    if not path.is_file() or path.stat().st_size > 32 * 2 ** 20:
        return None
    triangles, colours = _read_mesh(*_chunks(path.read_bytes()), max_vertices=200_000, max_triangles=120_000, max_texture_side=8192, finest=FINEST)
    # The reader turns Y-up files upright. Prepared models already stand along Z, as the browser draws them, so turn them back.
    triangles = np.stack([triangles[..., 0], triangles[..., 2], -triangles[..., 1]], axis=-1)
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    return ((triangles - (low + high) / 2) / (high - low)).astype(np.float32), colours


def _yaw(quaternion):
    return scan_room._yaw(quaternion)


def _quaternion(yaw):
    return math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)


@dataclass(frozen=True)
class Place:
    """One measured work area for the hand. Takes the part of a `Station` in the bench."""
    area: scan_room.ScanRoom
    record: dict
    items: tuple                # in the order of `bench.props`
    low: float                  # height of the floor in the bench: how far the robot bends its knees

    name = "room"
    kitchen = False
    camera = camera_pose = None         # the usual head camera
    home = 1.58, .86, .99               # the hand starts in front of the surface's edge, where it hides nothing on it from the camera

    @property
    def counter(self):
        return self.area.height + self.low

    @property
    def room(self):
        return dict(id=self.record["id"], revision=self.record["digest"])

    @property
    def shift(self):
        return np.array([EDGE - self.area.surface[2], BASE[1], self.low])

    @property
    def cell(self):
        matrix = np.array(self.area.cell).reshape(4, 4).T.copy()
        matrix[:3, 3] += self.shift
        return tuple(float(v) for v in matrix.T.ravel().round(12))

    @property
    def scan(self):
        return self._backdrop

    @cached_property
    def _backdrop(self):
        """The scan drawn behind the solid shapes, in this frame."""
        if self.area.scan is None:
            return None
        return replace_backdrop(self.area.scan, np.eye(3), self.shift)

    palette = property(lambda self: {})

    @property
    def work_volume(self):
        """Seen from the hip: the surface up to its back edge, and the air above it."""
        x0, _, x1, _ = self.area.surface
        # Stops short of the back edge: scanned points of a wall there would look like small objects.
        return (.13, -.55, self.counter - .848 - .072), (min(1.05, BASE[0] - EDGE + x1 - x0 - .03), .55, .52)

    def visuals(self, _):
        return ()               # the bench already lists them

    @property
    def stance(self):
        """Leg joints that put the hip lower by `low`."""
        bend = math.acos(min(1., max(-1., (2 * LEG * math.cos(.15) - self.low) / (2 * LEG))))
        return ((-.10, 0., 0., .30, -.20, 0.) if not self.low else (-bend, 0., 0., 2 * bend, -bend, 0.)) * 2

    def variation(self, seed=None):
        """The scene for a bench. A seed shifts and turns every object a little, as a new start does."""
        items = self.items
        if seed is not None:
            rng, spread = np.random.default_rng(seed), self.area.jitter
            items = tuple(dict(o, xy=tuple(float(v) for v in np.add(o["xy"], rng.uniform(-spread, spread, 2))),
                               yaw=o["yaw"] + float(rng.uniform(-TURN, TURN)) * (o["shape"] != "cylinder" and self._turns(o))) for o in items)
        return dict(semantic_objects=list(items), object={}, hinge={}, station=self)

    def _turns(self, item):
        """Is there room to turn it? Its corners may come near a neighbour."""
        radius = math.hypot(*item["dimensions"][:2]) / 2
        return all(math.dist(o["xy"], item["xy"]) - math.hypot(*o["dimensions"][:2]) / 2 > radius + .03 for o in self.items if o is not item)

    def add_to(self, root, world):
        text = room_physics._text
        assets = root.find("asset")
        if assets is None:
            assets = ET.SubElement(root, "asset")
        if self.low:
            world.find("geom[@name='floor']").set("pos", text((0, 0, self.low)))
        for name, position, quaternion, size, friction, _ in self.area.statics:
            ET.SubElement(world, "geom", name="env_" + name, type="box", pos=text(np.add(position, self.shift)), quat=text(quaternion),
                          size=text(v / 2 for v in size), friction=text(friction))
        for o in self.area.fixed:
            geom = room_physics.object_geom(assets, "env_object_" + o.ident, dict(dimensions=o.dimensions, shape=o.shape, friction=o.friction, rgba=o.rgba))
            if _item(o)["triangles"] is not None:
                geom["rgba"] = "0 0 0 0"        # drawn by `standing`
            ET.SubElement(world, "geom", dict(geom, pos=text(np.add((*o.xy, o.half_height), self.shift)), quat=text(o.quaternion)))

    def add_items(self, root, world, items):
        """Bodies `prop_<i>`, each about the centre of its object."""
        text = room_physics._text
        for i, o in enumerate(items):
            body = ET.SubElement(world, "body", name=f"prop_{i}", pos=text((*o["xy"], self.counter + o["dimensions"][2] / 2 + .0003)), quat=text(_quaternion(o["yaw"])))
            ET.SubElement(body, "freejoint", name=f"prop_free_{i}")
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(o["mass"]), diaginertia=text(o["inertia"]))
            geom = room_physics.object_geom(root.find("asset"), f"prop_{i}_0", dict(o, friction=o["grip"]))
            if o["triangles"] is not None:
                geom["rgba"] = "0 0 0 0"        # the camera draws its model instead
            slices = solid_slices(o)
            if slices:
                root.find("asset").remove(root.find(f"asset/mesh[@name='prop_{i}_0']"))
            for j, corners in enumerate(slices or [None]):
                name = f"prop_{i}_{j}"
                if corners is not None:
                    ET.SubElement(root.find("asset"), "mesh", name=name, vertex=text(corners.ravel()))
                    geom = dict(geom, name=name, mesh=name)
                ET.SubElement(body, "geom", geom)

    @cached_property
    def standing(self):
        """The look of the objects outside the work area, which stay where they are."""
        looks = [(o, _item(o)) for o in self.area.fixed]
        return tuple((0, item["triangles"] @ rooms.rotation(o.quaternion).T + np.add((*o.xy, o.half_height), self.shift), item["colours"])
                     for o, item in looks if item["triangles"] is not None)

    def actions(self):
        """What can be asked here, and why the rest cannot. Doors are included. The robot is put in front of each one; it does not walk there."""
        return [*_actions(self), *door_actions(self.record)]

    def album(self, name):
        """Pictures of the model that a person chose for this label. None for other words: a picture cannot confirm “the blue mug”."""
        item = next((o for o in self.items if o["category"] == name and o["pictured"]), None)
        return None if item is None else room_pictures.Album(item)

    @property
    def geoms(self):
        return self.area.geoms

    def sensor(self, bench, *, scale=4):
        from .vision_camera import HeadCamera
        return HeadCamera(bench.model, manipulating=True, visuals=bench.visuals, scale=scale, scan=self.scan, work_volume=self.work_volume)


GRIP = .088                     # widest side that fits in the open hand (0.104 m) with room to miss a little
HEAVIEST = .35                  # kg: heavier than anything the hand was developed with
REACH = ((.86, .40), (1.40, 1.25))      # of the hand over the surface, bench x and y
TALLEST = .26                   # m above the surface that a held object may need while it is carried over another
ASIDE_BY = .12                  # what “move to the left” aims at


SEEN_AT_MOST = (450, 50, 55)    # pixels, width and height: anything larger is not taken for one object (`semantic_perception._depth_proposals`)
HAND = .085                     # m from the middle of the hand to the outside of an open finger


def _radius(o):
    x, y = o["dimensions"][:2]
    return x / 2 if o["shape"] != "box" else math.hypot(x, y) / 2


def _outline_area(points):
    """Area of the convex outline of a few points."""
    points = sorted(map(tuple, points))
    turn = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    ring = []
    for row in (points, points[::-1]):
        side = []
        for p in row:
            while len(side) > 1 and turn(side[-2], side[-1], p) <= 0:
                side.pop()
            side.append(p)
        ring += side[:-1]
    x, y = np.array(ring).T
    return float(abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2)


def _looks_too_big(place, o):
    """Would the camera see it so large that it does not take it for one object? Its outline, before the hand moves."""
    camera = calibration()
    eye = np.array(camera["T_mount_camera"]).reshape(4, 4)
    c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
    corners = np.array([(a, b, h) for a in (-.5, .5) for b in (-.5, .5) for h in (0, 1)]) * o["dimensions"]
    corners[:, :2] = corners[:, :2] @ np.array(((c, s), (-s, c))) + o["xy"]
    seen = np.stack([BASE[0] - corners[:, 0], BASE[1] - corners[:, 1], corners[:, 2] + place.counter - .848], axis=1)
    x, y, z = ((seen - eye[:3, 3]) @ eye[:3, :3]).T
    points = np.stack([camera["fx"] * x / z, camera["fy"] * y / z], axis=1)
    size = np.ptp(points, axis=0)
    return _outline_area(points) > SEEN_AT_MOST[0] or size[0] > SEEN_AT_MOST[1] or size[1] > SEEN_AT_MOST[2]


def _unseen(place, o):
    """Why the camera cannot find this by its name, or None."""
    name = o["category"]
    if not o["pictured"]:
        return "no_picture", f"The {name} is a plain shape, so the camera cannot tell what it is. Give it a model in the Room builder."
    if _looks_too_big(place, o):
        return "too_big", f"The {name} is too big or too near for the robot's camera to pick it out."
    return None


def _hold_problem(place, o):
    """Why the hand cannot pick this up, or None."""
    name, (x, y, z) = o["category"], o["dimensions"]
    if min(x, y) > GRIP:
        return "too_wide", f"The {name} is wider than the robot's hand."
    if o["mass"] > HEAVIEST:
        return "too_heavy", f"The {name} is too heavy for the hand."
    if not all(low <= v <= high for v, low, high in zip(o["xy"], *REACH)):
        return "out_of_reach", f"The {name} is out of reach of the robot's hand."
    return _unseen(place, o)


def _free(place, spot, radius, skip=()):
    """Can something this wide stand here, on the surface and clear of everything else?"""
    x0, y0, x1, y1 = np.array(place.area.surface) + np.tile(place.shift[:2], 2)
    if not (x0 + radius <= spot[0] <= x1 - radius and y0 + radius <= spot[1] <= y1 - radius):
        return False
    if not all(low <= v <= high for v, low, high in zip(spot, *REACH)):
        return False
    if any(math.dist(o["xy"], spot) < _radius(o) + radius + .03 for o in place.items if o["ident"] not in skip):
        return False
    for rect, _ in place.area.obstacles:
        rect = np.array(rect) + np.tile(place.shift[:2], 2)
        if math.hypot(*(max(rect[k] - spot[k], spot[k] - rect[k + 2], 0) for k in range(2))) < max(radius + .03, HAND):
            return False
    return True


def _actions(place):
    rows = []

    def add(action, target, text, problem, **more):
        code, reason = problem or (None, None)
        rows.append(dict(action=action, target=target, text=text, ready=problem is None, code=code, reason=reason, **more))

    for o in place.items:
        name, held, radius = o["category"], _hold_problem(place, o), _radius(o)
        add("lift", name, f"Pick up the {name}", held)
        for side, way in (("left", (0, -1)), ("right", (0, 1)), ("forward", (-1, 0)), ("back", (1, 0))):
            spot = np.add(o["xy"], np.multiply(way, ASIDE_BY))
            words = {"left": "to the left", "right": "to the right"}.get(side, side)
            blocked = None if _free(place, spot, radius, (o["ident"],)) else ("no_space", f"There is no free space for the {name} on that side.")
            add("move", name, f"Move the {name} {words}", held or blocked, side=side)
        for r in place.items:
            if r is o:
                continue
            other = r["category"]
            unseen = _unseen(place, r)
            top = None
            if r["shape"] == "ellipsoid":
                top = "no_space", f"The top of the {other} is not flat."
            elif min(r["dimensions"][:2]) < max(o["dimensions"][:2]) + .01:
                top = "no_space", f"The {other} is too small to hold the {name}."
            elif r["dimensions"][2] + o["dimensions"][2] > TALLEST:
                top = "out_of_reach", f"The {other} is too high to put the {name} on."
            add("on", name, f"Put the {name} on the {other}", held or unseen or top, reference=other)
            spots = [np.add(r["xy"], np.multiply((math.cos(a), math.sin(a)), _radius(r) + radius + .045)) for a in np.arange(0, 2 * math.pi, math.pi / 12)]
            room = None if any(_free(place, spot, radius, (o["ident"],)) for spot in spots) else ("no_space", f"There is no free space beside the {other}.")
            add("beside", name, f"Put the {name} beside the {other}", held or unseen or room, reference=other)
    for o in place.area.fixed:
        far = "out_of_reach", f"The {o.name} is out of reach of the robot."
        add("lift", o.name, f"Pick up the {o.name}", far)
        for r in place.items:
            for action in ("on", "beside"):
                add(action, r["category"], f"Put the {r['category']} {action} the {o.name}", _hold_problem(place, r) or far, reference=o.name)
    return rows


def require(place, text):
    """Refuse a request that this room cannot serve, with a reason a person can act on. The camera decides everything else."""
    from . import task_plan
    try:
        steps = task_plan.parse(text).steps
    except task_plan.Unresolved:
        return
    rows = place.actions()
    names = {r["target"] for r in rows}

    def known(said):
        """The label that a description ends with, as in “the blue mug”. None if it is described in other words."""
        return next((n for n in sorted(names, key=len, reverse=True) if said and (said == n or said.endswith(" " + n))), None)

    for step in steps:
        target, to = known(step.target), step.to
        if target is None:
            continue
        lift = next(r for r in rows if r["action"] == "lift" and r["target"] == target)
        if not lift["ready"]:
            raise ValueError(lift["reason"])
        if to is None or len(steps) > 1:            # later steps start from places that are not known yet
            continue
        row = next((r for r in rows if r["target"] == target and (r["action"] == "move" and to.relation == "direction" and r["side"] == to.side
                                                                 or r["action"] == to.relation and r.get("reference") == known(to.reference))), None)
        if row is not None and not row["ready"]:
            raise ValueError(row["reason"])


def named_door(record, text):
    """The door and the angle that “open the fridge door to 60 degrees” asks for, or None if the text is about something else."""
    said, doors = " ".join(text.lower().strip().removesuffix(".").split()), record.get("doors", ())
    match = re.fullmatch(r"open (?:the )?([a-z][a-z -]*?)( to \d+(?:\.\d+)? degrees)?", said)
    if re.search(r"\bopen\b", said) and re.search(r"\band\b|\bthen\b|,", said) and not any(match and d["label"] == match[1] for d in doors):
        raise NoDoor("door_alone", "Opening a door works only on its own for now. Ask for the other steps separately.")
    if match is None:
        return None
    door = next((d for d in doors if d["label"] == match[1]), None)
    if door is None:
        known = ", ".join(d["label"] for d in doors)
        raise NoDoor("no_door", f"There is no {match[1]} that can open in this room." + (f" You can name: {known}." if known else ""))
    return door, "Open the cupboard" + (match[2] or "")


def door_actions(record):
    """The doors of a room, with why one cannot be opened."""
    rows = []
    for door in record.get("doors", ()):
        problem = None
        try:
            door_place(record, door)
        except NoDoor as exc:
            problem = exc.code, str(exc)
        code, reason = problem or (None, None)
        rows.append(dict(action="open", target=door["label"], text=f"Open the {door['label']}", ready=problem is None, code=code, reason=reason))
    return rows


SLICE = .010                    # m: how finely a model with a handle is cut to make it solid
AROUND = np.array([(math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)) for a in np.arange(16) * math.pi / 8 for b in np.arange(-3, 4) * math.pi / 6])


def solid_slices(item):
    """The solid of a round thing with a handle: its model cut across its long side, each slice filled. None for anything else.

    One oval around body and handle would be solid where the camera sees nothing, and a finger would land on it. The size stays the recorded one."""
    x, y, _ = item["dimensions"]
    if item["shape"] != "cylinder" or abs(x - y) < 1e-6 or not item["pictured"]:
        return None
    axis = int(y > x)
    ends = item["triangles"][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3).astype(float)
    ends = np.take_along_axis(ends, np.argsort(ends[..., axis], axis=1)[..., None], axis=1)
    low, high = ends[:, 0, axis], ends[:, 1, axis]
    cuts = np.linspace(low.min(), high.max(), math.ceil((high.max() - low.min()) / SLICE) + 1)
    slices = []
    for a, b in zip(cuts, cuts[1:]):
        points = [ends[(ends[..., axis] >= a) & (ends[..., axis] <= b)]]
        for cut in (a, b):
            across = (low < cut) & (high > cut)
            share = (cut - low[across]) / (high - low)[across]
            points.append(ends[across, 0] + share[:, None] * (ends[across, 1] - ends[across, 0]))
        points = np.concatenate(points)
        slices.append(points[np.unique(np.argmax(points @ AROUND.T, axis=0))])      # the outermost ones: MuJoCo fills what lies between them
    return slices


def _item(o):
    """What the scene builder and the graders know about one object. `triangles` is its look in metres, about its centre."""
    size = np.array(o.dimensions)
    look = model(o.asset) if o.asset else None
    if look is not None:
        triangles, colours = look[0] * size, look[1]
    elif o.shape == "ellipsoid" or o.shape == "cylinder" and abs(size[0] - size[1]) > 1e-6:
        triangles, colours = _solid(o), None
    else:
        triangles = colours = None
    if triangles is not None and colours is None:
        colours = np.broadcast_to(np.rint(np.clip(o.rgba[:3], 0, 1) * 255).astype(np.uint8), (len(triangles), 3))
    return dict(category=o.name, ident=o.ident, asset=o.asset, pictured=look is not None, xy=o.xy, yaw=_yaw(o.quaternion), scale=1., shape=o.shape,
                dimensions=tuple(o.dimensions), mass=o.mass, inertia=tuple(o.inertia), friction=o.friction[0], grip=tuple(o.friction), rgba=tuple(o.rgba),
                triangles=triangles, colours=colours)


def _solid(o):
    if o.shape == "ellipsoid":
        turns, levels = np.linspace(0, 2 * np.pi, 25), np.linspace(-np.pi / 2, np.pi / 2, 13)
        grid = np.stack([np.stack([np.cos(b) * np.cos(turns), np.cos(b) * np.sin(turns), np.full(25, np.sin(b))], -1) for b in levels]) * np.array(o.dimensions) / 2
        a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]
        return np.concatenate([np.stack([a, b, c], -2).reshape(-1, 3, 3), np.stack([a, c, d], -2).reshape(-1, 3, 3)])
    return scan_room.prism_triangles(o.dimensions)


def workplace(record, scan=None, area=None):
    """The place where the hand can work in this room. Raises scan_room.NoWorkArea with what to change."""
    area = area or scan_room.work_cell(record, scan)
    upright = tuple(o for o in area.objects if _yaw(o.quaternion) is not None)
    if len(upright) != len(area.objects):
        area = replace(area, objects=upright, fixed=(*area.fixed, *(replace(o, half_height=area.height + o.half_height) for o in area.objects if o not in upright)))
    shift = EDGE - area.surface[2], BASE[1]
    items = tuple(dict(_item(o), xy=(o.xy[0] + shift[0], o.xy[1] + shift[1])) for o in area.objects)
    return Place(area, record, items, round(min(CROUCH, max(0., COUNTER - area.height)), 9))


def replay(frames, place, area):
    """The recorded frames in the frame of the room's work area, where the browser draws the room."""
    matrix = _matrix(area.cell) @ np.linalg.inv(_matrix(place.cell))
    turn = _quaternion(math.atan2(matrix[1, 0], matrix[0, 0]))

    def moved(part):
        w, x, y, z = part["quat"]
        a, _, _, b = turn
        return dict(part, pos=(matrix[:3, :3] @ part["pos"] + matrix[:3, 3]).tolist(), quat=[a * w - b * z, a * x - b * y, a * y + b * x, a * z + b * w])

    result = []
    for frame in frames:
        frame = dict(frame, geoms=[moved(g) for g in frame["geoms"]],
                     objects=[dict(moved(o), name=o["label"]) if "label" in o else moved(o) for o in frame["objects"]])
        if frame.get("selected_object") is not None:
            frame["selected_object"] = next((o["name"] for i, o in enumerate(frame["objects"]) if f"prop_{i}" == frame["selected_object"]), frame["selected_object"])
        if "door" in frame:
            frame["door"] = moved(frame["door"])
        middle = moved(dict(pos=frame["bowl"], quat=frame["quat"]))
        result.append(dict(frame, bowl=middle["pos"], quat=middle["quat"]))
    return result


def _matrix(cell):
    return np.array(cell).reshape(4, 4).T


# --- doors --------------------------------------------------------------------------------------------------------------

DOOR_X, KNOB, STEM = 1.184, .025, .024     # the front of a door in the bench, and the grip that the hand knows how to hold
KNOB_HEIGHT = (.955, 1.20)                 # of the handle in the bench
ASIDE = .125                               # the robot stands this far from the handle, towards the hinge
SWING_LIMIT = .60                          # a wider door swings into the robot


class NoDoor(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _oval(item):
    return item["shape"] == "cylinder" and abs(item["dimensions"][0] - item["dimensions"][1]) > 1e-6


@dataclass(frozen=True)
class DoorPlace:
    """The robot in front of one door of a measured room. The bench knows the parts by the names of the kitchen cupboard."""
    record: dict
    door: dict
    turn: tuple                 # rows of the rotation, room to bench
    move: tuple                 # then this shift
    low: float
    scan_points: object = None
    offset: tuple = (0., 0.)    # where the robot stands for another start

    name = "room"
    kitchen = False
    camera = camera_pose = None
    counter = COUNTER
    work_volume = ((.13, -.55, -.25), (1.05, .55, .52))
    geoms = ((), ())
    stance = Place.stance

    @property
    def shift(self):
        return np.array(self.move) + (*self.offset, 0.)

    @property
    def cell(self):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = np.array(self.turn), self.shift
        return tuple(float(v) for v in matrix.T.ravel().round(12))

    @property
    def palette(self):
        from .vision_perception import PALETTE
        return {k: PALETTE[k] for k in ("handle", "door")}

    @cached_property
    def scan(self):
        if self.scan_points is None:
            return None
        view = replace_backdrop(self.scan_points, np.array(self.turn), self.shift)
        view.palette = np.array(list(self.palette.values()), np.uint8)
        return view

    def visuals(self, _):
        """Oval things, which the camera cannot draw from the solid shapes. They stand still, so they belong to the world body."""
        yaw, out = math.atan2(self.turn[1][0], self.turn[0][0]), []
        for o in self.record["objects"]:
            if o["shape"] and _oval(o):
                turned = rooms.rotation(scan_room._turned(yaw, o["quaternion"]))
                out.append((0, scan_room.prism_triangles(o["dimensions"]) @ turned.T + self._put(o["position"]),
                            np.array([round(255 * c) for c in o["rgba"][:3]], np.uint8)))
        return tuple(out)

    def variation(self, seed=None):
        hinge = dict(side=self.door["hinge"], damping=self.door["damping"], friction=self.door["friction"], handle_height=self.door["handle"][2] + self.low)
        place = self
        if seed is not None:            # another start: a little to one side, and a hinge that turns more or less easily
            rng = np.random.default_rng(seed)
            hinge.update({k: hinge[k] * float(rng.uniform(.7, 1.3)) for k in ("damping", "friction")})
            place = replace(self, offset=tuple(float(v) for v in rng.uniform(-.01, .01, 2)))
        return dict(object={}, hinge=hinge, station=place)

    def _put(self, position):
        return np.array(self.turn) @ np.array(position) + self.shift

    def add_to(self, root, world):
        text = room_physics._text
        world.find("geom[@name='floor']").set("pos", text((0, 0, self.low)))
        yaw = math.atan2(self.turn[1][0], self.turn[0][0])
        outward, along = rooms.door_frame(self.door, self.record["statics"])
        depth = float(np.abs(outward) @ self.door["panel"]["size"])
        for s in self.record["statics"]:
            if s.get("role") == "floor":
                continue
            position, size = np.array(s["position"]), np.abs(np.array(s["size"]))
            if s["id"] == self.door["collider"]:         # the panel takes the front of its box
                position, size = position - outward * depth / 2, size - np.abs(outward) * depth
            ET.SubElement(world, "geom", name="env_" + s["id"], type="box", pos=text(self._put(position)), size=text(size / 2),
                          quat=text(scan_room._turned(yaw, s["quaternion"])), friction=text(s.get("friction", (.8, .005, .0001))))
        assets = root.find("asset")
        if assets is None:
            assets = ET.SubElement(root, "asset")
        for o in self.record["objects"]:
            if o["shape"]:
                geom = room_physics.object_geom(assets, "env_object_" + o["id"], o)
                if _oval(o):
                    geom["rgba"] = "0 0 0 0"            # drawn by `visuals`
                ET.SubElement(world, "geom", dict(geom, pos=text(self._put(o["position"])), quat=text(scan_room._turned(yaw, o["quaternion"]))))

    def add_items(self, root, world, items):
        pass

    def add_door(self, world, hinge, friction_scale=1.):
        """Body and joint of the door, turning about its outer edge away from the handle."""
        text, door = room_physics._text, self.door
        size, handle = np.array(door["panel"]["size"]), np.array(door["handle"])
        outward, along = rooms.door_frame(door, self.record["statics"])
        depth, width = float(np.abs(outward) @ size), float(np.abs(along) @ size)
        pivot = np.array(door["panel"]["position"]) - along * width / 2
        turn = np.array(self.turn)
        out, side = turn @ outward, turn @ along                        # (1, 0, 0) and (0, +-1, 0) in the bench
        sign = 1 if side[1] > 0 else -1
        body = ET.SubElement(world, "body", name="cupboard_door", pos=text(self._put(pivot)))
        ET.SubElement(body, "joint", name="cupboard_hinge", type="hinge", axis=text((0, 0, -sign)), range=f"0 {math.radians(door['maxAngleDeg']):.6f}",
                      damping=str(hinge["damping"]), frictionloss=str(hinge["friction"]))
        gap = .002                                                      # so that the edges do not rub
        ET.SubElement(body, "geom", name="door_panel", type="box", pos=text(side * width / 2), size=text((depth / 2, width / 2 - gap, size[2] / 2 - gap)),
                      mass=str(door["massKg"]), rgba=".69 .45 .25 1", contype="1", conaffinity="1")
        knob = turn @ (handle - pivot)
        stem = knob - out * (knob @ out - depth / 2) / 2
        ET.SubElement(body, "geom", name="handle_stem", type="box", pos=text(stem), size=text(((knob @ out - depth / 2) / 2, .012, .012)), mass=".016", rgba=".26 .24 .22 1")
        ET.SubElement(body, "geom", name="cupboard_handle", type="sphere", pos=text(knob), size=str(KNOB), mass=".028",
                      friction=text((1.5 * friction_scale, .01, .001)), rgba=".30 .32 .34 1")


def replace_backdrop(points, turn, shift):
    moved = object.__new__(scan_room.Backdrop)
    moved.__dict__.update(points.__dict__, points=points.points @ turn.T + shift)
    return moved


def door_place(record, door, scan=None):
    """The robot in front of this door, or NoDoor with the reason why it cannot open it."""
    label = door["label"]
    box = next((s for s in record["statics"] if s["id"] == door["collider"]), None)
    if box is None or rooms.aligned(box) is None:
        raise NoDoor("no_door", f"The {label} no longer has its solid box.")
    outward, along = rooms.door_frame(door, record["statics"])
    size, handle, panel = np.array(door["panel"]["size"]), np.array(door["handle"]), np.array(door["panel"]["position"])
    if float(np.abs(along) @ size) > SWING_LIMIT:
        raise NoDoor("door_wide", f"The {label} is too wide. It would swing into the robot.")
    low = round(min(CROUCH, max(0., .985 - handle[2])), 9)
    if not KNOB_HEIGHT[0] <= handle[2] + low <= KNOB_HEIGHT[1]:
        raise NoDoor("out_of_reach", f"The handle of the {label} is too {'low' if handle[2] < 1 else 'high'} for the robot's hand.")
    turn = np.array([outward, np.cross((0, 0, 1.), outward), (0, 0, 1.)])
    front = panel + outward * float(np.abs(outward) @ size) / 2
    at = np.array([front @ outward, (handle - along * ASIDE) @ turn[1], 0.])
    move = np.array([DOOR_X, BASE[1], low]) - at
    floors = [s for s in record["statics"] if s.get("role") == "floor"]
    feet = turn.T @ (np.array([BASE[0], BASE[1], low]) - move)
    if not any((np.abs((feet - f["position"])[:2]) <= np.array(f["size"][:2]) / 2).all() for f in floors):
        raise NoDoor("nowhere_to_stand", f"There is no floor in front of the {label}.")
    sweep = float(np.abs(along) @ size) + .02
    for s in record["statics"]:
        if s is box or s.get("role") == "floor":
            continue
        middle = turn @ np.array(s["position"]) + move
        half = np.abs(turn @ rooms.rotation(s["quaternion"])) @ (np.array(s["size"]) / 2)
        lowest, highest = middle - half, middle + half
        if highest[2] < low + .04 or lowest[2] > low + 1.6:
            continue
        stands = lowest[0] < BASE[0] + .22 and highest[0] > BASE[0] - .22 and lowest[1] < BASE[1] + .24 and highest[1] > BASE[1] - .24
        hinge = turn @ (panel - along * float(np.abs(along) @ size) / 2) + move
        way = float((turn @ along)[1])
        across = sorted((hinge[1], hinge[1] + way * sweep))
        swings = (lowest[0] < DOOR_X + .5 and highest[0] > DOOR_X + .03 and lowest[1] < across[1] and highest[1] > across[0]
                  and lowest[2] < front[2] + size[2] / 2 + low and highest[2] > front[2] - size[2] / 2 + low)
        if stands or swings:
            raise NoDoor("nowhere_to_stand" if stands else "door_blocked",
                         f"“{s.get('name') or s['id']}” is in the way " + ("of the robot in front of" if stands else "of") + f" the {label}.")
    points = None
    if scan is not None:
        points = scan_room.Backdrop(record, _Whole, scan)
    return DoorPlace(record, door, tuple(map(tuple, turn.tolist())), tuple(move.tolist()), low, points)


class _Whole:
    """The room in its own frame, for cleaning its scan."""
    palette = {"handle": (76, 82, 87), "door": (176, 115, 64)}
    cell = tuple(np.eye(4).ravel())
