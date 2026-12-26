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
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .. import calibrated_room as rooms, room_physics
from . import scan_room
from .kitchen_manipulation_physics import BASE, COUNTER

EDGE = 1.42                     # where the work surface ends in the bench, in front of the robot
CROUCH = .24                    # the most that the hip goes down
LEG = .30                       # thigh and shank, for drawing the bent legs
TURN = .20                      # how far a new start may turn an object, radians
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
    triangles, colours = _read_mesh(*_chunks(path.read_bytes()), max_vertices=200_000, max_triangles=120_000, max_texture_side=8192)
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
        moved = object.__new__(scan_room.Backdrop)
        moved.__dict__.update(self.area.scan.__dict__, points=self.area.scan.points + self.shift)
        return moved

    palette = property(lambda self: {})

    @property
    def work_volume(self):
        """Seen from the hip: the surface up to its back edge, and the air above it."""
        x0, _, x1, _ = self.area.surface
        return (.13, -.55, self.counter - .848 - .072), (min(1.05, BASE[0] - EDGE + x1 - x0), .55, .52)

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
            ET.SubElement(body, "geom", geom)

    @property
    def geoms(self):
        return self.area.geoms

    def sensor(self, bench, *, scale=4):
        from .vision_camera import HeadCamera
        return HeadCamera(bench.model, manipulating=True, visuals=bench.visuals, scale=scale, scan=self.scan, work_volume=self.work_volume)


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
