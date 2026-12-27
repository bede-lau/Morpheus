"""Turn one revision of a calibrated room into a Discover work area: a stretch of a real surface the robot can stand at and reach.

The work area has its own frame ("cell"): X points from the surface to the robot, Z is up, and the origin is on the floor under the
middle of the work area. `ScanRoom.cell` is the column-major matrix from room metres to that frame. Shapes and objects keep the
sizes in the record; nothing is refitted here.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property
import math
import threading
from xml.etree import ElementTree as ET

import numpy as np

from .. import calibrated_room as rooms, room_physics, room_shapes
from .discovery_backdrop import raster
from .discovery_goals import compile_goals, inside, touches, workspace
from .discovery_rooms import Object, Room

HEIGHTS = (.40, .95)            # the push tool reaches surfaces in this range
DEPTH, WIDTH, NARROWEST = .66, .80, .32
SEAM = .004                     # a gap this narrow between two pieces of a surface is rounding
STAND = (.14, .70)              # distance from the edge that the robot's body occupies
TOOL = .018                     # radius of the push tool's ball
FLAT = .028                     # the ball's centre stays 23 mm above the surface: it meets a 24 mm book at its top edge (0 of 8 learned; 35 mm works)
MISALIGNED_M, UNEVEN_M = .050, .020
DIRECTIONS = {"left": (0., -1.), "right": (0., 1.), "forward": (-1., 0.), "back": (1., 0.)}     # the robot faces -X


class NoWorkArea(ValueError):
    pass


@dataclass(frozen=True)
class SizedObject(Object):
    """An object whose three sizes, turn, balance and grip come from the room record."""
    dimensions: tuple = ()
    quaternion: tuple = (1., 0., 0., 0.)
    inertia: tuple = ()
    friction: tuple = ()
    ident: str = ""
    asset: str | None = None
    estimates: tuple = ()

    @property
    def footprint(self):
        return self.radius

    @property
    def solid(self):
        """What `room_physics.object_geoms` needs."""
        return dict(dimensions=self.dimensions, shape=self.shape, friction=self.friction, rgba=self.rgba, assetId=self.asset)


@dataclass(frozen=True)
class ScanRoom(Room):
    statics: tuple = ()         # (name, position, quaternion, full size, friction, "support" | "fixture")
    fixed: tuple = ()           # objects outside the work area, solid but not movable
    digest: str = ""
    revision: int = 1
    title: str = ""
    cell: tuple = ()
    start: float = .035         # height of the push tool above the surface before it moves

    # Not fields, so they never enter a provenance hash.
    scan = None

    @property
    def geoms(self):
        support = tuple("env_" + s[0] for s in self.statics if s[5] == "support")
        return support, tuple("env_" + s[0] for s in self.statics if s[5] != "support") + tuple(
            name for o in self.fixed for name in room_physics.part_names("env_object_" + o.ident, o.solid))

    def add_to(self, root, world):
        """Append this room's shapes and objects to a Discover MJCF tree."""
        text = room_physics._text
        for name, position, quaternion, size, friction, role in self.statics:
            ET.SubElement(world, "geom", name="env_" + name, type="box", pos=text(position), quat=text(quaternion), size=text(v / 2 for v in size),
                          friction=text(friction))
        assets = root.find("asset")
        if assets is None:
            assets = ET.SubElement(root, "asset")
        for o in (*self.objects, *self.fixed):
            position = text((*o.xy, self.height + o.half_height if o in self.objects else o.half_height))
            place = world
            if o in self.objects:
                place = ET.SubElement(world, "body", name=o.name, pos=position, quat=text(o.quaternion))
                ET.SubElement(place, "freejoint", name=o.name + "_free")
                ET.SubElement(place, "inertial", pos="0 0 0", mass=str(o.mass), diaginertia=text(o.inertia))
            for geom in room_physics.object_geoms(assets, "object_" + o.name if o in self.objects else "env_object_" + o.ident, o.solid):
                geom["condim"] = "6"
                if geom["type"] == "mesh":
                    geom["rgba"] = "0 0 0 0"    # the camera draws it from `visuals`; its rasteriser has no mesh geoms
                ET.SubElement(place, "geom", geom if o in self.objects else dict(geom, pos=position, quat=text(o.quaternion)))

    @cached_property
    def palette(self):
        return {o.name: tuple(int(v) for v in np.rint(np.clip(o.rgba[:3], 0, 1) * 255)) for o in self.objects}

    @property
    def work_volume(self):
        """Seen from the robot's hip, which rides .848 m up. The low side follows the surface."""
        return (.13, -.65, self.height - .848 - .06), (1.30, .65, .50)

    def visuals(self, model):
        """Triangles of the mesh shapes, which the camera cannot draw from the model. Fixed objects belong to the world body."""
        out = []
        for o in (*self.objects, *self.fixed):
            if room_shapes.oval(o.solid):
                parts = room_physics.part_names("object_" + o.name if o in self.objects else "env_object_" + o.ident, o.solid)
                colour = self.palette[o.name] if o in self.objects else np.rint(np.clip(o.rgba[:3], 0, 1) * 255)
                out.append((model.body(o.name).id if o in self.objects else 0, room_physics.solid_triangles(model, [model.geom(p).id for p in parts]), np.array(colour, np.uint8)))
        return tuple(out)


def prism_triangles(dimensions):
    points = room_physics.prism(dimensions)
    n = len(points) // 2
    low, high, turn = np.arange(n), np.arange(n) + n, np.roll(np.arange(n), -1)
    fan = np.arange(1, n - 1)
    return points[np.concatenate([np.stack([low, turn, high], -1), np.stack([turn, turn + n, high], -1), np.stack([fan * 0, fan + 1, fan], -1),
                                  np.stack([fan * 0 + n, fan + n, fan + n + 1], -1)])]


def _yaw(quaternion):
    """Turn about Z in radians, or None for a tilted box."""
    m = rooms.rotation(quaternion)
    return math.atan2(m[1, 0], m[0, 0]) if m[2, 2] > 1 - 1e-6 else None


def _turned(yaw, quaternion):
    a, b = math.cos(yaw / 2), math.sin(yaw / 2)
    w, x, y, z = quaternion
    return tuple(round(v, 12) for v in (a * w - b * z, a * x - b * y, a * y + b * x, a * z + b * w))


def _bounds(position, quaternion, size):
    half = np.abs(rooms.rotation(quaternion)) @ (np.array(size) / 2)
    return np.array(position) - half, np.array(position) + half


def _joined(statics, ground):
    """The largest rectangle that several touching boxes of one height cover together. Proposed shapes cut one table top into pieces."""
    boxes = [_bounds(s["position"], s["quaternion"], s["size"]) for s in statics if s.get("role") != "floor" and rooms.aligned(s) is not None]
    levels = []
    for _, high in boxes:
        if HEIGHTS[0] <= high[2] - ground <= HEIGHTS[1] and not any(abs(high[2] - level) < .003 for level in levels):
            levels.append(float(high[2]))
    groups = []
    for level in levels:
        left = [(low, high) for low, high in boxes if abs(high[2] - level) < .003]
        while left:                                                     # pieces that touch, so two tables stay two tables
            group, grew = [left.pop()], True
            while grew:
                near = [b for b in left if any((np.minimum(b[1], g[1]) - np.maximum(b[0], g[0]) > -SEAM)[:2].all() for g in group)]
                left = [b for b in left if not any(b is n for n in near)]
                group, grew = group + near, bool(near)
            if len(group) > 1:
                groups.append((level, group))
    for level, solid in groups:
        xs, ys = (np.unique([v for low, high in solid for v in (low[k], high[k])]) for k in (0, 1))
        xs, ys = (v[np.r_[True, np.diff(v) > SEAM]] for v in (xs, ys))              # pieces meet only up to rounding
        middle_x, middle_y = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
        covered = np.zeros((len(middle_x), len(middle_y)), bool)
        for low, high in solid:
            covered |= np.outer((middle_x > low[0]) & (middle_x < high[0]), (middle_y > low[1]) & (middle_y < high[1]))
        best = 0., None
        for a in range(len(middle_x)):
            column = np.ones(len(middle_y), bool)
            for b in range(a, len(middle_x)):
                column &= covered[b]
                start = None
                for c, full in enumerate([*column, False]):
                    if full and start is None:
                        start = c
                    elif not full and start is not None:
                        area = (xs[b + 1] - xs[a]) * (ys[c] - ys[start])
                        if area > best[0]:
                            best = area, (xs[a], ys[start], xs[b + 1], ys[c])
                        start = None
        if best[1]:
            x0, y0, x1, y1 = map(float, best[1])
            yield dict(position=[(x0 + x1) / 2, (y0 + y1) / 2, level - .01], size=[x1 - x0, y1 - y0, .02], quaternion=[1., 0., 0., 0.])


def _cells(record):
    """Every surface and side the robot could use, with the objects it would reach."""
    statics = record["statics"]
    floors = [s for s in statics if s.get("role") == "floor"]
    ground = max((s["position"][2] + s["size"][2] / 2 for s in floors), default=0.)
    for support in (*statics, *_joined(statics, ground)):
        yaw = _yaw(support["quaternion"])
        top = support["position"][2] + support["size"][2] / 2 - ground
        if support.get("role") == "floor" or yaw is None or not HEIGHTS[0] <= top <= HEIGHTS[1] or min(support["size"][:2]) < .20:
            continue
        for quarter in range(4):
            turn = -(yaw + quarter * math.pi / 2)           # cell X is this side's outward direction
            c, s = math.cos(turn), math.sin(turn)
            spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
            size = np.array(support["size"])[[1, 0] if quarter % 2 else [0, 1]]
            middle = spin @ np.array(support["position"])
            low, high = middle[:2] - size / 2, middle[:2] + size / 2
            x1 = high[0]
            x0 = max(low[0], x1 - DEPTH)
            placed = []
            for item in record["objects"]:
                if item["shape"] is None:
                    continue
                at, half = spin @ np.array(item["position"]), rooms.half_extents(dict(item, quaternion=_turned(turn, item["quaternion"])))
                placed.append((item, at, half, abs(at[2] - half[2] - ground - top) < .005 and item["movable"]))
            on = [(i, at, half) for i, at, half, rests in placed if rests and low[1] < at[1] < high[1] and x0 < at[0] < x1]
            if not on:
                continue
            for centre in {round(float(np.mean([at[1] for _, at, _ in on])), 6), *(round(float(at[1]), 6) for _, at, _ in on)}:
                width = min(WIDTH, size[1])
                if width < NARROWEST:
                    continue
                y0 = min(max(low[1], centre - width / 2), high[1] - width)
                yield dict(support=support, turn=turn, spin=spin, ground=ground, top=top, rect=(x0, y0, x1, y0 + width), placed=placed)


def _clearance(record, cell):
    """Free distance around the place where the robot stands. Negative when something solid is in the way, or no floor is there."""
    x0, y0, x1, y1 = cell["rect"]
    stand = (x1 + STAND[0], (y0 + y1) / 2 - .24, x1 + STAND[1], (y0 + y1) / 2 + .24)
    free, floor = 1., False
    centre = ((stand[0] + stand[2]) / 2, (stand[1] + stand[3]) / 2)
    for s in record["statics"]:
        low, high = _bounds(cell["spin"] @ s["position"], _turned(cell["turn"], s["quaternion"]), s["size"])
        if s.get("role") == "floor":
            floor |= bool((low[:2] <= centre).all() and (high[:2] >= centre).all())
        elif high[2] > cell["ground"] + .04 and low[2] < cell["ground"] + 1.6:
            gap = max(low[0] - stand[2], stand[0] - high[0], low[1] - stand[3], stand[1] - high[1])
            free = min(free, gap)
    return free if floor else -1.


def work_cell(record, scan=None):
    """The work area with the most reachable objects. Raises NoWorkArea with what to change."""
    best = None
    blocked = crowded = False
    for cell in _cells(record):
        free = _clearance(record, cell)
        if free < 0:
            blocked = True
            continue
        room = _assemble(record, cell)
        crowded |= room is None
        if room is not None:
            rank = len(room.objects), round(min(free, .5), 3), (room.surface[2] - room.surface[0]) * (room.surface[3] - room.surface[1]), -abs(cell["turn"])
            if best is None or rank > best[0]:
                best = rank, room
    if best is None:
        if crowded:
            raise NoWorkArea("Every object stands too close to the edge, or something solid stands right against it.")
        if blocked:
            raise NoWorkArea("The robot has nowhere to stand next to the objects. It needs about 0.6 m of free floor beside the surface.")
        raise NoWorkArea(f"Put at least one movable object on a surface between {HEIGHTS[0]:.2f} and {HEIGHTS[1]:.2f} m high, within reach of its edge.")
    room = best[1]
    if scan is not None:
        object.__setattr__(room, "scan", Backdrop(record, room, scan))
    return room


def _assemble(record, cell):
    x0, y0, x1, y1 = cell["rect"]
    shift = np.array([(x0 + x1) / 2, (y0 + y1) / 2, cell["ground"]])
    place = lambda p: tuple(round(float(v), 9) for v in cell["spin"] @ np.array(p) - shift)
    surface = tuple(round(float(v), 9) for v in (x0 - shift[0], y0 - shift[1], x1 - shift[0], y1 - shift[1]))
    height = round(float(cell["top"]), 9)
    statics, obstacles = [], []
    for s in record["statics"]:
        if s.get("role") == "floor":
            continue
        position, quaternion = place(s["position"]), _turned(cell["turn"], s["quaternion"])
        low, high = _bounds(position, quaternion, s["size"])
        level = abs(high[2] - height) < .003 and _yaw(quaternion) is not None
        statics.append((s["id"], position, quaternion, tuple(s["size"]), tuple(s.get("friction", (.8, .005, .0001))), "support" if level else "fixture"))
        rect = (max(low[0], surface[0]), max(low[1], surface[1]), min(high[0], surface[2]), min(high[1], surface[3]))
        if not level and high[2] > height + .003 and low[2] < height + .20 and rect[2] - rect[0] > .002 and rect[3] - rect[1] > .002:
            obstacles.append((tuple(round(float(v), 9) for v in rect), round(float(high[2] - height), 9)))
    objects, fixed, colours = [], [], set()
    for item, _, half, rests in cell["placed"]:
        at = place(item["position"])
        radius = float(max(half[:2]) if item["shape"] != "box" else math.hypot(*half[:2]))
        reach = rests and inside(at, surface, radius + .012) and not any(touches(at, r, radius * .7) for r, _ in obstacles)
        rgba = list(item["rgba"])
        while tuple(round(v * 255) for v in rgba[:3]) in colours:      # the camera tells known objects apart by exact colour
            rgba[2] = round(rgba[2] * 255 + (1 if rgba[2] < .5 else -1)) / 255
        colours.add(tuple(round(v * 255) for v in rgba[:3]))
        made = SizedObject(item["label"], at[:2], item["shape"], radius, float(half[2]) if reach else at[2], item["massKg"], tuple(rgba),
                           dimensions=tuple(item["dimensions"]), quaternion=_turned(cell["turn"], item["quaternion"]), inertia=tuple(item["inertia"]),
                           friction=tuple(item["friction"]), ident=item["id"], asset=item["assetId"], estimates=tuple(item["estimates"]))
        (objects if reach else fixed).append(made)
    if not objects:
        return None
    # A new start may shift every object by this much. It must not push one into its neighbour.
    gaps = [math.dist(a.xy, b.xy) - a.radius - b.radius for i, a in enumerate(objects) for b in objects[i + 1:]]
    gaps += [2 * (math.hypot(*(max(r[k] - a.xy[k], a.xy[k] - r[k + 2], 0) for k in range(2))) - a.radius) for a in objects for r, _ in obstacles]
    jitter = round(max(.002, min([.010, *(g / 4 for g in gaps)])), 4)
    tallest = max(2 * o.half_height for o in objects)
    start = .035 if tallest <= .07 else round(min(.15, tallest + .045), 6)      # above things that it would knock over on its way across
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = cell["spin"], -shift
    return ScanRoom(record["id"] or "room", surface, height, .5, tuple(objects), tuple(obstacles), (), jitter, statics=tuple(statics), fixed=tuple(fixed),
                    digest=record["digest"], revision=record["revision"], title=record["name"], cell=tuple(float(v) for v in matrix.T.ravel().round(12)), start=start)


class Backdrop:
    """The measured scan behind the work area, without the splats of the things that were replaced."""

    def __init__(self, record, room, scan):
        points = rooms.room_points(record, scan)
        keep = scan.opacity >= .1
        for item in record["objects"]:
            if item["replaces"]:
                low, high = rooms.site_box(item["replaces"], .015)
                keep &= ~((points > low) & (points < high)).all(axis=1)
        cell = np.array(room.cell).reshape(4, 4).T
        points = points @ cell[:3, :3].T + cell[:3, 3]
        keep &= (np.abs(points[:, :2]) < 4.5).all(axis=1)
        self.points, self.colours, self.opacity = points[keep], scan.colours[keep].astype(np.float32), scan.opacity[keep]
        self.radii = scan.radii[keep] * record["calibration"]["scale"]
        self.palette = np.array(list(room.palette.values()), np.uint8)
        self.info = dict(status="room_scan", registered_kitchen=False, fallback=False, sample_free=False, scan_file=record["source"]["fileName"],
                         expected_sha256=record["source"]["sha256"], actual_sha256=scan.sha256, expected_bytes=None, actual_bytes=None, reason=None)

    def __call__(self, *, eye, right, down, forward, width, height, fx, fy, cx, cy, **_):
        colour, depth = raster(self.points, self.radii, self.colours, self.opacity, eye=eye, right=right, down=down, forward=forward,
                               width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)
        rgb = (np.clip(colour, 0, 1) * 255 + .5).astype(np.uint8)
        for known in self.palette:                  # a wall that happens to have an object's colour is not that object
            same = (rgb == known).all(axis=-1)
            rgb[same, 2] ^= 1
        return rgb, depth


def solids(room):
    """For a browser: the shapes the robot can touch, of the things that are not one plain shape. Rows of corners in metres, about the object's centre."""
    found = {}
    for o in (*room.objects, *room.fixed):
        slices = room_shapes.solid_slices(o.solid)
        if slices:
            found[o.ident] = [corners.round(5).tolist() for corners in slices]
    return found


def scan_view(record, room):
    """What a browser needs to draw the scan in the work area's frame: one matrix, and the places where the originals are hidden."""
    cell = np.array(room.cell).reshape(4, 4).T
    matrix = cell @ np.array(record["calibration"]["matrix"]).reshape(4, 4).T
    turn = math.atan2(cell[1, 0], cell[0, 0])
    sites = []
    for item in record["objects"]:
        if item["replaces"]:
            low, high = rooms.site_box(item["replaces"], .010)
            sites.append(dict(position=(cell @ [*((low + high) / 2), 1])[:3].tolist(), size=(high - low).tolist(), quaternion=list(_turned(turn, (1, 0, 0, 0)))))
    return dict(matrix=matrix.T.ravel().tolist(), sites=sites, format=record["source"]["format"], fileName=record["source"]["fileName"])


def registration(room):
    """Where the robot's camera is in the room, and how well the scan and the solid shapes agree in what it sees."""
    import mujoco as mj
    from .discovery_physics import build
    from .vision_camera import FAR, HeadCamera, calibration
    model = build(room)
    data = mj.MjData(model)
    x0, y0, x1, y1 = room.surface
    data.joint("base_x").qpos[0], data.joint("base_y").qpos[0] = x1 + .42, (y0 + y1) / 2
    mj.mj_forward(model, data)
    camera = HeadCamera(model)
    turn = data.xmat[camera.mount].reshape(3, 3)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = turn @ camera.pose[:3, :3], data.xpos[camera.mount] + turn @ camera.pose[:3, 3]
    in_room = np.linalg.inv(np.array(room.cell).reshape(4, 4).T) @ pose
    result = dict(status="unchecked", camera="robot head", matrix=in_room.T.ravel().round(9).tolist(), matrixOrder="column-major",
                  intrinsics={k: calibration()[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}, digest=room.digest,
                  medianDepthErrorM=None, p90DepthErrorM=None, pixels=0, reason="No scan file was given.")
    if room.scan is None:
        return result
    for body in room.objects:                       # compare the room itself, not the things put into it
        model.geom("object_" + body.name).rgba[3] = 0
    for name in ("tool_tip", "base_support"):
        model.geom(name).rgba[3] = 0
    solid = HeadCamera(model).capture(data, step=0, phase="registration").depth
    fx, fy, cx, cy, *_ = camera.projection
    _, seen = room.scan(eye=pose[:3, 3], right=pose[:3, 0], down=pose[:3, 1], forward=pose[:3, 2], width=camera.width, height=camera.height, fx=fx, fy=fy, cx=cx, cy=cy)
    both = np.isfinite(seen) & (solid > 0) & (seen < FAR) & (solid < FAR * .99)
    if both.sum() >= 200:
        error = np.abs(seen - solid)[both]
        median = float(np.median(error))
        result.update(status="misaligned" if median > MISALIGNED_M else "uneven" if median > UNEVEN_M else "registered", medianDepthErrorM=median,
                      p90DepthErrorM=float(np.percentile(error, 90)), pixels=int(both.sum()), reason=None)
    else:
        result.update(pixels=int(both.sum()), reason="The robot's camera sees too little of the scan to compare.")
    return result


def pushed(room, name, metres, direction):
    item = next(o for o in room.objects if o.name == name)
    dx, dy = DIRECTIONS[direction]
    return round(item.xy[0] + dx * metres, 6), round(item.xy[1] + dy * metres, 6)


def _tool_fits(room, o, step, metres):
    """Whether the push tool finds room for its whole way: over to its start behind the object, down, and along the push.

    The learner starts `standoff` behind the object, measured from the size the camera sees, not close behind it (`vision_policy.proposals`)."""
    turn = rooms.rotation(o.quaternion)
    turned = np.array([2 * o.radius, 2 * o.radius, 2 * o.half_height]) if not o.dimensions else (
        np.linalg.norm(turn * o.dimensions, axis=1) if o.shape == "cylinder" else np.abs(turn) @ o.dimensions)
    x0, y0, x1, y1 = workspace(room)
    standoff = max(.069, 2.2 * max(turned[:2]))
    start = np.clip(np.subtract(o.xy, np.multiply(step, standoff)), (x0, y0), (x1, y1))
    home = room.surface[2] + .09, (room.surface[1] + room.surface[3]) / 2
    travel = min(turned[2] / 2 + max(.075, 2.5 * turned[2]), .15) - TOOL     # lowest point of the tool above the surface on its way over
    end = np.add(o.xy, np.multiply(step, metres))
    for rect, height in room.obstacles:       # a touch of these fails the push; a touch of a neighbour does not
        for a, b, low in ((home, start, travel), (start, end, 0.)):
            if height > low and any(touches(np.add(a, np.multiply(np.subtract(b, a), t)), rect, TOOL + .005) for t in np.linspace(0, 1, 40)):
                return False
    return True


def examples(room, limit=4, distances=(.10, .08), every=False):
    """Requests that fit: the target is reachable, on the surface, and nothing stands in between. One distance per direction, or ``every`` one."""
    found = []
    for o in room.objects:
        options = []
        # Suggested only for sizes and weights that have been pushed: tin, tea box, candle, notebook and mug.
        if 2 * o.half_height < FLAT or 2 * o.half_height > .105 or not .045 <= 2 * o.radius <= .155 or not .10 <= o.mass <= .22:
            continue
        for direction, step in DIRECTIONS.items():
            for metres in distances:       # on development seeds the learner managed these and often missed longer pushes
                target = pushed(room, o.name, metres, direction)
                try:
                    compile_goals(room, [dict(kind="at", obj=o.name, xy=list(target), tol=.03)])
                except ValueError:
                    continue
                others = [math.dist(p.xy, (o.xy[0] + step[0] * t, o.xy[1] + step[1] * t)) - p.radius - o.radius
                          for p in room.objects if p is not o for t in np.linspace(0, metres, 7)]
                walls = [math.hypot(*(max(r[k] - q[k], q[k] - r[k + 2], 0) for k in range(2))) - o.radius for r, _ in room.obstacles
                         for t in np.linspace(0, metres, 7) for q in [(o.xy[0] + step[0] * t, o.xy[1] + step[1] * t)]]
                # The tool needs room behind the object to start its push.
                behind = (o.xy[0] - step[0] * (o.radius + .05), o.xy[1] - step[1] * (o.radius + .05))
                if min([1., *others, *walls]) > .015 and inside(behind, workspace(room)) and not any(touches(behind, r, .03) for r, _ in room.obstacles) and _tool_fits(room, o, step, metres):
                    options.append((min([.1, *others, *walls]), metres, direction))
                    if not every:
                        break
        options.sort(reverse=True)
        found.append([f"Push the {o.name} {metres * 100:.0f} cm {'to the ' if direction in ('left', 'right') else ''}{direction}" for _, metres, direction in options])
    ordered = [row[i] for i in range(max(map(len, found), default=0)) for row in found if i < len(row)]
    return ordered[:limit]
