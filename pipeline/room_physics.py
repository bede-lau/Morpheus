"""Compile a calibrated room in MuJoCo and decide whether a robot may train in it."""
from __future__ import annotations

import math
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from . import calibrated_room as rooms, room_shapes

PENETRATION_M, GAP_M, MOVED_M, TIPPED_DEG, SETTLE_S = .002, .003, .010, 5., 2.
SIDES = 48


def _text(values):
    return " ".join(format(float(v), ".12g") for v in values)


def prism(dimensions):
    """Corners of an upright elliptic prism. Its outermost points lie on the axes, so both diameters are exact."""
    x, y, z = np.array(dimensions) / 2
    turn = np.arange(SIDES) * 2 * np.pi / SIDES
    ring = np.stack([x * np.cos(turn), y * np.sin(turn)], -1)
    return np.concatenate([np.column_stack([ring, np.full(SIDES, side)]) for side in (-z, z)])


def object_geom(assets, name, item):
    """MJCF attributes for the collision shape of an object, about its own centre."""
    x, y, z = (v / 2 for v in item["dimensions"])
    if item["shape"] == "cylinder" and abs(x - y) > 1e-6:
        ET.SubElement(assets, "mesh", name=name, vertex=_text(prism(item["dimensions"]).ravel()))
        shape = dict(type="mesh", mesh=name)
    elif item["shape"] == "cylinder":
        shape = dict(type="cylinder", size=_text((x, z)))
    else:
        shape = dict(type=item["shape"], size=_text((x, y, z)))
    return dict(shape, name=name, friction=_text(item["friction"]), rgba=_text(item["rgba"]), condim="4")


def part_names(name, item):
    """Names of the collision shapes of one object: its own, then one more per further slice."""
    return [name, *(f"{name}/{i}" for i in range(1, len(room_shapes.solid_slices(item) or [None])))]


def object_geoms(assets, name, item, names=None):
    """MJCF attributes for all collision shapes of an object, about its own centre. One, or a row of slices for a thing with a handle."""
    slices = room_shapes.solid_slices(item)
    if not slices:
        return [object_geom(assets, name, item)]
    geoms = []
    for part, corners in zip(names or part_names(name, item), slices):
        ET.SubElement(assets, "mesh", name=part, vertex=_text(corners.ravel()))
        geoms.append(dict(type="mesh", mesh=part, name=part, friction=_text(item["friction"]), rgba=_text(item["rgba"]), condim="4"))
    return geoms


def solid_triangles(model, geoms):
    """The surface of these mesh shapes as MuJoCo compiled them, about the centre of their body."""
    out = []
    for g in geoms:
        mesh = model.mesh(int(model.geom_dataid[g]))
        points = model.mesh_vert[mesh.vertadr[0]:][:mesh.vertnum[0]] @ rooms.rotation(model.geom_quat[g]).T + model.geom_pos[g]
        out.append(points[model.mesh_face[mesh.faceadr[0]:][:mesh.facenum[0]]])
    return np.concatenate(out)


def share_grip(root):
    """Let both materials count wherever a measured object touches something: the grip of a contact is the geometric mean of the two.

    MuJoCo alone takes the higher one, so a table's default would hide the grip saved for the object. The rule is the same for the table, the push tool,
    the fingers and other objects. Everything else about a contact stays as MuJoCo would mix it."""
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    names = [model.geom(g).name for g in range(model.ngeom)]
    objects = [g for g, name in enumerate(names) if name.startswith(("object_", "prop_", "env_object_"))]
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for n, a in enumerate(objects):
        for b in range(model.ngeom):
            touching = model.geom_contype[a] & model.geom_conaffinity[b] or model.geom_contype[b] & model.geom_conaffinity[a]
            still = not model.body_weldid[model.geom_bodyid[a]] and not model.body_weldid[model.geom_bodyid[b]]
            if b in objects[:n + 1] or not touching or still or model.geom_bodyid[a] == model.geom_bodyid[b]:
                continue
            if not names[b]:
                raise ValueError("A shape that objects can touch has no name.")
            slide, spin, roll = np.sqrt(model.geom_friction[a] * model.geom_friction[b])
            ET.SubElement(contact, "pair", geom1=names[a], geom2=names[b], friction=_text((slide, slide, spin, roll, roll)),
                          condim=str(max(model.geom_condim[a], model.geom_condim[b])),
                          solref=_text((model.geom_solref[a] + model.geom_solref[b]) / 2), solimp=_text((model.geom_solimp[a] + model.geom_solimp[b]) / 2))


def least_rolling(root, metres):
    """Raise the rolling friction of every shape to at least this. A higher value that the room lists stays; the saved room is not changed."""
    for geom in root.iter("geom"):
        values = [float(v) for v in geom.get("friction", "").split()]
        if len(values) == 3 and values[2] < metres:
            geom.set("friction", _text((*values[:2], metres)))


def add_static(world, collider):
    ET.SubElement(world, "geom", name="env_" + collider["id"], type="box", pos=_text(collider["position"]), size=_text(v / 2 for v in collider["size"]),
                  quat=_text(collider["quaternion"]), friction=_text(collider.get("friction", [.8, .005, .0001])), rgba=".62 .64 .66 1")


def scene_xml(record, extra=None):
    root = ET.Element("mujoco", model="calibrated-room")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81", integrator="implicitfast")
    assets, world, actuators = (ET.SubElement(root, k) for k in ("asset", "worldbody", "actuator"))
    for collider in record["statics"]:
        add_static(world, collider)
    for item in record["objects"]:
        if item["shape"] is None:
            continue
        name = "object_" + item["id"]
        body = ET.SubElement(world, "body", name=name, pos=_text(item["position"]), quat=_text(item["quaternion"]))
        if item["movable"]:
            ET.SubElement(body, "freejoint", name=name)
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(item["massKg"]), diaginertia=_text(item["inertia"]))
        for geom in object_geoms(assets, name, item):
            ET.SubElement(body, "geom", geom)
    if extra:
        extra(world, actuators)
    share_grip(root)
    return ET.tostring(root, encoding="unicode")


def compile_scene(record, extra=None):
    try:
        return mj.MjModel.from_xml_string(scene_xml(record, extra))
    except ValueError as exc:
        raise ValueError(f"MuJoCo could not build this room: {exc}") from None


def collider_dimensions(model, ident):
    """Full x, y, z size of the compiled collision shape along the object's own axes."""
    geom = model.geom(ident if ident.startswith("object_") else "object_" + ident)
    kind, size = int(geom.type[0]), geom.size
    if kind == mj.mjtGeom.mjGEOM_MESH:
        return np.ptp(solid_triangles(model, _parts(model, ident)).reshape(-1, 3), axis=0)
    return 2 * (np.array([size[0], size[0], size[1]]) if kind == mj.mjtGeom.mjGEOM_CYLINDER else np.array(size))


def _problem(code, message, fix, item=None, **more):
    return dict(code=code, message=message, fix=fix, **({"object": item["id"]} if item else {}), **more)


def _name(model, geom, record):
    name = model.geom(geom).name.split("/")[0]
    if name.startswith("object_"):
        return next(o["label"] for o in record["objects"] if "object_" + o["id"] == name)
    return next((s.get("name") or s["id"] for s in record["statics"] if "env_" + s["id"] == name), name)


def _parts(model, ident):
    """Every collision shape of an object of a room."""
    body = model.geom(ident if ident.startswith("object_") else "object_" + ident).bodyid[0]
    return list(range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]))


def _placement(record, model, data, measurements):
    problems = []
    geoms = {o["id"]: _parts(model, o["id"]) for o in record["objects"] if o["shape"]}
    statics = [g for g in range(model.ngeom) if model.geom(g).name.startswith("env_")]
    line = np.zeros(6)
    for n, item in enumerate(o for o in record["objects"] if o["shape"]):
        mine, half = geoms[item["id"]], float(np.linalg.norm(item["dimensions"])) / 2
        later = [g for o in [o for o in record["objects"] if o["shape"]][n + 1:] for g in geoms[o["id"]]]
        others = [g for o in record["objects"] if o["shape"] and o is not item for g in geoms[o["id"]]]
        reach = {g: min(mj.mj_geomDistance(model, data, part, g, .05, line) for part in mine) for g in statics + others}
        deepest = min(((d, g) for g, d in reach.items() if g in statics or g in later), default=(1, -1))
        if deepest[0] < -PENETRATION_M:
            deep, other = -deepest[0] * 1000, _name(model, deepest[1], record)
            under = data.geom_xpos[deepest[1]][2] < item["position"][2]
            problems.append(_problem("penetration", f"The {item['label']} is {deep:.0f} mm inside “{other}”.",
                                     f"Raise it by {deep:.0f} mm, or let it rest on the surface." if under else "Move it or make it smaller.", item,
                                     **({"action": "rest"} if under else {})))
        elif item["movable"] and min(reach.values(), default=1) > GAP_M:
            hit = np.zeros(1, np.int32)
            below = item["position"][2] - rooms.half_extents(item)[2]
            drop = mj.mj_ray(model, data, np.array(item["position"]), np.array([0., 0, -1]), None, 1, model.geom_bodyid[mine[0]], hit)
            gap = drop - (item["position"][2] - below)
            text = f"The {item['label']} floats {gap * 1000:.0f} mm above “{_name(model, int(hit[0]), record)}”." if drop >= 0 else f"There is nothing solid under the {item['label']}."
            problems.append(_problem("unsupported", text, "Let it rest on the surface." if drop >= 0 else "Move it onto a surface, or add the missing shape in the Room builder.",
                                     item, **({"action": "rest"} if drop >= 0 else {})))
        measurements.setdefault("clearanceM", {})[item["id"]] = min(reach.values(), default=None)
    return problems


def _stability(record, model, data, skip, measurements):
    problems = []
    start = data.xpos.copy(), data.xmat.copy()
    for _ in range(round(SETTLE_S / model.opt.timestep)):
        mj.mj_step(model, data)
    broken = bool(data.warning.number.any()) or not np.isfinite(data.qpos).all()
    for item in record["objects"]:
        if not item["movable"] or not item["shape"]:
            continue
        body = model.body("object_" + item["id"]).id
        moved = float(np.linalg.norm(data.xpos[body] - start[0][body])) if not broken else math.inf
        upright = np.clip(start[1][body].reshape(3, 3)[:, 2] @ data.xmat[body].reshape(3, 3)[:, 2], -1, 1) if not broken else -1
        tipped = math.degrees(math.acos(upright))
        measurements.setdefault("settledM", {})[item["id"]] = moved if math.isfinite(moved) else None
        if item["id"] not in skip and (moved > MOVED_M or tipped > TIPPED_DEG):
            what = "falls over" if tipped > TIPPED_DEG else f"slides {moved * 1000:.0f} mm"
            problems.append(_problem("unstable", f"Left alone, the {item['label']} {what} within {SETTLE_S:.0f} seconds.", "Put more of it on the surface, away from the edge.", item))
    return problems


def check(record, scan=None, expected_digest=None):
    """Every reason not to train in this room. Runs all checks it can, so one visit shows everything there is to fix."""
    measurements, problems = {}, []
    digest = rooms.revision_digest(record)
    if record["digest"] != digest or expected_digest not in (None, digest):
        problems.append(_problem("stale_revision", "The room was changed after this version was chosen.", "Open the room again and use its newest version."))
    problems += rooms.calibration_problems(record, None if scan is None else scan.sha256)
    statics = record["statics"]
    if not statics:
        problems.append(_problem("missing_collision", "Nothing in this room is solid yet.", "Generate and check the shapes in the Room builder."))
    elif not any(s.get("role") == "floor" for s in statics):
        problems.append(_problem("missing_collision", "The room has no solid floor.", "Add a floor shape in the Room builder."))
    if statics and not record["environment"]["reviewed"]:
        problems.append(_problem("unreviewed", "Nobody has checked the room's solid shapes yet.", "Look through them in the Room builder and confirm."))
    for item in record["objects"]:
        if item["shape"] is None:
            problems.append(_problem("missing_collision", f"The {item['label']} has no solid shape, so a robot would pass through it.", "Choose box, cylinder or ellipsoid for it.", item))
        if not item["reviewed"]:
            problems.append(_problem("unreviewed", f"The weight and grip of the {item['label']} are estimates nobody has checked.", "Correct them if you can, then confirm.", item))
        if item["replaces"]:
            for collider in statics:
                if collider.get("role") != "floor" and rooms.blocks_site(collider, item["replaces"]):
                    problems.append(_problem("leftover_collider", f"“{collider.get('name') or collider['id']}” still fills the place where the {item['label']} was.",
                                             "Save the room again, or lower that shape in the Room builder.", item))
    for door in record.get("doors", ()):
        if not door["reviewed"]:
            problems.append(_problem("unreviewed", f"The weight and hinge of the {door['label']} are estimates nobody has checked.", "Correct them if you can, then confirm.", door))
    try:
        model = compile_scene(record)
    except ValueError as exc:
        problems.append(_problem("missing_collision", str(exc), "Check the sizes of the objects."))
        model = None
    if model is not None and (statics or record["objects"]):
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        for item in record["objects"]:
            if item["shape"]:
                error = float(np.abs(collider_dimensions(model, item["id"]) - item["dimensions"]).max())
                measurements.setdefault("dimensionErrorM", {})[item["id"]] = error
                if error > rooms.DIMENSION_TOLERANCE_M:
                    problems.append(_problem("missing_collision", f"The solid shape of the {item['label']} is {error * 1000:.1f} mm off its size.", "Choose another shape.", item))
        placed = _placement(record, model, data, measurements)
        problems += placed
        # A floating or overlapping object always moves; one message about it is enough.
        problems += _stability(record, model, data, {p["object"] for p in placed}, measurements)
    return dict(ready=not problems, digest=digest, problems=problems, warnings=_warnings(record), measurements=measurements)


def _warnings(record):
    warnings = []
    for item in record["objects"]:
        if item["estimates"]:
            words = dict(massKg="weight", inertia="balance", friction="grip", shape="solid shape", dimensions="size")
            warnings.append(f"{item['label'].capitalize()}: {', '.join(words[e] for e in item['estimates'])} estimated, not measured.")
    fit = record["calibration"]
    if fit["status"] == "measured" and fit["references"]:
        turn = np.array(fit["base"]).reshape(4, 4).T[:3, :3]
        rise = [abs((turn @ np.subtract(r["b"], r["a"]))[2]) / math.dist(r["a"], r["b"]) for r in fit["references"] + ([fit["check"]] if fit["check"] else [])]
        if max(rise) < .7:
            warnings.append("No height was measured. A height, such as a door, would also confirm the vertical size.")
    return warnings


def rest(record, ident):
    """Put an object down exactly on whatever solid is under its centre."""
    item = next((o for o in record["objects"] if o["id"] == ident), None)
    if item is None:
        raise ValueError("That object is not in this room.")
    model = compile_scene(dict(record, objects=[o for o in record["objects"] if o is not item]))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    half = float(rooms.half_extents(item)[2])
    hit = np.zeros(1, np.int32)
    # Start above the object, or above a surface it has sunk into, but below anything overhead.
    top = item["position"][2] + half
    down = mj.mj_ray(model, data, np.array([*item["position"][:2], top + .001]), np.array([0., 0, -1]), None, 1, -1, hit)
    if down < 0:
        raise ValueError(f"There is nothing solid under the {item['label']}.")
    height = top + .001 - down + half
    objects = [dict(o, position=[*o["position"][:2], round(height, 9)]) if o["id"] == ident else o for o in record["objects"]]
    return rooms.update(record, objects=objects)


def probe(record, ident, *, miss, radius=.010, speed=.15):
    """Move a small ball at an object, or once around and over it without touching it, and report everything it met."""
    item = next(o for o in record["objects"] if o["id"] == ident)
    half, centre = rooms.half_extents(item), np.array(item["position"])
    low = centre[2] - half[2]
    height = low + max(radius + .003, min(half[2], .04))
    if miss:
        x, y = half[:2] + radius + .015
        ring = [(-x, -y), (x, -y), (x, y), (-x, y), (-x, -y)]
        over = centre[2] + half[2] + radius + .015
        path = [np.array([*(centre[:2] + p), height]) for p in ring] + [np.array([*(centre[:2] + ring[0]), over]), np.array([*(centre[:2] + (x, y)), over])]
    else:
        path = None

    def ball(world, actuators):
        body = ET.SubElement(world, "body", name="probe", gravcomp="1")
        for axis, way in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")):
            ET.SubElement(body, "joint", name="probe_" + axis, type="slide", axis=way, damping="6")
            ET.SubElement(actuators, "position", joint="probe_" + axis, kp="900", kv="30", forcerange="-20 20")
        ET.SubElement(body, "geom", name="probe", type="sphere", size=str(radius), mass=".1")

    model = compile_scene(record, ball)
    joints = [model.joint("probe_" + a).qposadr[0] for a in "xyz"]
    controls = np.arange(3)
    tip, body = model.geom("probe").id, model.body("object_" + ident).id
    mine = _parts(model, ident)
    if path is None:
        data, line = mj.MjData(model), np.zeros(6)
        best = None
        for way in np.array([(0, -1), (1, 0), (-1, 0), (0, 1)], float):
            start = np.array([*(centre[:2] - way * (half[:2] @ np.abs(way) + radius + .03)), height])
            stop = np.array([*(centre[:2] + way * .04), height])
            room_left = 1.
            for t in np.linspace(0, 1, 9):
                data.qpos[joints] = start + (stop - start) * t
                mj.mj_forward(model, data)
                room_left = min(room_left, *(mj.mj_geomDistance(model, data, tip, g, .2, line) for g in range(model.ngeom) if g not in (tip, *mine)))
            if best is None or room_left > best[0] + 1e-9:
                best = room_left, [start, stop]
        path = best[1]
    data = mj.MjData(model)
    data.qpos[joints] = data.ctrl[controls] = path[0]
    mj.mj_forward(model, data)
    origin = data.xpos[body].copy()
    contacts, touched, force, worst = 0, set(), np.zeros(6), 0.
    for start, stop in zip(path, path[1:]):
        steps = max(1, round(float(np.linalg.norm(stop - start)) / speed / model.opt.timestep))
        for k in range(steps):
            data.ctrl[controls] = start + (stop - start) * (k + 1) / steps
            mj.mj_step(model, data)
            for i, contact in enumerate(data.contact[:data.ncon]):
                if tip in (contact.geom1, contact.geom2):
                    other = contact.geom2 if contact.geom1 == tip else contact.geom1
                    mj.mj_contactForce(model, data, i, force)
                    worst = max(worst, abs(float(force[0])))
                    contacts += other in mine
                    if other not in mine:
                        touched.add(model.geom(int(other)).name)
    return dict(contacts=int(contacts), touched=sorted(touched), objectMovedM=float(np.linalg.norm(data.xpos[body] - origin)), peakForceN=worst,
                travelledM=float(sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:]))), steps=int(round(data.time / model.opt.timestep)))
