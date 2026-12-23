"""Declarative terminal predicates. No predicate specifies a control or action order."""

import math
import json


def at(obj, xy, tol=.032):
    return {"kind": "at", "obj": obj, "xy": list(xy), "tol": tol}


def left_of(a, b, gap):
    return {"kind": "left_of", "a": a, "b": b, "gap": gap}


def separate(a, b, gap):
    a, b = sorted((a, b))
    return {"kind": "separate", "a": a, "b": b, "gap": gap}


def row(objs, axis, spacing):
    return {"kind": "row", "objs": list(objs), "axis": axis, "spacing": spacing}


def in_region(obj, rect):
    return {"kind": "in_region", "obj": obj, "rect": rect if isinstance(rect, str) else list(rect)}


def avoid(region):
    return {"kind": "avoid", "region": region if isinstance(region, str) else list(region)}


def _number(value, lo, hi):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError("invalid goal coordinate or tolerance")
    return float(value)


def _vector(value, count):
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError("invalid goal coordinate count")
    return [_number(x, -10, 10) for x in value]


def inside(xy, rect, margin=0.):
    return all(rect[i] + margin <= xy[i] <= rect[i+2] - margin for i in range(2))


def touches(xy, rect, radius):
    return math.hypot(*(max(rect[i]-xy[i], xy[i]-rect[i+2], 0.) for i in range(2))) <= radius


def _rect(room, value):
    if isinstance(value, str):
        try:
            value = dict(room.regions)[value]
        except KeyError as exc:
            raise ValueError("unknown room region") from exc
    bounds = _vector(value, 4)
    if any(bounds[i] >= bounds[i+2] for i in range(2)) or not inside(bounds[:2], room.surface) or not inside(bounds[2:], room.surface):
        raise ValueError("region must lie on the support surface")
    return bounds


def workspace(room):
    x0, y0, x1, y1 = room.surface
    return x0+.065, y0+.025, x1+.12, y1-.025


def compile_goals(room, goals):
    if not isinstance(goals, (list, tuple)) or not 1 <= len(goals) <= 12:
        raise ValueError("expected 1–12 goal predicates")
    objects = {o.name: o for o in room.objects}
    specs = {
        "at": {"obj", "xy", "tol"}, "left_of": {"a", "b", "gap"},
        "row": {"objs", "axis", "spacing"}, "in_region": {"obj", "rect"}, "avoid": {"region"},
        "separate": {"a", "b", "gap"},
    }
    active, excluded, normalized = set(), [], []
    limits = {}

    def names(values):
        if any(not isinstance(n, str) or n not in objects for n in values) or len(set(values)) != len(values):
            raise ValueError("invalid or repeated object name")
        active.update(values)

    def intersect(name, rect):
        prev = limits.get(name, room.surface)
        rect = [max(prev[0], rect[0]), max(prev[1], rect[1]), min(prev[2], rect[2]), min(prev[3], rect[3])]
        if any(rect[i] > rect[i+2] for i in range(2)):
            raise ValueError("contradictory object goals")
        limits[name] = rect

    for goal in goals:
        if not isinstance(goal, dict) or not isinstance(goal.get("kind"), str) or goal["kind"] not in specs:
            raise ValueError("unknown goal predicate")
        kind = goal["kind"]
        if goal.keys() != specs[kind] | {"kind"}:
            raise ValueError("unexpected or missing goal fields")
        if kind == "at":
            name = goal["obj"]
            names([name])
            xy, tol = _vector(goal["xy"], 2), _number(goal["tol"], .005, .15)
            radius = objects[name].footprint
            if not inside(xy, room.surface, radius):
                raise ValueError("target is off the support surface")
            if not inside(xy, workspace(room)):
                raise ValueError("target is outside the certified tool workspace")
            if any(touches(xy, r, radius) for r, _ in room.obstacles):
                raise ValueError("target is blocked by a fixture")
            intersect(name, [xy[0]-tol, xy[1]-tol, xy[0]+tol, xy[1]+tol])
            normalized.append(at(name, xy, tol))
        elif kind == "in_region":
            name = goal["obj"]
            names([name])
            bounds = _rect(room, goal["rect"])
            r = objects[name].footprint
            intersect(name, [bounds[0]+r, bounds[1]+r, bounds[2]-r, bounds[3]-r])
            normalized.append(in_region(name, bounds))
        elif kind in ("left_of", "separate"):
            a, b = goal["a"], goal["b"]
            names([a, b])
            gap = _number(goal["gap"], .015, 2.)
            dx, dy = (room.surface[i+2]-room.surface[i]-objects[a].footprint-objects[b].footprint
                      for i in range(2))
            if gap > (dx if kind == "left_of" else math.hypot(dx, dy)):
                raise ValueError("separation exceeds the surface")
            normalized.append((left_of if kind == "left_of" else separate)(a, b, gap))
        elif kind == "row":
            objs, axis = goal["objs"], goal["axis"]
            if not isinstance(objs, (tuple, list)) or not 2 <= len(objs) <= len(objects) or axis not in ("x", "y"):
                raise ValueError("invalid row")
            names(objs)
            spacing = _number(goal["spacing"], .02, 1.)
            idx = int(axis == "y")
            if (len(objs)-1)*(spacing-.022) > room.surface[idx+2]-room.surface[idx]:
                raise ValueError("row exceeds the surface")
            normalized.append(row(objs, axis, spacing))
        else:
            bounds = _rect(room, goal["region"])
            excluded.append(bounds)
            normalized.append(avoid(bounds))
    if not active:
        raise ValueError("an object terminal goal is required")
    normalized.sort(key=lambda goal: json.dumps(goal, sort_keys=True))
    return normalized, frozenset(active), tuple(sorted(excluded))


def violations(room, goals, positions):
    radii = {o.name: o.footprint for o in room.objects}
    distances = []
    valid = True
    for g in goals:
        kind = g["kind"]
        if kind == "at":
            d = math.dist(g["xy"], positions[g["obj"]][:2])
            distances.append(d)
            valid &= d <= g["tol"]
        elif kind in ("left_of", "separate"):
            a, b = positions[g["a"]], positions[g["b"]]
            delta = b[0]-a[0] if kind == "left_of" else math.dist(a[:2], b[:2])
            d = max(0., g["gap"] - delta)
            distances.append(d)
            valid &= d <= 1e-9
        elif kind == "row":
            i = int(g["axis"] == "y")
            ps = [positions[n] for n in g["objs"]]
            for a, b in zip(ps, ps[1:]):
                axial, cross = abs(b[i]-a[i]-g["spacing"]), abs(b[1-i]-a[1-i])
                distances.extend((axial, cross))
                valid &= max(axial, cross) <= .022
        elif kind == "in_region":
            obj, rect = g["obj"], g["rect"]
            p, r = positions[obj], radii[obj]
            d = math.hypot(*(max(rect[i]+r-p[i], p[i]-rect[i+2]+r, 0.) for i in range(2)))
            distances.append(d)
            valid &= d <= 1e-9
    return bool(valid), math.fsum(distances)
