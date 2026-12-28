"""One saved record for a scanned room: how it was measured, what is solid, and which objects were put in.

Metres, kilograms, right-handed, Z up, quaternions w x y z, full sizes, column-major matrices. A record is plain JSON. Its `digest`
names the content, so a run can say exactly which room it used. Nothing here needs MuJoCo; see room_physics for that.
"""
from __future__ import annotations

import copy
from hashlib import sha256
import json
import math
import re

import numpy as np

from .export import ManifestError, validate_manifest

KIND, VERSION = "calibrated-room", 1
UP = {"x": (1, 0, 0), "-x": (-1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, 1), "-z": (0, 0, -1)}
SHAPES = ("box", "cylinder", "ellipsoid")
# Declared before any demonstration was run. Every size or distance is in metres.
FIT_TOLERANCE_M, FIT_TOLERANCE_RELATIVE = .020, .015
CHECK_TOLERANCE_M, CHECK_TOLERANCE_RELATIVE = .015, .010
SCALE_UNCERTAINTY_LIMIT = .02
DIMENSION_TOLERANCE_M = .001
MIN_DISTANCE_M = .20
SITE_MARGIN, SITE_RISE, THIN = .010, .010, .010
SEAT_RING = .10
EVIDENCE_POINTS = 6
NOT_CONTENT = {"id", "name", "revision", "parentDigest", "savedAt", "digest", "cameraRegistration"}
# Whole-object densities in kg/m³ of the bounding shape. Guesses, and always listed as estimates.
DENSITY = {"mug": 450, "cup": 120, "bowl": 370, "plate": 300, "book": 700, "vase": 500, "candle": 850}
FRICTION = [.6, .005, .0001]


def number(value, what, low=-math.inf, high=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a number.")
    if not low <= value <= high:
        raise ValueError(f"{what} must be between {low:g} and {high:g}.")
    return float(value)


def vector(value, n, what, low=-math.inf, high=math.inf):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"{what} needs {n} numbers.")
    return [number(v, what, low, high) for v in value]


def unit_quaternion(value, what):
    q = vector(value, 4, what)
    length = math.hypot(*q)
    if length < 1e-9:
        raise ValueError(f"{what} cannot be zero.")
    return q if abs(length - 1) < 1e-12 else [v / length for v in q]


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _canonical(value):
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    value = round(float(value), 9)
    return int(value) if value == int(value) else value


def content_digest(value):
    return sha256(json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def revision_digest(record):
    return content_digest({k: v for k, v in record.items() if k not in NOT_CONTENT})


# --- the metric fit ---------------------------------------------------------------------------------------------------

def _distance(entry, what):
    if not isinstance(entry, dict):
        raise ValueError(f"{what} needs two points and a real distance.")
    name = entry.get("name") or what
    if not isinstance(name, str) or len(name) > 80:
        raise ValueError(f"{what} needs a short name.")
    result = dict(name=name, a=vector(entry.get("a"), 3, name), b=vector(entry.get("b"), 3, name),
                  metres=number(entry.get("metres"), f"The real distance of “{name}”", MIN_DISTANCE_M, 100),
                  sigmaM=number(entry.get("sigmaM", .005), f"The tape error of “{name}”", .0005, .1))
    if math.dist(result["a"], result["b"]) < 1e-9:
        raise ValueError(f"“{name}” needs two different points.")
    return result


def _same(one, two):
    slack = .05 * math.dist(one["a"], one["b"])
    return any(math.dist(one["a"], a) <= slack and math.dist(one["b"], b) <= slack for a, b in ((two["a"], two["b"]), (two["b"], two["a"])))


def _allowed(metres, floor, relative):
    return max(floor, relative * metres)


def calibrate(source, *, base, references=(), check=None):
    """Least-squares scale from two or more tape distances. The check distance is only compared, never fitted."""
    base = vector(base, 16, "The levelling transform")
    matrix = np.array(base).reshape(4, 4).T
    turn = matrix[:3, :3]
    if not np.allclose(turn @ turn.T, np.eye(3), atol=1e-6) or np.linalg.det(turn) < 0 or not np.allclose(matrix[3], (0, 0, 0, 1), atol=1e-9):
        raise ValueError("The levelling transform may only turn and move the scan. Scale comes from measured distances.")
    if (turn @ np.array(UP[source["axes"]["up"]], float))[2] < math.cos(math.radians(15)):
        raise ValueError("The levelling transform does not turn the chosen up axis upwards.")
    references = [_distance(r, f"Measurement {i + 1}") for i, r in enumerate(references or [])]
    check = None if check is None else _distance(check, "Check distance")
    for i, one in enumerate(references):
        for two in references[i + 1:] + ([check] if check else []):
            if _same(one, two):
                raise ValueError(f"“{one['name']}” and “{two['name']}” are the same distance. Measure something else.")
    result = dict(status="unknown", base=base, references=references, check=check)
    result["inputsDigest"] = content_digest(dict(sha256=source["sha256"], axes=source["axes"], base=base, references=references, check=check))
    if len(references) < 2:
        return result
    raw = np.array([math.dist(r["a"], r["b"]) for r in references])
    real = np.array([r["metres"] for r in references])
    weight = np.array([r["sigmaM"] for r in references]) ** -2.
    information = float((weight * raw * raw).sum())
    scale = float((weight * raw * real).sum() / information)
    errors = real - scale * raw
    spread = float((weight * errors * errors).sum() / (len(raw) - 1))
    relative = math.sqrt(max(1., spread) / information) / scale         # never better than the tape itself
    placed = matrix.copy()
    placed[:3] *= scale
    result.update(status="measured", scale=scale, matrix=placed.T.ravel().tolist(), matrixOrder="column-major",
                  residual=dict(rmsM=float(np.sqrt((errors ** 2).mean())), maxM=float(np.abs(errors).max()), perReferenceM=errors.tolist()),
                  uncertainty=dict(scaleRelative=relative, perMetreM=relative), checkResult=None)
    if check:
        predicted = scale * math.dist(check["a"], check["b"])
        error, allowed = predicted - check["metres"], _allowed(check["metres"], CHECK_TOLERANCE_M, CHECK_TOLERANCE_RELATIVE)
        result["checkResult"] = dict(measuredM=check["metres"], predictedM=predicted, errorM=error, toleranceM=allowed, passed=abs(error) <= allowed)
    return result


def calibration_problems(record, scan_sha256=None):
    fit, source = record["calibration"], record["source"]
    stale = lambda why, fix: dict(code="stale_transform", message=why, fix=fix)
    problems = []
    try:
        fresh = calibrate(source, base=fit["base"], references=fit["references"], check=fit["check"])
    except (KeyError, TypeError, ValueError):
        fresh = None
    if scan_sha256 is not None and scan_sha256 != source["sha256"]:
        problems.append(stale("The scan file is not the one that was measured.", "Open the right scan, or measure this one."))
    if fresh is None or content_digest(fresh) != content_digest(fit):
        problems.append(stale("The saved scale no longer follows from the measured distances.", "Measure the room again in the Room builder."))
        return problems
    if fit["status"] != "measured":
        problems.append(dict(code="unknown_scale", message="Nobody has measured this room, so its real size is unknown.",
                             fix="In the Room builder, measure two things you know and one more to check."))
        return problems
    for reference, error in zip(fit["references"], fit["residual"]["perReferenceM"]):
        if abs(error) > _allowed(reference["metres"], FIT_TOLERANCE_M, FIT_TOLERANCE_RELATIVE):
            problems.append(dict(code="poor_fit", message=f"“{reference['name']}” is {abs(error) * 1000:.0f} mm off the other measurements.",
                                 fix="Measure it again, and click exactly on its two ends."))
    if fit["uncertainty"]["scaleRelative"] > SCALE_UNCERTAINTY_LIMIT:
        problems.append(dict(code="poor_fit", message=f"The scale could be wrong by {fit['uncertainty']['scaleRelative'] * 100:.1f} %.", fix="Measure longer distances."))
    check = fit["checkResult"]
    if check is None:
        problems.append(dict(code="check_missing", message="No separate distance has confirmed the scale.", fix="Measure one more thing in the Room builder."))
    elif not check["passed"]:
        problems.append(dict(code="check_failed", message=f"“{fit['check']['name']}” should be {check['measuredM']:.3f} m but comes out at {check['predictedM']:.3f} m. "
                             f"At most {check['toleranceM'] * 1000:.0f} mm of difference is allowed.", fix="Check that distance with a tape, then measure the room again."))
    current = fit["inputsDigest"]
    if any(b != current for b in [record["environment"].get("calibrationDigest"), *(o.get("calibrationDigest") for o in (*record["objects"], *record.get("doors", ())))]):
        problems.append(stale("The room was measured again after its shapes or objects were placed.", "Check the shapes and objects at the new size, then save them again."))
    return problems


# --- objects ----------------------------------------------------------------------------------------------------------

def estimated_inertia(shape, mass, dimensions):
    x, y, z = (v / 2 for v in dimensions)
    if shape == "ellipsoid":
        factors = (y * y + z * z) / 5, (x * x + z * z) / 5, (x * x + y * y) / 5
    elif shape == "cylinder":
        factors = y * y / 4 + z * z / 3, x * x / 4 + z * z / 3, (x * x + y * y) / 4
    else:
        factors = (y * y + z * z) / 3, (x * x + z * z) / 3, (x * x + y * y) / 3
    return [mass * f for f in factors]


def estimated_mass(shape, dimensions, category=None):
    fill = {"cylinder": math.pi / 4, "ellipsoid": math.pi / 6}.get(shape, 1.)
    return round(min(200., max(.005, DENSITY.get(category, 400) * fill * math.prod(dimensions))), 3)


def half_extents(item):
    """Half the room-aligned box around an object."""
    return np.abs(rotation(item["quaternion"])) @ (np.array(item["dimensions"]) / 2)


def _object(item, calibration_digest):
    if not isinstance(item, dict):
        raise ValueError("Every object needs its size and place.")
    ident, label = item.get("id"), item.get("label")
    if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", ident):
        raise ValueError("Every object needs an id of letters, digits, _ or -.")
    if not isinstance(label, str) or not re.fullmatch(r"[a-z][a-z -]{0,30}[a-z]", label):
        raise ValueError("Name each object in plain lower-case words, such as “tea box”.")
    shape = item.get("shape")
    if shape is not None and shape not in SHAPES:
        raise ValueError(f"The shape of the {label} must be box, cylinder or ellipsoid.")
    dimensions = vector(item.get("dimensions"), 3, f"The size of the {label}", .003, 6)
    estimates = set(item.get("estimates") or [])
    if not estimates <= {"massKg", "inertia", "friction", "shape", "dimensions"}:
        raise ValueError(f"The {label} lists an unknown estimate.")
    if item.get("massKg") is None:
        estimates.add("massKg")
    mass = estimated_mass(shape, dimensions, item.get("category")) if item.get("massKg") is None else number(item["massKg"], f"The weight of the {label}", .001, 200)
    if item.get("friction") is None:
        estimates.add("friction")
    friction = vector(item.get("friction") or FRICTION, 3, f"The grip of the {label}", 0, 5)
    if item.get("inertia") is None:
        estimates.add("inertia")
    if "inertia" in estimates:
        inertia = estimated_inertia(shape, mass, dimensions)
    else:
        inertia = vector(item["inertia"], 3, f"The inertia of the {label}", 1e-12, 1e4)
        if max(inertia) > sum(inertia) - max(inertia) + 1e-12:
            raise ValueError(f"No real object can have the inertia given for the {label}.")
    rgba = vector(item.get("rgba") or [.75, .74, .70, 1], 4, f"The colour of the {label}", 0, 1)
    result = dict(id=ident, label=label, assetId=item.get("assetId"), position=vector(item.get("position"), 3, f"The place of the {label}", -100, 100),
                  quaternion=unit_quaternion(item.get("quaternion", [1, 0, 0, 0]), f"The turn of the {label}"), dimensions=dimensions, shape=shape,
                  massKg=mass, inertia=inertia, friction=friction, movable=item.get("movable", True) is True, rgba=rgba,
                  estimates=sorted(estimates), reviewed=item.get("reviewed") is True, chosenBy=item.get("chosenBy") or "manual",
                  calibrationDigest=item.get("calibrationDigest") or calibration_digest, replaces=None)
    if result["assetId"] is not None and (not isinstance(result["assetId"], str) or not re.fullmatch(r"[A-Za-z0-9_]{1,96}", result["assetId"])):
        raise ValueError(f"The model of the {label} is unknown.")
    if item.get("replaces") is not None:
        site = item["replaces"]
        if not isinstance(site, dict):
            raise ValueError(f"The place the {label} replaces needs a position and a size.")
        surface = site.get("surfaceZ")
        # What the original stood on, fixed when it was replaced. Later moves of the object must not change what gets cut.
        surface = result["position"][2] - float(half_extents(result)[2]) if surface is None else number(surface, "The surface height", -100, 100)
        result["replaces"] = dict(position=vector(site.get("position"), 3, f"The place the {label} replaces", -100, 100),
                                  size=vector(site.get("size"), 3, f"The size of the place the {label} replaces", .003, 6), surfaceZ=surface)
    return result


def _door(item, colliders, calibration_digest):
    """A hinged front on one of the solid boxes. What is behind it stays solid, because nobody measured the inside."""
    if not isinstance(item, dict):
        raise ValueError("Every door needs its hinge, panel and handle.")
    ident, label = item.get("id"), item.get("label")
    if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", ident):
        raise ValueError("Every door needs an id of letters, digits, _ or -.")
    if not isinstance(label, str) or not re.fullmatch(r"[a-z][a-z -]{0,30}[a-z]", label):
        raise ValueError("Name each door in plain lower-case words, such as “fridge door”.")
    box = next((c for c in colliders if c["id"] == item.get("collider")), None)
    limits = None if box is None or box.get("role") == "floor" else aligned(box)
    if limits is None:
        raise ValueError(f"The {label} needs an upright solid box to belong to.")
    if item.get("hinge") not in ("left", "right"):
        raise ValueError(f"Say on which side the {label} turns, left or right, as seen from the front.")
    panel = item.get("panel") if isinstance(item.get("panel"), dict) else {}
    position, size = vector(panel.get("position"), 3, f"The place of the {label}", -100, 100), vector(panel.get("size"), 3, f"The size of the {label}", .005, 3)
    handle = vector(item.get("handle"), 3, f"The handle of the {label}", -100, 100)
    axis = 0 if size[0] < size[1] else 1
    side = 1 if position[axis] > (limits[0][axis] + limits[1][axis]) / 2 else -1
    front = limits[1][axis] if side > 0 else limits[0][axis]
    low, high = np.array(position) - np.array(size) / 2, np.array(position) + np.array(size) / 2
    if abs((high[axis] if side > 0 else low[axis]) - front) > .01 or (low < limits[0] - .005).any() or (high > limits[1] + .005).any():
        raise ValueError(f"The {label} has to lie in the front of its box.")
    out, across = side * (handle[axis] - front), 1 - axis
    if not .02 <= out <= .12 or not (low[across] < handle[across] < high[across] and low[2] < handle[2] < high[2]):
        raise ValueError(f"The handle of the {label} has to stick out 2 to 12 cm in front of it.")
    # Seen from the front: facing the box along -side*axis, left is this way.
    left = (-side if axis == 0 else side) * (1 if item["hinge"] == "left" else -1)
    reach = (handle[across] - (low[across] if left < 0 else high[across])) * -left
    if reach < .5 * size[across]:
        raise ValueError(f"The handle of the {label} has to be on the side away from its hinge.")
    estimates = set(item.get("estimates") or [])
    if not estimates <= {"massKg", "damping", "friction", "maxAngleDeg"}:
        raise ValueError(f"The {label} lists an unknown estimate.")
    usual = dict(massKg=round(max(.2, 600 * math.prod(size)), 3), damping=.10, friction=.03, maxAngleDeg=110.)
    ranges = dict(massKg=(.05, 60), damping=(.001, 5), friction=(0, 5), maxAngleDeg=(20, 180))
    values = {}
    for key, (least, most) in ranges.items():
        if item.get(key) is None:
            estimates.add(key)
        values[key] = usual[key] if item.get(key) is None else number(item[key], f"The {key} of the {label}", least, most)
    return dict(id=ident, label=label, collider=box["id"], hinge=item["hinge"], panel=dict(position=position, size=size), handle=handle, **values,
                estimates=sorted(estimates), reviewed=item.get("reviewed") is True, calibrationDigest=item.get("calibrationDigest") or calibration_digest)


def door_frame(door, colliders):
    """Outward direction of a door, and the direction from its hinge to its handle, both along the floor."""
    size, handle, at = door["panel"]["size"], np.array(door["handle"]), np.array(door["panel"]["position"])
    axis = 0 if size[0] < size[1] else 1
    outward, along = np.zeros(3), np.zeros(3)
    outward[axis] = math.copysign(1, handle[axis] - at[axis])
    along[1 - axis] = math.copysign(1, handle[1 - axis] - at[1 - axis])
    return outward, along


def objects_from_replacements(replacements, assets=None, taken=()):
    """Read `simready-replacements` version 1, with one scale, three scales or `dimensions` in metres."""
    assets = {} if assets is None else {a["id"]: a for a in assets}
    objects, used = [], set(taken)
    for item in replacements:
        if not isinstance(item, dict) or not {"id", "assetId", "position", "quaternion"} <= set(item):
            raise ValueError("A saved object is missing its model or place.")
        asset = assets.get(item.get("assetId")) or item.get("asset")
        if not isinstance(asset, dict):
            raise ValueError("A saved object uses a model that is not in the library.")
        dimensions = replacement_dimensions(item, asset)
        category = asset.get("category") or "object"
        base = re.sub(r"[^a-z -]", "", category.lower()).strip(" -") or "object"
        label, n = base, 1
        while label in used:                                            # mug, mug b, mug c
            n += 1
            label = f"{base} {'abcdefghijklmnopqrstuvwxyz'[n - 1]}" if n <= 26 else f"{base} {'x' * (n - 25)}"
        used.add(label)
        shape = "cylinder" if category in ("mug", "cup", "bowl", "plate", "vase", "candle", "kettle", "jug", "pan") else "box"
        objects.append(dict(id=item["id"], label=label, assetId=item["assetId"], position=list(item["position"]), quaternion=list(item["quaternion"]),
                            dimensions=dimensions, shape=shape, massKg=estimated_mass(shape, dimensions, category), inertia=None, friction=None,
                            movable=max(dimensions) <= .4, reviewed=False, chosenBy=item.get("chosenBy", "manual"),
                            estimates=["friction", "inertia", "massKg", "shape"], replaces=copy.deepcopy(item.get("selection"))))
    return objects


def replacement_dimensions(item, asset):
    if item.get("dimensions") is not None:
        return vector(item["dimensions"], 3, "The object size", .003, 6)
    scale = item.get("scale")
    scale = vector(scale, 3, "The object scale", .01, 100) if isinstance(scale, list) else [number(scale, "The object scale", .01, 100)] * 3
    return [d * s for d, s in zip(vector(asset.get("dimensions"), 3, "The model size", 1e-6, 100), scale)]


# --- static shapes ------------------------------------------------------------------------------------------------------

def aligned(collider):
    """Room-aligned low and high corners, or None for a box that is tilted or turned by something other than a right angle."""
    size = np.abs(rotation(collider["quaternion"]))
    if not np.allclose(np.sort(size.ravel())[-3:], 1, atol=1e-6):
        return None
    half, centre = size.round() @ (np.array(collider["size"]) / 2), np.array(collider["position"])
    return centre - half, centre + half


def site_box(site, margin=0.):
    centre, half = np.array(site["position"]), np.array(site["size"]) / 2 + margin
    low, high = centre - half, centre + half
    low[2] = site["surfaceZ"]
    return low, high


def blocks_site(collider, site):
    """Does this static shape still rise into the place of a replaced object?"""
    low, high = site_box(site)
    low[2] += SITE_RISE
    box = aligned(collider)
    if box is None:
        half = np.abs(rotation(collider["quaternion"])) @ (np.array(collider["size"]) / 2)
        inside = np.abs(rotation(collider["quaternion"]).T @ ((low + high) / 2 - collider["position"])) < np.array(collider["size"]) / 2
        return bool(inside.all()) or bool(((np.array(collider["position"]) > low) & (np.array(collider["position"]) < high)).all() and (half < 1).all())
    return bool((np.minimum(box[1], high) - np.maximum(box[0], low) > 1e-6).all())


def _static(collider, low, high, suffix=""):
    return dict(collider, id=(collider["id"] + suffix)[:96], position=((low + high) / 2).round(9).tolist(), size=(high - low).round(9).tolist(), quaternion=[1., 0., 0., 0.])


def seat(item, points):
    """Set a new object down on the surface the scan shows around the thing it replaces. A box drawn by hand is a few centimetres off."""
    site = item.get("replaces")
    if not isinstance(site, dict) or points is None:
        return item
    if {"position", "size"} - set(site):
        return item
    centre, half = np.array(site["position"], float), np.array(site["size"], float) / 2
    away = np.abs(points - centre)
    ring = points[(away[:, :2] < half[:2] + SEAT_RING).all(axis=1) & (away[:, 2] < half[2] + SEAT_RING) & ~(away[:, :2] < half[:2]).all(axis=1), 2]
    if len(ring) < EVIDENCE_POINTS:
        return item
    heights = np.sort(ring)                                            # the 1 cm band holding the most points is the flat part
    inside = np.searchsorted(heights, heights + .01, side="right") - np.arange(len(heights))
    start = int(inside.argmax())
    if inside[start] < max(EVIDENCE_POINTS, .3 * len(heights)):
        return item                                                    # no clear surface: leave it, and let the checks speak
    surface = round(float(np.median(heights[start:start + inside[start]])), 4)
    lift = half_extents(item)[2]
    return dict(item, position=[*item["position"][:2], round(surface + float(lift), 9)], replaces=dict(site, surfaceZ=surface))


def _level_with_neighbours(site, cut, statics):
    """The height to cut down to. A table top proposed in pieces must not be left with a step of a few millimetres."""
    low, high = cut
    tops = [box[1][2] for box in map(aligned, statics) if box is not None
            and (np.minimum(box[1][:2], high[:2]) - np.maximum(box[0][:2], low[:2]) > -1e-6).all() and abs(box[1][2] - site["surfaceZ"]) <= SITE_RISE]
    return float(min(tops, key=lambda top: abs(top - site["surfaceZ"]))) if tops else site["surfaceZ"]


def resolve_statics(colliders, objects, evidence=None):
    """Cut replaced objects out of the static shapes.

    A proposed column wraps a small object in a block of air. What is left around the cut is kept only where the scan shows something
    there. `evidence` is an array of scan points in room metres. Without it nothing uncertain is dropped, and the checks decide.
    """
    statics = [copy.deepcopy(c) for c in colliders if c.get("enabled", True)]
    sites = [(o["id"], o["replaces"]) for o in objects if o["replaces"]]
    removals = []
    if evidence is not None:
        for _, site in sites:
            low, high = site_box(site, .005)
            evidence = evidence[~((evidence > low) & (evidence < high)).all(axis=1)]

    def shown(low, high):
        if evidence is None:
            return True
        low = low - [.01, .01, 0]
        return int(((evidence > low) & (evidence < high + .01)).all(axis=1).sum()) >= EVIDENCE_POINTS

    for ident, site in sites:
        cut_low, cut_high = site_box(site, SITE_MARGIN)
        kept = []
        for collider in statics:
            box = aligned(collider)
            if collider.get("role") == "floor" or not blocks_site(collider, site):
                kept.append(collider)
                continue
            if box is None:
                removals.append(dict(collider=collider["id"], object=ident, action="removed", note="Turned box in the place of the object."))
                continue
            low, high = box
            surface = _level_with_neighbours(site, box, statics)
            pieces = []
            if surface - low[2] >= THIN:
                pieces.append((low, np.array([high[0], high[1], surface]), "", True))
            bottom = max(low[2], surface)
            a, b = np.maximum(low, cut_low), np.minimum(high, cut_high)
            around = [((low[0], low[1], bottom), (a[0], high[1], high[2]), "_w"), ((b[0], low[1], bottom), (high[0], high[1], high[2]), "_e"),
                      ((a[0], low[1], bottom), (b[0], a[1], high[2]), "_s"), ((a[0], b[1], bottom), (b[0], high[1], high[2]), "_n"),
                      ((a[0], a[1], cut_high[2]), (b[0], b[1], high[2]), "_t")]
            dropped = 0
            for lo, hi, suffix in around:
                lo, hi = np.array(lo), np.array(hi)
                if (hi - lo).min() < THIN:
                    continue
                if shown(np.array([lo[0], lo[1], max(lo[2], surface + min(.02, (hi[2] - surface) / 2))]), hi):
                    pieces.append((lo, hi, suffix, False))
                else:
                    dropped += 1
            kept += [_static(collider, lo, hi, suffix) for lo, hi, suffix, _ in pieces]
            upper = sum(not below for *_, below in pieces)
            removals.append(dict(collider=collider["id"], object=ident, action="split" if upper else "trimmed" if pieces else "removed",
                                 note="Empty air around the object was dropped too." if dropped else "Only the place of the object was cut out."))
        statics = kept
    return statics, removals


# --- the record ---------------------------------------------------------------------------------------------------------

def _source(source):
    if not isinstance(source, dict):
        raise ValueError("The room needs to say which scan it came from.")
    name, digest = source.get("fileName"), source.get("sha256")
    if not isinstance(name, str) or not 1 <= len(name) <= 200:
        raise ValueError("The scan needs a file name.")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("The scan needs its SHA-256 fingerprint.")
    axes = source.get("axes")
    if not isinstance(axes, dict) or axes.get("up") not in UP:
        raise ValueError("Say which axis of the scan points up: x, -x, y, -y, z or -z.")
    return dict(fileName=name, sha256=digest, bytes=int(number(source.get("bytes", 0), "The scan size", 0, 2 ** 40)),
                format=str(source.get("format") or name.rsplit(".", 1)[-1].lower())[:16], axes=dict(up=axes["up"]), synthetic=source.get("synthetic") is True)


def _environment(environment, calibration_digest):
    environment = environment if environment is not None else {}
    if not isinstance(environment, dict) or not isinstance(environment.get("colliders", []), list):
        raise ValueError("The collision shapes must be a list of boxes.")
    colliders = environment.get("colliders", [])
    if colliders:
        try:
            colliders = validate_manifest(dict(version=1, name="room", units="m", upAxis="Z", objects=colliders))["objects"]
        except ManifestError as exc:
            raise ValueError(f"A collision shape is not usable: {exc}") from None
    return dict(colliders=colliders, reviewed=environment.get("reviewed") is True, calibrationDigest=environment.get("calibrationDigest") or calibration_digest)


def normalise(data):
    """Validate a record and return a clean copy. Stored results are kept as they are, so the checks can still find stale ones."""
    if not isinstance(data, dict) or data.get("kind", KIND) != KIND or data.get("version", VERSION) != VERSION or isinstance(data.get("version"), bool):
        raise ValueError("Expected a version 1 calibrated room.")
    if data.get("units", "m") != "m" or data.get("upAxis", "Z") != "Z":
        raise ValueError("A calibrated room is in metres with Z up.")
    name = data.get("name") or "My room"
    if not isinstance(name, str) or len(name) > 80:
        raise ValueError("Give the room a name of up to 80 characters.")
    source = _source(data.get("source"))
    calibration = data.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError("The room needs its levelling transform, and its measured distances once you have them.")
    if "inputsDigest" in calibration:
        calibration = copy.deepcopy(calibration)
        for key in ("base", "references", "status"):
            if key not in calibration:
                raise ValueError("The saved measurements are incomplete.")
    else:
        calibration = calibrate(source, base=calibration.get("base"), references=calibration.get("references"), check=calibration.get("check"))
    environment = _environment(data.get("environment"), calibration["inputsDigest"])
    objects = data.get("objects") or []
    if not isinstance(objects, list) or len(objects) > 30:
        raise ValueError("A room can hold up to 30 objects.")
    objects = [_object(o, calibration["inputsDigest"]) for o in objects]
    for key, what in (("id", "id"), ("label", "name")):
        if len({o[key] for o in objects}) != len(objects):
            raise ValueError(f"Two objects have the same {what}. Give each its own.")
    record = dict(version=VERSION, kind=KIND, id=data.get("id"), name=name, revision=data.get("revision", 1), parentDigest=data.get("parentDigest"),
                  savedAt=data.get("savedAt"), units="m", upAxis="Z", source=source, calibration=calibration, environment=environment, objects=objects,
                  cameraRegistration=data.get("cameraRegistration"))
    if data.get("doors"):                       # a room without doors keeps the digest it always had
        if not isinstance(data["doors"], list) or len(data["doors"]) > 12:
            raise ValueError("A room can hold up to 12 doors.")
        record["doors"] = [_door(d, environment["colliders"], calibration["inputsDigest"]) for d in data["doors"]]
        for key, what in (("id", "id"), ("label", "name")):
            if len({d[key] for d in record["doors"]}) != len(record["doors"]) or {d[key] for d in record["doors"]} & {o[key] for o in objects}:
                raise ValueError(f"Two things have the same {what}. Give each its own.")
    if "statics" in data:
        statics = data["statics"]
        record["statics"] = _environment(dict(colliders=statics), None)["colliders"]
        record["removals"] = copy.deepcopy(data.get("removals") or [])
    else:
        record["statics"], record["removals"] = resolve_statics(environment["colliders"], objects)
    try:
        record["digest"] = revision_digest(record)
    except (TypeError, ValueError):
        raise ValueError("The room contains something that is not plain, finite data.") from None
    return record


def room_points(record, scan):
    """Scan points in room metres, or None while the scale is unknown."""
    if scan is None or "matrix" not in record["calibration"]:
        return None
    matrix = np.array(record["calibration"]["matrix"]).reshape(4, 4).T
    return scan.points @ matrix[:3, :3].T + matrix[:3, 3]


def _derive(record, scan):
    solid = scan.solid if scan is not None else None
    points = room_points(record, scan)
    statics, removals = resolve_statics(record["environment"]["colliders"], record["objects"], None if points is None else points[solid])
    record = dict(record, statics=statics, removals=removals)
    return dict(record, digest=revision_digest(record))


def create(data, *, scan=None):
    """A first record from measurements, reviewed shapes and objects. Results somebody else computed are ignored."""
    data = {k: v for k, v in data.items() if k not in ("statics", "removals", "digest", "truth", "license")}
    calibration = data.get("calibration")
    if isinstance(calibration, dict):
        data["calibration"] = {k: calibration.get(k) for k in ("base", "references", "check")}
    if scan is not None and isinstance(data.get("source"), dict) and data["source"].get("sha256") != scan.sha256:
        raise ValueError("The scan file is not the one named in the room.")
    return _derive(normalise(data), scan)


def update(record, *, name=None, calibration=None, environment=None, objects=None, doors=None, scan=None):
    """The next revision. Shapes and objects keep the measurement they were placed under until they are saved again."""
    data = copy.deepcopy(record)
    if name is not None:
        data["name"] = name
    if calibration is not None:
        data["calibration"] = {k: calibration.get(k) for k in ("base", "references", "check")}
    if environment is not None:
        data["environment"] = {k: v for k, v in environment.items() if k != "calibrationDigest"}
    if objects is not None:
        data["objects"] = [{k: v for k, v in o.items() if k != "calibrationDigest"} if isinstance(o, dict) else o for o in objects]
    if doors is not None:
        data["doors"] = [{k: v for k, v in d.items() if k != "calibrationDigest"} if isinstance(d, dict) else d for d in doors] if isinstance(doors, list) else doors
    result = normalise(data)
    sites = lambda r: [(o["id"], o["replaces"]) for o in r["objects"] if o["replaces"]]
    if content_digest([result["environment"], sites(result)]) != content_digest([record["environment"], sites(record)]) or calibration is not None:
        result = _derive(result, scan)
    return dict(result, revision=record["revision"] + 1, parentDigest=record["digest"], cameraRegistration=None)


def resize(record, ident, axis, metres):
    """Change one dimension of one object. A new height keeps the underside where it was, so the object still rests."""
    if axis not in (0, 1, 2):
        raise ValueError("Choose the x, y or z size.")
    objects = copy.deepcopy(record["objects"])
    item = next((o for o in objects if o["id"] == ident), None)
    if item is None:
        raise ValueError("That object is not in this room.")
    before = half_extents(item)[2]
    item["dimensions"][axis] = number(metres, f"The size of the {item['label']}", .003, 6)
    lift = float(half_extents(item)[2] - before)
    if abs(lift) > 1e-12:
        item["position"][2] = round(item["position"][2] + lift, 9)
    data = dict(copy.deepcopy(record), objects=objects)
    return dict(normalise(data), revision=record["revision"] + 1, parentDigest=record["digest"], cameraRegistration=None)
