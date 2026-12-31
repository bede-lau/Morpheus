"""Seeded scene overlays and geometric robustness evaluation. No physics success claims."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import re
import threading
import uuid
from itertools import pairwise
from pathlib import Path

import numpy as np

from .object_server import saved_scene
from .read_api import EnvironmentStore
from .simready import prepared_assets
from .task_planner import ROBOTS, World, plan_task

ROOT = Path(__file__).resolve().parents[1] / "output" / "experiments"
LOCK = threading.Lock()
# Identity of the campaign whose worker currently holds LOCK (visitor root + experiment id).
ACTIVE = {"root": None, "id": None}
VERSION = 1
TASKS = {"bowl": "sink", "cup": "table", "plate": "counter"}

SERVERLESS_ERROR = (
    "Robustness experiments are unavailable on this serverless deployment. "
    "Background evaluation threads require a persistent worker that maintains state "
    "across requests. Run the development server locally or deploy to Railway."
)


def is_serverless():
    """Detect serverless environments where background threads are terminated."""
    return bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))


def implementation_identity():
    root = Path(__file__).parent
    return {
        "code": hashlib.sha256(
            b"".join(
                (root / name).read_bytes()
                for name in (
                    "experiments.py",
                    "task_planner.py",
                    "landmarks.py",
                    "room_mesh.py",
                    "raster.py",
                    "calibrated_room.py",
                )
            )
        ).hexdigest(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "trimesh", "mujoco")
        },
    }


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class StorageLimit(ValueError):
    """A fixed per-campaign limit that retrying the same trial cannot fix."""


def encode(value, *, compact=False):
    separators = (",", ":") if compact else None
    return json.dumps(value, allow_nan=False, separators=separators).encode()


def write(path, value, *, limit=None, compact=False):
    data = encode(value, compact=compact)
    if limit is not None and len(data) > limit:
        raise StorageLimit("Experiment storage limit reached")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return len(data)


def defaults(scene_path=None):
    world = World()
    surfaces = []
    for lm in world.landmarks:
        if lm["kind"] in ("table", "counter", "sink"):
            x, y = lm["position"][:2]
            sx, sy = lm["size"][:2]
            surfaces.append(
                {
                    "id": lm["id"],
                    "kind": lm["kind"],
                    "bounds": [x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2],
                    "height": lm["size"][2],
                    "reviewed": False,
                }
            )
    scene = saved_scene(scene_path)
    return {
        "version": VERSION,
        "environmentRevision": EnvironmentStore().snapshot()["revision"],
        "source": scene,
        "assets": prepared_assets(),
        "surfaces": surfaces,
        "destinationIds": {
            t: next((s["id"] for s in surfaces if s["kind"] == kind), None)
            for t, kind in TASKS.items()
        },
        "targetIds": {
            category: next(
                (
                    o["id"]
                    for o in scene.get("replacements", [])
                    if o.get("asset", {}).get("category") == category
                ),
                None,
            )
            for category in TASKS
        },
        "seed": 42,
        "repetitions": 100,
        "robots": ["stretch"],
        "tasks": ["bowl", "cup", "plate"],
        "distractors": 3,
        "edgeMargin": 0.02,
        "gap": 0.01,
    }


def _scene_numbers(value):
    """Match JSON.stringify for integral coordinates, leaving booleans distinct."""
    if isinstance(value, dict):
        return {key: _scene_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scene_numbers(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def freeze(body, scene_path=None):
    base = defaults(scene_path)
    if (
        not isinstance(body, dict)
        or body.get("environmentRevision") != base["environmentRevision"]
    ):
        raise ValueError("Room revision changed. Reload configuration.")
    if "source" in body and digest(_scene_numbers(body["source"])) != digest(
        _scene_numbers(base["source"])
    ):
        raise ValueError("Saved object scene changed. Reload configuration.")
    out = {
        k: body.get(k, base[k])
        for k in (
            "seed",
            "repetitions",
            "robots",
            "tasks",
            "distractors",
            "edgeMargin",
            "gap",
            "surfaces",
        )
    }
    for key, low, high in [
        ("seed", 0, 2**32 - 1),
        ("repetitions", 1, 1000),
        ("distractors", 0, 10),
    ]:
        if type(out[key]) is not int or not low <= out[key] <= high:
            raise ValueError(f"Invalid {key}")
    for key, allowed in [("robots", {"stretch", "go2", "g1"}), ("tasks", set(TASKS))]:
        if (
            not isinstance(out[key], list)
            or not out[key]
            or len(out[key]) != len(set(out[key]))
            or not set(out[key]) <= allowed
        ):
            raise ValueError(f"Invalid {key}")
    for key in ("edgeMargin", "gap"):
        if (
            not isinstance(out[key], (int, float))
            or not math.isfinite(out[key])
            or not 0.01 <= out[key] <= 0.2
        ):
            raise ValueError(f"Invalid {key}")
    surfaces = out["surfaces"]
    if not isinstance(surfaces, list) or not 1 <= len(surfaces) <= 30:
        raise ValueError("Review supporting surfaces first")
    ids = set()
    for s in surfaces:
        if (
            not isinstance(s, dict)
            or s.get("reviewed") is not True
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", s.get("id", ""))
            or s["id"] in ids
        ):
            raise ValueError("Surfaces need unique IDs and explicit review")
        ids.add(s["id"])
        b = s.get("bounds")
        h = s.get("height")
        if (
            s.get("kind") not in ("table", "counter", "sink")
            or not isinstance(b, list)
            or len(b) != 4
            or not all(
                isinstance(v, (int, float)) and math.isfinite(v) and abs(v) < 100
                for v in b
            )
            or not b[0] < b[2]
            or not b[1] < b[3]
            or not isinstance(h, (int, float))
            or not 0.1 < h < 3
        ):
            raise ValueError("Invalid surface bounds or height")
    if not all(any(s["kind"] == TASKS[t] for s in surfaces) for t in out["tasks"]):
        raise ValueError("Missing task destination surface")
    assets = base["assets"]
    requested = body.get(
        "assetIds",
        [
            a["id"]
            for a in assets
            if a["category"] in ("bowl", "cup", "plate", "mug", "spoon")
        ],
    )
    if (
        not isinstance(requested, list)
        or not requested
        or not set(requested) <= {a["id"] for a in assets}
    ):
        raise ValueError("Unknown prepared assets")
    assets = [a for a in assets if a["id"] in requested]
    if any(not any(a["category"] == t for a in assets) for t in out["tasks"]):
        raise ValueError("Each task needs a matching asset")
    target_ids = body.get("targetIds", base["targetIds"])
    originals = {o["id"]: o for o in base["source"].get("replacements", [])}
    if not isinstance(target_ids, dict) or any(
        t not in TASKS
        or (
            ident is not None
            and (
                ident not in originals
                or originals[ident].get("asset", {}).get("category") != t
            )
        )
        for t, ident in target_ids.items()
    ):
        raise ValueError("Invalid target identity")
    out["targetIds"] = target_ids
    destinations = body.get("destinationIds", base.get("destinationIds", {}))
    if not isinstance(destinations, dict) or any(
        not any(
            s["id"] == destinations.get(t) and s["kind"] == TASKS[t] for s in surfaces
        )
        for t in out["tasks"]
    ):
        raise ValueError("Select a reviewed destination for each task")
    out["destinationIds"] = destinations
    out.update(
        version=VERSION,
        environmentRevision=base["environmentRevision"],
        source=base["source"],
        assets=assets,
        assetIds=[a["id"] for a in assets],
    )
    # Freeze the full room so a saved experiment never reads a later edited scene.
    snapshot = EnvironmentStore().snapshot()
    if snapshot.get("revision", out["environmentRevision"]) != out["environmentRevision"]:
        raise ValueError("Room revision changed. Reload configuration.")
    out["room"] = snapshot["scene"]
    world = World(out["room"])
    if world.mesh is None:
        raise ValueError("Download the companion collider before evaluating scenarios")
    mesh = world.mesh
    a, b, c = mesh["plane"]
    out["supportGrid"] = {
        "xs": mesh["xs"].tolist(),
        "ys": mesh["ys"].tolist(),
        "height": (
            mesh["surface"] + a * mesh["xs"][None, :] + b * mesh["ys"][:, None] + c
        ).tolist(),
        "occupied": (mesh["surface"] > 0).tolist(),
        "top": (
            mesh["top"] + a * mesh["xs"][None, :] + b * mesh["ys"][:, None] + c
        ).tolist(),
    }
    from .room_mesh import GLB

    out["colliderSha256"] = hashlib.sha256(GLB.read_bytes()).hexdigest()
    out["implementation"] = implementation_identity()
    from .simready import CACHE

    out["assetHashes"] = {a["id"]: asset_content_hash(a, CACHE) for a in out["assets"]}
    out["hash"] = digest(out)
    return out


def asset_content_hash(asset, cache):
    """Hash a prepared asset for freeze.

    Prefer the on-disk mesh when present; fall back to metadata geometrySha256 so
    serverless preview works when model.glb is excluded from the Vercel bundle.
    """
    mesh = Path(cache) / "prepared" / asset["id"] / "model.glb"
    if mesh.is_file():
        return hashlib.sha256(mesh.read_bytes()).hexdigest()
    if asset.get("geometrySha256"):
        return asset["geometrySha256"]
    raise FileNotFoundError(f"Prepared asset mesh missing: {asset['id']}")


def supported(config, box, height):
    grid = config.get("supportGrid")
    if not grid:
        return True
    xs = np.array(grid["xs"])
    ys = np.array(grid["ys"])
    if box[0] < xs[0] or box[2] > xs[-1] or box[1] < ys[0] or box[3] > ys[-1]:
        return False
    ix = np.unique(
        [
            int(np.argmin(abs(xs - x)))
            for x in np.linspace(
                box[0], box[2], max(2, math.ceil((box[2] - box[0]) / 0.025) + 1)
            )
        ]
    )
    iy = np.unique(
        [
            int(np.argmin(abs(ys - y)))
            for y in np.linspace(
                box[1], box[3], max(2, math.ceil((box[3] - box[1]) / 0.025) + 1)
            )
        ]
    )
    return bool(
        np.array(grid["occupied"])[np.ix_(iy, ix)].all()
        and np.max(np.abs(np.array(grid["height"])[np.ix_(iy, ix)] - height)) <= 0.05
    )


def sample(config, index):
    rng = np.random.default_rng(np.random.SeedSequence([config["seed"], index]))
    surfaces = [s for s in config["surfaces"] if s["kind"] != "sink"]
    if not surfaces:
        raise ValueError("No source supporting surface")
    weights = np.array(
        [
            (s["bounds"][2] - s["bounds"][0]) * (s["bounds"][3] - s["bounds"][1])
            for s in surfaces
        ],
        dtype=float,
    )
    weights /= weights.sum()
    objects = []
    rejected = 0
    originals = {o["id"]: o for o in config.get("source", {}).get("replacements", [])}
    # (role_id, category, is_task_target) — never infer targets from an "target-" ID prefix;
    # saved object IDs may legally start with that string.
    roles = [("target-" + t, t, True) for t in config["tasks"]]
    selected = {config.get("targetIds", {}).get(t) for t in config["tasks"]}
    # Namespace unselected saved roles so an ID like "target-bowl" cannot collide
    # with the task role that evaluate/world.by_id resolve.
    roles += [
        ("saved-" + ident, o.get("asset", {}).get("category"), False)
        for ident, o in originals.items()
        if ident not in selected
        and any(
            a["category"] == o.get("asset", {}).get("category")
            for a in config["assets"]
        )
    ]
    roles += [
        ("distractor-" + str(i), None, False)
        for i in range(int(rng.integers(config["distractors"] + 1)))
    ]
    for role, category, is_task_target in roles:
        candidates = [
            a for a in config["assets"] if category is None or a["category"] == category
        ]
        asset = copy.deepcopy(candidates[int(rng.integers(len(candidates)))])
        # Only task targets and saved-* roles may reuse a saved object's identity/scale.
        original = (
            originals.get(config.get("targetIds", {}).get(category))
            if is_task_target
            else originals.get(role.removeprefix("saved-"))
            if role.startswith("saved-")
            else None
        )
        scale = (
            original.get("scale", 1)
            if original and original["assetId"] == asset["id"]
            else 1
        )
        dims = np.array(asset["dimensions"]) * scale
        asset["dimensions"] = dims.tolist()
        # Period is excluded from saved IDs, so generated.* cannot collide with them.
        ident = original["id"] if original else "generated." + role
        for attempt in range(200):
            surface = surfaces[int(rng.choice(len(surfaces), p=weights))]
            x0, y0, x1, y1 = surface["bounds"]
            yaw = float(rng.uniform(-math.pi, math.pi))
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            half = np.array(
                [(c * dims[0] + s * dims[1]) / 2, (s * dims[0] + c * dims[1]) / 2]
            )
            margin = config["edgeMargin"]
            x, y = float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))
            box = [x - half[0], y - half[1], x + half[0], y + half[1]]
            if (
                box[0] < x0 + margin
                or box[1] < y0 + margin
                or box[2] > x1 - margin
                or box[3] > y1 - margin
            ):
                rejected += 1
                continue
            if not supported(config, box, surface["height"]):
                rejected += 1
                continue
            gap = config["gap"]
            if any(
                not (
                    box[2] + gap < o["bounds"][0]
                    or box[0] - gap > o["bounds"][2]
                    or box[3] + gap < o["bounds"][1]
                    or box[1] - gap > o["bounds"][3]
                )
                for o in objects
            ):
                rejected += 1
                continue
            objects.append(
                {
                    "id": ident,
                    "role": role,
                    "assetId": asset["id"],
                    "asset": asset,
                    "position": [x, y, surface["height"] + dims[2] / 2],
                    "quaternion": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
                    "scale": scale,
                    "bounds": box,
                    "surface": surface["id"],
                    "synthetic": True,
                    "selection": {
                        "position": [x, y, surface["height"] + dims[2] / 2],
                        "size": dims.tolist(),
                    },
                }
            )
            break
        else:
            return {
                "index": index,
                "status": "generation_exhausted",
                "rejections": rejected,
                "objects": objects,
            }
    result = {
        "index": index,
        "status": "valid",
        "rejections": rejected,
        "objects": objects,
    }
    result["hash"] = digest(result)
    return result


def carried_collision(config, scenario, replay):
    """Conservative Stretch carried-object proxy swept at <=1 cm center spacing.

    Matches the viewer's analytic tip and lift interpolation; not robot-arm physics.
    """
    if replay["robot"] != "stretch":
        return None
    from .task_planner import ARM_BASE, ARM_LINK, ARM_MOUNT

    for carry in replay.get("carried", []):
        obj = next(o for o in scenario["objects"] if o["id"] == carry["objectId"])
        dx, dy, dz = obj["asset"]["dimensions"]
        radius = math.hypot(dx, dy) / 2
        previous = None
        for frame in replay["frames"]:
            t = frame["time"]
            if t < carry["pickTime"] or t > carry["placeTime"]:
                continue
            x, y, z = frame["position"]
            lift = 0.98
            for moment, height in [
                (carry["pickTime"], carry["pickAt"][2]),
                (carry["placeTime"], carry["placeAt"][2]),
            ]:
                u = max(
                    0,
                    min(
                        1,
                        (t - (moment - 0.8)) / 0.8
                        if t <= moment
                        else 1 - (t - moment) / 0.8,
                    ),
                )
                weight = u * u * (3 - 2 * u)
                lift += (height - carry["carryOffset"][2] - z + 0.086 - lift) * weight
            c, s = math.cos(frame["yaw"]), math.sin(frame["yaw"])
            arm = ARM_MOUNT[0] + ARM_LINK * (ARM_BASE + frame["armExtension"])
            center = (
                np.array(
                    [
                        x + arm * c - ARM_MOUNT[1] * s,
                        y + arm * s + ARM_MOUNT[1] * c,
                        z + lift - 0.086,
                    ]
                )
                + carry["carryOffset"]
            )
            hit = _proxy_hits(config, scenario, obj, radius, dz, previous, center, t)
            if hit is not None:
                return hit
            previous = center
        # Sweep to the rendered release centre (placeAt), not the release-frame tip —
        # arm_pose_for can clamp extension so tip XY overshoots the recorded placement.
        if previous is not None:
            place = np.array(carry["placeAt"], float)
            hit = _proxy_hits(
                config, scenario, obj, radius, dz, previous, place, carry["placeTime"]
            )
            if hit is not None:
                return hit
    return None


def _box_half_extents(box):
    """Axis-aligned half extents of a room box, expanding by its quaternion when present."""
    size = np.array(box["size"], float)
    quat = box.get("quaternion")
    if not quat or list(quat) == [1, 0, 0, 0]:
        return size / 2
    from .calibrated_room import rotation

    return np.abs(rotation(quat)) @ (size / 2)


def _proxy_hits(config, scenario, obj, radius, dz, previous, center, t):
    points = (
        [center]
        if previous is None
        else np.linspace(
            previous,
            center,
            max(2, math.ceil(np.linalg.norm(center - previous) / 0.01) + 1),
        )
    )
    for point in points:
        px, py, pz = point
        for box in config["room"]["objects"]:
            if not box.get("enabled", True) or box.get("role") == "floor":
                continue
            bx, by, bz = box["position"]
            hx, hy, hz = _box_half_extents(box)
            if (
                abs(px - bx) < radius + hx
                and abs(py - by) < radius + hy
                and pz - dz / 2 < bz + hz - 0.005
                and pz + dz / 2 > bz - hz + 0.005
            ):
                return t
        for other in scenario["objects"]:
            if other["id"] == obj["id"]:
                continue
            ox, oy, oz = other["position"]
            sz = other["asset"]["dimensions"][2]
            if (
                abs(px - ox)
                < radius + (other["bounds"][2] - other["bounds"][0]) / 2
                and abs(py - oy)
                < radius + (other["bounds"][3] - other["bounds"][1]) / 2
                and abs(pz - oz) < dz / 2 + sz / 2
            ):
                return t
    return None


def _mark_failed(replay, failure, time=None):
    """Flip a completed/partial verdict to failed and keep the terminal event consistent."""
    replay["verdict"].update(status="failed", summary=failure)
    if replay["verdict"].get("steps"):
        replay["verdict"]["steps"][-1].update(status="failed", note=failure)
    events = replay.setdefault("events", [])
    for event in reversed(events):
        if event.get("label") in (
            "Task completed",
            "Task partially completed",
            "Task failed",
        ):
            event["label"] = "Task failed"
            if time is not None:
                event["time"] = round(float(time), 1)
            return
    events.append(
        {
            "time": round(float(time if time is not None else replay.get("duration", 0)), 1),
            "label": "Task failed",
        }
    )


def evaluate(config, scenario, task, robot):
    world = World(config["room"])
    landmarks = [lm for lm in world.landmarks if lm["kind"] != "object"]
    for surface in config["surfaces"]:
        x0, y0, x1, y1 = surface["bounds"]
        h = surface["height"]
        lm = {
            "id": "surface-" + surface["id"],
            "kind": surface["kind"],
            "label": "Reviewed " + surface["kind"],
            "experimentDestination": True,
            "position": [(x0 + x1) / 2, (y0 + y1) / 2, h / 2],
            "size": [x1 - x0, y1 - y0, h],
        }
        landmarks.append(lm)
    for o in scenario["objects"]:
        landmarks.append(
            {
                "id": o.get("role", o["id"]),
                "kind": "object",
                "label": o["asset"]["category"],
                "objectId": o["id"],
                "assetId": o["assetId"],
                "position": o["position"],
                "meshPosition": o["position"],
                "size": [
                    o["bounds"][2] - o["bounds"][0],
                    o["bounds"][3] - o["bounds"][1],
                    o["asset"]["dimensions"][2],
                ],
                "halfHeight": o["asset"]["dimensions"][2] / 2,
            }
        )
    world.landmarks = landmarks
    world.by_id = {lm["id"]: lm for lm in landmarks}
    destination = next(
        s for s in config["surfaces"] if s["id"] == config["destinationIds"][task]
    )
    target = next(
        o for o in scenario["objects"] if o.get("role", o["id"]) == "target-" + task
    )
    landing = world.by_id["surface-" + destination["id"]]
    x, y = landing["position"][:2]
    dx = target["bounds"][2] - target["bounds"][0]
    dy = target["bounds"][3] - target["bounds"][1]
    box = [x - dx / 2, y - dy / 2, x + dx / 2, y + dy / 2]
    b = destination["bounds"]
    m = config["edgeMargin"]
    gap = config["gap"]
    blocked = (
        box[0] < b[0] + m
        or box[1] < b[1] + m
        or box[2] > b[2] - m
        or box[3] > b[3] - m
        or not supported(config, box, destination["height"])
    )
    blocked = blocked or any(
        o["id"] != target["id"]
        and o["surface"] == destination["id"]
        and not (
            box[2] + gap < o["bounds"][0]
            or box[0] - gap > o["bounds"][2]
            or box[3] + gap < o["bounds"][1]
            or box[1] - gap > o["bounds"][3]
        )
        for o in scenario["objects"]
    )
    if blocked:
        landing["experimentInvalid"] = "Destination footprint obstructed or unsupported"
    steps = [
        {"action": a, "target": t}
        for a, t in [
            ("navigate", "target-" + task),
            ("pick", "target-" + task),
            ("navigate", "surface-" + destination["id"]),
            ("place", "surface-" + destination["id"]),
        ]
    ]
    envelope = plan_task(
        "Experiment transfer " + task,
        robot,
        world,
        config["environmentRevision"],
        False,
        (steps, "rules", None),
    )
    replay = envelope["replay"]
    frames = replay["frames"]
    length = sum(
        math.dist(a["position"][:2], b["position"][:2]) for a, b in pairwise(frames)
    )
    failure = next(
        (
            s.get("note", "")
            for s in replay["verdict"]["steps"]
            if s["status"] == "failed"
        ),
        None,
    )
    for carried in replay.get("carried", []):
        target = next(o for o in scenario["objects"] if o["id"] == carried["objectId"])
        x, y, _ = carried["placeAt"]
        # Use the same yaw-adjusted footprint accepted by the first landing check.
        dx = target["bounds"][2] - target["bounds"][0]
        dy = target["bounds"][3] - target["bounds"][1]
        bounds = destination["bounds"]
        frame = min(frames, key=lambda f: abs(f["time"] - carried["placeTime"]))
        actual_distance = math.dist(frame["position"][:2], carried["placeAt"][:2])
        blocked = actual_distance - 0.15 > ROBOTS[robot]["reach"]
        blocked = (
            blocked
            or x - dx / 2 < bounds[0] + config["edgeMargin"]
            or y - dy / 2 < bounds[1] + config["edgeMargin"]
            or x + dx / 2 > bounds[2] - config["edgeMargin"]
            or y + dy / 2 > bounds[3] - config["edgeMargin"]
        )
        blocked = blocked or any(
            o["id"] != target["id"]
            and abs(o["position"][2] - carried["placeAt"][2])
            < o["asset"]["dimensions"][2] / 2 + target["asset"]["dimensions"][2] / 2
            and not (
                x + dx / 2 < o["bounds"][0]
                or x - dx / 2 > o["bounds"][2]
                or y + dy / 2 < o["bounds"][1]
                or y - dy / 2 > o["bounds"][3]
            )
            for o in scenario["objects"]
        )
        if blocked:
            failure = "Placement point unreachable, obstructed or unsupported"
            _mark_failed(replay, failure)
    collision = carried_collision(config, scenario, replay)
    if collision is not None:
        failure = "Conservative carried-object proxy intersects scene geometry"
        _mark_failed(replay, failure, collision)
        replay["events"].append({"time": collision, "label": failure})
        replay["events"].sort(key=lambda event: event["time"])
    points = np.array([f["position"][:2] for f in frames])
    clearance = float(np.min(world.clearance(points))) - ROBOTS[robot]["radius"]
    if world.mesh is not None:
        from .room_mesh import cell_index

        ii, jj, ok = cell_index(world.mesh, points)
        if ok.all():
            clearance = min(
                clearance,
                float(np.min(world.mesh_clear[ii, jj])) - ROBOTS[robot]["radius"],
            )
    return {
        "scenario": scenario["index"],
        "task": task,
        "robot": robot,
        "status": replay["verdict"]["status"],
        "failureReason": failure,
        "minimumBaseClearance": clearance,
        "duration": replay["duration"],
        "pathLength": length,
        "envelope": envelope,
        "carriedProxyChecked": robot == "stretch" and bool(replay.get("carried")),
        "evidence": "geometric",
        "limitations": ["Grasp and full-arm collision not validated"]
        + (
            ["Carried-object collision not checked for this robot"]
            if robot != "stretch"
            else []
        ),
    }


def summary(results):
    groups = {}
    for r in results:
        key = r["task"] + "/" + r["robot"]
        groups.setdefault(key, []).append(r)
    out = {}
    for key, rows in groups.items():
        valid = [r for r in rows if r["status"] in ("completed", "partial", "failed")]
        n = len(valid)
        k = sum(r["status"] == "completed" for r in valid)
        z = 1.95996398454
        if n:
            p = k / n
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = (
                z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            )
            interval = [max(0, center - half), min(1, center + half)]
        else:
            interval = None
        out[key] = {
            "evaluated": n,
            "completed": k,
            "partial": sum(r["status"] == "partial" for r in valid),
            "failed": sum(r["status"] == "failed" for r in valid),
            "failureReasons": {
                reason: sum(r.get("failureReason") == reason for r in valid)
                for reason in sorted(
                    {r.get("failureReason") for r in valid if r.get("failureReason")}
                )
            },
            "byOutcome": {
                status: {
                    "count": len(group),
                    "meanDuration": sum(r["duration"] for r in group) / len(group),
                    "meanPathLength": sum(r["pathLength"] for r in group) / len(group),
                    "minimumBaseClearance": min(
                        r["minimumBaseClearance"] for r in group
                    ),
                }
                for status in ("completed", "partial", "failed")
                if (group := [r for r in valid if r["status"] == status])
            },
            "errors": len(rows) - n,
            "completionRate": k / n if n else None,
            "wilson95": interval,
        }
    return out


def verify_assets(config):
    from .simready import CACHE

    for asset, expected in config.get("assetHashes", {}).items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", asset):
            raise ValueError("Invalid prepared asset ID")
        mesh = CACHE / "prepared" / asset / "model.glb"
        if not mesh.is_file() or hashlib.sha256(mesh.read_bytes()).hexdigest() != expected:
            raise ValueError("Prepared asset missing or changed. Start a new experiment.")


def verify_dependencies(config):
    if (
        "implementation" in config
        and config["implementation"] != implementation_identity()
    ):
        raise ValueError(
            "Evaluator code or dependency versions changed; start a new experiment"
        )
    verify_assets(config)
    if "colliderSha256" in config:
        from .room_mesh import GLB

        if (
            hashlib.sha256(GLB.read_bytes()).hexdigest()
            != config["colliderSha256"]
        ):
            raise ValueError("Companion collider changed")


def read_scenario(path, index):
    if path.name != f"scenario-{index:04}.json":
        raise ValueError("Missing saved scenario")
    scenario = json.loads(path.read_bytes())
    if not isinstance(scenario, dict) or scenario.get("index") != index:
        raise ValueError("Saved scenario index does not match its file")
    if "hash" in scenario and scenario["hash"] != digest(
        {k: v for k, v in scenario.items() if k != "hash"}
    ):
        raise ValueError("Saved scenario changed. Start a new experiment.")
    return scenario


def saved_progress(root):
    # Scenario files are committed before the progress report. An interrupted
    # state can therefore lag the durable layouts by one or more records.
    sampled = exhausted = rejected = 0
    for path in sorted(root.glob("scenario-*.json")):
        scenario = read_scenario(path, sampled)
        sampled += 1
        exhausted += scenario["status"] == "generation_exhausted"
        rejected += scenario["rejections"]
    if any(int(p.name.split("-")[1]) >= sampled for p in root.glob("trial-*.json")):
        raise ValueError("Missing saved scenario for a recorded trial")
    return {
        "sampledScenarios": sampled,
        "generationExhausted": exhausted,
        "generationRejections": rejected,
    }


class Store:
    verify_replay_assets = False

    def __init__(self, root=ROOT, scene_path=None):
        self.root = Path(root)
        self.scene_path = scene_path

    def path(self, ident):
        if not re.fullmatch(r"[0-9a-f]{32}", ident):
            raise ValueError("Invalid experiment ID")
        return self.root / ident

    def _running(self, ident):
        return (
            LOCK.locked()
            and ACTIVE.get("root") == str(self.root.resolve())
            and ACTIVE.get("id") == ident
        )

    def get(self, ident):
        root = self.path(ident)
        state = json.loads((root / "state.json").read_text())
        if state.get("status") == "running" and not self._running(ident):
            # A worker may have published its terminal state and released
            # the lease just after the first read.
            state = json.loads((root / "state.json").read_text())
            if state.get("status") == "running" and not self._running(ident):
                state["status"] = "interrupted"
                state.update(saved_progress(root))
        results = []
        for p in sorted(root.glob("trial-*.json")):
            row = json.loads(p.read_text())
            row.pop("envelope", None)
            results.append(row)
        state["results"] = results
        state["summary"] = summary(results)
        return state

    def send_export(self, handler, ident):
        folder = self.path(ident)
        handler._json(
            200,
            {
                "config": json.loads((folder / "config.json").read_text()),
                "report": self.get(ident),
                "scenarios": [
                    read_scenario(path, index)
                    for index, path in enumerate(sorted(folder.glob("scenario-*.json")))
                ],
            },
        )

    def _admit(self, root, config, *, resume):
        """Recover durable progress before publishing a running state."""
        return saved_progress(root) if resume else {}

    def _artifact(self, path, value):
        write(path, value)

    def _release(self):
        LOCK.release()

    def start(self, body, ident=None):
        if not LOCK.acquire(blocking=False):
            raise ValueError("An experiment is already running")
        try:
            resume = ident is not None
            if resume:
                root = self.path(ident)
                config = json.loads((root / "config.json").read_text())
                if (
                    EnvironmentStore().snapshot()["revision"]
                    != config["environmentRevision"]
                ):
                    raise ValueError("Room revision changed")
            else:
                config = freeze(body, self.scene_path)
                ident = uuid.uuid4().hex
                root = self.path(ident)
            progress = self._admit(root, config, resume=resume)
            if not resume:
                self._artifact(root / "config.json", config)
            (root / "cancel").unlink(missing_ok=True)
            write(
                root / "state.json",
                {
                    "id": ident,
                    "status": "running",
                    **progress,
                    "total": config["repetitions"]
                    * len(config["tasks"])
                    * len(config["robots"]),
                },
            )
            ACTIVE["root"] = str(self.root.resolve())
            ACTIVE["id"] = ident
            threading.Thread(
                target=self.run, args=(ident, config, progress), daemon=True
            ).start()
            return {"id": ident}
        except Exception:
            if ACTIVE.get("id") == ident:
                ACTIVE["root"] = None
                ACTIVE["id"] = None
            self._release()
            raise

    def run(self, ident, config, progress=None):
        root = self.path(ident)
        total = config["repetitions"] * len(config["tasks"]) * len(config["robots"])
        progress = progress or {}
        sampled = progress.get("sampledScenarios", 0)
        exhausted = progress.get("generationExhausted", 0)
        rejected = progress.get("generationRejections", 0)
        status = "completed"
        try:
            verify_dependencies(config)
            for i in range(config["repetitions"]):
                if (root / "cancel").exists():
                    status = "cancelled"
                    break
                scenario_path = root / f"scenario-{i:04}.json"
                if i < sampled and all(
                    (root / f"trial-{i:04}-{task}-{robot}.json").exists()
                    for task in config["tasks"]
                    for robot in config["robots"]
                ):
                    continue
                if i < sampled or scenario_path.exists():
                    scenario = read_scenario(scenario_path, i)
                else:
                    scenario = sample(config, i)
                    self._artifact(scenario_path, scenario)
                if i >= sampled:
                    sampled = i + 1
                    rejected += scenario["rejections"]
                    exhausted += scenario["status"] != "valid"
                    write(
                        root / "state.json",
                        {
                            "id": ident,
                            "status": "running",
                            "total": total,
                            "sampledScenarios": sampled,
                            "generationExhausted": exhausted,
                            "generationRejections": rejected,
                        },
                    )
                if scenario["status"] != "valid":
                    continue
                for task in config["tasks"]:
                    for robot in config["robots"]:
                        if (root / "cancel").exists():
                            status = "cancelled"
                            break
                        path = root / f"trial-{i:04}-{task}-{robot}.json"
                        if path.exists():
                            continue
                        try:
                            result = evaluate(config, scenario, task, robot)
                        except Exception as exc:  # noqa: BLE001 -- retain unexpected evaluator failures as explicit trial/job errors
                            result = {
                                "scenario": i,
                                "task": task,
                                "robot": robot,
                                "status": "error",
                                "error": str(exc),
                            }
                        self._artifact(path, result)
            write(
                root / "state.json",
                {
                    "id": ident,
                    "status": status,
                    "total": total,
                    "sampledScenarios": sampled,
                    "generationExhausted": exhausted,
                    "generationRejections": rejected,
                },
            )
        except Exception as exc:  # noqa: BLE001 -- retain unexpected evaluator failures as explicit trial/job errors
            state = {"id": ident, "status": "error", "error": str(exc), "total": total}
            if isinstance(exc, StorageLimit):
                state.update(
                    resumable=False,
                    errorCode="storage_limit",
                    sampledScenarios=sampled,
                    generationExhausted=exhausted,
                    generationRejections=rejected,
                )
            write(root / "state.json", state)
        finally:
            if ACTIVE.get("id") == ident and ACTIVE.get("root") == str(self.root.resolve()):
                ACTIVE["root"] = None
                ACTIVE["id"] = None
            self._release()


def _prepare_collider(handler):
    """Download the companion collider when the hosted prepare_plan hook is available."""
    prepare = getattr(handler, "prepare_plan", None)
    if callable(prepare):
        prepare()


def handle(handler, method, path, body=None, *, store=None):
    """Shared local/hosted routes; hosted owner root is supplied by prepare_visitor."""
    if path != "/api/experiments" and not path.startswith("/api/experiments/"):
        return False
    serverless = is_serverless() or not getattr(handler, "supports_background_work", True)
    root = getattr(handler, "experiment_root", ROOT)
    scene_path = getattr(handler, "scene_path", None)
    if scene_path and not Path(scene_path).exists():
        scene_path = getattr(handler, "scene_fallback", None)
    if store is None:
        store = Store(root, scene_path)
    try:
        parts = path.strip("/").split("/")
        if path == "/api/experiments/defaults" and method == "GET":
            _prepare_collider(handler)
            result = defaults(store.scene_path)
        elif path == "/api/experiments/preview" and method == "POST":
            _prepare_collider(handler)
            config = freeze(body, store.scene_path)
            result = {"config": config, "scenario": sample(config, 0)}
        elif path == "/api/experiments" and method == "POST":
            if serverless:
                handler._json(503, {"error": SERVERLESS_ERROR})
                return True
            _prepare_collider(handler)
            result = store.start(body)
        elif len(parts) >= 3:
            ident = parts[2]
            folder = store.path(ident)
            if len(parts) == 3 and method == "GET":
                result = store.get(ident)
            elif len(parts) == 4 and parts[3] == "cancel" and method == "POST":
                if serverless:
                    handler._json(503, {"error": SERVERLESS_ERROR})
                    return True
                if not folder.exists():
                    raise FileNotFoundError()
                (folder / "cancel").touch()
                result = {"id": ident, "status": "cancelling"}
            elif len(parts) == 4 and parts[3] == "resume" and method == "POST":
                if serverless:
                    handler._json(503, {"error": SERVERLESS_ERROR})
                    return True
                _prepare_collider(handler)
                result = store.start(None, ident)
            elif len(parts) == 4 and parts[3] == "csv" and method == "GET":
                stream = io.StringIO()
                columns = [
                    "scenario",
                    "task",
                    "robot",
                    "status",
                    "failureReason",
                    "duration",
                    "pathLength",
                    "minimumBaseClearance",
                    "error",
                ]
                writer = csv.DictWriter(
                    stream, fieldnames=columns, extrasaction="ignore"
                )
                writer.writeheader()
                writer.writerows(store.get(ident)["results"])
                handler._send(200, stream.getvalue().encode(), "text/csv")
                return True
            elif len(parts) == 4 and parts[3] == "export" and method == "GET":
                store.send_export(handler, ident)
                return True
            elif (
                len(parts) == 4
                and re.fullmatch(
                    r"trial-\d{4}-(bowl|cup|plate)-(stretch|go2|g1)", parts[3]
                )
                and method == "GET"
            ):
                trial = json.loads((folder / (parts[3] + ".json")).read_text())
                config = json.loads((folder / "config.json").read_text())
                if store.verify_replay_assets:
                    verify_assets(config)
                result = {
                    "trial": trial,
                    "scenario": read_scenario(
                        folder / f"scenario-{trial['scenario']:04}.json",
                        trial["scenario"],
                    ),
                    "source": config["source"],
                }
            else:
                raise FileNotFoundError()
        else:
            raise FileNotFoundError()
        handler._json(200, result)
    except FileNotFoundError:
        handler._json(404, {"error": "Experiment artifact not found"})
    except (ValueError, TypeError, KeyError) as exc:
        handler._json(400, {"error": str(exc)})
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    config = freeze(json.loads(args.config.read_text()))
    store = Store(args.output)
    ident = uuid.uuid4().hex
    if not LOCK.acquire(False):
        raise SystemExit("Worker busy")
    write(store.path(ident) / "config.json", config)
    store.run(ident, config)
    print(json.dumps(store.get(ident), indent=2))


if __name__ == "__main__":
    main()
