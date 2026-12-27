"""Read-only office tour. Regenerate Matt's three plans using the current planner.

The public Spark fireplace sample has no companion mesh. Its approximate collision
columns and landmarks come from PR #2. No visitor data or recorded runs are loaded.
"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .export import validate_manifest, validate_physics
from .read_api import ROBOTS
from .task_planner import World, plan_task, slugify
from .landmarks import find_door, landmark, rect_distance, split_boxes

REPO = Path(__file__).resolve().parents[1]
ENV_ID = "office"
SCENE = Path(__file__).parent / "fixtures/office.json"
TASKS = ("put the book in the bin", "bring the book to the armchair", "go to the fireplace")

# Anchors in the shared world frame (metres, Z-up), from Terra detections lifted to 3D.
# Each landmark rect is the union of collision columns within `radius` of the anchor.
ANCHORS = [
    # id, label, kind, anchor xy, radius, usable top (m; None = tallest column)
    # The reachable floor is the rug strip down the middle (x -0.95..0.75); low book piles (0.2-0.3 m) block the rest.
    ("armchair", "Reading armchair", "table", (-1.55, 0.40), 0.05, 0.55),
    ("table", "Side table", "table", (1.10, -2.20), 0.30, None),
    ("bin", "Waste bin", "counter", (-0.90, 1.16), 0.08, 0.55),
    ("fireplace", "Fireplace", "counter", (0.40, 0.75), 0.10, 0.45),
]
BOOK = {"position": (1.22, -2.17), "size": (0.16, 0.22, 0.0324)}


def load_scene(path=SCENE):
    return json.loads(Path(path).read_text())


def _cluster(boxes, xy, radius):
    p = np.array(xy, float)
    near = [b for b in boxes if rect_distance([p], [b["rect"]])[0] <= radius]
    if not near:
        raise ValueError(f"no collision columns near anchor {xy}")
    rects = np.array([b["rect"] for b in near])
    return (float(rects[:, 0].min()), float(rects[:, 1].min()), float(rects[:, 2].max()), float(rects[:, 3].max())), near


def compute_office_landmarks(scene=None):
    """Same shape as landmarks.compute_landmarks(): {landmarks, door, floor, floorZ, rects, boxes, notes, mesh, meshClearance}."""
    scene = scene or load_scene()
    floor, floor_z, boxes = split_boxes(scene)
    rects = [b["rect"] for b in boxes]
    out = []
    for ident, label, kind, xy, radius, top in ANCHORS:
        rect, near = _cluster(boxes, xy, radius)
        height = top if top is not None else max(b["top"] for b in near)
        out.append(landmark(ident, label, kind, rect, height))
    table = next(lm for lm in out if lm["id"] == "table")
    bx, by = BOOK["position"]
    sx, sy, sz = BOOK["size"]
    top = table["size"][2]
    out.append({"id": "object_1", "label": "Book (Terra detection on the side table)", "kind": "object",
                "position": [bx, by, round(top + sz / 2, 4)], "size": [sx, sy, sz],
                "objectId": "office-book-1", "assetId": "morpheus_book", "category": "book",
                "halfHeight": sz / 2, "meshPosition": [bx, by, round(top + sz / 2, 4)]})
    door = find_door(floor, rects)
    spawn = np.array(door["spawn"], float)
    half = 0.3
    out.append(landmark("door", "Study door", "door", (spawn[0] - half, spawn[1] - half, spawn[0] + half, spawn[1] + half), 2.0))
    notes = ["Office colliders are splat-only columns from the environment builder (no companion mesh for this scan).",
             "Armchair, side table, bin and fireplace are anchored on gpt-6.1-terra detections lifted to 3D.",
             "Scale is assumed. These are planned paths, not physical grasp trials."]
    return {"environmentId": ENV_ID, "landmarks": out, "door": door, "floor": floor, "floorZ": floor_z, "rects": rects, "boxes": boxes,
            "notes": notes, "mesh": None, "meshClearance": None, "droppedBoxes": [], "spawnLabel": "Spawned at the study door"}


URL = "https://sparkjs.dev/assets/splats/fireplace.spz"
SOURCE_SHA = "f11fe4c9bbf0c5aaff9ce4886e59cc8e325f4bacca535a934eb0ab813b7437a0"
BASE = "/api/office"


@lru_cache(maxsize=1)
def tour():
    scene = validate_manifest(load_scene())
    info = compute_office_landmarks(scene)
    book = next(lm for lm in info["landmarks"] if lm["kind"] == "object")
    asset = json.loads((REPO/"output/simready/prepared/morpheus_book/metadata.json").read_bytes())
    if not np.allclose(asset["dimensions"], book["size"]):
        raise ValueError("Office book dimensions have changed")
    placement = dict(id=book["objectId"], assetId=asset["id"], asset=asset,
                     position=book["position"], quaternion=[1,0,0,0], scale=1, chosenBy="manual",
                     selection=dict(position=book["position"], size=[.26,.30,.10]))
    transform = scene["source"]["transform"]
    objects = dict(version=1, kind="simready-replacements", units="m", upAxis="Z", revision=1,
                   interactionValidated=False, source=dict(sha256=SOURCE_SHA, transform=transform),
                   replacements=[placement])
    revision = sha256(json.dumps([scene,info["landmarks"],objects],sort_keys=True).encode()).hexdigest()
    tasks = [dict(task=t,slug=slugify(t)) for t in TASKS]
    default = tasks[0]["slug"]
    return dict(version=1, id=ENV_ID, revision=revision, scene=scene, validation=validate_physics(scene),
                visual=dict(splatUrl=URL, meshUrl=None, sourceSha256=SOURCE_SHA,
                            sourceUpAxis="Y-down", transform=transform),
                replays={r:dict(status="available",url=f"{BASE}/tasks/{default}/{r}") for r in ROBOTS},
                objects=objects, tasks=tasks)


@lru_cache(maxsize=len(TASKS)*len(ROBOTS))
def replay(task, robot):
    data = tour()
    world = World(info=compute_office_landmarks(data["scene"]))
    return plan_task(task,robot,world,data["revision"],use_openai=False)


def read(path):
    if path == BASE:
        return tour()
    for task in TASKS:
        for robot in ROBOTS:
            if path == f"{BASE}/tasks/{slugify(task)}/{robot}":
                return replay(task,robot)
    return None
