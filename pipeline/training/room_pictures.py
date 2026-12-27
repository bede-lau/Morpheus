"""Pictures of an object of a measured room, taken from the model that a person chose for it in the Builder.

The object stands alone on a plain table and is photographed all around, from two heights, near and far, in warm, neutral and
cool light. Nothing of the room is used: not where the object stands, not how it is turned, not the light there. Recognition may
use these pictures when the name alone leaves it unsure. It never replaces the name, and a match by picture is reported as one.
"""
from __future__ import annotations

import math

import numpy as np

SIDE = 160                      # pixels of one picture
FILL = 1 / 1.35                 # share of the picture that the object takes, as in the camera's crops
TURNS = 8
TABLE = np.array((168, 164, 158))
HEIGHTS = (35., 60.), (.45, .8)         # degrees above the table, and distance in m that goes with it
LIGHTS = (((.5, .3, .81), (1.06, 1., .90)), ((-.4, .5, .77), (1., 1., 1.)), ((.1, -.6, .79), (.90, .97, 1.06)))


def lit(triangles, colours, light, tint, ambient=.55):
    """Colours under a lamp in the direction `light`. Faces turned away from it are darker."""
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = ambient + (1.15 - ambient) * np.clip(normals @ (np.array(light) / np.linalg.norm(light)), 0, 1)
    return np.clip(np.rint(colours * shade[:, None] * np.array(tint)), 0, 255).astype(np.uint8)


def photograph(triangles, colours, *, turn, height, distance, light, tint):
    """One square picture. `triangles` are in metres about the centre of the object."""
    from .vision_camera import FAR, _draw
    turn, height = math.radians(turn), math.radians(height)
    forward = -np.array((math.cos(turn) * math.cos(height), math.sin(turn) * math.cos(height), math.sin(height)))
    right = np.array((-math.sin(turn), math.cos(turn), 0.))
    axes = np.stack((right, np.cross(forward, right), forward), axis=1)
    points = triangles @ axes + (0, 0, distance)
    flat = points[..., :2] / points[..., 2:]
    low, high = flat.min(axis=(0, 1)), flat.max(axis=(0, 1))
    focal = FILL * SIDE / float((high - low).max())
    cx, cy = (SIDE - 1) / 2 - focal * (low + high) / 2
    projection = focal, focal, cx, cy, np.arange(SIDE)[None, :], np.arange(SIDE)[:, None]
    rgb = np.broadcast_to(np.clip(np.rint(TABLE * np.array(tint)), 0, 255).astype(np.uint8), (SIDE, SIDE, 3)).copy()
    _draw(points, lit(triangles, colours, light, tint), np.full((SIDE, SIDE), 1 / FAR, np.float32), rgb, projection)
    return rgb


def pictures(item):
    """All pictures of an item of `room_manipulation.Place`."""
    out = []
    for i in range(TURNS):
        for k, (height, distance) in enumerate(zip(*HEIGHTS)):
            light, tint = LIGHTS[(i + k) % len(LIGHTS)]
            out.append(photograph(item["triangles"], item["colours"], turn=360 / TURNS * (i + k / 2), height=height, distance=distance, light=light, tint=tint))
    return out


# On development scenes other models reached .85 and the right one mostly .85 to .95. The limit for a saved camera picture (.90)
# is for two pictures by the same camera.
ALIKE = .87
COLOUR = .12                    # largest distance from the mean colour of some picture, brightness left out. Another lamp gives about .07
GREY = 128                      # behind an object that is cut out


def cut_out(picture):
    """The object alone on grey, like `Candidate.foreground`. The first pixel shows the table."""
    out = picture.copy()
    out[np.all(picture == picture[0, 0], axis=-1)] = GREY
    return out


def tone(crop):
    """Mean colour of a cut-out object without its brightness."""
    mean = crop[np.any(crop != GREY, axis=-1)].astype(float)
    mean = mean.mean(axis=0) if len(mean) else np.ones(3)
    return mean / max(mean.sum(), 1e-9)


_encoded = {}                   # what the pictures of a model look like to the recogniser; making them takes some seconds


class Album:
    """The pictures of one object, made only when recognition asks for them."""
    def __init__(self, item):
        self.item = item

    def _pictures(self, model):
        key = self.item["asset"], self.item["dimensions"], self.item["rgba"], id(model)
        if key not in _encoded:
            crops = [cut_out(p) for p in pictures(self.item)]
            looks = np.concatenate([np.asarray(model.embed(crops[i:i + 8]), dtype=float) for i in range(0, len(crops), 8)])
            while len(_encoded) >= 16:
                _encoded.pop(next(iter(_encoded)))
            _encoded[key] = looks, np.stack([tone(c) for c in crops])
        return _encoded[key]

    def alike(self, crops, model):
        """How much each cut-out object looks like the most similar picture, from -1 to 1. Another colour counts as no likeness."""
        known, tones = self._pictures(model)
        looks = np.concatenate([np.asarray(model.embed(crops[i:i + 8]), dtype=float) for i in range(0, len(crops), 8)]) @ known.T
        far = np.linalg.norm(np.stack([tone(c) for c in crops])[:, None] - tones, axis=2).min(axis=1)
        return np.where(far <= COLOUR, looks.max(axis=1), -1.)
