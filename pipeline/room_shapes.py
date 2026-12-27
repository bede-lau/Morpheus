"""What the prepared 3D models of a room's objects look like, and what of them is solid. One shape for lifting, pushing, doors, the room checks and the page."""
from __future__ import annotations

from functools import lru_cache
import math
import os
from pathlib import Path

import numpy as np

FINEST = .006                   # m: longer triangles of a model are cut, so that a printed picture still shows
SLICE = .010                    # m: how finely a model with a handle is cut to make it solid
AROUND = np.array([(math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)) for a in np.arange(16) * math.pi / 8 for b in np.arange(-3, 4) * math.pi / 6])
MODELS = Path(__file__).resolve().parents[1] / "output/simready/prepared"


def _models():
    return Path(os.environ.get("MORPHEUS_ROOM_MODELS", MODELS))


@lru_cache(maxsize=12)
def model(ident):
    """Triangles of a prepared model in a unit box about its centre, and their colours. None if it is not on this computer."""
    from .training.local_props import _chunks, _read_mesh
    path = _models() / ident / "model.glb"
    if not path.is_file() or path.stat().st_size > 32 * 2 ** 20:
        return None
    triangles, colours = _read_mesh(*_chunks(path.read_bytes()), max_vertices=200_000, max_triangles=120_000, max_texture_side=8192, finest=FINEST)
    # The reader turns Y-up files upright. Prepared models already stand along Z, as the browser draws them, so turn them back.
    triangles = np.stack([triangles[..., 0], triangles[..., 2], -triangles[..., 1]], axis=-1)
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    return ((triangles - (low + high) / 2) / (high - low)).astype(np.float32), colours


def oval(item):
    return item["shape"] == "cylinder" and abs(item["dimensions"][0] - item["dimensions"][1]) > 1e-6


def solid_slices(item):
    """The solid of a round thing with a handle: its model cut across its long side, each slice filled. None for anything else.

    `item` needs `shape`, `dimensions` and `assetId`. One oval around body and handle would be solid where the camera sees nothing, and a finger
    would land on it. The size stays the recorded one. Without its model on this computer the thing stays an oval."""
    if not oval(item) or not item.get("assetId"):
        return None
    return _slices(item["assetId"], tuple(float(v) for v in item["dimensions"]))


@lru_cache(maxsize=64)
def _slices(ident, dimensions):
    look = model(ident)
    return None if look is None else cut(look[0] * np.array(dimensions), int(dimensions[1] > dimensions[0]))


def cut(triangles, axis):
    """The outermost points of each slice across this axis."""
    ends = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3).astype(float)
    ends = np.take_along_axis(ends, np.argsort(ends[..., axis], axis=1)[..., None], axis=1)
    low, high = ends[:, 0, axis], ends[:, 1, axis]
    cuts = np.linspace(low.min(), high.max(), math.ceil((high.max() - low.min()) / SLICE) + 1)
    slices = []
    for a, b in zip(cuts, cuts[1:]):
        points = [ends[(ends[..., axis] >= a) & (ends[..., axis] <= b)]]
        for level in (a, b):
            across = (low < level) & (high > level)
            share = (level - low[across]) / (high - low)[across]
            points.append(ends[across, 0] + share[:, None] * (ends[across, 1] - ends[across, 0]))
        points = np.concatenate(points)
        slices.append(points[np.unique(np.argmax(points @ AROUND.T, axis=0))])      # MuJoCo fills what lies between them
    return tuple(slices)
