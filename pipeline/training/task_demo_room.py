"""Synthetic metric work cell for sequence development, not a qualification room."""

import numpy as np

from .room_manipulation import workplace
from .scan_room import ScanRoom, SizedObject

NAME = "sequence-demo"
PROMPT = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."


def landmark(name, candidates):
    """In the demo, look for a broad neutral sink or a warm brown tabletop."""
    matches = []
    for candidate in candidates:
        if candidate.surface_rgb is None or candidate.grasp_cloud is None:
            continue
        points, support = candidate.grasp_cloud
        short = min(np.ptp(points[:, :2], axis=0))
        if short < 0.10 or np.median(points[:, 2]) - support > short:
            continue
        r, g, b = np.median(candidate.surface_rgb, axis=0)
        neutral = min(r, g, b) >= 0.72 * max(r, g, b)
        brown = 1.45 * g < r and g > 1.2 * b
        if (name == "sink" and neutral) or (name == "table" and brown):
            matches.append(candidate.grasp_cloud)
    if len(matches) == 1:
        return matches[0], "seen"
    return None, "ambiguous" if matches else "absent"


def _object(label, xy, shape, dimensions, mass, rgba):
    return SizedObject(
        label,
        xy,
        shape,
        max(dimensions[:2]) / 2,
        dimensions[2] / 2,
        mass,
        rgba,
        dimensions=dimensions,
        inertia=tuple(
            mass * (dimensions[(i + 1) % 3] ** 2 + dimensions[(i + 2) % 3] ** 2) / 12
            for i in range(3)
        ),
        friction=(1.0, 0.01, 0.001),
        ident=label,
    )


def place():
    area = ScanRoom(
        NAME,
        (-0.33, -0.4, 0.33, 0.4),
        0.74,
        0.9,
        (
            _object(
                "mug",
                (0.05, -0.31),
                "cylinder",
                (0.058, 0.058, 0.061),
                0.10,
                (0.10, 0.33, 0.87, 1.0),
            ),
            _object(
                "sink",
                (-0.02, -0.09),
                "box",
                (0.125, 0.125, 0.045),
                0.30,
                (0.48, 0.53, 0.59, 1.0),
            ),
            _object(
                "sponge",
                (0.05, 0.23),
                "box",
                (0.085, 0.054, 0.030),
                0.035,
                (0.89, 0.71, 0.19, 1.0),
            ),
            _object(
                "table",
                (-0.05, 0.08),
                "box",
                (0.14, 0.14, 0.045),
                0.30,
                (0.46, 0.29, 0.15, 1.0),
            ),
        ),
        (),
        (),
        0.008,
        statics=(
            (
                "counter",
                (0.0, 0.0, 0.71),
                (1.0, 0.0, 0.0, 0.0),
                (0.66, 0.80, 0.06),
                (0.9, 0.008, 0.001),
                "support",
            ),
        ),
        cell=(
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ),
        digest="synthetic-metric-v1",
        title="G1 sequence development room",
    )
    return workplace({"id": NAME, "digest": area.digest}, area=area)
