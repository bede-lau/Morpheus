"""Synthetic metric work cell for sequence development, not a qualification room."""

import numpy as np

from .room_manipulation import workplace
from .scan_room import ScanRoom, SizedObject

NAME = "sequence-demo"
PROMPT = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."
SWATCHES = {
    "blue mug": (26, 84, 222),
    "mug": (26, 84, 222),
    "sink": (122, 135, 150),
    "sponge": (227, 181, 48),
    "table": (117, 74, 38),
}


def select(name, candidates):
    """Read the demo's calibrated colour swatches on live, separate depth surfaces."""
    swatch = SWATCHES.get(name)
    if swatch is None:
        return None, "absent"
    matches = []
    for candidate in candidates:
        pixels = candidate.surface_rgb
        if (
            pixels is not None
            and np.mean(np.linalg.norm(pixels.astype(float) - swatch, axis=1) <= 12)
            >= 0.90
        ):
            matches.append(candidate.grasp_cloud)
    if len(matches) == 1:
        return matches[0], "seen"
    return None, "ambiguous" if matches else "absent"


def embed(crop):
    pixels = crop.reshape(-1, 3).astype(float)
    palette = np.array(list(dict.fromkeys(SWATCHES.values())))
    weights = np.mean(np.linalg.norm(pixels[:, None] - palette, axis=2) <= 12, axis=0)
    return (weights / max(np.linalg.norm(weights), 1e-9)).tolist()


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
