"""Write the two synthetic rooms used by the calibrated-room tests: python scripts/make-room-fixtures.py [folder]

Everything here is drawn from the box lists below, so the files are free to redistribute. Each scan is stored in its own arbitrary
units and orientation. The true scale is kept in the JSON under "truth", for grading only: the calibration never reads it.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import struct
import sys
from hashlib import sha256

import numpy as np

# name, centre, full size, colour, splat spacing in metres. Room frame: metres, Z up, floor at 0.
ROOMS = {
    "galley": dict(
        title="Synthetic galley kitchen", up="-y", scale=.42, shift=(3.1, -.8, 1.7), seed=64000001,
        solids=[
            ("floor", (0, 0, -.05), (3.2, 2.6, .1), (.72, .66, .56), .045),
            ("wall_back", (0, 1.33, 1.1), (3.2, .06, 2.2), (.88, .86, .80), .05),
            ("wall_side", (-1.63, 0, 1.1), (.06, 2.6, 2.2), (.84, .85, .82), .05),
            ("counter", (0, 1.0, .45), (2.0, .60, .90), (.60, .46, .33), .02),
            ("fridge", (1.35, .97, .90), (.50, .65, 1.80), (.80, .82, .84), .035),
            ("bread_bin", (.02, 1.20, .97), (.30, .16, .14), (.44, .30, .22), .012),
        ],
        # What a column proposal makes of two small things on a counter: tall blocks that fill the air around them.
        proposals=[("column_tin", (-.15, .92, .505), (.22, .22, 1.01)), ("column_tea", (.12, .90, .945), (.10, .08, .09))],
        items=[
            dict(id="tin", label="tin", position=(-.15, .92, .95), dimensions=(.07, .07, .10), shape="cylinder", rgba=(.86, .24, .16, 1), massKg=.18),
            dict(id="tea-box", label="tea box", position=(.12, .90, .94), dimensions=(.07, .05, .08), shape="box", rgba=(.16, .44, .72, 1), massKg=.11),
        ],
        distances=[("Counter length", (-1.0, .70, .90), (1.0, .70, .90)), ("Fridge height", (1.10, .645, 0), (1.10, .645, 1.80)),
                   ("Counter depth", (1.0, .70, .90), (1.0, 1.30, .90))],
        check=("Counter height", (-1.0, .70, 0), (-1.0, .70, .90)),
    ),
    "reading-room": dict(
        title="Synthetic reading room", up="y", scale=1.73, shift=(-.6, .25, .9), seed=64000002,
        solids=[
            ("floor", (0, 0, -.05), (3.4, 3.0, .1), (.55, .42, .33), .045),
            ("wall_back", (0, 1.53, 1.1), (3.4, .06, 2.2), (.78, .80, .86), .05),
            ("bookcase", (-1.0, 1.35, .95), (.90, .30, 1.90), (.42, .28, .20), .035),
            ("sofa", (-1.2, -.2, .40), (.80, 1.70, .80), (.36, .46, .42), .035),
            ("low_table", (0, 0, .23), (.70, 1.0, .46), (.68, .52, .36), .018),
            ("lamp_foot", (-.24, .40, .56), (.12, .12, .20), (.86, .80, .62), .010),
        ],
        proposals=[("column_candle", (.05, -.14, .27), (.22, .22, .54)), ("column_notebook", (.08, .17, .48), (.14, .12, .045))],
        items=[
            dict(id="candle", label="candle", position=(.05, -.14, .49), dimensions=(.07, .07, .06), shape="cylinder", rgba=(.90, .78, .30, 1), massKg=.16),
            dict(id="notebook", label="notebook", position=(.08, .17, .4775), dimensions=(.09, .12, .035), shape="box", rgba=(.52, .20, .58, 1), massKg=.20),
        ],
        distances=[("Table length", (.35, -.5, .46), (.35, .5, .46)), ("Bookcase height", (-.55, 1.20, 0), (-.55, 1.20, 1.90)),
                   ("Sofa depth", (-1.6, -1.05, .80), (-.8, -1.05, .80))],
        check=("Bookcase width", (-1.45, 1.20, 1.90), (-.55, 1.20, 1.90)),
    ),
}
# Column-major rotation, raw scan → level. The same two conventions as src/viewer.ts.
LEVEL = {"-y": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float), "y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)}


def surface(centre, size, spacing):
    """Grid points on the six faces of a box, with a frame (two tangents and the normal) for each."""
    centre, half = np.array(centre, float), np.array(size, float) / 2
    points, frames = [], []
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        grids = [np.linspace(-half[k] + min(spacing / 2, half[k]), half[k] - min(spacing / 2, half[k]), max(2, round(2 * half[k] / spacing))) for k in (u, v)]
        a, b = (g.ravel() for g in np.meshgrid(*grids))
        for side in (-1, 1):
            p = np.zeros((len(a), 3))
            p[:, u], p[:, v], p[:, axis] = a, b, side * half[axis]
            frame = np.zeros((3, 3))
            frame[u, 0], frame[v, 1], frame[axis, 2] = 1, 1, 1
            points.append(p + centre)
            frames.append(np.repeat(frame[None], len(a), 0))
    return np.concatenate(points), np.concatenate(frames)


def round_surface(centre, size, spacing):
    """The same for an upright cylinder."""
    rx, ry, h = np.array(size, float) / 2
    turns = np.linspace(0, 2 * np.pi, max(12, round(2 * np.pi * rx / spacing)), endpoint=False)
    levels = np.linspace(-h + spacing / 2, h - spacing / 2, max(2, round(2 * h / spacing)))
    points, frames = [], []
    for t in turns:
        c, s = np.cos(t), np.sin(t)
        for z in levels:
            points.append((rx * c, ry * s, z)); frames.append(np.array([[-s, 0, c], [c, 0, s], [0, 1, 0]]))
    for r in np.arange(spacing / 2, 1.0001 * rx, spacing):
        for t in np.linspace(0, 2 * np.pi, max(5, round(2 * np.pi * r / spacing)), endpoint=False):
            for z in (-h, h):
                points.append((r * np.cos(t), r * np.sin(t) * ry / rx, z)); frames.append(np.eye(3))
    return np.array(points) + np.array(centre, float), np.array(frames)


def quaternions(frames):
    """x y z of unit quaternions with w >= 0. Every frame here is a proper or mirrored axis frame, so mirror the normal when needed."""
    out = np.zeros((len(frames), 3))
    for i, m in enumerate(frames):
        if np.linalg.det(m) < 0:
            m = m * [1, 1, -1]
        w = np.sqrt(max(0, 1 + np.trace(m))) / 2
        if w > 1e-6:
            q = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]]) / (4 * w)
        else:
            values, vectors = np.linalg.eigh(m)
            q = vectors[:, np.argmax(values)]
        out[i] = q
    return out


def write_spz(path, points, frames, colours, radii):
    """SPZ version 2, no harmonics: positions, alphas, colours, log scales, rotations."""
    n, bits = len(points), 12
    fixed = np.rint(points * (1 << bits)).astype(np.int64) & 0xFFFFFF
    packed = np.stack([fixed & 255, (fixed >> 8) & 255, (fixed >> 16) & 255], -1).astype(np.uint8)
    byte = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)
    scales = np.stack([radii, radii, radii * .12], -1)
    body = (packed.tobytes() + np.full(n, 250, np.uint8).tobytes() + byte(((colours - .5) / .282095 * .15 + .5) * 255).tobytes()
            + byte((np.log(scales) + 10) * 16).tobytes() + byte(quaternions(frames) * 127.5 + 127.5).tobytes())
    path.write_bytes(gzip.compress(struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, bits, 0, 0) + body, 9, mtime=0))


def make(name, folder):
    spec = ROOMS[name]
    rng = np.random.default_rng(spec["seed"])
    level, scale = LEVEL[spec["up"]], spec["scale"]
    raw = lambda p: (np.asarray(p, float) / scale) @ level + spec["shift"]     # rows: level.T applied to each point
    parts = [(*surface(c, s, gap), colour, gap) for _, c, s, colour, gap in spec["solids"]]
    for item in spec["items"]:
        shape = round_surface if item["shape"] == "cylinder" else surface
        parts.append((*shape(item["position"], item["dimensions"], .006), item["rgba"][:3], .006))
    points = np.concatenate([p for p, *_ in parts])
    frames = np.concatenate([level.T @ f for _, f, *_ in parts])
    colours = np.concatenate([np.repeat([c], len(p), 0) for p, _, c, _ in parts]) + rng.normal(0, .018, (len(points), 1))
    radii = np.concatenate([np.full(len(p), gap * .62 / scale) for p, _, _, gap in parts])
    scan = folder / f"{name}.spz"
    write_spz(scan, raw(points), frames, np.clip(colours, 0, 1), radii)

    def distance(entry):
        # A person clicks a few millimetres off and reads a tape to the nearest millimetre or so.
        label, a, b = entry
        a, b = np.array(a, float), np.array(b, float)
        return dict(name=label, a=raw(a + rng.normal(0, .002, 3)).round(6).tolist(), b=raw(b + rng.normal(0, .002, 3)).round(6).tolist(),
                    metres=round(float(np.linalg.norm(a - b) + rng.normal(0, .002)), 3), sigmaM=.005)

    base = np.eye(4)
    base[:3, :3] = level
    base[:3, 3] = -level @ np.array(spec["shift"], float)
    boxes = [dict(id=n, name=n.replace("_", " ").capitalize(), type="box", role="floor" if n == "floor" else "wall" if n.startswith("wall") else "surface" if n in ("counter", "low_table") else "obstacle",
                  position=list(map(float, c)), size=list(map(float, s)), quaternion=[1, 0, 0, 0]) for n, c, s, *_ in spec["solids"]]
    boxes += [dict(id=n, name=n.replace("_", " ").capitalize(), type="box", role="obstacle", source="geometry-proposal", position=list(map(float, c)),
                   size=list(map(float, s)), quaternion=[1, 0, 0, 0]) for n, c, s in spec["proposals"]]
    items = [dict(item, position=list(map(float, item["position"])), dimensions=list(map(float, item["dimensions"])), rgba=list(map(float, item["rgba"])),
                  quaternion=[1, 0, 0, 0], movable=True, reviewed=True, assetId=None,
                  # A person draws the box a centimetre larger than the thing.
                  replaces=dict(position=list(map(float, item["position"])), size=[round(v + .02, 4) for v in item["dimensions"]]))
             for item in spec["items"]]
    data = dict(name=spec["title"], license="CC0-1.0. Generated by scripts/make-room-fixtures.py",
                source=dict(fileName=scan.name, sha256=sha256(scan.read_bytes()).hexdigest(), bytes=scan.stat().st_size, format="spz",
                            axes=dict(up=spec["up"]), synthetic=True),
                calibration=dict(base=base.T.ravel().round(12).tolist(), references=[distance(d) for d in spec["distances"]], check=distance(spec["check"])),
                environment=dict(reviewed=True, colliders=boxes), objects=items, truth=dict(metresPerUnit=scale, splats=len(points)))
    (folder / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n")
    print(f"{name}: {len(points):,} splats, {scan.stat().st_size/1000:.0f} kB")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "tests/fixtures/rooms"
    target.mkdir(parents=True, exist_ok=True)
    for room in ROOMS:
        make(room, target)
