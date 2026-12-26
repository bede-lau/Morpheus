#!/usr/bin/env python3
"""Two plain models for measured rooms: a book and a chopping board. Flat on top, so other things can stand on them.

Made from coloured boxes, CC0. Same files as a prepared SimReady model, so the Builder and Discover find them by themselves.
"""
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "output/simready/prepared"
# Each box: low corner, high corner, colour. Metres, Z up.
PAGES, COVER, GOLD = (.93, .90, .80), (.60, .10, .12), (.90, .74, .36)
WOOD, DARK, HOLE = (.80, .60, .37), (.70, .49, .28), (.28, .19, .11)


def book():
    x, y, z, t = .080, .110, .032, .003
    rows = [((-x, -y, 0), (x, y, t), COVER), ((-x, -y, z - t), (x, y, z), COVER), ((-x, -y, t), (-x + t, y, z - t), COVER),
            ((-x + t, -y + .004, t), (x - .004, y - .004, z - t), PAGES)]
    top = lambda a, b, c, d: ((a, b, z), (c, d, z + .0004), GOLD)
    rows += [top(-.052, .060, .052, .066), top(-.052, -.066, .052, -.060), top(-.040, .016, .040, .030), top(-.026, -.006, .026, .004), top(-.018, -.046, .018, -.040)]
    # Page edges show as thin lines on the three open sides.
    rows += [((x - .0042, -y + .004, h), (x - .0038, y - .004, h + .0008), (.74, .70, .60)) for h in np.arange(.007, z - .006, .004)]
    rows += [((-x + t, s * (y - .004) - .0002, h), (x - .004, s * (y - .004) + .0002, h + .0008), (.74, .70, .60)) for s in (-1, 1) for h in np.arange(.007, z - .006, .004)]
    return "book", "red book", rows


def board():
    x, y, z = .085, .135, .018
    edges = np.linspace(-x, x, 8)
    rows = [((a, -y, 0), (b, y, z), WOOD if i % 2 else DARK) for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    rows += [((-.022, y - .034, z), (.022, y - .020, z + .0004), HOLE)]
    return "chopping board", "wooden chopping board", rows


def write(ident, category, name, rows):
    corners = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    faces = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    low, high = np.min([r[0] for r in rows], axis=0), np.max([r[1] for r in rows], axis=0)
    centre, colours = (low + high) / 2, sorted({r[2] for r in rows})
    data, views, accessors, primitives, count = b"", [], [], [], 0

    def add(array, target, kind, component):
        nonlocal data
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=array.nbytes, target=target))
        info = dict(bufferView=len(views) - 1, componentType=component, count=len(array), type=kind)
        if kind == "VEC3":
            info.update(min=array.min(axis=0).tolist(), max=array.max(axis=0).tolist())
        accessors.append(info)
        data += array.tobytes() + b"\0" * (-array.nbytes % 4)
        return len(accessors) - 1

    for number, colour in enumerate(colours):
        flat = np.concatenate([(np.array(a) + corners * np.subtract(b, a) - centre)[faces].reshape(-1, 3) for a, b, c in rows if c == colour]).astype("<f4")
        triangles = flat.reshape(-1, 3, 3)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.repeat(normals / np.linalg.norm(normals, axis=1, keepdims=True), 3, axis=0).astype("<f4")
        count += len(triangles)
        primitives.append(dict(attributes=dict(POSITION=add(flat, 34962, "VEC3", 5126), NORMAL=add(normals, 34962, "VEC3", 5126)),
                               indices=add(np.arange(len(flat), dtype="<u2")[:, None], 34963, "SCALAR", 5123), material=number))
    doc = dict(asset=dict(version="2.0", generator="morpheus make-room-models"), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(name=name, mesh=0)], meshes=[dict(primitives=primitives)],
               materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[*c, 1.], metallicFactor=0., roughnessFactor=.8)) for c in colours],
               buffers=[dict(byteLength=len(data))], bufferViews=views, accessors=accessors)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    folder = OUT / ident
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.glb").write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(data)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(data), b"BIN\0") + data)
    (folder / "metadata.json").write_text(json.dumps(dict(
        id=ident, category=category, name=name, sourceUrl="https://github.com/bede-lau/Morpheus/blob/main/scripts/make-room-models.py", license="CC0-1.0", attribution="Morpheus", revision="1", meshCount=1, triangles=count,
        units="m", upAxis="Z", sourceMetersPerUnit=1., sourceUpAxis="Z", sourceCenterMeters=[0., 0., 0.], dimensions=(high - low).round(6).tolist()), indent=2) + "\n")
    picture = Image.new("RGB", (384, 384), (245, 245, 245))
    draw = ImageDraw.Draw(picture)
    view = np.array([(.82, -.57, 0), (.35, .50, .79)]) * 1150
    boxes = [(np.array(a) + corners * np.subtract(b, a) - centre, c) for a, b, c in rows]
    for box, colour in sorted(boxes, key=lambda r: (r[0][:, 2].max(), -(r[0].mean(0) @ (.35, .50, 0)))):
        at = box @ view.T * (1, -1) + 192
        for corners_of, shade in (((0, 4, 5, 1), .72), ((0, 1, 3, 2), .6), ((1, 3, 7, 5), 1.)):
            draw.polygon([tuple(at[i]) for i in corners_of], fill=tuple(round(255 * v * shade) for v in colour))
    picture.save(folder / "preview.jpg", quality=90)
    print(ident, count, "triangles", (high - low).round(4).tolist())


if __name__ == "__main__":
    for make in (book, board):
        category, name, rows = make()
        write("morpheus_" + category.replace(" ", "_"), category, name, rows)
