"""Deterministic stand-ins for the private inventory benchmark inputs.

make-surrogate-inventory.py OUT [--meshes 340] [--seed 1]

OUT must not exist. It is created here so that nothing is ever overwritten.

Writes OUT/props/*.glb, OUT/sensors/*.npz and OUT/manifest.json for
benchmark-preview-inventory.py. These are random painted solids and nominal
pinhole cameras. Their scores compare two revisions on identical inputs and
are not comparable with scores from the calibrated cameras or scanned props.
"""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path

import numpy as np
import trimesh

# Vertical field of view in degrees for a 640x480 pinhole, one per profile.
CAMERAS = {
    "go2": 58.0,
    "iiwa": 52.0,
    "jaco": 55.0,
    "kinova3": 50.0,
    "panda": 57.0,
    "g1-pantry": 60.0,
    "so101": 62.0,
    "stretch": 54.0,
    "ur5e": 48.0,
    "xarm7": 46.0,
}
PAINTS = np.array(
    [[190, 50, 40], [40, 90, 170], [210, 180, 60], [70, 140, 80], [200, 200, 195]]
)


def _part(rng):
    kind = rng.integers(4)
    size = rng.uniform(0.35, 1.0, 3)
    if kind == 0:
        mesh = trimesh.creation.box(extents=size)
    elif kind == 1:
        sides = int(rng.integers(5, 14))
        mesh = trimesh.creation.cylinder(size[0] / 2, size[2], sections=sides)
    elif kind == 2:
        sides = int(rng.integers(4, 12))
        mesh = trimesh.creation.cone(size[0] / 2, size[2], sections=sides)
    else:
        mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
        mesh.apply_scale(size)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def _solid(rng):
    # A few repeated paints, so colour alone rarely identifies an object.
    parts, base = [], 0.0
    for _ in range(int(rng.integers(1, 3))):
        mesh = _part(rng)
        height = mesh.extents[2]
        shift = [*rng.uniform(-0.15, 0.15, 2), base + height / 2]
        mesh.apply_translation(shift)
        base += height * rng.uniform(0.7, 1.0)
        color = PAINTS[rng.integers(len(PAINTS))] + rng.integers(-12, 13, 3)
        parts.append((mesh, color / 255))
    return parts


def _glb(parts):
    payload = b""
    views, accessors, primitives, materials = [], [], [], []
    for mesh, color in parts:
        # glTF is Y up. The loader maps (x, y, z) to (x, -z, y).
        points = np.asarray(mesh.vertices, "<f4")[:, [0, 2, 1]] * [1, 1, -1]
        points = points.astype("<f4")
        faces = np.asarray(mesh.faces, "<u2").ravel()
        for data, kind, component, count in (
            (points, "VEC3", 5126, len(points)),
            (faces, "SCALAR", 5123, len(faces)),
        ):
            views.append(
                {"buffer": 0, "byteOffset": len(payload), "byteLength": data.nbytes}
            )
            accessors.append(
                {
                    "bufferView": len(views) - 1,
                    "componentType": component,
                    "count": count,
                    "type": kind,
                }
            )
            payload += data.tobytes()
            payload += b"\0" * (-len(payload) % 4)
        primitives.append(
            {
                "attributes": {"POSITION": len(accessors) - 2},
                "indices": len(accessors) - 1,
                "material": len(materials),
            }
        )
        materials.append(
            {"pbrMetallicRoughness": {"baseColorFactor": [*color.tolist(), 1.0]}}
        )
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}],
        "materials": materials,
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": len(payload)}],
    }
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(payload))
        + struct.pack("<I4s", len(text), b"JSON")
        + text
        + struct.pack("<I4s", len(payload), b"BIN\0")
        + payload
    )


def _name(i):
    letters = "".join(chr(97 + (i // 26**k) % 26) for k in (1, 0))
    return f"solid-{letters}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--meshes", type=int, default=340)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not 92 <= args.meshes <= 676:
        parser.error("Expected between 92 and 676 meshes")
    try:
        args.out.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Output path already exists: {args.out}")
    for folder in ("props", "sensors"):
        (args.out / folder).mkdir()
    rng = np.random.default_rng(args.seed)
    for i in range(args.meshes):
        (args.out / "props" / f"{_name(i)}.glb").write_bytes(_glb(_solid(rng)))
    manifest = []
    for profile, fovy in CAMERAS.items():
        focal = 240 / np.tan(np.deg2rad(fovy) / 2)
        k = np.array([[focal, 0, 319.5], [0, focal, 239.5], [0, 0, 1.0]])
        path = args.out / "sensors" / f"{profile}.npz"
        np.savez(path, intrinsics=k)
        digest = sha256(path.read_bytes()).hexdigest()
        manifest.append({"sha256": digest, "profile": profile})
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
