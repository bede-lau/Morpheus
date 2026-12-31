"""Prepare separate Y-up GLBs for a source-grounded GSO camera experiment.

Only accepts centered, uniformly scaled meshes retaining the original scan
coordinates. No class names, camera results or recognition targets inform
the rotation. Source metadata is retained for provenance, never inference.
"""

import argparse
import json
import struct
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.local_props import MAX_BYTES, _chunks, _read_mesh


def orient(data, metadata):
    if metadata.get("source") != "Google Scanned Objects":
        raise ValueError("Expected Google Scanned Objects metadata")
    info = metadata["glb_processing"]
    if info["normalization"] != "center_aabb_to_origin+scale_max_extent_to_1":
        raise ValueError("Unknown normalization")
    span = np.asarray(info["orig_extents"], dtype=float)
    center = np.asarray(info["orig_aabb_center"], dtype=float)
    if (
        span.shape != (3,)
        or center.shape != (3,)
        or not np.isfinite([span, center]).all()
        or min(span) <= 0
        or not np.allclose(info["applied_translation"], -center, rtol=0, atol=1e-7)
        or not np.isclose(info["applied_scale"], 1 / max(span))
    ):
        raise ValueError("Inconsistent source bounds")
    # Source scans are in metres. Require an unambiguous floor on Z and
    # both horizontal coordinates centered near the origin, away from it
    # at their minima. Reject centered scans with no source floor evidence.
    low = center - span / 2
    if abs(low[2]) > 0.0002 or max(low[:2]) > -0.005 or max(abs(center[:2])) > 0.002:
        raise ValueError("No unique source Z floor")
    if len(data) > MAX_BYTES:
        raise ValueError("Oversized input")
    doc, payload = _chunks(data)
    if (
        len(doc["scenes"]) != 1
        or len(doc["scenes"][0]["nodes"]) != 1
        or any(
            {"matrix", "rotation", "translation", "scale"} & node.keys()
            for node in doc["nodes"]
        )
    ):
        raise ValueError("Expected one untransformed source scene")
    # Undo the regular reader's Y-up conversion for this validation only.
    triangles, _ = _read_mesh(doc, payload)
    source = triangles[:, :, [0, 2, 1]] * (1, 1, -1)
    final = span / max(span)
    if (
        len(source) != info["faces"]
        or not np.allclose(final, info["final_extents"], rtol=0, atol=1e-6)
        or not np.allclose(source.min((0, 1)), -final / 2, rtol=0, atol=1e-6)
        or not np.allclose(source.max((0, 1)), final / 2, rtol=0, atol=1e-6)
    ):
        raise ValueError("Mesh and source metadata differ")
    # glTF matrices are column-major. Rotate -90 degrees around X,
    # mapping (x,y,z) to (x,z,-y). Leave the binary chunk untouched.
    root = doc["scenes"][0]["nodes"][0]
    doc["nodes"][root]["matrix"] = [1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    binary = data[20 + struct.unpack_from("<I", data, 12)[0] :]
    result = (
        struct.pack(
            "<4sIII4s", b"glTF", 2, 20 + len(header) + len(binary), len(header), b"JSON"
        )
        + header
        + binary
    )
    if len(result) > MAX_BYTES or not np.array_equal(
        _read_mesh(*_chunks(result))[0], source
    ):
        raise ValueError("Reader did not reproduce the original coordinates")
    return result


def prepare(folder, output):
    files = sorted(folder.glob("*.glb"))
    if not files:
        raise ValueError("No source GLBs")
    prepared = []
    for path in files:
        raw = path.read_bytes()
        sidecar = path.with_suffix(".json").read_bytes()
        result = orient(raw, json.loads(sidecar))
        prepared.append((path, sidecar, sha256(raw).hexdigest(), result))
    output.mkdir(exist_ok=False)
    for path, sidecar, original, result in prepared:
        (output / path.name).write_bytes(result)
        (output / path.with_suffix(".json").name).write_bytes(sidecar)
        print(path.name, original, sha256(result).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.folder, args.output)
