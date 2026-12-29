"""The source-specific orientation experiment never changes ordinary loading."""

import json
import runpy
import struct
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training.local_props import _chunks, _read_mesh

API = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts" / "prepare-gso-orientation.py")
)


def example(x=10, y=15, z=20):
    span = np.array([x, y, z]) / 100
    bounds = span / span.max()
    position = (np.array([[-1, -1, -1], [1, -1, 1], [1, 1, -1]]) * bounds / 2).astype(
        "<f4"
    )
    binary = position.tobytes()
    doc = {
        "asset": {"version": "2.0"},
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteLength": len(binary)}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
        ],
    }
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    data = (
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(text) + len(binary), len(text), b"JSON"
        )
        + text
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )
    sidecar = {
        "source": "Google Scanned Objects",
        "glb_processing": {
            "normalization": "center_aabb_to_origin+scale_max_extent_to_1",
            "orig_extents": span.tolist(),
            "orig_aabb_center": [0, 0, span[2] / 2],
            "applied_translation": [0, 0, -span[2] / 2],
            "applied_scale": 1 / span.max(),
            "final_extents": bounds.tolist(),
            "faces": 1,
        },
    }
    return data, sidecar, position


@given(st.integers(2, 30), st.integers(2, 30), st.integers(2, 30))
def test_roundtrip_preserves_positions_and_binary(x, y, z):
    source, metadata, original = example(x, y, z)
    result = API["orient"](source, metadata)
    assert bytes(_chunks(source)[1]) == bytes(_chunks(result)[1])
    np.testing.assert_array_equal(_read_mesh(*_chunks(result))[0][0], original)
    with pytest.raises(ValueError, match="untransformed"):
        API["orient"](result, metadata)


def test_reject_unverified_coordinates():
    source, metadata, _ = example()
    with pytest.raises(ValueError, match="Google"):
        API["orient"](source, {**metadata, "source": "other"})
    with pytest.raises(ValueError, match="differ"):
        API["orient"](source, example(11)[1])
    meta = metadata["glb_processing"]
    meta["orig_aabb_center"] = [0, 0.075, 0]
    meta["applied_translation"] = [0, -0.075, 0]
    with pytest.raises(ValueError, match="floor"):
        API["orient"](source, metadata)


def test_refuses_to_overwrite_inputs(tmp_path):
    source, metadata, _ = example()
    file = tmp_path / "source.glb"
    file.write_bytes(source)
    file.with_suffix(".json").write_text(json.dumps(metadata))
    with pytest.raises(FileExistsError):
        API["prepare"](tmp_path, tmp_path)
    assert file.read_bytes() == source
