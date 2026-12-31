"""Metric evidence remains separate from trusted object metadata."""

import sqlite3

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.room_inventory import RoomInventory
from pipeline.training.room_surfaces import MAX_VIEWS, estimate


def capture(room, stamp, eye, offset=0, depth=True):
    # Matched views of a small, sloping surface at approximately 2 metres.
    image = np.zeros((96, 200, 3), dtype=np.uint8)
    z = np.full((96, 200), 3.0)
    x = 76 - round(eye * 80) + offset
    image[24:72, x : x + 48] = np.random.default_rng(1).integers(
        0, 256, (48, 48, 3), np.uint8
    )
    z[24:72, x : x + 48] = np.linspace(1.96, 2.04, 48) if depth else np.inf
    transform = np.eye(4)
    transform[0, 3] = eye
    d = room.ingest(
        image,
        stamp=stamp,
        proposals=[{"box": (x, 24, x + 48, 72)}],
        depth=z,
        intrinsics=np.array([[160, 0, 100], [0, 160, 48], [0, 0, 1.0]]),
        world_from_camera=transform,
    )
    assert d[0]["id"] == 1
    return room.snapshot()[0]


def test_angle_baseline_restart_and_user_dimensions(tmp_path):
    db = tmp_path / "survey.sqlite"
    with RoomInventory(db, "A", reproject=True, measure=True) as room:
        assert capture(room, 0, -0.4)["surface_estimate"] is None
        room.edit(1, dimensions=(0.6, 0.6, 0.15), name="sample")
        assert capture(room, 1, -0.4)["surface_estimate"] is None
    with RoomInventory(db, "A", reproject=True, measure=True) as room:
        row = capture(room, 0, 0.4)
        assert row["dimensions"] == (0.6, 0.6, 0.15)
        e = row["surface_estimate"]
        assert e["views"] == 2 and e["separation_deg"] > 15
        assert e["span_m"] == pytest.approx([0.55, 0.55, 0.075], abs=0.03)
        assert capture(room, 1, 0.4, offset=68)["surface_estimate"] is None
    with RoomInventory(db, "B", reproject=True, measure=True) as other:
        assert not other.snapshot()


@settings(max_examples=20, deadline=None)
@given(eye=st.floats(min_value=-0.18, max_value=0.18))
def test_small_baselines_and_missing_depth_abstain(eye):
    with RoomInventory(":memory:", "one", reproject=True, measure=True) as room:
        capture(room, 0, 0)
        assert capture(room, 1, eye)["surface_estimate"] is None
        assert capture(room, 2, 0.4, depth=False).get("surface_estimate") is None


def test_per_object_storage_and_reset_when_switching_mode(tmp_path):
    path = tmp_path / "db"
    with RoomInventory(path, "lab", reproject=True, measure=True) as room:
        for k, eye in enumerate(np.linspace(-0.5, 0.5, 9)):
            capture(room, k, eye)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM room_surfaces_v1").fetchone() == (
            MAX_VIEWS,
        )
    with RoomInventory(path, "lab", reproject=True) as room:
        capture(room, 0, 0)
    with RoomInventory(path, "lab", reproject=True, measure=True) as room:
        assert "surface_estimate" not in room.snapshot()[0]


def test_invalid_samples_and_unregistered_measurements_fail_closed():
    with pytest.raises(ValueError, match="registered"):
        RoomInventory(":memory:", "lab", measure=True)
    with pytest.raises(ValueError):
        estimate([b"invalid", b"invalid"])
