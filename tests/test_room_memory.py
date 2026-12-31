"""Synthetic descriptor tests exercise identity, not image recognition quality."""

import sqlite3

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.room_memory import RoomMemory


def sample(x=1, *, pos=None, dims=None, name=None):
    feature = np.array([x, np.sqrt(1 - x * x), 0], dtype=np.float32)
    return {"feature": feature, "position": pos, "dimensions": dims, "name": name}


def test_room_reopen_two_views_and_visibility(tmp_path):
    path = tmp_path / "nested" / "rooms.db"
    initial = sample(pos=(1, 2, 3), dims=(0.2, 0.4, 0.1), name="Tea mug")
    with RoomMemory(path, "room-A/rgb-v1") as first:
        assert first.update([initial], stamp=123) == [1]
        initial["feature"][:] = 0
    with RoomMemory(path, "room-A/rgb-v1") as second:
        for t, (vis, occ, status) in enumerate(
            [
                ([1], [], "unconfirmed"),
                ([1], [1], "occluded"),
                ([], [], "offscreen"),
                ([1], [], "unconfirmed"),
                ([1], [], "missing"),
            ]
        ):
            assert second.update([], stamp=t, visible_ids=vis, occluded_ids=occ) == []
            obj = second.snapshot()[0]
            assert obj["status"] == status and obj["last_seen"] == 123
        assert second.update([sample(0.97, pos=(3, 2, 1))], stamp=5) == [1]
        obj = second.snapshot()[0]
        assert obj["status"] == "visible" and obj["misses"] == 0
        assert obj["position"] == (3.0, 2.0, 1.0)
        assert obj["dimensions"] == (0.2, 0.4, 0.1) and obj["name"] == "Tea mug"
        assert np.array_equal(obj["feature"], [1, 0, 0])
    with RoomMemory(path, "room-B/rgb-v2") as third:
        assert not third.snapshot()
        assert third.update([{"feature": np.eye(5)[0]}], stamp=1) == [1]


def test_partial_must_not_enrol_or_replace_measured_geometry():
    with RoomMemory(":memory:", "test") as m:
        partial = dict(sample(pos=(1, 1.08, 1), dims=(0.1, 0.2, 0.1)), partial=True)
        assert m.update([partial], stamp=0) == [None]
        assert m.snapshot() == []
        item = sample(pos=(1, 1, 1), dims=(0.3, 0.6, 0.2))
        assert m.update([item], stamp=1) == [1]
        assert m.update([partial], stamp=2) == [1]
        obj = m.snapshot()[0]
        assert obj["position"] == item["position"]
        assert obj["dimensions"] == item["dimensions"]
        assert obj["last_seen"] == 2
        assert m.update([dict(sample(0), partial=True)], stamp=3) == [None]
        assert len(m.snapshot()) == 1


def test_distant_partial_cannot_claim_a_hidden_object_even_with_identical_pixels():
    with RoomMemory(":memory:", "test") as m:
        target = sample(pos=(1, 2, 3), name="Jar", dims=(0.1, 0.2, 0.1))
        assert m.update([target], stamp=1) == [1]
        fragment = dict(sample(pos=(1.09, 2.09, 3)), partial=True)
        assert m.update([fragment], stamp=2, occluded_ids=[1]) == [None]
        (record,) = m.snapshot()
        assert record["last_seen"] == 1 and record["status"] == "occluded"
        assert record["name"] == "Jar" and record["position"] == target["position"]
        # A complete observation can still recover a moved object.
        assert m.update([dict(fragment, partial=False)], stamp=3) == [1]


def test_overlapping_writers_cannot_rewind_position_or_clear_misses(tmp_path):
    path = tmp_path / "shared.sqlite"
    origin = sample(pos=(0, 0, 1))
    moved = sample(pos=(1, 0, 1))
    with RoomMemory(path, "A") as a, RoomMemory(path, "A") as b:
        assert a.update([origin], stamp=1) == [1]
        assert b.update([moved], stamp=100) == [1]
        for stamp in (2, 50, 100):
            with pytest.raises(ValueError, match="stale"):
                a.update([origin], stamp=stamp)
        assert a.snapshot()[0]["position"] == moved["position"]
        b.update([], stamp=101, visible_ids=[1])
        b.update([], stamp=102, visible_ids=[1])
        with pytest.raises(ValueError, match="stale"):
            a.update([origin], stamp=101.5)
        assert a.snapshot()[0]["status"] == "missing"
        assert a.update([moved], stamp=103) == [1]
        with pytest.raises(ValueError, match="stale"):
            b.update([], stamp=102.5, visible_ids=[1])
        assert b.snapshot()[0]["status"] == "visible"
    with RoomMemory(path, "A") as restarted:
        assert restarted.update([origin], stamp=0) == [1]


def test_late_append_preserves_history_and_cannot_reset_shared_clock(tmp_path):
    path = tmp_path / "shared.sqlite"
    with RoomMemory(path, "A") as a, RoomMemory(path, "A") as b:
        assert a.update([sample()], stamp=10, rgb_boxes=[(5, 6, 7, 8)]) == [1]
        assert b.update([sample(0)], stamp=1) == [2]
        assert a.snapshot()[0]["status"] == "visible"
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT id,l,t,r,b FROM room_last_rgb_v1").fetchall() == [
                (1, 5, 6, 7, 8)
            ]
        with pytest.raises(ValueError, match="stale"):
            b.update([sample()], stamp=2)
        with pytest.raises(ValueError, match="stale"):
            b.update([sample(), {"feature": np.array([0.0, 0.0, 1.0])}], stamp=3)
        assert len(a.snapshot()) == 2
        assert b.update([sample(), sample(0)], stamp=11) == [1, 2]


def test_missing_object_requires_more_evidence_than_an_uninterrupted_view():
    with RoomMemory(":memory:", "test") as m:
        fixed = (1, 2, 3)
        assert m.update([sample(pos=fixed)], stamp=1) == [1]
        assert m.update([sample(0.92, pos=fixed)], stamp=2) == [1]
        m.update([], stamp=3, visible_ids=[1])
        m.update([], stamp=4, visible_ids=[1])
        assert m.update([sample(0.92, pos=fixed)], stamp=5) == [None]
        m.update([], stamp=6)
        assert m.update([sample(0.92, pos=fixed)], stamp=7) == [None]
        assert m.update([sample()], stamp=8) == [1]


def test_uncalibrated_revisit_requires_strong_visual_support():
    with RoomMemory(":memory:", "rgb") as m:
        assert m.update([sample()], stamp=1) == [1]
        assert m.update([sample(0.94)], stamp=2) == [None]
        assert m.update([sample(0.97)], stamp=3) == [1]


def test_dimension_and_name_conflicts_cannot_relabel():
    with RoomMemory(":memory:", "revision") as m:
        assert m.update([sample()], stamp=1) == [1]
        assert m.update([sample(name="box", dims=(1, 2, 3))], stamp=2) == [1]
        assert m.update([sample(name="cup")], stamp=3) == [None]
        assert m.update([sample(dims=(1, 2, 0.3))], stamp=4) == [None]
        assert m.update([sample(dims=(1, 1.9, 3.1))], stamp=5) == [1]
        assert m.snapshot()[0]["dimensions"] == (1, 2, 3)
        assert m.snapshot()[0]["name"] == "box"


def test_ties_between_tracks_and_repeated_proposals_do_not_create_ids():
    with RoomMemory(":memory:", "test") as m:
        twin = sample()
        assert m.update([twin, twin], stamp=1) == [None, None]
        assert m.snapshot() == []
        assert m.update([twin], stamp=2) == [1]
        assert m.update([twin, twin], stamp=3) == [None, None]
        assert m.update([sample(0.88)], stamp=4, visible_ids=[1]) == [None]
        assert len(m.snapshot()) == 1 and m.snapshot()[0]["status"] == "unconfirmed"
    with RoomMemory(":memory:", "test") as m:
        twins = [sample(pos=(0, 0, 1)), sample(pos=(1, 0, 1))]
        assert m.update(twins, stamp=1) == [1, 2]
        assert m.update(twins[::-1], stamp=2) == [None, None]
        assert m.update([twins[0]], stamp=3) == [None]
        assert len(m.snapshot()) == 2


def test_positions_do_not_force_same_id_after_movement_or_replacement():
    with RoomMemory(":memory:", "test") as m:
        a, b = (0.3, 0, 0), (0, 0.4, 0)
        assert m.update([sample(pos=a), sample(0, pos=b)], stamp=1) == [1, 2]
        assert m.update([sample(0, pos=a), sample(pos=b)], stamp=2) == [2, 1]
        assert m.update([sample(0.93, pos=a)], stamp=3) == [None]
        assert m.update(
            [{"feature": np.array([0.0, 0.0, 1.0]), "position": a}], stamp=4
        ) == [3]
        assert m.update([sample(0, pos=a)], stamp=5) == [2]


def test_atomic_batch_validation_and_snapshot_isolation(tmp_path):
    db = tmp_path / "room"
    with RoomMemory(db, "one") as a, RoomMemory(db, "one") as b:
        assert a.update([sample()], stamp=1) == [1]
        assert b.update([sample(0)], stamp=0) == [2]
        wrong = [
            {"feature": [0.0, 0.0, 0.0]},
            {"feature": [1.0, 1.0, 1.0]},
            {"feature": [np.nan, 0.0, 0.0]},
            {"feature": [1.0, 0.0]},
            sample(pos=(np.inf, 0, 0)),
            sample(dims=(0, 0, 0)),
            sample(name=""),
        ]
        for item in wrong:
            with pytest.raises(ValueError):
                a.update([sample(name="bad"), item], stamp=2)
        with pytest.raises(ValueError):
            a.update([], stamp=2, occluded_ids=[111])
        for t in (1, 0.5, np.nan, np.inf, True):
            with pytest.raises(ValueError):
                a.update([], stamp=t)
        assert all(x["name"] is None for x in a.snapshot())
        assert a.update([sample(), sample(0)], stamp=2) == [1, 2]
    with sqlite3.connect(db) as con:
        con.execute("UPDATE room_instances_v1 SET feature=zeroblob(12)")
    with RoomMemory(db, "one") as m, pytest.raises(ValueError, match="Corrupt"):
        m.update([sample()], stamp=0)


def test_320_unique_instances_mixed_occlusions_replacement_and_reopen(tmp_path):
    rng = np.random.default_rng(28111)
    features = rng.normal(size=(420, 256)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    path = tmp_path / "rooms.sqlite"

    def obs(i):
        return {
            "feature": features[i],
            "position": (float(i % 20), float(i // 20), 0.0),
        }

    with RoomMemory(path, "dense") as first:
        assert first.update(map(obs, range(320)), stamp=1) == list(range(1, 321))
        order = rng.permutation(np.arange(60, 420)).tolist()
        actual = first.update(
            map(obs, order),
            stamp=2,
            occluded_ids=range(1, 31),
            visible_ids=range(31, 61),
        )
        assert len(set(actual)) == 360
        assert all(
            k == i + 1 if i < 320 else k > 320
            for i, k in zip(order, actual, strict=True)
        )
        first.update(
            map(obs, order),
            stamp=3,
            occluded_ids=range(1, 31),
            visible_ids=range(31, 61),
        )
    with RoomMemory(path, "dense") as reopened:
        assert len(reopened.snapshot()) == 420
        assert [x["status"] for x in reopened.snapshot()[:60]] == ["occluded"] * 30 + [
            "missing"
        ] * 30
        order = rng.permutation(320).tolist()
        assert reopened.update(map(obs, order), stamp=1) == [i + 1 for i in order]


@settings(max_examples=60, deadline=None)
@given(
    st.permutations(tuple(range(14))),
    st.integers(1, 13),
    st.floats(0.91, 0.99),
    st.booleans(),
)
def test_permutations_and_visibility_gaps_cannot_change_ids(
    order, split, similarity, registered
):
    x = np.eye(14, dtype=np.float32)

    def views(ids):
        for i in ids:
            yield {"feature": x[i], "position": (i, 0, 1) if registered else None}

    with RoomMemory(":memory:", "test") as m:
        m.update(views(range(14)), stamp=1)
        m.update(
            views(order[:split]), stamp=2, occluded_ids=[i + 1 for i in order[split:]]
        )
        x = x * similarity + np.roll(x, 1, axis=0) * np.sqrt(1 - similarity**2)
        result = m.update(views(order), stamp=3)
        if registered or np.float32(similarity) >= 0.95:
            assert result == [i + 1 for i in order]
        else:
            assert result == [None] * len(order)
