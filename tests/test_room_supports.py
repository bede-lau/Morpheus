"""Full-frame discovery at multiple supporting elevations in a calibrated room."""

import sqlite3

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.room_inventory import _View
from pipeline.training.room_mapper import RoomMapper
from pipeline.training.room_supports import SupportMemory, levels, regions


def capture(offset=0, noise=0, seed=74):
    rng = np.random.default_rng(seed)
    rgb = np.full((120, 240, 3), 91, np.uint8)
    z = np.full((120, 240), 1.6, np.float32)
    z[:, 120:] = 1.0
    for x in (30, 165):
        z[40:70, x : x + 25] -= 0.06
        rgb[40:70, x : x + 25] = rng.integers(0, 256, (30, 25, 3), np.uint8)
    z += rng.uniform(-noise, noise, z.shape)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 2.0 + offset
    return {
        "rgb": rgb,
        "depth": z,
        "intrinsics": np.array([[180.0, 0, 120], [0, 180, 60], [0, 0, 1]]),
        "world_from_camera": pose,
    }


def view(params):
    return _View(params["depth"], params["intrinsics"], params["world_from_camera"])


@settings(max_examples=36, deadline=None)
@given(
    width=st.integers(3, 14),
    height=st.integers(3, 7),
    offset=st.floats(-1.0, 1.0),
)
def test_small_patch_needs_32_pixels_and_a_clean_measured_border(width, height, offset):
    frame = capture(offset)
    depth = frame["depth"]
    target = (76, 26, 76 + width, 26 + height)
    depth[26 : 26 + height, 76 : 76 + width] -= 0.03

    def boxes(separate):
        patches = regions(frame["rgb"], view(frame), separate_surfaces=separate)
        return {r["box"] for r in patches}

    assert target not in boxes(False)
    assert (target in boxes(True)) == (min(width, height) >= 4 and width * height >= 32)
    for missing in (0.0, np.nan, 1.59, 1.62):
        depth[23, 73] = missing
        assert target not in boxes(True)


def test_small_fragments_and_sparse_depth_do_not_create_extra_ids():
    frame = capture()
    z = frame["depth"]
    z[10:18, 78:86] -= 0.03
    z[19:27, 78:86] -= 0.03
    z[80:88, 75:83] -= 0.03
    z[81:87, 76:82] = 0  # Only 28 foreground pixels survive.
    z[82:85, 135:182] -= 0.04  # Long thin edge.
    patches = regions(frame["rgb"], view(frame), separate_surfaces=True)
    assert len(patches) == 2


def test_small_regions_cannot_displace_full_regions_at_capacity():
    frame = capture()
    z = np.full((390, 520), 1.6, np.float32)
    for y in range(8, 360, 14):
        for x in range(8, 500, 14):
            z[y : y + 7, x : x + 7] -= 0.03
    z[366:382, 470:486] -= 0.04
    frame.update(depth=z, rgb=np.zeros((*z.shape, 3), np.uint8))
    patches = regions(frame["rgb"], view(frame), separate_surfaces=True)
    assert len(patches) == 512
    assert patches[-1]["box"] == (470, 366, 486, 382)


@settings(max_examples=20, deadline=None)
@given(offset=st.floats(-3, 3), noise=st.floats(0, 0.001))
def test_two_planes_are_relative_to_the_camera(offset, noise):
    frame = capture(offset, noise)
    sensor = view(frame)
    assert len(levels(sensor)) == 2
    rows = regions(frame["rgb"], sensor)
    assert [d["box"] for d in rows] == [(30, 40, 55, 70), (165, 40, 190, 70)]
    assert all(d["mask"].all() for d in rows)


def test_no_phantom_holes_or_horizontal_plane_with_unknown_range():
    frame = capture()
    frame["depth"][:] = np.nan
    assert regions(frame["rgb"], view(frame)) is None
    frame = capture()
    frame["depth"][40:70, 30:55] = 0
    assert [d["box"] for d in regions(frame["rgb"], view(frame))] == [
        (165, 40, 190, 70)
    ]


@given(st.integers(0, 10000))
@settings(max_examples=25, deadline=None)
def test_noisy_supports_use_real_samples_without_filling_holes(seed):
    frame = capture(seed=seed)
    z = frame["depth"]
    z += np.random.default_rng(seed).normal(0.0, 0.003, z.shape)
    z[50:53, 40:43] = np.nan
    z[55:58, 175:178] = 0
    original = z.copy()
    results = regions(frame["rgb"], view(frame))
    assert len(results) == 2
    for row in results:
        x, y, u, v = row["box"]
        assert 21 <= u - x <= 29 and 26 <= v - y <= 34
        assert 600 <= row["mask"].sum() <= 790
        samples = z[y:v, x:u][row["mask"]]
        assert np.all(np.isfinite(samples) & (samples > 0))
    np.testing.assert_array_equal(z, original)


def test_noisy_depth_check_ignores_slopes_and_missing_samples():
    from pipeline.training.room_supports import _depth_noise

    plane = np.tile(np.linspace(2, 5, 120), (64, 1))
    assert not _depth_noise(plane)
    plane[:, ::2] = np.nan
    assert not _depth_noise(plane)
    assert not _depth_noise(np.zeros((2, 2)))


@given(st.floats(0.0025, 0.007), st.integers(0, 10000))
@settings(max_examples=30, deadline=None)
def test_depth_noise_estimate_is_robust_to_steps(sigma, seed):
    from pipeline.training.room_supports import _depth_noise

    frame = capture()
    z = frame["depth"]
    z += np.random.default_rng(seed).normal(0.0, sigma, z.shape)
    assert _depth_noise(z) == pytest.approx(sigma, rel=0.20)


class Bank:
    labels = ("cup", "cap")

    def encoder(self, crops):
        y = np.zeros((len(crops), 768), np.float32)
        for i, c in enumerate(crops):
            y[i, int(c[0, 0, 0])] = 1.0
        return y

    def assess(self, vector):
        return {"name": None}


def mapper(path, room="a"):
    return RoomMapper(
        path,
        room,
        vocabulary=Bank(),
        visual_memory=True,
        multiview=True,
        steady=True,
        reproject=True,
        support_levels=True,
    )


def test_tiny_object_keeps_its_id_after_blank_frame_and_sqlite_restart(tmp_path):
    db = tmp_path / "tiny.sqlite"
    frame = capture()
    frame["depth"][80:88, 78:86] -= 0.04
    frame["rgb"][80:88, 78:86] = [241, 33, 64]
    options = {
        "vocabulary": Bank(),
        "visual_memory": True,
        "reproject": True,
        "support_levels": True,
        "relocate": True,
        "follow_moves": True,
    }
    with RoomMapper(db, "test", **options) as m:
        first = m.submit(stamp=0, **frame).result()
        tiny = next(d for d in first["detections"] if d["box"] == (78, 80, 86, 88))
        assert tiny["id"] is not None
        missing = m.submit(stamp=1, **capture()).result()
        assert all(d["id"] != tiny["id"] for d in missing["detections"])
    with RoomMapper(db, "test", **options) as m:
        returned = m.submit(stamp=2, **frame).result()
        same = [d for d in returned["detections"] if d["id"] == tiny["id"]]
        assert len(same) == 1 and same[0]["box"] == tiny["box"]


def test_room_scope_restart_immutable_reference_and_invalid_evidence(tmp_path):
    db = tmp_path / "memory.sqlite"
    params = capture()
    with mapper(db) as m:
        first = m.submit(stamp=0, boxes=[(30, 40, 55, 70)], **params).result()[
            "detections"
        ]
        assert len(first) == 2 and all(r["support_measured"] for r in first)
        assert "depth_proposal" not in first[0] and first[1]["depth_proposal"]
    with sqlite3.connect(db) as conn:
        rows = conn.execute("SELECT data FROM room_support_v1 ORDER BY id").fetchall()
        assert len(rows) == 2 and all(len(r[0]) == 876 for r in rows)
        with mapper(db) as m:
            last = m.submit(stamp=1, boxes=[], **params).result()["detections"]
        assert [d["id"] for d in first] == [d["id"] for d in last]
        assert (
            rows
            == conn.execute("SELECT data FROM room_support_v1 ORDER BY id").fetchall()
        )
        conn.execute("UPDATE room_support_v1 SET data=zeroblob(876) WHERE room='a'")
    with mapper(db) as m, pytest.raises(ValueError, match="descriptor"):
        m.submit(stamp=2, **params).result()
    with mapper(db, "b") as m:
        assert len(m.submit(stamp=0, **params).result()["detections"]) == 2


def test_missing_geometry_fails_closed():
    with pytest.raises(ValueError, match="visual memory"):
        RoomMapper(":memory:", "x", support_levels=True)
    with mapper(":memory:") as m, pytest.raises(ValueError, match="registered"):
        m.submit(capture()["rgb"], stamp=0).result()


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "partial",
        "trusted",
        "measured",
        "previous_veto",
        "twin",
        "reused",
        "different_colour",
        "different_size",
        "competing_box",
        "competing_texture",
    ],
)
def test_corroboration_cannot_overrule_conflicts(case):
    vector = np.zeros(768, np.float32)
    vector[0] = 1.0
    anchor = np.zeros(1024, np.float32)
    anchor[256:258] = np.array([0.94, np.sqrt(1 - 0.94**2)]) * np.sqrt(0.5)
    signature = np.zeros(219, np.float32)
    signature[0] = 1.0
    signature[-3:] = [0.018, 0.03, 0.06]
    row = {
        "embedding": vector,
        "support_signature": signature.copy(),
        "partial": case == "partial",
        "surface_reused": case == "reused",
    }
    rec = {
        "id": 1,
        "feature": anchor,
        "name": "cup" if case == "trusted" else None,
        "dimensions": (0.1, 0.1, 0.1) if case == "measured" else None,
    }
    if case == "different_colour":
        row["support_signature"][:2] = [0, 1]
    if case == "different_size":
        row["support_signature"][-1] = 0.15
    observations = [row, row] if case == "competing_box" else [row]
    records = [rec]
    if case in {"twin", "competing_texture"}:
        records.append(
            dict(rec, id=2, feature=anchor if case == "twin" else np.zeros(1024))
        )
    mem = SupportMemory(observations)
    mem.prior = {1: signature}
    values = np.full(
        (len(observations), len(records)),
        0.8 if case == "previous_veto" else 0.65,
        np.float32,
    )
    if case == "competing_texture":
        values[0, 1] = 0.91
    baseline = values.copy()
    mem.compare(records, values)
    if case == "ok":
        assert values[0, 0] >= 0.95
    else:
        assert np.array_equal(baseline, values)


def test_two_nearby_slender_objects_remain_separate():
    p = capture()
    z = p["depth"]
    z[:, :120] = 1.6
    z[35:70, 32:39] = 1.56
    z[35:70, 40:47] = 1.53
    rows = regions(p["rgb"], view(p))
    assert [d["box"] for d in rows][:2] == [(32, 35, 39, 70), (40, 35, 47, 70)]


@pytest.mark.parametrize(
    "case",
    ["other_copy", "nearby", "strong_texture", "different_colour", "different_visual"],
)
def test_distant_weak_alias_cannot_be_rescued_by_another_appearance_check(case):
    sig = np.zeros(219, np.float32)
    sig[0] = 1
    sig[-3:] = [0.01, 0.03, 0.06]
    vec = np.eye(1, 768, dtype=np.float32)[0]
    row = {
        "support_signature": sig,
        "position": (0.5, 0.0, 1.0),
        "feature": np.zeros(1024),
        "embedding": vec,
        "partial": False,
    }
    row["feature"][0] = np.sqrt(0.5)
    records = []
    for k in (1, 2):
        feature = np.zeros(1024)
        feature[256] = (
            0.65 if k == 2 and case == "different_visual" else 0.96
        ) * np.sqrt(0.5)
        feature[0] = np.sqrt(0.5) if case == "strong_texture" else 0
        records.append(
            {
                "id": k,
                "feature": feature,
                "position": (0.49 if case == "nearby" else 0.0, 0.0, 1.0),
                "name": None,
                "dimensions": None,
            }
        )
    memory = SupportMemory([row])
    memory.prior = {1: sig, 2: sig.copy()}
    if case == "different_colour":
        memory.prior[2][:2] = [0.0, 1.0]
    scores = np.array([[0.96, 0.87]], dtype="f4")
    memory.compare(records, scores)
    scores[0, 0] = 0.97
    memory.veto_aliases(records, scores)
    if case == "other_copy":
        assert scores.max() <= 0.801
    else:
        assert scores[0, 0] > 0.96
