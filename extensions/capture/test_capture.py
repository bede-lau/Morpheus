"""Run from the Morpheus root with python -m pytest extensions/capture."""

import json
import zipfile

import mujoco
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from plyfile import PlyData, PlyElement

from extensions.capture import geometry as geo
from extensions.capture import store as db
from extensions.capture.navigation import corridor

positive = st.floats(0.55, 9, allow_nan=False, allow_infinity=False)


def raw():
    return {
        "version": 1,
        "name": "test",
        "units": "m",
        "upAxis": "Z",
        "source": {
            "reviewed": False,
            "scaleConfirmed": False,
            "transform": {"matrix": np.eye(4).flatten().tolist(), "unitsPerSourceUnit": 1},
        },
        "objects": [
            {
                "id": "floor",
                "type": "box",
                "role": "floor",
                "position": [0, 0, -0.05],
                "size": [4, 4, 0.1],
            },
            {
                "id": "chair",
                "type": "box",
                "role": "obstacle",
                "position": [0, 0, 0.3],
                "size": [0.5, 0.5, 0.6],
            },
        ],
    }


@given(positive, positive, positive)
def test_scale_has_no_drift_and_preserves_manual_depth(width, depth, height):
    before = raw()
    edits = {"chair": {"size": [0.4, depth, height]}}
    out = geo.calibrate(before, width, edits)
    assert out == geo.calibrate(before, width, edits) and before == raw()
    box = out["objects"][1]
    assert box["size"] == [0.4, depth, height] and box["position"][2] == pytest.approx(height / 2)
    assert out["objects"][0]["size"][0] == pytest.approx(width)
    assert out["source"]["transform"]["matrix"][5] == pytest.approx(width / 4)


@given(st.sampled_from(list(geo.ROTATIONS)), positive, st.tuples(positive, positive, positive))
def test_matrix_matches_proposals(axis, width, offset):
    xyz = np.random.default_rng(9).normal(size=(400, 3)) + offset
    aligned, matrix, _extent = geo.align(xyz, axis)
    r = raw()
    r["source"]["transform"]["matrix"] = matrix.T.ravel().tolist()
    scene = geo.calibrate(r, width, {})
    m = np.array(scene["source"]["transform"]["matrix"]).reshape(4, 4).T
    assert np.linalg.det(m[:3, :3]) == pytest.approx((width / 4) ** 3)
    np.testing.assert_allclose(xyz @ m[:3, :3].T + m[:3, 3], aligned * width / 4, atol=1e-11)


@given(st.one_of(st.floats(max_value=0), st.just(float("nan")), st.just(float("inf")), st.booleans()))
def test_bad_measurements_fail(value):
    with pytest.raises(ValueError):
        geo.calibrate(raw(), value, {})
    with pytest.raises(ValueError):
        geo.calibrate(raw(), 4, {"chair": {"size": [1, value, 1]}})


@given(st.floats(-1.45, 1.45), st.floats(-1.45, 1.45), st.floats(0.2, 0.7))
@settings(max_examples=30, deadline=None)
def test_approach_clearance(x, y, depth):
    s = geo.calibrate(raw(), 4, {"chair": {"position": [x, y, 0.3], "size": [0.4, depth, 0.6]}})
    floor = np.mgrid[-2:2:0.04, -2:2:0.04].reshape(2, -1).T
    r = corridor(s, floor)
    points = np.linspace(r["origin"], r["stop"], 100)
    dist = np.maximum(0, abs(points - [x, y]) - [0.2, depth / 2])
    assert np.linalg.norm(dist, axis=1).min() >= 0.40
    assert np.linalg.norm(points[-1] - points[0]) == pytest.approx(r["distance"])
    assert np.max(abs(points)) < 1.6


def test_no_exploration_on_unobserved_floor():
    for s in (raw(), geo.calibrate(raw(), 4, {})):
        with pytest.raises(ValueError):
            corridor(s, np.zeros((0, 2)))


def test_raised_object_dimensions():
    rng = np.random.default_rng(22)
    surface = rng.uniform([-0.7, -0.7, 0.749], [0.7, 0.7, 0.751], (32000, 3))
    obj = rng.uniform([0.04, -0.08, 0.75], [0.18, 0.08, 0.92], (3000, 3))
    items = geo.on_surface(np.vstack([surface, obj]), np.array([4.0, 4.0, 2.5]))
    assert len(items) == 1
    np.testing.assert_allclose(items[0]["size"], [0.14, 0.16, 0.17], atol=0.025)
    np.testing.assert_allclose(items[0]["position"], [0.11, 0, 0.835], atol=0.02)


@given(st.floats(-0.055, 0.055), st.floats(-0.055, 0.055))
@settings(max_examples=24, deadline=None)
def test_tilted_floor_is_flat_after_alignment(a, b):
    rng = np.random.default_rng(1)
    xy = rng.uniform(-1.5, 1.5, (2400, 2))
    ground = np.column_stack((xy, xy @ [a, b]))
    cloud = np.vstack((ground, ground + [0, 0, 2.4]))
    aligned, _, _ = geo.align(cloud, "z-up")
    assert abs(aligned[: len(xy), 2]).max() < 1e-6


def test_reject_misaligned_mesh():
    glb = db.sources(db.SAMPLE)[-1]
    if glb.suffix != ".glb":
        pytest.skip("Optional kitchen mesh not installed")
    with pytest.raises(ValueError, match="misaligned"):
        geo.mesh_points(glb, np.random.default_rng(7).normal(40, 0.1, (3000, 3)))


def make_ply(path):
    rng = np.random.default_rng(31)
    floor = np.column_stack((rng.uniform(-2, 2, (40000, 2)), np.zeros(40000)))
    box = rng.uniform([0.25, 0.15, 0], [0.95, 0.85, 0.85], (5000, 3))
    wall = rng.uniform([-2, 1.96, 0], [2, 2, 2.5], (9000, 3))
    cloud = np.concatenate([floor, box, wall])
    keys = [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    v = np.zeros(len(cloud), dtype=[(n, "f4") for n in keys])
    v["x"], v["y"], v["z"] = cloud[:, 0], -cloud[:, 2], cloud[:, 1]
    v["rot_0"] = 1
    for k in keys[7:10]:
        v[k] = -4.5
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(path))


def test_ply_metric_ground_truth(tmp_path):
    path = tmp_path / "desk.ply"
    make_ply(path)
    scene, floor = geo.reconstruct(path, recognize=False)
    out = geo.calibrate(scene, 4, {})
    box = next(
        o
        for o in out["objects"][1:]
        if abs(o["position"][0] - 0.6) < 0.2 and abs(o["position"][1] - 0.5) < 0.2
    )
    np.testing.assert_allclose(box["size"], [0.7, 0.7, 0.85], atol=0.16)
    assert len(floor) > 30000


def test_watcher_ignores_partial_and_symlink(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "INBOX", tmp_path)
    w = db.Watch()
    f = tmp_path / "test.spz"
    f.write_bytes(b"a")
    (tmp_path / "bad.spz").symlink_to(f)
    (tmp_path / "a.spz.part").write_bytes(b"xx")
    assert list(w.ready()) == []
    f.write_bytes(b"ab")
    assert list(w.ready()) == []
    [(file, stamp)] = list(w.ready())
    assert file == f
    w.done[file] = stamp
    assert list(w.ready()) == []
    f.with_suffix(".glb").write_bytes(b"mesh")
    assert list(w.ready()) == []
    assert next(iter(w.ready()))[0] == f
    with pytest.raises(ValueError):
        db.sources(tmp_path / "nested" / "test.spz")


def test_review_stale_and_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "HOME", tmp_path)
    key = "b" * 24
    path = tmp_path / key
    path.mkdir()
    db.save(path / "raw.json", dict(raw(), revision=key))
    with pytest.raises(ValueError):
        db.train(key, key, None)
    scene = db.review(key, key, 4, {"chair": {"size": [0.5, 0.75, 0.6]}})
    with pytest.raises(ValueError):
        db.review(key, key, 2, {})
    assert db.current(path) == scene
    m = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    assert m.geom("env_chair").size[1] == pytest.approx(0.375)
    with zipfile.ZipFile(path / "bundle.zip") as z:
        assert json.loads(z.read("scene.json")) == scene
    db.save(path / "run.json", {"revision": scene["revision"]})
    assert db.describe(key)["run"]
    db.review(key, scene["revision"], 4, {})
    assert db.describe(key)["run"] is None
    for key in ("..", "../secrets", "/tmp", "f" * 23):
        with pytest.raises(ValueError):
            db.directory(key)
