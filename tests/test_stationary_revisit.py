"""No pretrained weights. Calibrated toy exposures exercise real mapper restores."""

import json
import runpy
import sqlite3
import sys
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from survey_fixture import exposure
from test_detail_endpoints import detail
from test_room_supports import Bank

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-stationary-revisit.py")
)
env = api["simulate"].__globals__


def test_fork_real_native_detail_and_same_registered_pose(monkeypatch, tmp_path):
    calls, restored = [], []

    class Encoder:
        clear_cache_calls = 0

        def clear_cache(self):
            self.clear_cache_calls += 1

        def __call__(self, crops):
            return Bank().encoder(crops)

    bank = Bank()
    bank.encoder = Encoder()

    def render(
        draw, pieces, t, *, sensor_k, camera, robot_detail=False, owner_maps=None
    ):
        assert t == 0
        assert robot_detail == (draw == "detail")
        if isinstance(camera, np.ndarray):
            assert camera[0, 3] == pytest.approx(0.06)
        else:
            assert camera == 0
        frame = exposure(
            0,
            camera if isinstance(camera, np.ndarray) else None,
            colour=0 if pieces == "original" else 100,
        )
        calls.append((draw, pieces, frame["world_from_camera"][0, 3]))
        if robot_detail:
            return detail(frame), [], {}
        mask = frame["depth"] < 1.0
        y, x = np.nonzero(mask)
        owner_maps[0] = np.where(mask, 0, -1)
        return frame, [[x.min(), y.min(), x.max() + 1, y.max() + 1]], {}

    real = env["RoomMapper"]

    def open_mapper(db, room, **kwargs):
        assert kwargs["cell_landmarks"]
        restored.append((db.parent.name, kwargs["stationary_revisit"]))
        return real(db, room, **kwargs)

    monkeypatch.setitem(env, "RoomMapper", open_mapper)
    monkeypatch.setitem(env, "fixtures", lambda *_: ("original", "donor"))
    monkeypatch.setitem(env["scene"], "render", render)
    report = api["simulate"](("native", "detail"), bank, [], None, 3, tmp_path)
    assert bank.encoder.clear_cache_calls == 1
    assert restored == [
        ("enrollment", True),
        ("positive-baseline", False),
        ("positive-candidate", True),
        ("replacement-baseline", False),
        ("replacement-candidate", True),
    ]
    assert calls == [
        (draw, pieces, pose)
        for pieces, pose in (("original", 0), ("original", 0.06), ("donor", 0.06))
        for draw in ("native", "detail")
    ]
    assert report["initial"] == report["enrolled"] == 1
    assert report["candidate"]["positive"]["pairs"] == [(0, 1)]
    for arm in ("baseline", "candidate"):
        assert not report[arm]["replacement"]["pairs"]
    with closing(sqlite3.connect(tmp_path / "enrollment" / "native.sqlite")) as db:
        assert db.execute("SELECT last_seen FROM room_instances_v1").fetchall() == [
            (0,)
        ]
        assert db.execute("SELECT count(*) FROM room_stationary_v1").fetchone()[0] > 0
    json.dumps(report, allow_nan=False)


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10000))
def test_held_out_mesh_partition_and_jitter(seed):
    names = list(range(28))

    def load(i):
        return SimpleNamespace(triangles=np.array([i]))

    def fixture(labels, n):
        return [(labels[i % len(labels)], np.array([n, i]), 0, 1) for i in range(320)]

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(env["scene"], "fixture", fixture)
        mp.setattr(env["scene"]["local_props"], "load", load)
        original, replacement = api["fixtures"](names, seed)
        assert len({p[0] for p in replacement}) == 12
        assert not {p[0] for p in original} & {p[0] for p in replacement}
        for a, b in zip(original, replacement, strict=True):
            assert np.array_equal(a[1], b[1]) and a[1] is not b[1]
        with pytest.raises(ValueError, match="leak"):
            api["fixtures"]([*names, 0], seed)


def test_all_old_native_ids_count_even_if_partial_unscoreable_and_duplicate():
    initial = {
        "prior": set(),
        "saved": {1, 2, 3},
        "observed": {1, 2, 3, 4},
        "verified": {8: 1},
        "claims": {1: {8}},
    }
    now = {
        "prior": {1, 2, 3},
        "observed": {1, 2, 4, 1000},
        "verified": {8: 1},
        "claims": {1: {8}, 2: set(), 4: {-1}},
        "duplicates": {2},
        "visible": {8},
    }
    out = api["grade"](initial, now, substitute=True)
    assert out["false_reuse_ids"] == [1, 2, 4]
    assert out["false_reuse"] == out["used_old"] == 3
    assert out["retained"] == 0
    now["prior"].remove(2)
    with pytest.raises(ValueError, match="restore"):
        api["grade"](initial, now, substitute=False)


def test_positive_counts_only_matching_native_owner_pairs():
    initial = {
        "prior": set(),
        "saved": {1, 2, 3},
        "observed": {1, 2, 3},
        "verified": {0: 1, 1: 2, 2: 3},
        "claims": {1: {0}, 2: {1}, 3: {2}},
    }
    now = {
        "prior": {1, 2, 3},
        "observed": {1, 2, 3},
        "verified": {0: 2, 1: 1, 2: 3},
        "claims": {1: {1}, 2: {0}, 3: {2}},
        "duplicates": set(),
        "visible": {0, 1, 2},
    }
    out = api["grade"](initial, now, substitute=False)
    assert out["retained"] == 1 and out["pairs"] == [(2, 3)]
    assert out["false_reuse_ids"] == [1, 2]


@pytest.mark.parametrize("duplicate", [True, False])
def test_reject_invalid_ten_profile_panel_before_model_load(
    monkeypatch, tmp_path, duplicate
):
    sensor = tmp_path / "sensor.npz"
    sensor.write_bytes(b"x")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            str(tmp_path),
            "--seed",
            "1",
            "--vocabulary",
            "unused",
            "--require-ten",
            *(["--sensor", str(sensor)] * (10 if duplicate else 1)),
        ],
    )
    monkeypatch.setitem(
        env, "FastEmbedding", lambda **_: pytest.fail("unexpected weight load")
    )
    with pytest.raises(SystemExit) as exc:
        api["main"]()
    assert exc.value.code == 2


def test_ten_profile_cli_writes_every_arm_after_one_regression(
    monkeypatch, tmp_path, capsys
):
    vocab = tmp_path / "words"
    vocab.write_text("lamp\nmug")
    manifest = tmp_path / "manifest.json"
    argv = [
        "benchmark",
        str(tmp_path),
        "--seed",
        "80",
        "--vocabulary",
        str(vocab),
        "--require-ten",
        "--manifest",
        str(manifest),
    ]
    entries = []
    for i in range(10):
        path = tmp_path / f"{i}.npz"
        np.savez_compressed(
            path, rgb=np.zeros((480, 640, 3), np.uint8), intrinsics=np.eye(3) * (i + 1)
        )
        entries.append(
            {"profile": f"rig-{i}", "sha256": sha256(path.read_bytes()).hexdigest()}
        )
        argv.extend(["--sensor", str(path)])
    manifest.write_text(json.dumps(entries[::-1]))
    events = []

    def build(**kwargs):
        assert kwargs["survey"] is True
        events.append("open")
        return SimpleNamespace(
            warmup=lambda: events.append("warm"), close=lambda: events.append("close")
        )

    def simulate(draws, bank, names, k, seed, folder):
        assert folder.is_dir() and k[0, 0] == seed - 79
        assert bank == ["lamp", "mug"] and draws == (True, False)
        return {"passed": seed != 81, "seed": seed}

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS", str(tmp_path))
    monkeypatch.setitem(env, "cv2", SimpleNamespace(setNumThreads=lambda _: None))
    monkeypatch.setitem(env, "FastEmbedding", build)
    monkeypatch.setitem(env, "OpenVocabulary", lambda _, labels: labels)
    monkeypatch.setitem(env, "simulate", simulate)
    props = SimpleNamespace(load=lambda _: None, listing=list)
    monkeypatch.setitem(
        env,
        "scene",
        {
            "local_props": props,
            "compile_renderer": lambda path, robot_sensor=False: robot_sensor,
        },
    )
    assert api["main"]() == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events == ["open", "warm", "close"]
    assert [row["seed"] for row in rows] == list(range(80, 90))
    assert [row["profile"] for row in rows] == [e["profile"] for e in entries]
    assert [row["sensor_sha256"] for row in rows] == [e["sha256"] for e in entries]
