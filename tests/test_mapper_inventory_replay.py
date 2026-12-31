"""Run the mapper benchmark with synthetic registered rays and no model files."""

import json
import runpy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_angle_survey import exposure, shifted
from test_detail_endpoints import detail
from test_preview_revisit import _displaced

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-mapper-inventory.py")
)
env = api["run"].__globals__


class Encoder:
    network_calls = 0

    def clear_cache(self):
        pass

    def __call__(self, crops):
        self.network_calls += 1
        return np.tile(np.eye(1, 768, dtype=np.float32), (len(crops), 1))


def _render(draw, pieces, t, *, owner_maps, sensor_k, camera, robot_detail):
    if isinstance(camera, np.ndarray):
        frame = _displaced(3, camera)
    elif t == 7:
        frame = shifted(2)
    else:
        frame = exposure(0, gap=t != 0)
    if robot_detail:
        frame = detail(frame)
    mask = frame["rgb"][..., 0] > 90
    owner_maps[t] = np.where(mask, 0, -1)
    box = None
    if mask.any():
        y, x = np.nonzero(mask)
        box = [x.min(), y.min(), x.max() + 1, y.max() + 1]
    return frame, [box], {}


def test_registered_replay_commits_two_restarts_and_one_real_request(
    monkeypatch, tmp_path
):
    monkeypatch.setitem(env, "SHAPES", ((160, 160), (320, 320)))
    monkeypatch.setitem(env["scene"], "render", _render)
    monkeypatch.setitem(
        env["bench"]["survey"]["sub"], "make_scene", lambda *_: ([], [], set())
    )
    bank = SimpleNamespace(
        labels=("cup", "tile"), encoder=Encoder(), assess=lambda _: {"name": None}
    )
    row = api["run"](tmp_path, (None, None), bank, [], np.eye(3), 10)
    assert row["passed"] and row["follow_ups"] == 1 and row["frames"] == 5
    assert row["moved_by_return"] == row["persistent_by_return"] == [0, 1]
    assert row["records"] == row["current"] == row["persistent"] == 1
    assert not row["identity_error_ids"] and row["encoder_calls"] > 0
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize(
    "fault", ["duplicate", "replacement", "unknown_id", "ray", "swapped", "empty"]
)
def test_false_or_vacuous_claim_fails_even_on_an_intermediate_stamp(fault):
    samples, reports = [], []
    for stamp in range(5):
        source = exposure(stamp)
        mask = source["rgb"][..., 0] > 90
        y, x = np.nonzero(mask)
        box = [x.min(), y.min(), x.max() + 1, y.max() + 1]
        position = [0.0, 0.0, 0.08]
        rows = [{"box": box, "position": position, "preview_id": 1}]
        owner = int(stamp == 2 and fault == "swapped")
        pixels = np.where(mask, owner, -1)
        if stamp == 2:
            if fault == "duplicate":
                rows *= 2
            elif fault == "unknown_id":
                rows[0]["preview_id"] = 11
            elif fault == "ray":
                pixels[:] = -1
        if fault == "empty":
            rows.clear()
        samples.append((source, [box] if not owner else [None, box], pixels))
        reports.append({"stamp": stamp, "regions": rows})
    changed = {0} if fault == "replacement" else set()
    row = api["grade"](samples, reports, changed)
    assert not row["passed"]
    assert bool(row["identity_error_ids"]) == (fault != "empty")


def _inputs(folder):
    sensor = folder / "camera.npz"
    np.savez(sensor, rgb=np.zeros((480, 640, 3), np.uint8), intrinsics=np.eye(3))
    entries = [
        {"profile": f"camera{i}", "sha256": sha256(bytes([i])).hexdigest()}
        for i in range(10)
    ]
    entries[0]["sha256"] = sha256(sensor.read_bytes()).hexdigest()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps(entries))
    return manifest, sensor


@pytest.mark.parametrize("bad", ["sensor", "profile", "digest", "count", "unlisted"])
def test_camera_manifest_is_bound_to_sensor_bytes_before_model_start(tmp_path, bad):
    manifest, sensor = _inputs(tmp_path)
    (camera,) = api["cameras"](manifest, [sensor])
    assert camera[:2] == ("camera0", sha256(sensor.read_bytes()).hexdigest())
    entries = json.loads(manifest.read_text())
    if bad == "profile":
        entries[1]["profile"] = "camera0"
    elif bad == "digest":
        entries[1]["sha256"] = entries[0]["sha256"]
    elif bad == "count":
        entries.pop()
    elif bad == "unlisted":
        sensor.write_bytes(b"changed")
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError):
        api["cameras"](manifest, [sensor] * (2 if bad == "sensor" else 1))


def test_cli_failure_exit_and_metadata(tmp_path, monkeypatch, capsys):
    manifest, sensor = _inputs(tmp_path)
    words = tmp_path / "words.txt"
    words.write_text("mug\nlamp\n")
    events = []
    encoder = SimpleNamespace(
        warmed=True,
        device="cpu",
        warmup=lambda: events.append("warm"),
        close=lambda: events.append("closed"),
    )
    monkeypatch.setenv("MORPHEUS_LOCAL_PROPS", "")
    monkeypatch.setenv("MORPHEUS_SIGLIP_DEVICE", "cpu")
    monkeypatch.setitem(env["bench"], "FastEmbedding", lambda **kwargs: encoder)
    monkeypatch.setitem(env["bench"], "OpenVocabulary", lambda *args: None)
    monkeypatch.setitem(env["scene"], "compile_renderer", lambda *a, **kw: None)
    monkeypatch.setitem(
        env["scene"],
        "local_props",
        SimpleNamespace(listing=list, load=lambda _: None),
    )
    monkeypatch.setitem(env, "run", lambda *args: {"seed": args[-1], "passed": False})
    code = api["main"](
        [
            str(tmp_path),
            "--manifest",
            str(manifest),
            "--vocabulary",
            str(words),
            "--sensor",
            str(sensor),
            "--device",
            "cpu",
            "--seed",
            "7",
        ]
    )
    row = json.loads(capsys.readouterr().out)
    assert code == 1 and not row["passed"] and events == ["warm", "closed"]
    assert row["seed"] == 7 and row["profile"] == "camera0"
    assert row["sensor_sha256"] == sha256(sensor.read_bytes()).hexdigest()
    assert row["vocabulary_sha256"] == sha256(words.read_bytes()).hexdigest()
