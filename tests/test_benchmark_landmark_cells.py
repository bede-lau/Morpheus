import json
import runpy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from pipeline.training.room_reprojection import Reprojection

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/benchmark-landmark-cells.py"


def _scene(tmp_path, *, sparse=True):
    depth = np.ones((120, 160), np.float32)
    depth[20:56, 20:56] = 0.94
    depth[20:56, 84:120] = 0.95
    if sparse:
        # A connected mask with a hole at every ordinary grid sample.
        depth[21:56:3, 85:120:3] = 1
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 2
    path = tmp_path / "camera.npz"
    np.savez(
        path,
        rgb=np.zeros((*depth.shape, 3), np.uint8),
        depth=depth,
        intrinsics=np.array([[150, 0, 80], [0, 150, 60], [0, 0, 1]]),
        world_from_camera=pose,
        stamp=0,
    )
    return path


def test_registered_input_benchmarks_both_total_paths(tmp_path, capsys):
    path = _scene(tmp_path)
    main = runpy.run_path(str(SCRIPT))["main"]
    assert main([str(path), "--warmups", "1", "--samples", "2"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert report["ordinary_accepted"] == report["ordinary_misses"] == 1
    assert report["stable_accepted"] == report["optimized_accepted"] == 1
    assert report["changed_blobs"] == 0
    assert set(report["timings_ms"]) == {
        "ordinary",
        "stable_fallback",
        "optimized_fallback",
        "stable_total",
        "optimized_total",
    }
    for stats in report["timings_ms"].values():
        assert 0 <= stats["p50"] <= stats["p95"]


def test_changed_bytes_fail_even_when_acceptance_counts_match(tmp_path, monkeypatch):
    benchmark = runpy.run_path(str(SCRIPT))["benchmark"]
    original = Reprojection.capture_cells_after_miss

    def changed(self, index):
        blob = original(self, index)
        return bytes([blob[0] ^ 1]) + blob[1:]

    monkeypatch.setattr(Reprojection, "capture_cells_after_miss", changed)
    report = benchmark(_scene(tmp_path), samples=1, warmups=1)
    assert report["changed_blobs"] == 1 and not report["passed"]


def test_no_supplemental_evidence_cannot_pass(tmp_path):
    benchmark = runpy.run_path(str(SCRIPT))["benchmark"]
    path = _scene(tmp_path, sparse=False)
    assert not benchmark(path, samples=1, warmups=1)["passed"]
    with pytest.raises(ValueError, match="warmups"):
        benchmark(path, samples=1, warmups=0)
