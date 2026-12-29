"""The surrogate asset generator must never write into an existing path."""

import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "make-surrogate-inventory.py"
SENTINELS = ("props/solid-aa.glb", "sensors/go2.npz", "manifest.json")


def generate(out, meshes=92):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(out), "--meshes", str(meshes)],
        capture_output=True,
        check=False,
        text=True,
    )


def snapshot(root):
    return {
        str(p.relative_to(root)): p.read_bytes() if p.is_file() else None
        for p in root.rglob("*")
    }


def populate(root):
    for name in SENTINELS:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"keep " + name.encode())


def assert_rejected(result):
    assert result.returncode == 2
    assert "Output path already exists" in result.stderr


@pytest.mark.parametrize("populated", [True, False])
def test_existing_directory_is_left_untouched(tmp_path, populated):
    out = tmp_path / "out"
    out.mkdir()
    if populated:
        populate(out)
    before = snapshot(tmp_path)
    assert_rejected(generate(out))
    assert snapshot(tmp_path) == before


def test_existing_file_is_left_untouched(tmp_path):
    out = tmp_path / "out"
    out.write_bytes(b"keep")
    assert_rejected(generate(out))
    assert out.read_bytes() == b"keep"


@pytest.mark.parametrize("target", ["populated", "empty", "file", "dangling"])
def test_symlink_is_rejected_without_following_it(tmp_path, target):
    real = tmp_path / "real"
    if target in ("populated", "empty"):
        real.mkdir()
        if target == "populated":
            populate(real)
    elif target == "file":
        real.write_bytes(b"keep")
    out = tmp_path / "link"
    try:
        out.symlink_to(real, target_is_directory=target in ("populated", "empty"))
    except OSError:
        pytest.skip("Symlinks are unavailable")
    before = snapshot(tmp_path)
    assert_rejected(generate(out))
    assert out.is_symlink() and out.readlink() == real
    assert snapshot(tmp_path) == before
    assert real.exists() == (target != "dangling")


def test_invalid_mesh_count_creates_nothing(tmp_path):
    assert generate(tmp_path / "out", meshes=91).returncode == 2
    assert not list(tmp_path.iterdir())


def test_fresh_output_is_complete_and_cannot_be_regenerated(tmp_path):
    out = tmp_path / "new" / "out"
    result = generate(out)
    assert result.returncode == 0, result.stderr
    assert len(list((out / "props").glob("*.glb"))) == 92
    manifest = json.loads((out / "manifest.json").read_text())
    assert len(manifest) == 10
    for entry in manifest:
        sensor = out / "sensors" / f"{entry['profile']}.npz"
        assert sha256(sensor.read_bytes()).hexdigest() == entry["sha256"]
    before = snapshot(out)
    assert_rejected(generate(out))
    assert snapshot(out) == before
