"""The image needs the supported G1 rig and a grasp scorer, not full vision models."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from pipeline.training import prepare, prepare_vision
from pipeline.training import prepare_hosted_chore as chore


def test_only_pinned_supported_hand_assets():
    entries = {name: (url, digest) for name, url, digest in chore.assets()}
    assert set(entries) == {"g1/robot/g1_12dof.xml", "g1/LICENSE", "manipulation/grasp-v2.pt"}
    assert entries["g1/robot/g1_12dof.xml"] == (
        prepare.UNITREE + "resources/robots/g1_description/g1_12dof.xml",
        "747ede40aa726b7352bae8353e95d0d0f908cec2257a27cbd78bc6e5a2d5a314",
    )
    metadata = json.loads(Path(prepare_vision.__file__).with_name("vision_assets.json").read_text())
    assert entries["manipulation/grasp-v2.pt"] == (
        prepare_vision.WEIGHTS + "grasp-v2.pt", metadata["manipulation/grasp-v2.pt"]
    )


def test_installs_verified_assets_then_reuses_them_offline(tmp_path, monkeypatch):
    content = b"test asset"
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(chore, "assets", lambda: [("g1/test.xml", "test-url", digest)])
    calls = []

    def fetch(url, *, timeout):
        calls.append((url, timeout))
        return io.BytesIO(content)

    chore.install(tmp_path, fetch=fetch)
    chore.install(tmp_path, fetch=fetch)
    assert calls == [("test-url", 90)]
    assert (tmp_path / "g1/test.xml").read_bytes() == content


def test_corrupt_download_cannot_replace_existing_file(tmp_path, monkeypatch):
    model = tmp_path / "model.pt"
    model.write_bytes(b"existing")
    monkeypatch.setattr(chore, "assets", lambda: [("model.pt", "test-url", "0" * 64)])
    with pytest.raises(ValueError, match="Unexpected checksum for model.pt"):
        chore.install(tmp_path, fetch=lambda *args, **kwargs: io.BytesIO(b"wrong"))
    assert model.read_bytes() == b"existing"
