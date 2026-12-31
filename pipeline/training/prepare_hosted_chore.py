"""Install only the public assets used by the hosted supported-hand G1 demo."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from . import prepare, prepare_vision


def assets():
    # discovery_physics._mount_g1 extracts the body tree and removes visual
    # meshes. The supported rig never runs the locomotion policy.
    yield ("g1/robot/g1_12dof.xml", prepare.UNITREE + "resources/robots/g1_description/g1_12dof.xml",
           "747ede40aa726b7352bae8353e95d0d0f908cec2257a27cbd78bc6e5a2d5a314")
    yield ("g1/LICENSE", prepare.UNITREE + "LICENSE",
           "aef6394ba1597725a68308167324e675f562e6606027404deb1b9da254c2b9c1")
    model = "manipulation/grasp-v2.pt"
    digests = json.loads(Path(prepare_vision.__file__).with_name("vision_assets.json").read_text())
    yield model, prepare_vision.WEIGHTS + Path(model).name, digests[model]


def install(root, *, fetch=urlopen):
    for name, url, digest in assets():
        target = root / name
        if target.is_file() and prepare_vision.sha(target) == digest:
            continue
        with fetch(url, timeout=90) as response:
            data = response.read(4 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / target.name
            staged.write_bytes(data)
            staged.replace(target)


if __name__ == "__main__":
    install(prepare.ASSETS)
