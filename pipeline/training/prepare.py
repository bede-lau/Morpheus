"""Fetch only the pinned models used by the simulation. No API key required."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET
import hashlib
import json
import sys

ASSETS = Path(__file__).resolve().parents[2] / ".morpheus" / "assets"
MENAGERIE = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/b0655057a9df2abe39ea7fc989914ba6f248301c/"
UNITREE = "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_gym/276801e46c5d433564f24658bac64f254b7d2d4b/"
GO2 = "https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat/resolve/9a723b7ab0784cd86abb942836aa1f208ddde891/"


def fetch(item):
    url, path = item
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=90) as response:
            data = response.read()
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(data)
        temp.replace(path)
    return path


def arm_dependencies(path):
    """Only the mesh names declared in the pinned, verified arm model."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != "982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805":
        raise ValueError("Unexpected SO-101 model checksum")
    return ["LICENSE"] + ["assets/"+node.attrib["file"] for node in ET.parse(path).findall(".//asset/mesh[@file]")]


def prepare_arm():
    url = "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/526cc497b73413ecd990200b926be9357c6e6b26/robotstudio_so101/"
    folder = ASSETS / "so101"
    path = fetch((url+"so101.xml", folder/"so101.xml"))
    files = arm_dependencies(path)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [(url+f,folder/f) for f in files]))
    print("SO-101 ready in", folder)


def prepare():
    prepare_arm()
    jobs = [(GO2 + f, ASSETS / "go2" / f) for f in ("policy.onnx", "policy.onnx.data", "params/deploy.yaml")]
    jobs.append((UNITREE + "deploy/pre_train/g1/motion.pt", ASSETS / "g1/motion.pt"))
    for robot, source, filename, digest in [
        ("go2", MENAGERIE + "unitree_go2/", "go2.xml", "50adb09a4365293e2acdaf2010ae35a82b0f09fea18ae51806fef91e310ed04a"),
        ("stretch", MENAGERIE + "hello_robot_stretch_3/", "stretch.xml", "154088989df3b3d01a184b8e2df7cb82481efcd532f2498719acf1d77f001a6d"),
        ("g1", UNITREE + "resources/robots/g1_description/", "g1_12dof.xml", "747ede40aa726b7352bae8353e95d0d0f908cec2257a27cbd78bc6e5a2d5a314"),
    ]:
        folder = ASSETS / robot
        jobs.append(((UNITREE if robot == "g1" else source) + "LICENSE", folder / "LICENSE"))
        if robot == "g1":
            folder /= "robot"
        path = fetch((source + filename, folder / filename))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected {filename} checksum")
        root = ET.parse(path)
        compiler = root.find("compiler")
        for node in root.findall(".//asset/*[@file]"):
            rel = str(Path(compiler.get("meshdir", compiler.get("assetdir", ""))) / node.get("file"))
            jobs.append((source + rel, folder / rel))
    jobs.extend(_credit_jobs(ASSETS.parents[1] / "output/simready"))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
    print("Training assets ready in", ASSETS)


def _credit_jobs(cache):
    """Restore original credit files for upstream SimReady assets."""
    for meta in (cache / "prepared").glob("*/metadata.json"):
        item = json.loads(meta.read_text())
        revision, name = item["revision"], meta.parent.name
        # Locally generated room models carry their own credit and version.
        if name.startswith("morpheus_") and item.get("attribution") == "Morpheus" and item.get("license") == "CC0-1.0":
            continue
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Invalid SimReady revision")
        yield (f"https://huggingface.co/datasets/nvidia/simready-assets/resolve/{revision}/{name}/.metadata/LICENSE.txt",
               cache / "source" / name / ".metadata/LICENSE.txt")


if __name__ == "__main__":
    prepare_arm() if "--so101" in sys.argv else prepare()
