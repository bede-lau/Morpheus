"""Build the local 3D library from a clean, pinned Menagerie checkout."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import subprocess
import sys

REV = "526cc497b73413ecd990200b926be9357c6e6b26"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "catalog"
SOURCE = Path(sys.argv[1]).resolve()

# Distinct physical configurations, excluding controller or solver-only duplicates.
EXTRAS = {
    "unitree_g1/g1_with_hands": "Unitree G1 with hands",
    "boston_dynamics_spot/spot": "Boston Dynamics Spot",
    "franka_fr3_duo/fr3_duo_with_spine": "Franka FR3 Duo with spine",
    "franka_emika_panda/panda_nohand": "Franka Panda without hand",
    "ufactory_xarm7/xarm7_nohand": "xArm7 without hand",
    "ufactory_lite6/lite6_gripper_narrow": "Lite 6 narrow gripper",
    "ufactory_lite6/lite6_gripper_wide": "Lite 6 wide gripper",
    "unitree_z1/z1_gripper": "Unitree Z1 with gripper",
    "i2rt_yam/yam_linear_4310": "YAM Linear 4310",
    "trossen_wxai/wxai_follower_biarm": "Trossen WXAI dual arm",
    "stanford_tidybot/base": "Stanford TidyBot base",
    "rainbow_robotics_rby1/rby1m_1.2": "Rainbow RBY1M 1.2",
    "rainbow_robotics_rby1/rby1m_1.3": "Rainbow RBY1M 1.3",
    "rainbow_robotics_rby1/rby1a_1.2_no_gripper": "Rainbow RBY1A 1.2 without grippers",
    "rainbow_robotics_rby1/rby1m_1.2_no_gripper": "Rainbow RBY1M 1.2 without grippers",
}
NAMES = {
    "robotstudio_so101/so101": "SO-101",
    "trs_so_arm100/so_arm100": "SO-ARM100",
    "boston_dynamics_spot/spot_arm": "Boston Dynamics Spot with arm",
    "rainbow_robotics_rby1/rby1a_1.2": "Rainbow RBY1A 1.2",
    "dyna_taku/taku": "Dyna Taku",
}
TASKS = {"unitree_g1/g1": "g1", "unitree_go2/go2": "go2", "hello_robot_stretch_3/stretch": "stretch"}


def models():
    # Read the pinned registry as data. Its gallery omits some recent additions.
    registry = (SOURCE / "catalog.py").read_text()
    entries = dict(re.findall(r"'([^']+)': ModelType\.([A-Z_]+)", registry))
    gallery = {}
    for line in (SOURCE / "README.md").read_text().splitlines():
        if "github:google-deepmind/mujoco_menagerie/main/" in line:
            _, preview, name, _, license_cell, _ = line.split("|")
            key = preview.split("assets/")[1].split(".png")[0]
            gallery[key] = (name.strip(), license_cell.split("[")[1].split("]")[0])
    for key, group in entries.items():
        folder, stem = key.split("/")
        name, license_id = gallery[folder + "-" + stem] if folder != "dyna_taku" else ("Dyna Taku", "Apache-2.0")
        variants = {key: NAMES.get(key, name)}
        if stem in ("left_hand", "right_hand"):
            variants = {f"{folder}/{side}_hand": f"{name} · {side}" for side in ("left", "right")}
        if stem != "hand":
            variants.update({k: v for k, v in EXTRAS.items() if k.startswith(folder + "/")})
        for path, label in variants.items():
            category = {"stanford_tidybot/base": "MOBILE_BASE", "trossen_wxai/wxai_follower_biarm": "DUAL_ARM"}.get(path, group)
            slug = re.sub("[^a-z0-9]+", "-", path.lower())
            xml = path + ("_position.xml" if folder.startswith("pal_") else ".xml")
            yield dict(id="so101" if path == "robotstudio_so101/so101" else slug, name=label,
                       category=category, xml=xml, license=license_id, task=TASKS.get(path))


def record_arm():
    """Record actual joint positions as the SO-101 tracks five position commands."""
    import mujoco
    import numpy as np
    model = mujoco.MjModel.from_xml_path(str(SOURCE / "robotstudio_so101/so101.xml"))
    data = mujoco.MjData(model)
    names = [model.joint(i).name for i in range(model.njnt)]
    assert names == [model.actuator(i).name for i in range(model.nu)]
    targets = [[.62, 0, .47, 1.17, 1.58, .73], [.62, 0, .47, 1.17, 1.58, .05],
               [-.55, -.38, .78, .76, 1.58, .05], [-.55, -.38, .78, .76, 1.58, .78], [0]*6]
    frames = [data.qpos.tolist()]
    for target in targets:
        start = data.ctrl.copy()
        for step in range(240):
            t = min((step + 1) / 200, 1)
            data.ctrl[:] = start + (target - start) * t*t*(3-2*t)
            mujoco.mj_step(model, data)
            if step % 8 == 7:
                frames.append(data.qpos.round(6).tolist())
        if not np.allclose(data.qpos, target, atol=.025):
            raise ValueError("SO-101 missed its commanded pose")
    trace = dict(names=names, dt=model.opt.timestep * 8, frames=frames)
    (OUT / "arm-motion.json").write_text(json.dumps(trace, allow_nan=False) + "\n")


def export(item):
    robot = item["id"]
    cmd = [sys.executable, str(ROOT / "scripts/export-robot-models.py"), robot,
           str(SOURCE / item["xml"]), str(OUT), "--catalog=1"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        print(robot, result.stderr[-650:], flush=True)
        return False
    print(robot, "OK", flush=True)
    return True


if __name__ == "__main__":
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    if revision != REV or subprocess.check_output(["git", "status", "--porcelain"], cwd=SOURCE):
        sys.exit(f"Expected a clean Menagerie checkout at {REV}")
    items = list(models())
    assert len({m["id"] for m in items}) == len(items)
    OUT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(export, items))
    if not all(results):
        sys.exit(f"{results.count(False)} exports failed")
    notices = []
    for folder in sorted({m["xml"].split("/")[0] for m in items}):
        notices.append(f"=== {folder} ===\n" + (SOURCE / folder / "LICENSE").read_text().rstrip())
    (OUT / "licenses.txt").write_text("\n\n".join(notices) + "\n")
    (OUT / "index.json").write_text(json.dumps(dict(revision=REV, models=items), indent=2) + "\n")
    record_arm()
