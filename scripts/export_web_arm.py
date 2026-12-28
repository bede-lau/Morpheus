"""Generate the browser physics package from the same MJCF as the native trainer."""
import base64
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
import zlib

from pipeline.training.prepare import arm_dependencies, ASSETS
from pipeline.training.so101 import model_tree


def export():
    source = ASSETS / "so101"
    arm_dependencies(source / "so101.xml")
    tree = model_tree()
    # Three.js already owns the visual meshes. Inertias are explicit in the MJCF.
    for body in tree.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("class") == "visual":
                body.remove(geom)
    used = {g.get("mesh") for g in tree.iter("geom") if g.get("mesh")}
    files = {}
    assets = tree.find("asset")
    for mesh in assets.findall("mesh"):
        file = Path(mesh.get("file"))
        if file.stem not in used:
            assets.remove(mesh)
            continue
        data = (source / "assets" / file).read_bytes()
        files[file.name] = base64.b64encode(zlib.compress(data, 9)).decode()
    assert len(files) == len(used) == 3
    tree.find("compiler").attrib.pop("meshdir")
    ET.indent(tree)
    folder = Path(__file__).resolve().parents[1] / "src/web-arm"
    record = dict(source="MuJoCo Menagerie robotstudio_so101 526cc497, visuals removed, tabletop added",
                  xml=ET.tostring(tree, encoding="unicode"), meshes=files)
    (folder / "model.json").write_text(json.dumps(record, indent=2)+"\n")
    shutil.copyfile(source / "LICENSE", folder / "LICENSE.txt")


if __name__ == "__main__":
    export()
