"""Run native decoders and training in short-lived processes outside the UI server."""

import sys
from pathlib import Path

import numpy as np

from .store import current, read, save


def main(action, folder):
    if action == "import":
        from .geometry import reconstruct

        meta = read(folder / "input.json")
        glb = folder / "scan.glb"
        scene, points = reconstruct(
            folder / ("scan" + meta["suffix"]),
            glb if glb.exists() else None,
            meta["up"],
            recognize=not (meta.get("desk") and meta["sample"]),
            desk=meta.get("desk", False),
        )
        if meta.get("desk") and meta["sample"]:
            for o in scene["objects"][1:]:
                o["label"] = (
                    "Blue bowl"
                    if o["size"][0] > 0.1
                    else "Orange block"
                    if o["position"][1] < 0
                    else "Green block"
                )
            scene["source"]["recognition"] = "synthetic desk · known scale"
        scene.update(name=Path(meta["name"]).stem, revision=meta["id"])
        scene["source"].update(
            fileName=meta["name"], capture=meta["id"], sample=meta["sample"], digest=meta["sha256"]
        )
        np.save(folder / "floor.npy", points)
        save(folder / "raw.json", scene)
    elif action == "arm":
        from .arm_jobs import train_arm

        train_arm(folder)
    elif action == "train":
        from .navigation import run

        scene = current(folder.parent)
        points = np.load(folder.parent / "floor.npy", allow_pickle=False)
        save(folder / "run.json", run(scene, points, read(folder / "request.json")["target"], folder))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
