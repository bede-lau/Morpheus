"""Ephemeral, user-authenticated SO-101 GPU jobs. Only public sources and arm meshes are mounted."""
import json
import os
import signal
import queue
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[2]


def make_image(base=None):
    if base:
        image = modal.Image.from_registry(base)
    else:
        image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
            "mujoco-core==4.1.0", "torch==2.15.0", "numpy>=2,<3",
            "warp-lang==1.20.1", "mujoco-warp==4.2.0")
    image = image.env({"PYTHONPATH": "/root", "WARP_CACHE_PATH": "/cache/warp"})
    sources = ["prepare.py", "so101.py", "so101_ppo.py", "so101_warp.py", "so101_camera.py", "compute.py"]
    for name in sources:
        path = "pipeline/training/" + name
        image = image.add_local_file(ROOT / path, "/root/" + path)
    for path in ["extensions/capture/arm.py", "pipeline/training/modal_runner.py"]:
        image = image.add_local_file(ROOT / path, "/root/" + path)
    assets = ROOT / ".morpheus/assets/so101"
    from pipeline.training.prepare import arm_dependencies
    for name in ["so101.xml", *dict.fromkeys(arm_dependencies(assets / "so101.xml"))]:
        file = assets / name
        if file.resolve() != file or not file.is_file():
            raise ValueError("Prepare an unmodified local copy of the SO-101 assets.")
        image = image.add_local_file(file, "/root/" + file.relative_to(ROOT).as_posix())
    return image


def events(payload, progress):
    from pipeline.training.compute import run_worker
    run_worker(payload, progress.put)
    progress.put({"done": True})


def halt(*_):
    raise SystemExit(1)


def main():
    payload = json.load(sys.stdin)
    gpu = payload.pop("gpu")
    image = make_image(os.getenv("MORPHEUS_MODAL_IMAGE"))
    app = modal.App("morpheus-so101")
    worker = app.function(image=image, gpu=gpu, timeout=900, max_containers=1,
                          scaledown_window=2, include_source=False, serialized=True,
                          volumes={"/cache": modal.Volume.from_name(
                              "morpheus-so101-build-cache", create_if_missing=True)})(events)
    signal.signal(signal.SIGTERM, halt)
    with app.run(), modal.Queue.ephemeral() as progress:
        call = worker.spawn(payload, progress)
        try:
            while True:
                try:
                    event = progress.get(timeout=1)
                except queue.Empty:
                    try:
                        call.get(timeout=0)
                    except TimeoutError:
                        continue
                    # A worker can finish between the queue timeout and get().
                    event = progress.get(timeout=5)
                if event.get("done"):
                    call.get()
                    break
                print(json.dumps(event, allow_nan=False), flush=True)
        except BaseException:
            call.cancel(terminate_containers=True)
            raise


if __name__ == "__main__":
    main()
