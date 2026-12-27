"""One bounded SO-101 CPU job. The parent owns cancellation and the wall clock."""
import base64
import json
from pathlib import Path
import secrets
import sys
import zlib

import mujoco
import torch

from . import compute, so101, so101_ppo as ppo


def table_for(sensor):
    # Same pinned collision meshes, inertias and tabletop as the WebAssembly trainer.
    # No outbound network or user-supplied MJCF, paths or robot assets.
    package = Path(__file__).resolve().parents[2] / "src/web-arm/model.json"
    data = json.loads(package.read_bytes())
    meshes = {name: zlib.decompress(base64.b64decode(blob)) for name, blob in data["meshes"].items()}
    model = mujoco.MjModel.from_xml_string(data["xml"], meshes)
    if (model.nq, model.nu, model.opt.timestep) != (13, 6, .005):
        raise ValueError("Unexpected SO-101 model")
    table = so101.Table(model=model)
    if sensor == "camera":
        from .so101_camera import camera_table
        return camera_table(table)
    return table


def run(payload, emit):
    torch.set_num_threads(1)
    sensor = payload["sensor"]
    initial = payload.get("initial")
    try:
        state = compute.weights(initial, sensor) if initial is not None else None
    except ValueError:
        emit(dict(error="Choose a valid SO-101 PPO policy matching the observation mode."))
        return
    table = table_for(sensor)
    if payload["trial"]:
        actor = ppo.network()
        actor.load_state_dict(state)
        ppo.rollout(table, actor, 300_000 + secrets.randbelow(1_000_000), capture=True)
        emit(dict(trial=dict(**table.result(), frames=table.frames)))
        return

    def report(point, clip):
        compute.validate_preview(point, clip, point["update"])
        emit(dict(point=point, clip=clip))

    # The training loop chooses weights only on the eight practice starts, then
    # evaluates the chosen network on 24 held-out starts in native MuJoCo.
    if "cloud" in payload:
        from .hosted_modal import train
        try:
            actor, best = train(payload["cloud"], sensor, initial, report)
        except Exception:
            emit(dict(error="Modal run failed. Check the authorized environment, GPU availability and workspace budget."))
            return
        rows = ppo.evaluate(table, actor, ppo.HOLDOUT, lambda: None)
    else:
        actor, best, _, rows = ppo.train(report, lambda: None, table=table, initial=state)
    ppo.rollout(table, actor, ppo.PROBES.start, capture=True)
    emit(dict(best=best, results=rows, policy=compute.policy(actor, sensor),
              preview=dict(**table.result(), frames=table.frames, update=best)))


if __name__ == "__main__":
    # Keep native diagnostics separate from the JSON-lines protocol.
    import os
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    run(json.loads(sys.stdin.readline()), lambda event: print(
        json.dumps(event, allow_nan=False, separators=(",", ":")), file=output, flush=True))
