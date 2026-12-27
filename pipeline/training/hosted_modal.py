"""Ephemeral, user-billed sandbox. Never send workspace credentials to the GPU."""
import json
import signal

from . import compute, so101_ppo as ppo


def image_for(modal):
    image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "mujoco-core==4.1.0", "torch==2.15.0", "numpy>=2,<3",
        "warp-lang==1.20.1", "mujoco-warp==4.2.0")
    image = image.env({"PYTHONPATH": "/root", "MUJOCO_GL": "disable", "OMP_NUM_THREADS": "1"})
    files = ["src/web-arm/model.json", "src/web-arm/LICENSE.txt"]
    for module in ("compute", "hosted_ppo", "prepare", "so101", "so101_camera", "so101_ppo", "so101_warp"):
        files.append("pipeline/training/" + module + ".py")
    for path in files:
        image = image.add_local_file(compute.ROOT / path, "/root/" + path)
    return image


def decode_events(chunks):
    pending, count = "", 0
    for chunk in chunks:
        pending += chunk
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            count += 1
            if count > ppo.UPDATES + 3 or len(line) > 512 * 1024:
                raise ValueError("Invalid worker output")
            yield json.loads(line)
        if len(pending) > 512 * 1024:
            raise ValueError("GPU event too large")
    if pending:
        raise ValueError("Truncated GPU event")


def events(cloud, payload):
    import modal
    auth = cloud["credentials"]
    if "tokenId" in auth:
        client = modal.Client.from_credentials(auth["tokenId"], auth["tokenSecret"])
    else:
        client = modal.Client.from_oauth_credentials(auth["refresh"], oauth_client_id=auth["client"],
                                                 oauth_jwt_key=auth["key"])
    app = modal.App.lookup("morpheus-so101", environment_name=cloud["environment"],
                           client=client, create_if_missing=True)

    def cancel(*_):
        raise SystemExit(1)

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        box = modal.Sandbox.create("python", "-u", "-m", "pipeline.training.compute",
                                   client=client, app=app, image=image_for(modal),
                                   workdir="/root",
                                   gpu=cloud["gpu"], timeout=900, block_network=True)
        try:
            box.stdin.write(json.dumps(payload, allow_nan=False).encode() + b"\n")
            box.stdin.write_eof()
            box.stdin.drain()
            yield from decode_events(box.stdout)
            box.wait()
            if box.returncode != 0:
                raise ValueError("GPU worker exited")
        finally:
            box.terminate()
    finally:
        signal.signal(signal.SIGTERM, previous)


def train(cloud, sensor, initial, report):
    # Accept JSON only from the user's workspace. No serialized Python objects.
    payload = dict(format=compute.FORMAT, hosted=True, sensor=sensor, seed=17, updates=ppo.UPDATES)
    if initial is not None:
        payload["initial"] = {k: initial[k] for k in ("format", "sensor", "weights")}
    count, result = 0, None
    stream = events(cloud, payload)
    try:
        for event in stream:
            if result is not None:
                raise ValueError("Unexpected output after weights")
            if "point" in event:
                compute.validate_preview(event["point"], event["clip"], count)
                report(event["point"], event["clip"])
                count += 1
            elif "policy" in event:
                result = event
            elif "hardware" not in event:
                raise ValueError("Unknown GPU event")
    finally:
        stream.close()
    if not result or count != ppo.UPDATES + 1 or type(result.get("best")) is not int or not 0 <= result["best"] < count:
        raise ValueError("Incomplete GPU result")
    actor = ppo.network()
    actor.load_state_dict(compute.weights(result["policy"], sensor))
    return actor, result["best"]
