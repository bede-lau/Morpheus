"""One SO-101 policy contract across CPU, CUDA and streamed training workers."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import torch

from . import so101, so101_ppo as ppo

FORMAT = "morpheus.so101.ppo.v1"
ROOT = Path(__file__).resolve().parents[2]
GPUS = ("L4", "L40S", "A10", "A100-40GB", "A100-80GB", "H100", "RTX-PRO-6000")
LIMIT = 900


def profiles():
    """Operator-controlled commands only. No user-supplied shell, registry or URL."""
    path = os.getenv("MORPHEUS_WORKERS")
    if not path:
        return {}
    try:
        data = json.loads(Path(path).read_text())
        if isinstance(data, dict) and all(
            re.fullmatch(r"[a-z][a-z0-9-]{0,39}", name) and isinstance(argv, list)
            and argv and all(isinstance(s, str) and s for s in argv)
            for name, argv in data.items()
        ):
            return data
    except (OSError, ValueError):
        pass
    raise ValueError("Check the local MORPHEUS_WORKERS JSON file.")


def choices():
    cuda = bool(importlib.util.find_spec("mujoco_warp") and torch.cuda.is_available())
    cloud = os.getenv("MORPHEUS_MODAL") == "1" and bool(importlib.util.find_spec("modal"))
    return dict(cuda=cuda, modal=cloud, gpus=GPUS, workers=list(profiles()),
                image="custom" if os.getenv("MORPHEUS_MODAL_IMAGE") else "default")


def options(data=None):
    if data is None:
        data = {}
    if not isinstance(data, dict) or set(data) - {"device", "sensor", "gpu", "consent"}:
        raise ValueError("Invalid training setup.")
    name, sensor = data.get("device", "cpu"), data.get("sensor", "state")
    if not isinstance(name, str) or sensor not in ("state", "camera"):
        raise ValueError("Choose valid compute and observation modes.")
    out = {"device": name, "sensor": sensor}
    if name == "cpu":
        return out
    if name == "cuda":
        if not choices()["cuda"]:
            raise ValueError("Install requirements-warp.txt on a CUDA machine or select CPU.")
        return out
    if data.get("consent") is not True:
        raise ValueError("Confirm transfer of the task and optional policy to a potentially paid worker.")
    if name == "modal":
        if not choices()["modal"]:
            raise ValueError("Start with --modal and authenticate Modal first.")
        if data.get("gpu") not in GPUS:
            raise ValueError("Select an available Modal GPU.")
        out["gpu"] = data["gpu"]
    elif not name.startswith("worker:") or name[7:] not in profiles():
        raise ValueError("Unknown training worker.")
    out["consent"] = True
    return out


def policy(actor, sensor):
    return dict(format=FORMAT, sensor=sensor,
                weights={key: t.detach().cpu().tolist() for key, t in actor.state_dict().items()})


def weights(data, sensor):
    if (not isinstance(data, dict) or data.get("format") != FORMAT or data.get("sensor") != sensor
            or not isinstance(data.get("weights"), dict)):
        raise ValueError("Choose a Morpheus SO-101 PPO JSON policy with matching observations.")
    raw = data["weights"]
    with torch.random.fork_rng(devices=[]):
        expected = ppo.network().state_dict()
    if set(raw) != set(expected):
        raise ValueError("The policy must use the SO-101 9–48–48–3 architecture.")
    try:
        result = {}
        for k, t in expected.items():
            a = np.asarray(raw[k])
            if (a.shape != tuple(t.shape) or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                    or np.max(np.abs(a.astype(float))) > 1e4):
                raise ValueError
            result[k] = torch.as_tensor(a, dtype=t.dtype)
        return result
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError("Invalid policy weights. Check dimensions and finite values.") from exc


def table_for(sensor, desk=None, stream=None):
    if desk is not None:
        from extensions.capture.arm import make_table
        table = make_table(desk)
    else:
        table = so101.Table(stream)
    if sensor == "camera":
        from .so101_camera import camera_table
        return camera_table(table)
    return table


def run_worker(payload, emit):
    """Portable JSON-lines protocol. Weights are data, never a pickle or an import path."""
    from . import so101_warp
    torch.set_num_threads(1)
    if payload["format"] != FORMAT or not torch.cuda.is_available():
        raise ValueError("A CUDA device and a v1 SO-101 job are required.")
    start = time.monotonic()
    emit(dict(status="initializing", hardware=torch.cuda.get_device_name()))
    sensor = payload["sensor"]
    if payload.get("hosted"):
        from .hosted_ppo import table_for as packaged_table
        table = packaged_table(sensor)
    else:
        table = table_for(sensor, payload.get("desk"))
    initial = weights(payload["initial"], sensor) if payload.get("initial") is not None else None
    def report(point, clip):
        emit(dict(point=point, clip=clip))
    def check():
        if time.monotonic() - start > LIMIT:
            raise ValueError("GPU training exceeded the runtime limit.")
    actor, best, _, _ = so101_warp.train(report, check, seed=payload["seed"],
        updates=payload["updates"], table=table, initial=initial)
    emit(dict(best=best, policy=policy(actor, sensor), seconds=time.monotonic()-start))


def stream(command, payload, check):
    """Bound output, poll cancellation even during cloud startup and close on early exit."""
    encoded = json.dumps(payload, allow_nan=False).encode()+b"\n"
    pipe = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            start_new_session=os.name == "posix")
    messages = queue.Queue(maxsize=8)
    stop = threading.Event()
    def read():
        while not stop.is_set():
            line = pipe.stdout.readline(512 * 1024)
            while not stop.is_set():
                try:
                    messages.put(line, timeout=.2)
                    break
                except queue.Full:
                    pass
            if not line:
                return
    def write():
        with contextlib.suppress(BrokenPipeError, OSError):
            with pipe.stdin:
                pipe.stdin.write(encoded)
    reader = threading.Thread(target=read, daemon=True)
    writer = threading.Thread(target=write, daemon=True)
    reader.start()
    writer.start()
    start = time.monotonic()
    try:
        while True:
            check()
            if time.monotonic() - start > LIMIT + 120:
                raise ValueError("Training worker timed out.")
            try:
                line = messages.get(timeout=.2)
            except queue.Empty:
                continue
            if not line:
                break
            if not line.endswith(b"\n"):
                raise ValueError("Oversized or truncated worker response.")
            event = json.loads(line)
            json.dumps(event, allow_nan=False)
            if not isinstance(event, dict) or "error" in event:
                raise ValueError(str(event.get("error", "Invalid worker response"))[:300]
                                 if isinstance(event, dict) else "Invalid worker response.")
            yield event
        if pipe.wait(timeout=5):
            raise ValueError("Worker exited unsuccessfully. Check authentication and the worker console.")
    finally:
        stop.set()
        # A wrapper can exit while its children still hold both pipe ends.
        # Ask the whole group to exit, allowing Modal to cancel its remote call.
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pipe.pid, signal.SIGTERM)
        elif pipe.poll() is None:
            pipe.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            pipe.wait(timeout=4)
        if os.name == "posix":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pipe.pid, signal.SIGKILL)
        elif pipe.poll() is None:
            pipe.kill()
        pipe.wait(timeout=2)
        writer.join(timeout=1)
        reader.join(timeout=1)
        # A detached process can hold the buffered reader lock past the join.
        if not reader.is_alive():
            pipe.stdout.close()


def validate_preview(point, clip, step):
    if not isinstance(clip, dict) or not isinstance(point, dict):
        raise ValueError("Training previews must be JSON objects.")
    if "camera" in clip:
        camera = clip["camera"]
        if not isinstance(camera, dict):
            raise ValueError("Invalid camera preview.")
        readings, snapshots = camera.get("readings"), camera.get("snapshots", [])
        if (not isinstance(readings, list) or len(readings) > 3
                or not isinstance(snapshots, list) or len(snapshots) > 3
                or any(not isinstance(s, str) or len(s) > 32768 for s in snapshots)
                or any(not isinstance(r, dict) or any(
                    type(r.get(k)) is not int or r[k] < 0 for k in ("pickupPixels", "rimPixels")
                ) for r in readings)):
            raise ValueError("Invalid camera preview.")
    frames = np.asarray(clip.get("frames"))
    if (frames.ndim != 2 or frames.shape[1] != 14 or not 1 <= len(frames) <= 186 or frames.dtype.kind not in "iuf"
            or not np.isfinite(frames).all() or not np.isin(frames[:,0], np.arange(6)).all()
            or type(clip.get("placed")) is not bool
            or any(type(point.get(k)) is not int for k in ("update", "episodes", "placed", "lifted", "trials"))
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point.values() if v is not None)
            or point["update"] != step or clip.get("update") != step
            or point["episodes"] != step * ppo.BATCH
            or not 0 <= point["placed"] <= point["lifted"] <= point["trials"] == len(ppo.PROBES)
            or not isinstance(clip.get("bowl"), list) or len(clip["bowl"]) != 2
            or not all(type(x) in (int,float) and math.isfinite(x) for x in clip["bowl"])):
        raise ValueError("Invalid SO-101 worker preview.")


def train(report, check, setup=None, *, initial=None, desk=None, seed=17, updates=ppo.UPDATES,
          notify=lambda event: None):
    setup = options(setup)
    device, sensor = setup["device"], setup["sensor"]
    if type(updates) is not int or not 1 <= updates <= ppo.UPDATES:
        raise ValueError("Use 1–40 PPO updates.")
    state = weights(initial, sensor) if initial is not None else None
    table = table_for(sensor, desk)
    if device == "cpu":
        return ppo.train(report, check, seed=seed, updates=updates, table=table, initial=state)
    payload = dict(format=FORMAT, sensor=sensor, seed=seed, updates=updates, initial=None)
    if initial is not None:
        payload["initial"] = {k: initial[k] for k in ("format", "sensor", "weights")}
    if desk is not None:
        # No raw scan, free text, IDs, labels, or absolute paths go to a worker.
        payload["desk"] = {k: desk[k] for k in (
            "yaw", "origin", "goal", "height", "radius", "size", "mass", "desk")}
        payload["desk"]["obstacles"] = [dict(id=str(i), position=o["position"], size=o["size"])
                                          for i, o in enumerate(desk["obstacles"])]
    if device == "modal":
        payload["gpu"] = setup["gpu"]
        command = [sys.executable, "-m", "pipeline.training.modal_runner"]
    elif device == "cuda":
        command = [sys.executable, "-m", "pipeline.training.compute"]
    else:
        command = profiles()[device[7:]]
    history, result = [], None
    with contextlib.closing(stream(command, payload, check)) as events:
        for event in events:
            if result is not None:
                raise ValueError("Unexpected data after policy.")
            if "point" in event:
                point, clip = event["point"], event["clip"]
                validate_preview(point, clip, len(history))
                if len(history) > updates:
                    raise ValueError("Unexpected extra training update.")
                history.append(point)
                report(point, clip)
            elif "policy" in event:
                result = event
            elif "hardware" in event:
                notify({"hardware": str(event["hardware"])[:100]})
            else:
                raise ValueError("Unknown worker message.")
    if (not result or len(history) != updates + 1 or type(result.get("best")) is not int
            or not 0 <= result["best"] <= updates):
        raise ValueError("Worker stopped without a complete training result.")
    actor = ppo.network()
    actor.load_state_dict(weights(result["policy"], sensor))
    notify({"workerSeconds": result.get("seconds")})
    # Never trust a remote success claim. Run all held-out tests locally.
    return actor, result["best"], history, ppo.evaluate(table, actor, ppo.HOLDOUT, check)


if __name__ == "__main__":
    # Keep CUDA and native library diagnostics off the JSON-lines file descriptor.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with contextlib.redirect_stdout(sys.stderr):
        run_worker(json.loads(sys.stdin.readline()), lambda e: print(
            json.dumps(e, allow_nan=False), file=output, flush=True))
