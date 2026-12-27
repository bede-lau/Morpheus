"""Visitor-scoped, short-lived SO-101 runs on a single Railway replica.

Only the simulation child imports PyTorch and MuJoCo 4.1. The web server keeps
serving the kitchen API on its original physics runtime while the child works.
"""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time

from .training.so101 import accepts
from . import modal_oauth

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "/api/training/so101"
ROUTE = re.compile(PREFIX + r"(?:/([a-f0-9]{24})(/policy)?|/modal)?")
MAX_BODY = 256 * 1024
MAX_RUNS = 24
TTL = 3600
TRAIN_TIMEOUT, TRIAL_TIMEOUT = 420, 45
# Hard ceilings per service, even if a caller rotates visitor IDs.
WINDOW = 900
QUOTAS = {False: (8, 3), True: (40, 12)}
LOG = logging.getLogger("morpheus.arm")


@dataclass
class Run:
    owner: str
    view: dict
    policy: dict | None = None
    finished: float | None = None
    process: subprocess.Popen | None = None
    stop: str | None = None

    def update(self, status, message, **values):
        self.view = dict(self.view, status=status, logs=[dict(message=message)], **values)


class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.runs = {}
        self.starts = {False: deque(), True: deque()}

    def _expire(self, now):
        for ident, job in list(self.runs.items()):
            if job.finished is not None and now - job.finished >= TTL:
                del self.runs[ident]

    def _admit(self, owner, now, trial):
        if any(j.view["active"] for j in self.runs.values()):
            return "The hosted CPU is busy. Try again shortly or select Browser CPU."
        events = self.starts[trial]
        while events and now - events[0][0] >= WINDOW:
            events.popleft()
        total, personal = QUOTAS[trial]
        if len(events) >= total or sum(v == owner for _, v in events) >= personal:
            return "Hosted limit reached. Try again in 15 minutes or select Browser CPU."
        events.append((now, owner))
        return None

    def request(self, owner, path, method, data):
        route = ROUTE.fullmatch(path)
        if not route or method not in ("GET", "POST"):
            return 404, {"error": "Unknown training route."}
        if path == PREFIX + "/modal":
            return modal_oauth.sessions.request(owner, method, data)
        ident, download = route.groups()
        credentials = None
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            job = self.runs.get(ident)
            if ident and (not job or job.owner != owner):
                return 404, {"error": "This hosted run expired or belongs to another browser."}
            if method == "GET":
                if not job:
                    return 404, {"error": "A run ID is required."}
                if download and job.policy is None:
                    return 409, {"error": "Policy not available."}
                return 200, job.policy if download else job.view
            if download or not isinstance(data, dict):
                return 400, {"error": "Invalid training command."}
            if job:
                if set(data) - {"text", "liveId"} or data.get("text") not in ("start", "cancel"):
                    return 400, {"error": "Use start or cancel."}
                if data["text"] == "cancel":
                    if job.view["active"]:
                        self._stop(job, "cancelled")
                    return 200, job.view
                if not job.view["qualified"] or not job.policy:
                    return 409, {"error": "Train a qualified policy before starting a trial."}
            else:
                setup, task = data.get("setup"), data.get("task")
                device = setup.get("device") if isinstance(setup, dict) else None
                token = device == "modal-token"
                cloud = token or device == "modal-cloud"
                fields = {"device", "sensor", "gpu", "consent", "environment", "connection"} if cloud else {"device", "sensor"}
                allowed = {"task", "robot", "room", "setup", "initial"}
                if token:
                    fields.remove("connection")
                    allowed.add("credentials")
                if (set(data) - allowed
                        or data.get("room") != "lab" or data.get("robot") != "so101"
                        or not isinstance(setup, dict) or set(setup) != fields
                        or setup["device"] not in ("hosted", "modal-cloud", "modal-token") or setup["sensor"] not in ("state", "camera")
                        or not isinstance(task, str) or len(task) > 256 or not accepts(task)):
                    return 400, {"error": "Hosted training supports the SO-101 tabletop. Try “Pick up the cube and place it in the bowl.”"}
                if cloud:
                    if (setup["consent"] is not True or setup["gpu"] not in modal_oauth.GPUS
                            or not isinstance(setup["environment"], str)
                            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", setup["environment"])):
                        return 400, {"error": "Choose a Modal GPU, environment and confirm workspace charges."}
                    if token:
                        credentials = data.get("credentials")
                        if (not isinstance(credentials, dict) or set(credentials) != {"tokenId", "tokenSecret"}
                                or not all(isinstance(v, str) and re.fullmatch(r"[a-zA-Z0-9_-]{12,128}", v)
                                           for v in credentials.values())):
                            return 400, {"error": "Enter your Modal API token ID and secret."}
                    else:
                        credentials = modal_oauth.sessions.credentials(owner, setup["connection"])
                    setup = {k: v for k, v in setup.items() if k != "connection"}
                    if not credentials:
                        return 401, {"error": "Sign in to Modal again before training."}
                initial = data.get("initial")
                if initial is not None and (not isinstance(initial, dict) or initial.get("sensor") != setup["sensor"]
                                            or initial.get("format") != "morpheus.so101.ppo.v1"
                                            or not isinstance(initial.get("weights"), dict)):
                    return 400, {"error": "Choose matching SO-101 PPO JSON weights."}
            python = os.environ.get("MORPHEUS_ARM_PYTHON")
            if not python:
                return 503, {"error": "Hosted training is unavailable. Select Browser CPU."}
            trial = job is not None
            reason = self._admit(owner, now, trial)
            if reason:
                return 429, {"error": reason}
            if not job:
                if len(self.runs) >= MAX_RUNS:
                    del self.runs[min(self.runs, key=lambda k: self.runs[k].finished)]
                ident = secrets.token_hex(12)
                job = Run(owner, dict(id=ident, robot="so101", request=task, qualified=False, liveId=None,
                                      frame=None, results=[], version="4.1.0",
                                      arm=dict(history=[], updates=40, batch=48, setup=setup,
                                               imported=initial is not None, hardware=("Modal · "+setup["gpu"] if cloud else "Hosted CPU"))))
                self.runs[ident] = job
            if trial:
                # A failed or cancelled attempt must never replay an earlier outcome.
                current = {key: value for key, value in job.view["arm"].items() if key != "trial"}
                job.view = dict(job.view, arm=current)
            job.finished = job.stop = None
            job.update("starting" if trial else "checking", "Starting the hosted simulation.", active=True)
            payload = dict(sensor=job.view["arm"]["setup"]["sensor"], trial=trial,
                           initial=job.policy if trial else initial)
            if credentials:
                payload["cloud"] = dict(credentials=credentials, gpu=setup["gpu"], environment=setup["environment"])
            threading.Thread(target=self._run, args=(job, python, payload), daemon=True).start()
            return 202, job.view

    def _stop(self, job, reason):
        job.stop = reason
        job.update("cancelling", "Stopping the hosted simulation.")
        if job.process is not None:
            if job.view["arm"]["setup"]["device"] in ("modal-cloud", "modal-token"):
                job.process.terminate()
                # Bound a stalled Modal shutdown without losing the graceful cancel path.
                def force(process):
                    if process.poll() is None:
                        process.kill()
                timer = threading.Timer(12, force, args=(job.process,))
                timer.daemon = True
                timer.start()
            else:
                job.process.kill()

    def _timeout(self, job, process):
        with self.lock:
            if job.process is process and not job.stop:
                self._stop(job, "timeout")

    def _process(self, job, python, payload):
        # No inherited API keys, command arguments, URLs or caller-controlled files.
        env = dict(PATH=os.defpath, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", MUJOCO_GL="disable", PYTHONNOUSERSITE="1")
        with subprocess.Popen([python, "-m", "pipeline.training.hosted_ppo"], cwd=ROOT, env=env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL if "cloud" in payload else None) as process:
            with self.lock:
                job.process = process
                if job.stop:
                    process.kill()
                    return None
            timer = threading.Timer(TRIAL_TIMEOUT if payload["trial"] else (1080 if "cloud" in payload else TRAIN_TIMEOUT),
                                    self._timeout, args=(job, process))
            timer.start()
            result = None
            try:
                with process.stdin:
                    process.stdin.write(json.dumps(payload, allow_nan=False).encode() + b"\n")
                while line := process.stdout.readline(512 * 1024):
                    if not line.endswith(b"\n") or result is not None:
                        raise ValueError("Unexpected training output")
                    event = json.loads(line)
                    if "point" not in event:
                        result = event
                        continue
                    point, clip = event["point"], event["clip"]
                    with self.lock:
                        if job.stop:
                            return None
                        arm = job.view["arm"]
                        if point["update"] != len(arm["history"]) or point["update"] > arm["updates"]:
                            raise ValueError("Unexpected update number")
                        job.update("testing" if point["update"] == arm["updates"] else "training",
                                   f"Update {point['update']} · {point['placed']}/{point['trials']} placed.",
                                   arm=dict(arm, history=[*arm["history"], point], preview=clip,
                                            initial=arm.get("initial", clip)))
                return result if process.wait() == 0 else None
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()

    def _run(self, job, python, payload):
        result = None
        try:
            result = self._process(job, python, payload)
        except Exception:
            if not job.stop:
                LOG.exception("Hosted trainer stopped unexpectedly.")
        with self.lock:
            job.process = None
            job.finished = time.monotonic()
            arm = job.view["arm"]
            if job.stop == "cancelled":
                job.update("cancelled", "Cancellation requested. Check your Modal workspace." if "cloud" in payload else "Stopped on the hosted CPU.", active=False)
            elif job.stop == "timeout":
                job.update("failed", "The hosted simulation reached its time limit.", active=False)
            elif not result or "error" in result:
                job.update("failed", (result or {}).get("error", "The hosted simulation stopped. Please retry."), active=False)
            elif payload["trial"] and "trial" in result:
                trial = result["trial"]
                job.update("passed" if trial["placed"] else "failed",
                           "Cube placed and settled." if trial["placed"] else "The cube missed this trial.",
                           arm=dict(arm, trial=dict(trial, update=arm["best"])), active=False)
            elif (not payload["trial"] and len(arm["history"]) == arm["updates"] + 1
                  and len(result.get("results", [])) == 24 and result.get("policy")
                  and 0 <= result.get("best", -1) <= arm["updates"] and result.get("preview")):
                count = sum(row["placed"] for row in result["results"])
                qualified = count >= math.ceil(.8 * len(result["results"]))
                job.policy = result["policy"]
                job.update("ready" if qualified else "failed",
                           "Ready for a fresh trial." if qualified else "Below the 80% placement threshold.",
                           qualified=qualified, results=result["results"], active=False,
                           arm=dict(arm, best=result["best"], preview=result["preview"], policyAvailable=True))
            else:
                job.update("failed", "The hosted simulation returned an incomplete result.", active=False)


jobs = Jobs()


def dispatch(handler):
    if not handler._allowed_origin():
        return handler._json(403, {"error": "Expected a same-origin request"})
    token = handler.headers.get("X-Morpheus-Visitor", "")
    if not re.fullmatch("[a-f0-9]{64}", token):
        return handler._json(401, {"error": "A valid visitor session is required"})
    body = None
    if handler.command == "POST":
        if handler.headers.get_content_type() != "application/json":
            return handler._json(415, {"error": "Expected application/json"})
        try:
            size = int(handler.headers.get("Content-Length", "-1"))
            if not 0 < size <= MAX_BODY:
                return handler._json(413, {"error": "Training requests must fit within 256 KB."})
            body = json.loads(handler.rfile.read(size))
            json.dumps(body, allow_nan=False)
        except (ValueError, RecursionError):
            return handler._json(400, {"error": "Invalid JSON"})
    owner = hashlib.sha256(token.encode()).hexdigest()
    return handler._json(*jobs.request(owner, handler.path, handler.command, body))
