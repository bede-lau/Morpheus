"""Authenticated Railway adapter for the existing geometric experiment engine."""

import fcntl
import json
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from . import experiments, landmarks, object_server, simready

PREFIX = "/api/experiments"
OWNER = re.compile(r"[0-9a-f]{64}")
ID = re.compile(r"[0-9a-f]{32}")
MAX_TRIALS = 1000
MAX_PER_OWNER = 8
MAX_CAMPAIGNS = 64
MAX_BYTES = 128 * 1024**2
RESERVE_BYTES = 128 * 1024**2
MAX_EXPORT = 24 * 1024**2
MAX_REQUEST = 12_000_000
RETENTION_DAYS = 7
REQUESTS = threading.BoundedSemaphore(4)


class Busy(Exception):
    pass


def _completed(state):
    # A corrupt report must not break admission for every other owner or
    # be mistaken for a completed run that is safe to evict.
    try:
        if state.is_symlink() or state.stat().st_size > 16 * 1024:
            return False
        data = json.loads(state.read_bytes())
        return isinstance(data, dict) and data.get("status") == "completed"
    except (OSError, ValueError, RecursionError):
        return False


class HostedStore(experiments.Store):
    """The mount lease complements the engine's single in-process worker."""

    verify_replay_assets = True
    lease = None

    def path(self, ident):
        folder = super().path(ident)
        if folder.is_symlink():
            raise FileNotFoundError()
        return folder

    @property
    def worker(self):
        return self.root.parent / ".worker"

    def _running(self, ident):
        if super()._running(ident):
            return True
        # Another process can serve a poll. A stale marker after process death
        # does not count unless its writer still holds the exclusive lease.
        try:
            with self.worker.open("r") as marker:
                try:
                    fcntl.flock(marker, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    return marker.read() == f"{self.root.name}/{ident}"
        except FileNotFoundError:
            pass
        return False

    def _capacity(self, root, *, resume):
        # The exclusive mount lease covers cleanup and the entire worker run.
        # Never evict the resume target. Only this adapter marks expirable runs.
        base = self.root.parent
        cutoff = time.time() - RETENTION_DAYS * 86400
        jobs = []
        completed = []
        for owner in base.iterdir():
            if (
                not OWNER.fullmatch(owner.name)
                or owner.is_symlink()
                or not owner.is_dir()
            ):
                continue
            for job in owner.iterdir():
                if not ID.fullmatch(job.name) or job.is_symlink() or not job.is_dir():
                    continue
                managed = job != root and (job / ".hosted").is_file()
                if managed and job.stat().st_mtime < cutoff:
                    shutil.rmtree(job)
                    continue
                jobs.append(job)
                state = job / "state.json"
                if managed and _completed(state):
                    completed.append((state.stat().st_mtime, job))
            if not any(owner.iterdir()):
                owner.rmdir()

        # Retain resumable work in preference to completed reports. Enforce the
        # owner's cap first so another visitor does not pay for that limit.
        completed.sort()
        required = MAX_BYTES + RESERVE_BYTES
        shortage = required - shutil.disk_usage(base).free
        if shortage > 0 and shortage > sum(
            file.stat().st_blocks * 512
            for _, job in completed
            for file in job.glob("*.json")
            if not file.is_symlink()
        ):
            raise Busy("Insufficient experiment storage")
        while True:
            personal = (
                not resume and sum(j.parent == self.root for j in jobs) >= MAX_PER_OWNER
            )
            full = not resume and len(jobs) >= MAX_CAMPAIGNS
            if not personal and not full and shutil.disk_usage(base).free >= required:
                return
            victim = next(
                (
                    item
                    for item in completed
                    if not personal or item[1].parent == self.root
                ),
                None,
            )
            if victim is None:
                raise Busy("Experiment capacity reached. Retry later.")
            completed.remove(victim)
            jobs.remove(victim[1])
            shutil.rmtree(victim[1])
            if not any(victim[1].parent.iterdir()):
                victim[1].parent.rmdir()

    def _admit(self, root, config, *, resume):
        total = config["repetitions"] * len(config["tasks"]) * len(config["robots"])
        if total > MAX_TRIALS:
            raise ValueError(f"Hosted experiments allow at most {MAX_TRIALS} trials")
        base = self.root.parent
        base.mkdir(parents=True, exist_ok=True)
        self.lease = self.worker.open("a+")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy("An experiment is already running") from None
        if resume:
            state = json.loads((root / "state.json").read_text())
            if state["status"] == "completed":
                raise ValueError("Experiment already completed")
            if "hash" in config and config["hash"] != experiments.digest(
                {k: v for k, v in config.items() if k != "hash"}
            ):
                raise ValueError("Frozen experiment configuration changed")
            # Never replace a recoverable state with an incompatible attempt.
            experiments.verify_dependencies(config)
        elif root.exists():
            raise Busy("Experiment ID collision")
        self._capacity(root, resume=resume)
        self.remaining = MAX_BYTES
        self.export = MAX_EXPORT
        for file in root.glob("*.json"):
            size = file.stat().st_size
            self.remaining -= size
            if not file.name.startswith("trial-"):
                self.export -= size
        self.lease.truncate(0)
        self.lease.write(f"{self.root.name}/{root.name}")
        self.lease.flush()

    def _artifact(self, path, value):
        trial = path.name.startswith("trial-")
        limit = min(self.remaining, 8 * 1024**2 if trial else self.export)
        size = experiments.write(path, value, limit=limit)
        if path.name == "config.json":
            (path.parent / ".hosted").touch()
        self.remaining -= size
        if not trial:
            self.export -= size

    def _release(self):
        try:
            if self.lease is not None:
                self.lease.close()
        finally:
            super()._release()

    def start(self, body, ident=None):
        result = super().start(body, ident)
        return {**result, "maxIdleDays": RETENTION_DAYS}


def _encode(value):
    data = json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()
    if len(data) > MAX_REQUEST:
        raise ValueError("Experiment request too large")
    return data


def _snapshot(files, scratch):
    if "scene.json" not in files:
        baseline = Path("/seed-output/simready/scene.json")
        return baseline if baseline.is_file() else simready.CACHE / "scene.json"
    scene = files["scene.json"]
    data = _encode(scene)
    if not isinstance(scene, dict) or not isinstance(scene.get("replacements"), list):
        raise TypeError("Invalid scene snapshot")
    if scene["replacements"] or scene.get("source") is not None:
        # Validation normalizes rotations in place. Preserve the exact saved
        # representation for the browser's stale-scene comparison.
        validated = object_server.normalize_object_scene(json.loads(data))
        for saved, item in zip(
            scene["replacements"], validated["replacements"], strict=True
        ):
            if any(
                saved.get("asset", {}).get(k) != item["asset"].get(k)
                for k in ("id", "category", "dimensions")
            ):
                raise ValueError("Prepared asset changed. Save the scene again.")
    path = Path(scratch) / "scene.json"
    path.write_bytes(data)
    return path


def dispatch(
    handler,
    root: Path,
    owner: str,
    path: str,
    method: str,
    body: dict | None,
    files: dict,
):
    """Serve one authenticated gateway request without mutating visitor files."""
    if not isinstance(owner, str) or not OWNER.fullmatch(owner):
        return handler._json(400, {"error": "Invalid experiment owner"})
    if not isinstance(path, str) or not (
        path == PREFIX or path.startswith(PREFIX + "/")
    ):
        return handler._json(404, {"error": "Unknown experiment route"})
    route = path[len(PREFIX) :]
    snapshot = (method, route) in (
        ("GET", "/defaults"),
        ("POST", "/preview"),
        ("POST", ""),
    )
    if not snapshot and (not route or not ID.fullmatch(route.split("/")[1])):
        return handler._json(400, {"error": "Invalid experiment ID"})
    if method not in ("GET", "POST") or "//" in route or route.endswith("/"):
        return handler._json(404, {"error": "Unknown experiment route"})
    folder = root / "experiments" / owner
    if folder.parent.is_symlink() or folder.is_symlink():
        return handler._json(404, {"error": "Experiment artifact not found"})
    if not isinstance(files, dict) or files.keys() - {"scene.json"}:
        return handler._json(400, {"error": "Invalid experiment files"})
    if (body is not None and not isinstance(body, dict)) or (
        body and not (snapshot and method == "POST")
    ):
        return handler._json(400, {"error": "Invalid experiment payload"})

    def prepare():
        hook = getattr(handler, "prepare_plan", None)
        if hook and hook() is False:
            raise Busy("Companion collider unavailable")

    # Leave cancellation available even while all snapshot/download slots are in use.
    limited = not (method == "POST" and route.endswith("/cancel"))
    if limited and not REQUESTS.acquire(blocking=False):
        return handler._json(503, {"error": "Experiment service busy"})
    try:
        proxy = SimpleNamespace(
            _json=handler._json,
            _send=getattr(handler, "_send", None),
            supports_background_work=getattr(handler, "supports_background_work", True),
            prepare_plan=prepare,
        )
        if not snapshot:
            return experiments.handle(
                proxy, method, path, body, store=HostedStore(folder)
            )
        with tempfile.TemporaryDirectory(prefix="experiment-") as scratch:
            scene = _snapshot(files, scratch)
            token = landmarks.visitor_scene_path.set(scene)
            try:
                return experiments.handle(
                    proxy,
                    method,
                    path,
                    json.loads(_encode(body)),
                    store=HostedStore(folder, scene),
                )
            finally:
                landmarks.visitor_scene_path.reset(token)
    except Busy as exc:
        return handler._json(503, {"error": str(exc)})
    except (
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
        KeyError,
    ):
        return handler._json(400, {"error": "Invalid experiment data"})
    except OSError:
        return handler._json(503, {"error": "Experiment storage unavailable"})
    finally:
        if limited:
            REQUESTS.release()
