"""Authenticated Railway adapter for the existing geometric experiment engine."""

import fcntl
import json
import mmap
import re
import shutil
import tempfile
import threading
import time
from collections import Counter
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from . import experiments, landmarks, object_server, simready
from .read_api import finite_number, validate_replay
from .task_planner import validate_carried

PREFIX = "/api/experiments"
OWNER = re.compile(r"[0-9a-f]{64}")
ID = re.compile(r"[0-9a-f]{32}")
RETIRING = re.compile(r"\.retiring-([0-9a-f]{64})-[0-9a-f]{32}")
MAX_TRIALS = 1000
MAX_PER_OWNER = 8
MAX_CAMPAIGNS = 64
MAX_BYTES = 128 * 1024**2
RESERVE_BYTES = 128 * 1024**2
MAX_EXPORT = 24 * 1024**2
MAX_REQUEST = 12_000_000
RETENTION_DAYS = 7
REQUESTS = threading.BoundedSemaphore(4)
_ROW_LOCKS = tuple(threading.Lock() for _ in range(64))


class Busy(Exception):
    pass


class RequestConflict(Exception):
    pass


def _at_limit(data):
    return data.get("status") == "error" and (
        data.get("errorCode") == "storage_limit"
        or data.get("error") == "Experiment storage limit reached"
    )


def _evictable(state):
    # A corrupt report must not break admission for every other owner or
    # be mistaken for a terminal run that is safe to evict.
    try:
        if state.is_symlink() or state.stat().st_size > 16 * 1024:
            return False
        data = json.loads(state.read_bytes())
        return isinstance(data, dict) and (
            data.get("status") == "completed" or _at_limit(data)
        )
    except (OSError, ValueError, RecursionError):
        return False


TRIAL = re.compile(r"trial-([0-9]{4})-(cup|bowl|plate)-(stretch|go2|g1)")
DAMAGED = "The saved trial does not match its replay or is damaged."


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=64)
def _trial_spec(path, stamp):
    # Keep only identity fields, never the room or the potentially large grid.
    config = json.loads(path.read_bytes())
    return (
        config["repetitions"], config["tasks"], config["robots"],
        config["environmentRevision"],
    )


def _identity(name, spec):
    match = TRIAL.fullmatch(name)
    if not match:
        raise ValueError("Invalid trial filename")
    index, task, robot = match.groups()
    count, tasks, robots, _ = spec
    if int(index) >= count or task not in tasks or robot not in robots:
        raise ValueError("Unexpected trial for this experiment")
    return int(index), task, robot


def _check_trial(row, identity, revision):
    _, task, robot = identity
    if (
        type(row["scenario"]) is not int
        or (row["scenario"], row["task"], row["robot"]) != identity
    ):
        raise ValueError(DAMAGED)
    if row["status"] == "error":
        if not isinstance(row.get("error"), str):
            raise ValueError(DAMAGED)
        return

    envelope = validate_replay(row["envelope"], robot, revision)
    replay = envelope["replay"]
    validate_carried(replay)
    verdict = replay["verdict"]
    if (
        row["status"] not in ("completed", "partial", "failed")
        or verdict["status"] != row["status"]
        or replay["task"] != "Experiment transfer " + task
        or envelope["task"] != replay["task"]
        or row["duration"] != replay["duration"]
        or not all(
            finite_number(row[k])
            for k in ("duration", "pathLength", "minimumBaseClearance")
        )
        or not isinstance(row.get("failureReason") or "", str)
    ):
        raise ValueError(DAMAGED)

    steps = verdict["steps"]
    if (
        not isinstance(verdict["summary"], str)
        or not isinstance(verdict.get("planner", ""), str)
        or not isinstance(steps, list)
        or not steps
        or any(
            step["status"] not in ("done", "failed", "skipped")
            or not isinstance(step["name"], str)
            or not isinstance(step.get("note", ""), str)
            for step in steps
        )
        or (row["status"] == "completed" and row.get("failureReason"))
        or (row["status"] == "completed") != all(s["status"] == "done" for s in steps)
    ):
        raise ValueError(DAMAGED)


@lru_cache(maxsize=MAX_TRIALS)
def _valid_layout(path, stamp, index):
    # Row exports can survive damage to the layout geometry. Only reconcile
    # the recorded slot and generation outcome here. Replay checks the hash.
    layout = json.loads(path.read_bytes())
    if layout["index"] != index or layout["status"] not in ("valid", "generation_exhausted"):
        raise ValueError("Invalid saved scenario")
    return layout["status"] == "valid"


@lru_cache(maxsize=MAX_TRIALS)
def _verified_row(path, stamp, identity, revision):
    # Immutable trial files are polled repeatedly. Cache only the checked row,
    # keyed by file version so a replacement cannot inherit an old success.
    row = json.loads(path.read_bytes())
    _check_trial(row, identity, revision)
    row.pop("envelope", None)
    return row


class HostedStore(experiments.Store):
    """The mount lease complements the engine's single in-process worker."""

    verify_replay_assets = True
    lease = None
    request_key = None
    request_digest = None
    unpublished = None
    publication = None
    deferred = ()
    pending_receipt = None

    def path(self, ident):
        folder = super().path(ident)
        if folder.is_symlink():
            raise FileNotFoundError()
        return folder

    def _state(self, ident):
        path = self.path(ident) / "state.json"
        state = json.loads(path.read_bytes())
        if state["status"] == "running" and not self._running(ident):
            # The worker can publish a terminal state just before releasing its lease.
            state = json.loads(path.read_bytes())
            if state["status"] == "running" and not self._running(ident):
                state["status"] = "interrupted"
        return state

    def _acknowledgement(self, ident):
        return {"id": ident, "status": self._state(ident)["status"]}

    def lookup(self, key, digest=None):
        # There are at most MAX_PER_OWNER campaigns. Keeping the receipt beside
        # its archive also gives it exactly the archive's lifetime.
        if not self.root.is_dir():
            return None
        for folder in self.root.iterdir():
            if not ID.fullmatch(folder.name) or folder.is_symlink():
                continue
            marker = folder / (".request-" + key)
            if not marker.is_file() or marker.is_symlink():
                continue
            try:
                with marker.open("rb") as receipt:
                    try:
                        fcntl.flock(receipt, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue  # The replacement has not committed its slot.
                    result = self._acknowledgement(folder.name)
                    expected = json.load(receipt)
            except FileNotFoundError:
                # Removed by retention or not yet published by Store.start.
                continue
            if digest is not None and expected != digest:
                raise RequestConflict
            return result
        return None

    def get(self, ident):
        return self._verified_report(ident, allow_partial=True)

    def _verified_report(self, ident, *, allow_partial=False):
        folder = self.path(ident)
        report = self._state(ident)
        if report["status"] == "interrupted":
            try:
                report.update(experiments.saved_progress(folder))
            except (FileNotFoundError, KeyError, TypeError, ValueError, RecursionError):
                # Resume can publish a new trial between the layout and trial scans.
                report = self._state(ident)
                if report["status"] == "interrupted":
                    if not allow_partial:
                        raise
                    report.update(
                        status="error", resumable=False,
                        error="A saved scenario is missing or damaged. Export the "
                        "recorded trials as CSV and start a new experiment.",
                    )
                    return self._verified_rows(folder, report, damaged_layout=True)
            else:
                # A preexisting or exhausted layout can finish without a scan
                # error. Recheck after validating the rows, then rebuild once
                # if a resumed worker published a newer state.
                saved = self._verified_rows(folder, report)
                report = self._state(ident)
                if report["status"] == "interrupted":
                    return saved
        return self._verified_rows(folder, report)

    @staticmethod
    def _verified_rows(folder, report, *, damaged_layout=False):
        # The worker publishes each layout's counters before its first
        # trial. A poll can overlap further layouts while reading the rows.
        visible = None
        if report["status"] == "running":
            visible = report.get("sampledScenarios", 0)
            if type(visible) is not int or visible < 0:
                raise ValueError("Invalid sampled scenario count")
        paths = sorted(folder.glob("trial-*.json"))
        rows = []
        damaged = False
        config = folder / "config.json"
        # Legacy layout-only exports have no trial specification. If a real
        # campaign lost every row, still reconcile its total against the layouts.
        check_empty = (
            not paths and report["status"] == "completed" and "total" in report
            and "generationExhausted" not in report
            and "repetitions" in json.loads(config.read_bytes())
        )
        if paths or "generationExhausted" in report or check_empty:
            spec = _trial_spec(config, _stamp(config))
            count, tasks, robots, revision = spec
            for path in paths:
                # Canonical filenames give each slot exactly one identity. A
                # copied row cannot claim its sibling's slot or inflate totals.
                try:
                    identity = _identity(path.stem, spec)
                except ValueError:
                    damaged = True
                    continue
                if visible is not None and identity[0] >= visible:
                    continue
                try:
                    # An LRU miss can execute concurrently for the same key.
                    # Share a cold validation, including the file version check.
                    with _ROW_LOCKS[hash(path) % len(_ROW_LOCKS)]:
                        row = _verified_row(
                            path, _stamp(path), identity, revision
                        ).copy()
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    damaged = True
                    index, task, robot = identity
                    row = {
                        "scenario": index,
                        "task": task,
                        "robot": robot,
                        "status": "error",
                        "error": DAMAGED,
                    }
                rows.append(row)

            if report["status"] == "completed":
                # An aggregate counter cannot tell us which slots ran. Check
                # the saved layouts so a missing trial cannot be hidden by it.
                valid = set()
                for index in range(count):
                    path = folder / f"scenario-{index:04}.json"
                    try:
                        if _valid_layout(path, _stamp(path), index):
                            valid.add(index)
                    except FileNotFoundError as exc:
                        raise ValueError("Missing saved scenario") from exc
                per_layout = len(tasks) * len(robots)
                if (
                    report["total"] != count * per_layout
                    or report.get("generationExhausted", count - len(valid)) != count - len(valid)
                    or len(rows) != len(valid) * per_layout
                    or any(row["scenario"] not in valid for row in rows)
                ):
                    raise ValueError(
                        "Saved experiment is incomplete. A trial record is missing or unexpected."
                    )

        if damaged and damaged_layout and not any(r["status"] != "error" for r in rows):
            raise ValueError(DAMAGED)
        if damaged and report["status"] != "running":
            report.update(status="error", resumable=False, error=DAMAGED)
        report.update(results=rows, summary=experiments.summary(rows))
        return report

    def send_export(self, handler, ident):
        # Verify each record before publishing headers. The handler sends a
        # bytes-like object synchronously, so the file can close immediately.
        folder = self.path(ident)
        remaining = MAX_EXPORT
        with tempfile.TemporaryFile() as archive:

            def record(path, index=None):
                nonlocal remaining
                remaining -= path.stat().st_size
                if remaining < 0:
                    raise ValueError("Experiment archive exceeds the export limit")
                value = (
                    json.loads(path.read_bytes())
                    if index is None
                    else experiments.read_scenario(path, index)
                )
                if not isinstance(value, dict):
                    raise TypeError("Invalid experiment record")
                archive.write(experiments.encode(value, compact=True))
                return value.get("repetitions")

            archive.write(b'{"config": ')
            repetitions = record(folder / "config.json")
            archive.write(b', "report": ')
            report = self._verified_report(ident)
            archive.write(experiments.encode(report, compact=True))
            archive.write(b', "scenarios": [')
            paths = sorted(folder.glob("scenario-*.json"))
            if report["status"] == "running":
                # Use the same progress boundary as the rows and summary.
                paths = paths[: report.get("sampledScenarios", 0)]
            if (
                report["status"] == "completed"
                and repetitions is not None
                and len(paths) != repetitions
            ):
                raise ValueError(
                    "Saved experiment is missing a scenario or has unexpected layouts."
                )
            if report.get("sampledScenarios", 0) > len(paths) or any(
                row["scenario"] >= len(paths) for row in report["results"]
            ):
                raise ValueError("Missing saved scenario")
            for index, path in enumerate(paths):
                if index:
                    archive.write(b", ")
                record(path, index)
            archive.write(b"]}")
            archive.flush()
            with mmap.mmap(archive.fileno(), 0, access=mmap.ACCESS_READ) as data:
                handler._send(200, data, "application/json")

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

    @staticmethod
    def _evict(job):
        # Retire the whole slot atomically under the mount lease. Removing
        # .hosted or state.json in place can leave an unrecognizable archive
        # if the process stops midway through deleting its trial files.
        base = job.parent.parent
        return job.rename(base / f".retiring-{job.parent.name}-{job.name}")

    def _capacity(self, root, *, resume):
        # The exclusive mount lease covers cleanup and the entire worker run.
        # Never evict the resume target. Only this adapter marks expirable runs.
        base = self.root.parent
        # A hard exit can strand config.tmp before even the .hosted flag
        # exists. Only reclaim the exact unpublished launch we recorded.
        pending = base / ".publishing"
        claim = None
        if pending.is_file() and not pending.is_symlink():
            with pending.open("rb") as stream:
                claim = stream.read(98)  # 64-character owner, slash, 32-character ID
        cutoff = time.time() - RETENTION_DAYS * 86400
        jobs = []
        completed = []
        stalled = set()
        for owner in base.iterdir():
            if owner.is_symlink() or not owner.is_dir():
                continue
            if retired := RETIRING.fullmatch(owner.name):
                try:
                    shutil.rmtree(owner)
                except OSError:
                    stalled.add(retired[1])
                continue
            if not OWNER.fullmatch(owner.name):
                continue
            for job in owner.iterdir():
                if not ID.fullmatch(job.name) or job.is_symlink() or not job.is_dir():
                    continue
                if (
                    job != root
                    and claim == f"{owner.name}/{job.name}".encode()
                    and not (job / "state.json").exists()
                    and all(
                        p.is_file()
                        and not p.is_symlink()
                        and re.fullmatch(
                            r"config\.(?:tmp|json)|state\.tmp|\.hosted|\.request-[0-9a-f]{32}(?:\.tmp)?",
                            p.name,
                        )
                        for p in job.iterdir()
                    )
                ):
                    shutil.rmtree(job)
                    continue
                managed = job != root and (job / ".hosted").is_file()
                if managed and job.stat().st_mtime < cutoff:
                    shutil.rmtree(self._evict(job))
                    continue
                jobs.append(job)
                state = job / "state.json"
                if managed and _evictable(state):
                    completed.append((state.stat().st_mtime, job))
            if not any(owner.iterdir()):
                owner.rmdir()

        if claim is not None:
            pending.unlink()

        # Retain resumable work in preference to terminal reports. Enforce the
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
        deferred = []
        counts = Counter(job.parent for job in jobs)
        while True:
            personal = not resume and counts[self.root] >= MAX_PER_OWNER
            full = not resume and len(jobs) >= MAX_CAMPAIGNS
            needs_space = shutil.disk_usage(base).free < required
            # A process may have published state before evicting a report.
            # Reclaim that owner's excess before charging another visitor.
            excess = next(
                (item for item in completed if counts[item[1].parent] > MAX_PER_OWNER),
                None,
            )
            # Finish crash recovery before retiring the requester's at-cap
            # report. A failed recovery rename must leave that report intact.
            if excess and not resume:
                victim = excess
            elif personal:
                victim = next(
                    (item for item in completed if item[1].parent == self.root), None
                )
            elif full or needs_space:
                victim = excess or (completed[0] if completed else None)
            else:
                return deferred
            if victim is None:
                raise Busy("Experiment capacity reached. Retry later.")
            # Never accumulate failed purges by displacing additional reports
            # for the same visitor or under shared capacity pressure.
            if stalled and (full or needs_space or victim[1].parent.name in stalled):
                raise Busy("Experiment cleanup pending. Retry later.")
            completed.remove(victim)
            jobs.remove(victim[1])
            counts[victim[1].parent] -= 1
            # Reclaim actual disk space now. A count limit alone can wait
            # until the replacement's config, receipt and state are on disk.
            if needs_space:
                shutil.rmtree(self._evict(victim[1]))
            else:
                deferred.append(victim[1])

    def _admit(self, root, config, *, resume):
        total = config["repetitions"] * len(config["tasks"]) * len(config["robots"])
        if total > MAX_TRIALS:
            raise ValueError(f"Hosted experiments allow at most {MAX_TRIALS} trials")
        # Reject an unstoreable snapshot before admission can evict a report.
        if not resume and len(experiments.encode(config, compact=True)) > min(
            MAX_BYTES, MAX_EXPORT
        ):
            raise experiments.StorageLimit(
                "The frozen configuration exceeds hosted storage. Reduce the saved scene."
            )
        base = self.root.parent
        base.mkdir(parents=True, exist_ok=True)
        self.lease = self.worker.open("a+")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Busy("An experiment is already running") from None
        # A dead worker can leave its identity behind. Clear it before the
        # new lease starts validating layouts for a different campaign.
        self.lease.truncate(0)
        if resume:
            # Only a new lease may clear a previous attempt's stop request.
            (root / ".cancel-on-resume").unlink(missing_ok=True)
            state = json.loads((root / "state.json").read_text())
            if state["status"] == "completed":
                raise ValueError("Experiment already completed")
            if _at_limit(state):
                raise ValueError(state["error"])
            if "hash" in config and config["hash"] != experiments.digest(
                {k: v for k, v in config.items() if k != "hash"}
            ):
                raise ValueError("Frozen experiment configuration changed")
            # Never replace a recoverable state with an incompatible attempt.
            experiments.verify_dependencies(config)
        elif root.exists():
            raise Busy("Experiment ID collision")
        progress = super()._admit(root, config, resume=resume)
        self.deferred = self._capacity(root, resume=resume)
        if not resume:
            with (base / ".publishing").open("x") as marker:
                marker.write(f"{self.root.name}/{root.name}")
            self.publication = base / ".publishing"
            self.unpublished = root
        self.remaining = MAX_BYTES
        self.export = MAX_EXPORT
        for file in root.glob("*.json"):
            # Only immutable artifacts consume these budgets during a fresh run.
            if file.name == "state.json":
                continue
            size = file.stat().st_size
            self.remaining -= size
            if not file.name.startswith("trial-"):
                self.export -= size
        self.lease.write(f"{self.root.name}/{root.name}")
        self.lease.flush()
        return progress

    def _artifact(self, path, value):
        trial = path.name.startswith("trial-")
        limit = min(self.remaining, 8 * 1024**2 if trial else self.export)
        try:
            size = experiments.write(path, value, limit=limit, compact=True)
        except experiments.StorageLimit as exc:
            resource = "Trial" if trial else "Scenario"
            if limit == self.remaining:
                resource = "Campaign"
            raise experiments.StorageLimit(
                f"{resource} storage limit reached. Export saved results and start a new "
                "experiment with fewer repetitions or objects."
            ) from exc
        if path.name == "config.json":
            (path.parent / ".hosted").touch()
            if self.request_key:
                # Store.start publishes state.json only after the receipt and
                # frozen config are durable, and only then starts evaluation.
                marker = path.parent / (".request-" + self.request_key)
                experiments.write(marker, self.request_digest)
                if self.deferred:
                    # Keep GET and retry lookups from observing a provisional
                    # state.json while a failed eviction can still roll it back.
                    self.pending_receipt = marker.open("rb")
                    fcntl.flock(self.pending_receipt, fcntl.LOCK_EX)
        self.remaining -= size
        if not trial:
            self.export -= size

    def run(self, ident, config, progress=None):
        # Store.start spawns this thread after publishing state.json. Keep
        # evaluation behind the final count check while the lease is held.
        if self.deferred:
            self._handoff.wait()
            if not self._accepted:
                return
        if self.unpublished is None:
            # Store.start removes the old cancel file *after* checking all
            # saved layouts. Restore any stop received during that scan.
            folder = self.path(ident)
            try:
                (folder / ".cancel-on-resume").replace(folder / "cancel")
            except FileNotFoundError:
                pass
            except OSError:
                # Fail closed. Releasing the lease keeps the run recoverable.
                experiments.ACTIVE.update(root=None, id=None)
                self._release()
                return
        self.unpublished = None
        super().run(ident, config, progress)

    def _release(self):
        try:
            if self.unpublished is not None:
                # Only a fresh, collision-checked launch can own this directory.
                shutil.rmtree(self.unpublished, ignore_errors=True)
                self.unpublished = None
            elif self.publication is not None:
                # If launch or cleanup failed, the next lease checks the claim.
                with suppress(OSError):
                    self.publication.unlink()
            self.publication = None
            if self.pending_receipt is not None:
                self.pending_receipt.close()
            if self.lease is not None:
                self.lease.close()
        finally:
            super()._release()

    def start(self, body, ident=None):
        self._handoff = threading.Event()
        self._accepted = False
        result = super().start(body, ident)
        if self.deferred:
            try:
                for job in self.deferred:
                    retired = self._evict(job)
                    # The slot is free. A later lease can finish removing
                    # its files without rolling back the new receipt.
                    with suppress(OSError):
                        shutil.rmtree(retired)
                if self.pending_receipt is not None:
                    self.pending_receipt.close()
                self._accepted = True
            except Exception:
                # The worker has not taken ownership yet. Roll back like a
                # failed Store.start without exposing an over-cap campaign.
                experiments.ACTIVE.update(root=None, id=None)
                self._release()
                raise
            finally:
                self._handoff.set()
        if self.request_key:
            return self._acknowledgement(result["id"])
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


def _with_scene(proxy, store, path, method, body, files):
    with tempfile.TemporaryDirectory(prefix="experiment-") as scratch:
        store.scene_path = _snapshot(files, scratch)
        token = landmarks.visitor_scene_path.set(store.scene_path)
        try:
            return experiments.handle(proxy, method, path, body, store=store)
        finally:
            landmarks.visitor_scene_path.reset(token)


def _launch_once(proxy, store, body, files):
    # Only serialize the initial publication, never the evaluation or the
    # socket write. Recheck after waiting for a competing process to publish.
    base = store.root.parent
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".launch").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = store.lookup(store.request_key, store.request_digest)
        if existing:
            return 200, existing
        replies = []
        proxy._json = lambda code, data: replies.append((code, data))
        _with_scene(proxy, store, PREFIX, "POST", body, files)
        return replies[0]


def _send_receipt(handler, status, result):
    try:
        return handler._json(status, result)
    except (BrokenPipeError, ConnectionResetError):
        # The caller can recover the receipt by GET. A disconnected socket
        # cannot accept another reply and does not imply a storage failure.
        return None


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
    lookup = re.fullmatch(r"/requests/([0-9a-f]{32})", route)
    if (
        not snapshot
        and not lookup
        and (not route or not ID.fullmatch(route.split("/")[1]))
    ):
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

    acquired = False
    try:
        store = HostedStore(folder)
        if lookup:
            if method != "GET" or files:
                return handler._json(400, {"error": "Expected a request ID lookup"})
            receipt = store.lookup(lookup[1])
            if receipt is None:
                return handler._json(404, {"error": "Experiment request not found"})
            return _send_receipt(handler, 200, receipt)
        if body and "clientRequestId" in body:
            key = body["clientRequestId"]
            if (
                route
                or method != "POST"
                or not isinstance(key, str)
                or not ID.fullmatch(key)
            ):
                return handler._json(400, {"error": "Invalid clientRequestId"})
            if experiments.is_serverless() or not getattr(
                handler, "supports_background_work", True
            ):
                return handler._json(503, {"error": experiments.SERVERLESS_ERROR})
            body = json.loads(_encode(body))
            store.request_key = body.pop("clientRequestId")
            store.request_digest = experiments.digest(body)
            receipt = store.lookup(key, store.request_digest)
            if receipt:
                return _send_receipt(handler, 200, receipt)

        # Leave cancellation and receipts available when all export slots are in use.
        if method == "POST" and re.fullmatch(r"/[0-9a-f]{32}/cancel", route):
            if experiments.is_serverless() or not getattr(
                handler, "supports_background_work", True
            ):
                return handler._json(503, {"error": experiments.SERVERLESS_ERROR})
            try:
                # Record intent first. The normal engine marker below handles
                # requests arriving once the worker has already started.
                (store.path(route.split("/")[1]) / ".cancel-on-resume").touch()
            except FileNotFoundError:
                return handler._json(404, {"error": "Experiment artifact not found"})
        else:
            acquired = REQUESTS.acquire(blocking=False)
            if not acquired:
                return handler._json(503, {"error": "Experiment service busy"})
        proxy = SimpleNamespace(
            _json=handler._json,
            _send=getattr(handler, "_send", None),
            supports_background_work=getattr(handler, "supports_background_work", True),
            prepare_plan=prepare,
        )
        if not snapshot:
            if method == "GET" and "/trial-" in route:
                # Check the exact payload being sent, including direct replay URLs.
                def checked_trial(code, data):
                    if code == 200:
                        if data["scenario"]["status"] != "valid":
                            raise ValueError("No trial ran for this scenario")
                        config = store.path(route.split("/")[1]) / "config.json"
                        spec = _trial_spec(config, _stamp(config))
                        identity = _identity(route.rsplit("/", 1)[1], spec)
                        _check_trial(data["trial"], identity, spec[3])
                    return handler._json(code, data)

                proxy._json = checked_trial
            return experiments.handle(proxy, method, path, body, store=store)
        if store.request_key:
            return _send_receipt(handler, *_launch_once(proxy, store, body, files))
        return _with_scene(proxy, store, path, method, json.loads(_encode(body)), files)
    except RequestConflict:
        return handler._json(
            409, {"error": "clientRequestId already used for a different configuration"}
        )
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
        if acquired:
            REQUESTS.release()
