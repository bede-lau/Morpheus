"""Durable, visitor-scoped G1 Chore runs on a single persistent Linux mount.

Only the child imports the simulation stack. A supervisor holds an OS lease
until that child exits. A new server can read terminal replays directly and
can distinguish abandoned jobs from a run served by a concurrent process.
"""

import fcntl
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / ".morpheus/assets"
PREFIX = "/api/training/discovery"
OWNER = re.compile("[0-9a-f]{64}")
ID = re.compile("[0-9a-f]{24}")
ROUTE = re.compile(PREFIX + r"/([0-9a-f]{24})(?:/(cancel|pause|resume))?")
REQUEST = re.compile("[0-9a-f]{32}")
ROOM = "sequence-demo"
LIBRARY = "sequence-demo-task-sequences.json"
MAX_BYTES = 4_000_000
MAX_LIVE_POSES = 128
MIN_FREE = 64 * 1024 * 1024
TIMEOUT = 480  # includes process startup and paused time
TTL = 7 * 24 * 3600
MAX_RUNS, PER_OWNER = 32, 6
WINDOW, STARTS, PERSONAL = 900, 8, 3
LOG = logging.getLogger(__name__)
_DESCRIBE_LOCK = threading.Lock()


def ready():
    """Cheap capability probe. Archived replays do not depend on this probe."""
    python = os.environ.get("MORPHEUS_DISCOVERY_PYTHON", "")
    return bool(
        os.path.isabs(python) and os.path.isfile(python) and os.access(python, os.X_OK)
        and (ASSETS / "g1/robot/g1_12dof.xml").is_file()
        and (ASSETS / "manipulation/grasp-v2.pt").is_file()
    )


def _worker(*args):
    # No visitor-controlled command arguments, credentials or model overrides.
    command = [
        os.environ["MORPHEUS_DISCOVERY_PYTHON"], "-B", "-m",
        "pipeline.training.hosted_discovery_worker", *args,
    ]
    env = {
        "PATH": os.defpath, "MUJOCO_GL": "disable", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1", "PYTHONNOUSERSITE": "1",
    }
    return {"args": command, "cwd": ROOT, "env": env, "stdin": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL}


@lru_cache(maxsize=1)
def _describe():
    output = subprocess.run(**_worker("describe"), stdout=subprocess.PIPE,
                            check=True, timeout=15).stdout
    return json.loads(output)


@contextmanager
def _locked(base):
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _write(path, data):
    if len(data) > MAX_BYTES:
        raise ValueError("Oversized Discover record")
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _save(folder, run):
    _write(folder / "run.json", json.dumps(
        run, allow_nan=False, separators=(",", ":")
    ).encode())


def _read(path):
    if path.is_symlink():
        raise ValueError("Invalid Discover archive")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Oversized Discover record")
    run = json.loads(raw)
    if (not isinstance(run, dict) or run.get("status") not in ("refine", "passed", "failed")
            or not isinstance(run.get("progress"), dict)):
        raise ValueError("Invalid Discover record")
    return run


def _valid_frames(frames):
    """Check the entire G1 replay before a scrub can reach a broken pose."""
    def number(value):
        return type(value) in (int, float) and abs(value) <= sys.float_info.max

    def vector(value, length):
        return isinstance(value, list) and len(value) == length and all(map(number, value))

    if not isinstance(frames, list):
        return False
    previous = -1
    for frame in frames:
        if (not isinstance(frame, dict) or not number(frame.get("time"))
                or frame["time"] < 0 or frame["time"] <= previous):
            return False
        previous = frame["time"]
        for key in ("geoms", "objects"):
            if not isinstance(frame.get(key), list):
                return False
            for part in frame[key]:
                if (not isinstance(part, dict) or not vector(part.get("pos"), 3)
                        or not vector(part.get("quat"), 4)):
                    return False
                if key == "geoms" and isinstance(part.get("mesh"), str):
                    continue
                if not vector(part.get("size"), 3) or not vector(part.get("rgba"), 4):
                    return False
    return True


def _read_replay(path):
    run = _read(path)
    if not _valid_frames(run.get("frames")):
        raise ValueError("Invalid Discover replay")
    return run


def _failure(run, code, message):
    return dict(run, status="failed", paused=False, failure_code=code, error=message,
                progress=dict(run["progress"], stage="done"))


def _running(folder, *, read_only=False):
    # Simultaneous readers must not mistake each other for a live supervisor.
    # Only the worker and its inherited lease hold an exclusive lock.
    with (folder / "lease").open("r" if read_only else "a+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def _recover(folder):
    run = _read_replay(folder / "run.json")
    if run.get("id") != folder.name:
        raise ValueError("Mismatched Discover archive")
    if run["status"] == "passed":
        # Replay and skill reuse must agree before showing a verified result.
        try:
            verified = _verified(run)
        except (KeyError, TypeError):
            verified = False
        if not verified:
            raise ValueError("Incomplete Chore verification")
    if run["status"] == "refine" and not _running(folder):
        shutil.rmtree(folder / "work", ignore_errors=True)
        if (folder / "cancel").exists():
            run = _failure(run, "cancelled", "Discovery cancelled.")
        else:
            run = _failure(run, "interrupted", "The simulator stopped before verification finished. Start a new run.")
        _save(folder, run)
    return run


def _remove(folder):
    shutil.rmtree(folder)
    if not any(folder.parent.iterdir()):
        folder.parent.rmdir()


def _admit(base, owner, initial, evictions, *, reconnect=True):
    now = time.time()
    finished, recent = [], []
    busy = False
    for visitor in base.iterdir():
        if not OWNER.fullmatch(visitor.name) or visitor.is_symlink() or not visitor.is_dir():
            continue
        for folder in visitor.iterdir():
            if not ID.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
                continue
            if _running(folder):
                # A dropped launch response leaves the visitor without a URL.
                # Reconnect only to their identical, still-live Chore. No new
                # simulation, quota charge, pause change or cross-owner read.
                if reconnect and visitor.name == owner and not (folder / "cancel").exists():
                    live = _read(folder / "run.json")
                    fields = ("room", "task", "robot", "controller", "hosted_scene")
                    if (live.get("id") == folder.name and live["status"] == "refine"
                            and all(live.get(key) == initial[key] for key in fields)):
                        return 202, {"id": folder.name, "status": "refine"}
                busy = True
                continue
            if not (folder / "run.json").is_file():
                _remove(folder)
                continue
            # Never parse other visitors' archives for admission. The lease
            # alone decides whether it is safe to expire or reclaim a job.
            if (folder / "work").exists():
                shutil.rmtree(folder / "work", ignore_errors=True)
            age = now - (folder / "run.json").stat().st_mtime
            if age >= TTL:
                _remove(folder)
                continue
            if now - (folder / "lease").stat().st_mtime < WINDOW:
                recent.append(visitor.name)
            finished.append((age, folder))
    if busy:
        return 409, {"error": "The simulator is busy. Try again shortly."}
    if len(recent) >= STARTS or recent.count(owner) >= PERSONAL:
        return 429, {"error": "Discovery limit reached. Try again in 15 minutes."}
    # Reclaim expired jobs above, but keep unexpired replays if a new run
    # cannot be admitted. A rejected launch must not spend a visitor's slot.
    if shutil.disk_usage(base).free < MIN_FREE:
        return 503, {"error": "Insufficient storage for a new simulation."}
    # An interrupted launch can leave any visitor over quota. Reserve the
    # incoming slot and keep each visitor's newest records before the global cut.
    counts = {owner: 1}
    remaining, excess = [], []
    for _, folder in sorted(finished):
        visitor = folder.parent.name
        count = counts.get(visitor, 0)
        if count >= PER_OWNER:
            excess.append(folder)
        else:
            counts[visitor] = count + 1
            remaining.append(folder)
    # Launch removes in reverse order, so personal excess goes first.
    evictions.extend(remaining[MAX_RUNS - 1:])
    evictions.extend(excess)
    return None


def _verified(run):
    # A successful exit alone is insufficient to promote a reusable skill.
    held = run["revalidation"]
    cases = held["cases"]
    if not isinstance(cases, list) or len(cases) != 3:
        return False
    # The nominal start cannot count toward the three frozen checks.
    starts = [run["seed"], *(case["pose_seed"] for case in cases)]
    return (
        run["status"] == "passed" and run["room"] == ROOM and run["robot"] == "g1"
        and run["commanded_control_steps"] > 0 and bool(run["frames"])
        and [s["state"] for s in run["steps"]] == ["verified", "verified"]
        and held["total"] == held["passed"] == held["as_is"] == 3 and held["replanned"] == 0
        and all(type(seed) is int and 0 <= seed < 2**32 for seed in starts)
        and len(set(starts)) == 4
        and all(case["success"] is True and case["mode"] == "frozen"
                and case.get("failure_code") is None and case.get("reason") is None for case in cases)
    )


def _restore_skill(folder, work, initial):
    # The archive, written last, is the commit record. A crash after writing
    # the skill but before publishing its passing replay cannot authorize reuse.
    skills = folder.parent.glob("*/" + LIBRARY)
    for skill in sorted(skills, key=lambda p: p.lstat().st_mtime, reverse=True):
        if not ID.fullmatch(skill.parent.name) or skill.parent.is_symlink() or skill.is_symlink():
            continue
        try:
            run = _read_replay(skill.parent / "run.json")
            if (run["id"] == skill.parent.name and run["task"] == initial["task"]
                    and _verified(run) and skill.stat().st_size <= MAX_BYTES):
                shutil.copyfile(skill, work / LIBRARY)
                return
        except (KeyError, TypeError, ValueError, OSError):
            continue


def _supervise(folder, lease, initial):
    base = folder.parent.parent
    work = folder / "work"
    progress = work / "progress.json"
    run = initial
    try:
        work.mkdir(mode=0o700)
        _restore_skill(folder, work, initial)
        deadline = time.monotonic() + TIMEOUT
        # The child inherits the lease. Even if this supervisor dies, a second
        # worker cannot start until the orphan has noticed and stopped.
        with subprocess.Popen(**_worker(str(work.absolute()), str(os.getpid())),
                              pass_fds=(lease.fileno(),), stdout=subprocess.DEVNULL) as proc:
            try:
                revision = None
                while True:
                    code = proc.poll()
                    with _locked(base):
                        if (folder / "cancel").exists():
                            run = _failure(run, "cancelled", "Discovery cancelled.")
                            break
                        if time.monotonic() >= deadline:
                            run = _failure(run, "timeout", "The simulator reached its time limit.")
                            break
                        if progress.exists():
                            stamp = progress.stat().st_mtime_ns
                            if stamp != revision or code is not None:
                                update = _read_replay(progress)
                                if any(update[k] != initial[k] for k in ("task", "room", "robot", "kind")):
                                    raise ValueError("Wrong simulator task")
                                # The original work cell belongs to the replay even if
                                # the next deployment changes or lacks the simulator.
                                update["hosted_scene"] = initial["hosted_scene"]
                                if update["status"] == "refine":
                                    # Before a nominal replay exists the simulator sends
                                    # one measured pose at a time. Keep the observed
                                    # motion for cancellation, timeout or a lost lease.
                                    if update["progress"]["stage"] in ("look", "policy"):
                                        poses = run["frames"]
                                        for pose in update["frames"]:
                                            if not poses or pose["time"] > poses[-1]["time"]:
                                                poses = (poses + [pose])[-MAX_LIVE_POSES:]
                                        update["frames"] = poses
                                    snapshot = dict(update, id=folder.name, paused=(folder / "pause").exists())
                                    _save(folder, snapshot)
                                    run = snapshot
                                elif code == 0:
                                    final = dict(update, id=folder.name, paused=False)
                                    if final["status"] == "passed":
                                        if not _verified(final):
                                            raise ValueError("Incomplete Chore verification")
                                        _write(folder / LIBRARY, (work / LIBRARY).read_bytes())
                                    elif final.get("failure_code") == "missing_simulation_asset":
                                        final["error"] = "Required simulation assets are unavailable."
                                    _save(folder, final)
                                    return
                                revision = stamp
                        if code is not None:
                            run = _failure(run, "worker_failed", "The simulator stopped before verification finished.")
                            break
                    time.sleep(0.2)
            finally:
                if proc.poll() is None:
                    proc.kill()
    except Exception:
        LOG.exception("Hosted discovery worker failed")
        run = _failure(run, "worker_failed", "The simulator could not complete verification.")
    finally:
        try:
            shutil.rmtree(work, ignore_errors=True)
            if run["status"] == "failed":
                with _locked(base):
                    _save(folder, run)
        finally:
            lease.close()


def _receipt(base, owner, key, task=None):
    # Each visitor has at most PER_OWNER archives. The marker expires with its
    # run and never enters the simulator, skill library or public replay.
    visitor = base / owner
    if not visitor.is_dir():
        return None
    for folder in visitor.iterdir():
        if not ID.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        marker = folder / (".request-" + key)
        if marker.is_symlink() or not marker.is_file():
            continue
        path = folder / "run.json"
        if not path.is_file():
            continue
        run = _read(path)
        if run.get("id") != folder.name:
            raise ValueError("Mismatched Discover archive")
        live = (run["status"] == "refine" and (folder / "lease").is_file()
                and _running(folder, read_only=True))
        if not live and time.time() - path.stat().st_mtime >= TTL:
            continue
        if task is not None and task.strip() != run["task"]:
            return 409, {"error": "clientRequestId already used for a different task."}
        # Run detail handles interrupted work. A lookup must never mutate it.
        status = "failed" if run["status"] == "refine" and not live else run["status"]
        return (202 if task is not None and live else 200), {"id": folder.name, "status": status}
    return None


def _lookup(base, owner, key, task=None):
    try:
        lock = (base / ".lock").open("r")
    except FileNotFoundError:
        return None
    with lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return _receipt(base, owner, key, task)


def _launch(base, owner, initial, key=None):
    with _locked(base):
        if key:
            # A concurrent launch may have published while we prepared the plan.
            known = _receipt(base, owner, key, initial["task"])
            if known:
                return known
        evictions = []
        response = _admit(base, owner, initial, evictions, reconnect=key is None)
        if response:
            return response
        ident = secrets.token_hex(12)
        folder = base / owner / ident
        folder.mkdir(mode=0o700, parents=True)
        run = dict(initial, id=ident)
        lease = None
        gate = threading.Event()
        admitted = False

        def supervise_when_admitted():
            gate.wait()
            if admitted:
                _supervise(folder, lease, run)

        try:
            lease = (folder / "lease").open("x")
            fcntl.flock(lease, fcntl.LOCK_EX)
            _save(folder, run)
            if key:
                _write(folder / (".request-" + key), b"")
            # Reserve the supervisor before evicting any replay. It must not
            # touch the new folder until retention and publication both succeed.
            try:
                threading.Thread(target=supervise_when_admitted, daemon=True).start()
            except RuntimeError as exc:
                raise OSError("Could not start the Discover supervisor") from exc
            for victim in reversed(evictions):
                _remove(victim)
            admitted = True
        except Exception:
            if lease is not None:
                lease.close()
            _remove(folder)
            raise
        finally:
            gate.set()
    return 202, {"id": ident, "status": "refine"}


def _access(base, owner, ident, action, query):
    folder = base / owner / ident
    missing = 404, {"error": "Discovery run not found."}
    with _locked(base):
        path = folder / "run.json"
        if folder.is_symlink() or path.is_symlink() or not path.is_file():
            return missing
        if time.time() - path.stat().st_mtime >= TTL and not _running(folder):
            _remove(folder)
            return missing
        try:
            run = _recover(folder)
        except ValueError:
            # A live worker can replace a broken snapshot. Once the lease
            # ends, retrying the same invalid archive would loop forever.
            if action or _running(folder):
                raise
            return 422, {"error": "This saved Chore recording cannot be opened. Start a new run."}
        if not action:
            if run["status"] == "refine":
                stage = run["progress"]["stage"]
                if stage in ("look", "policy"):
                    run["frames"] = run["frames"][-1:]
                elif stage == "revalidate" and query.get("have_replay") == "1":
                    run["frames"] = []
            return 200, run
        if run["status"] != "refine" or run["progress"]["stage"] == "finalizing" or (folder / "cancel").exists():
            return missing
        if action == "cancel":
            (folder / "cancel").touch()
            return 202, {"status": "refine"}
        paused = action == "pause"
        if paused:
            (folder / "pause").touch()
        else:
            (folder / "pause").unlink(missing_ok=True)
        _save(folder, dict(run, paused=paused))
        return 202, {"status": "refine", "paused": paused}


def request(root: Path, owner: str, path: str, method: str, body: dict | None,
            query: dict[str, str]) -> tuple[int, dict]:
    """Dispatch only the calibrated two-step G1 demo and its own replay."""
    base = root / "discover"
    if not isinstance(owner, str) or not OWNER.fullmatch(owner) or base.is_symlink() or (base / owner).is_symlink():
        return 403, {"error": "Invalid visitor."}
    bad = 400, {"error": "Choose the hosted G1 Chore example."}
    missing = 404, {"error": "Unknown discovery route."}
    try:
        key = None
        if path.startswith(PREFIX + "/requests/"):
            key = path[len(PREFIX + "/requests/"):]
            if method != "GET" or query or body is not None or not REQUEST.fullmatch(key):
                return bad
            return _lookup(base, owner, key) or missing
        route = ROUTE.fullmatch(path)
        if route:
            ident, action = route.groups()
            if action:
                if method != "POST" or query or body not in (None, {}):
                    return bad
            elif method != "GET" or body is not None or query not in ({}, {"have_replay": "1"}):
                return bad
            return _access(base, owner, ident, action, query)
        if path == PREFIX + "/examples" and method == "GET":
            if body is not None or query != {"room": ROOM}:
                return bad
        elif method == "POST" and path in (PREFIX, PREFIX + "/steps"):
            if query or not isinstance(body, dict) or not isinstance(body.get("task"), str) or len(body["task"]) > 500:
                return bad
            if path.endswith("/steps"):
                if set(body) != {"task"}:
                    return bad
            elif (set(body) - {"task", "room", "controller", "robot", "clientRequestId"} or body.get("room") != ROOM
                  or body.get("controller", "steps") != "steps" or body.get("robot", "g1") != "g1"):
                return bad
            elif "clientRequestId" in body:
                key = body["clientRequestId"]
                if not isinstance(key, str) or not REQUEST.fullmatch(key):
                    return bad
                known = _lookup(base, owner, key, body["task"])
                if known:
                    return known
        else:
            return missing
        if not ready():
            return 503, {"error": "The hosted Chore simulator is unavailable."}
        with _DESCRIBE_LOCK:
            examples, plan, initial = _describe()
        if method == "GET":
            return 200, examples
        if body["task"].strip() != examples["step_examples"][0]:
            if path.endswith("/steps"):
                return 200, {"steps": [], "code": "unsupported_task", "question": False,
                                 "message": bad[1]["error"]}
            return bad
        if path.endswith("/steps"):
            return 200, plan
        return _launch(base, owner, dict(initial, hosted_scene=examples['scene']), key)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        LOG.exception("Hosted discovery unavailable")
        return 503, {"error": "The hosted Chore simulator is unavailable."}
