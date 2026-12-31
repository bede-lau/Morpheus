"""Exercise durable hosted simulation with real subprocesses and isolated mounts."""

import json
import os
import subprocess
import sys
import time

import pytest

from pipeline import hosted_discovery as h

OWNER, OTHER = "a" * 64, "b" * 64
SCENE = {"cell": [1, 2]}
TASK = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."
BODY = {"task": TASK, "room": h.ROOM, "controller": "steps", "robot": "g1"}
INITIAL = {
    **BODY, "kind": "steps", "status": "refine", "paused": False, "frames": [], "seed": 0,
    "progress": {"stage": "look"}, "revalidation": {"passed": 0, "total": 3},
}
# A tiny isolated simulator exercises the same file/exit protocol without ML deps.
CHILD = """
import json, sys, time
from pathlib import Path
work, mode, initial = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
library = work / 'sequence-demo-task-sequences.json'
progress = work / 'progress.json'
def publish(run):
    temp = work / 'temp'
    temp.write_text(json.dumps(run))
    temp.replace(progress)
if mode == 'motion':
    for i, instant in enumerate((0.1, 0.4, 0.4, 0.8)):
        initial.update(frames=[{'time':instant,'geoms':[],'objects':[]}], progress={'stage':'policy', 'trial':i})
        publish(initial)
        while not (work / str(i)).exists():
            time.sleep(.05)
    sys.exit(1)
elif mode == 'bad':
    progress.write_text('broken')
elif mode == 'oversize':
    progress.write_bytes(b' ' * 4000001)
else:
    initial.update(frames=[{'time':0,'geoms':[],'objects':[]}], progress={'stage':'revalidate'}, reused=library.exists())
    publish(initial)
    if mode == 'wait':
        time.sleep(30)
    if mode == 'fail':
        sys.exit(1)
    library.write_text('{"verified":true}')
    initial.update(status='passed',progress={'stage':'done'},commanded_control_steps=1,
                   steps=[{'state':'verified'}]*2)
    if mode != 'partial':
        initial['revalidation'] = {'passed':3,'total':3,'as_is':3,'replanned':0,'cases':[
            {'pose_seed':s,'success':True,'mode':'frozen'} for s in range(907,910)]}
    publish(initial)
    if mode == 'crash':
        sys.exit(1)
"""


def call(root, suffix="", method="GET", body=None, owner=OWNER, **query):
    return h.request(root, owner, h.PREFIX + suffix, method, body, query)


def launch(root, owner=OWNER):
    code, started = call(root, "", "POST", BODY, owner)
    assert code == 202, started
    return "/" + started["id"]


def wait(root, path, owner=OWNER, *, timeout=8, live=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code, run = call(root, path, owner=owner)
        assert code == 200
        if live and run["progress"]["stage"] == "revalidate":
            return run
        if run["status"] != "refine" and not h._running(root / "discover" / owner / path[1:]):
            return run
        time.sleep(.1 if timeout < 10 else .5)
    pytest.fail("Simulator did not reach expected state")


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(h, "ready", lambda: True)
    monkeypatch.setattr(h, "_describe", lambda: ({"step_examples":[TASK], "scene":SCENE}, {}, INITIAL))

    def mode(value):
        def command(tmp, parent):
            return {"args": [sys.executable, "-S", "-c", CHILD, tmp, value, json.dumps(INITIAL)]}
        monkeypatch.setattr(h, "_worker", command)

    mode("pass")
    return mode


def test_pause_resume_busy_cancel_reap_and_replay(tmp_path, worker):
    worker("wait")
    path = launch(tmp_path)
    try:
        live = wait(tmp_path, path, live=True)
        assert live["frames"] and live["hosted_scene"] == SCENE
        assert call(tmp_path, path, have_replay="1")[1]["frames"] == []
        assert call(tmp_path, "", "POST", BODY, OTHER)[0] == 409
        for action, paused in (("pause", True), ("resume", False), ("pause", True)):
            assert call(tmp_path, path + "/" + action, "POST", {}) == (
                202, {"paused":paused, "status":"refine"})
            assert call(tmp_path, path)[1]["paused"] is paused
    finally:
        assert call(tmp_path, path + "/cancel", "POST")[0] == 202
        run = wait(tmp_path, path)
    assert run["status"] == "failed" and run["failure_code"] == "cancelled"
    assert run["paused"] is False and run["frames"]
    assert run["hosted_scene"] == SCENE
    assert call(tmp_path, path + "/resume", "POST")[0] == 404
    assert not list(tmp_path.rglob(h.LIBRARY))


@pytest.mark.parametrize("stop", ["cancel", "crash"])
def test_replay_observed_motion_on_early_stop(tmp_path, worker, stop):
    worker("motion")
    path = launch(tmp_path)
    folder = tmp_path / "discover" / OWNER / path[1:]
    for i, instant in enumerate((0.1, 0.4, 0.4, 0.8)):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            live = call(tmp_path, path)[1]
            if live["progress"].get("trial") == i:
                break
            time.sleep(.05)
        assert live["frames"] == [{"time": instant, "geoms": [], "objects": []}]
        if i < 3 or stop == "crash":
            (folder / "work" / str(i)).touch()
    if stop == "cancel":
        assert call(tmp_path, path + "/cancel", "POST")[0] == 202
    run = wait(tmp_path, path)
    assert run["status"] == "failed"
    assert run["failure_code"] == ("cancelled" if stop == "cancel" else "worker_failed")
    assert run["frames"] == [{"time": t, "geoms": [], "objects": []} for t in (0.1, 0.4, 0.8)]
    assert run == call(tmp_path, path, have_replay="1")[1]
    assert not list(tmp_path.rglob(h.LIBRARY))


@pytest.mark.parametrize("outage", ["one-write", "until-restart"])
def test_supervisor_write_failure_keeps_the_measured_pose(tmp_path, monkeypatch, outage):
    folder = archived(tmp_path, OWNER, 1, status="refine")
    first = {"time": 0.05, "geoms": [], "objects": []}
    run = dict(INITIAL, id=folder.name, hosted_scene=SCENE, frames=[first], progress={"stage": "policy"})
    h._save(folder, run)

    def command(work, parent):
        return {"args": [sys.executable, "-S", "-c", CHILD, work, "motion",
                         json.dumps(dict(INITIAL, id=folder.name))]}

    save = h._save
    attempts = []

    def unreliable(destination, record):
        attempts.append(record["status"])
        if len(attempts) == 1 or outage == "until-restart":
            raise OSError("temporary write failure")
        save(destination, record)

    with monkeypatch.context() as fault, (folder / "lease").open("a") as lease:
        fault.setattr(h, "_worker", command)
        fault.setattr(h, "_save", unreliable)
        fault.setattr(h, "TIMEOUT", 5)
        h.fcntl.flock(lease, h.fcntl.LOCK_EX)
        h._supervise(folder, lease, run)
        assert lease.closed
    assert attempts == ["refine", "failed"]
    path = "/" + folder.name
    code, failed = call(tmp_path, path)
    assert code == 200 and failed["status"] == "failed"
    assert failed["failure_code"] == ("worker_failed" if outage == "one-write" else "interrupted")
    assert failed["frames"] == [first, dict(first, time=0.1)]
    assert failed["hosted_scene"] == SCENE and call(tmp_path, path) == (200, failed)
    assert not (folder / "work").exists() and not (folder / "pending.json").exists()
    assert not list(tmp_path.rglob(h.LIBRARY))


@pytest.mark.parametrize("fault", ["skill", "archive", "persistent", "unconfirmed", "wrong-job", "bad-check"])
def test_unpublished_result_keeps_evidence_only_after_clean_worker_exit(tmp_path, monkeypatch, fault):
    folder = archived(tmp_path, OWNER, 1)
    result = h._read_replay(folder / "run.json")
    result["steps"] = [{"text": name, "state": "verified"} for name in ("Mug", "Sponge")]
    run = dict(INITIAL, id=folder.name, hosted_scene=SCENE,
               steps=[dict(step, state="pending") for step in result["steps"]])
    h._save(folder, run)
    work = folder / "work"
    write = h._write

    def finish(*args):
        write(work / h.LIBRARY, b'{"verified":true}')
        write(work / "progress.json", json.dumps(result).encode())
        return {"args": [sys.executable, "-S", "-c", "pass"]}

    def unavailable(path, data):
        if (fault in ("persistent", "wrong-job", "bad-check") or (fault == "skill" and path.name == h.LIBRARY)
                or (fault == "archive" and path.name == "run.json" and json.loads(data)["status"] == "passed")):
            raise OSError("storage unavailable")
        write(path, data)

    if fault == "unconfirmed":
        work.mkdir()
        finish()  # Lost supervisor before it could observe the worker exit.
    else:
        with monkeypatch.context() as outage, (folder / "lease").open("a") as lease:
            outage.setattr(h, "_worker", finish)
            outage.setattr(h, "_write", unavailable)
            h.fcntl.flock(lease, h.fcntl.LOCK_EX)
            h._supervise(folder, lease, run)

    if fault in ("wrong-job", "bad-check"):
        unsaved = folder / "unsaved.json"
        checkpoint = h._read_replay(unsaved)
        if fault == "wrong-job":
            checkpoint["id"] = "f" * 24
        else:
            checkpoint["revalidation"]["cases"][1]["pose_seed"] = 0
        write(unsaved, json.dumps(checkpoint).encode())

    path = "/" + folder.name
    assert call(tmp_path, path, owner=OTHER)[0] == 404
    code, saved = call(tmp_path, path)
    assert code == 200 and saved["status"] == "failed"
    expected = run if fault in ("unconfirmed", "wrong-job", "bad-check") else result
    for key in ("frames", "steps", "revalidation", "commanded_control_steps"):
        assert saved.get(key) == expected.get(key)
    if expected is result:
        assert saved["failure_code"] == "worker_failed" and "could not be saved" in saved["error"]
    else:
        assert saved["failure_code"] == "interrupted"
    assert saved["hosted_scene"] == SCENE and call(tmp_path, path) == (200, saved)
    assert not work.exists() and not list(tmp_path.rglob(h.LIBRARY))
    assert list(folder.glob("*.json")) == [folder / "run.json"]


@pytest.mark.parametrize("mode", ["bad", "oversize", "fail", "crash", "partial", "wait"])
def test_worker_failure_never_promotes_a_skill(tmp_path, monkeypatch, worker, mode):
    worker(mode)
    if mode == "wait":
        monkeypatch.setattr(h, "TIMEOUT", .3)
    run = wait(tmp_path, launch(tmp_path))
    assert run["status"] == "failed"
    assert run["failure_code"] == ("timeout" if mode == "wait" else "worker_failed")
    assert not list(tmp_path.rglob(h.LIBRARY))


@pytest.mark.parametrize("outage", ["checkpoint", "publication", "persistent"])
def test_acknowledged_cancel_wins_during_failed_save(tmp_path, monkeypatch, worker, outage):
    folder = archived(tmp_path, OWNER, 1, status="refine")
    initial = dict(INITIAL, id=folder.name, hosted_scene=SCENE)
    h._save(folder, initial)
    path = "/" + folder.name
    save = h._save
    replies = []
    if outage == "checkpoint":
        worker("motion")

    def unavailable(destination, record):
        if (outage == "checkpoint" and record["status"] == "refine"
                or record["status"] == "passed"
                or outage == "persistent" and record["status"] == "failed"):
            raise OSError("storage unavailable")
        save(destination, record)

    class CancelOnExit(subprocess.Popen):
        def __exit__(self, *args):
            # The supervisor releases the mount lock before reaping the
            # process. A real request can still see the live lease here.
            replies.append(call(tmp_path, path + "/cancel", "POST")[0])
            return super().__exit__(*args)

    with monkeypatch.context() as fault, (folder / "lease").open("a") as lease:
        fault.setattr(h, "_save", unavailable)
        fault.setattr(subprocess, "Popen", CancelOnExit)
        h.fcntl.flock(lease, h.fcntl.LOCK_EX)
        h._supervise(folder, lease, initial)

    assert replies == [202]
    code, saved = call(tmp_path, path)
    assert code == 200 and saved["status"] == "failed"
    assert saved["failure_code"] == "cancelled" and saved["error"] == "Discovery cancelled."
    assert call(tmp_path, path) == (200, saved)
    assert call(tmp_path, path + "/cancel", "POST")[0] == 404
    assert not list(tmp_path.rglob(h.LIBRARY))


def test_skill_is_private_and_replay_survives_without_worker(tmp_path, monkeypatch, worker):
    first = launch(tmp_path)
    run = wait(tmp_path, first)
    assert run["status"] == "passed" and not run["reused"]
    assert run["hosted_scene"] == SCENE
    assert wait(tmp_path, launch(tmp_path))["reused"]
    assert not wait(tmp_path, launch(tmp_path, OTHER), OTHER)["reused"]
    monkeypatch.setattr(h, "ready", lambda: False)
    assert call(tmp_path, first, have_replay="1") == (200, run)
    assert call(tmp_path, "", "POST", BODY)[0] == 503


def archived(root, owner, number, age=0, status="passed"):
    folder = root / "discover" / owner / f"{number:024x}"
    folder.mkdir(parents=True)
    (folder / "lease").touch()
    run = dict(INITIAL, id=folder.name, status=status)
    if status == "passed":
        run.update(progress={"stage": "done"}, frames=[{"time": 0, "geoms": [], "objects": []}],
                   commanded_control_steps=1,
                   steps=[{"state": "verified"}] * 2,
                   revalidation={"passed": 3, "total": 3, "as_is": 3, "replanned": 0, "cases": [
                       {"pose_seed": seed, "success": True, "mode": "frozen"} for seed in range(1, 4)
                   ]})
    h._save(folder, run)
    for file in folder.iterdir():
        stamp = time.time() - age
        os.utime(file, (stamp, stamp))
    return folder


def test_interruption_after_restart_is_terminal_and_not_reused(tmp_path, worker):
    folder = archived(tmp_path, OWNER, 1, status="refine")
    (folder / h.LIBRARY).write_text("{}")  # crash between writing skill and final run
    path = "/" + folder.name
    code, run = call(tmp_path, path)
    assert code == 200 and run["status"] == "failed" and run["failure_code"] == "interrupted"
    assert call(tmp_path, path)[1] == run
    assert not wait(tmp_path, launch(tmp_path))["reused"]


@pytest.mark.parametrize("admit_first", [False, True])
def test_lost_lease_recovers_completed_progress_without_authorizing_reuse(tmp_path, admit_first):
    folder = archived(tmp_path, OWNER, 1, status="refine")
    path = "/" + folder.name
    work = folder / "work"
    work.mkdir()
    (work / h.LIBRARY).write_text("{}")
    initial = dict(INITIAL, id=folder.name, hosted_scene=SCENE, steps=[
        {"text": label, "state": "pending"} for label in ("Mug", "Sponge")
    ])
    h._save(folder, initial)
    poses = [{"time": t, "geoms": [], "objects": []} for t in (0.1, 0.4)]
    progress = dict(initial, frames=poses, progress={"stage": "revalidate"},
                    steps=[dict(step, state="verified") for step in initial["steps"]],
                    revalidation={"passed": 1, "total": 3, "as_is": 1, "replanned": 0,
                                  "cases": [{"pose_seed": 907, "success": True, "mode": "frozen"}]})
    progress.pop("hosted_scene")
    h._write(work / "progress.json", json.dumps(progress).encode())
    with (folder / "lease").open("a") as lease:
        h.fcntl.flock(lease, h.fcntl.LOCK_EX)
        assert call(tmp_path, path) == (200, initial)
    if admit_first:
        with h._locked(folder.parent.parent):
            assert h._admit(folder.parent.parent, OTHER, initial, []) is None
        assert not (work / h.LIBRARY).exists()
    assert call(tmp_path, path, owner=OTHER)[0] == 404
    code, result = call(tmp_path, path)
    assert code == 200 and result["status"] == "failed" and result["failure_code"] == "interrupted"
    assert result["frames"] == poses and result["revalidation"] == progress["revalidation"]
    assert result["steps"] == progress["steps"] and result["hosted_scene"] == SCENE
    assert call(tmp_path, path) == (200, result)
    assert not work.exists() and not (folder / h.LIBRARY).exists()


@pytest.mark.parametrize("archived_stage, replace_motion", [
    ("revalidate", False), ("revalidate", True), ("finalizing", True),
])
def test_finalizing_checkpoint_is_evidence_only(tmp_path, archived_stage, replace_motion):
    folder = archived(tmp_path, OWNER, 1)
    update = h._read_replay(folder / "run.json")
    update.update(status="refine", progress={"stage": "finalizing"},
                  steps=[{"text": label, "state": "verified"} for label in ("Mug", "Sponge")])
    checks = update["revalidation"]
    prior = dict(checks, cases=checks["cases"][:2], passed=2, as_is=2)
    saved = dict(update, progress={"stage": archived_stage}, revalidation=prior)
    h._save(folder, saved)
    if replace_motion:
        update["frames"] = [dict(update["frames"][0], time=1)]
    work = folder / "work"
    work.mkdir()
    (work / h.LIBRARY).write_text("{}")
    h._write(work / "progress.json", json.dumps(update).encode())
    code, result = call(tmp_path, "/" + folder.name)
    assert code == 200 and result["status"] == "failed" and result["failure_code"] == "interrupted"
    assert result["revalidation"] == (prior if replace_motion else checks)
    assert result["frames"] == saved["frames"]
    assert not h._verified(result) and not list(folder.rglob(h.LIBRARY))


@pytest.mark.parametrize("change, accepted", [
    ({}, True),
    ({"success": False, "mode": None, "failure_code": "grasp_miss"}, True),
    ({"pose_seed": 1}, False),
    ({"pose_seed": 0}, False),
    ({"pose_seed": "3"}, False),
    ({"mode": "replanned"}, False),
    ({"failure_code": "grasp_miss"}, False),
    ({"reason": "The mug slipped."}, False),
])
def test_interrupted_checks_require_distinct_consistent_starts(tmp_path, change, accepted):
    folder = archived(tmp_path, OWNER, 1)
    candidate = h._read(folder / "run.json")
    candidate.update(status="refine", progress={"stage": "revalidate"},
                     steps=[{"text": label, "state": "verified"} for label in ("Mug", "Sponge")])
    held = candidate["revalidation"]
    prior = dict(held, passed=1, as_is=1, cases=held["cases"][:1])
    h._save(folder, dict(candidate, revalidation=prior))
    held["cases"][-1].update(change)
    held["passed"] = held["as_is"] = sum(case["success"] for case in held["cases"])
    work = folder / "work"
    work.mkdir()
    h._write(work / "progress.json", json.dumps(candidate).encode())

    code, result = call(tmp_path, "/" + folder.name)
    assert code == 200 and result["status"] == "failed" and result["failure_code"] == "interrupted"
    assert result["revalidation"] == (held if accepted else prior)
    assert result["frames"] == candidate["frames"]
    assert not (folder / h.LIBRARY).exists()


@pytest.mark.parametrize("damage", [
    "none", "foreign", "incomplete", "finished", "stale", "wrong-task",
    "stale-revalidation", "combined-size", "cancel", "rename", "save",
])
def test_pending_pose_can_only_extend_the_same_interrupted_recording(tmp_path, monkeypatch, damage):
    folder = archived(tmp_path, OWNER, 1, status="refine")
    work = folder / "work"
    work.mkdir()
    poses = [{"time": t, "geoms": [], "objects": []} for t in (0.2, 0.4, 0.6)]
    run = dict(INITIAL, id=folder.name, progress={"stage": "policy"}, frames=poses[:2])
    if damage == "stale-revalidation":
        run.update(progress={"stage": "revalidate"}, steps=[{"text": "Mug", "state": "verified"}],
                   revalidation={"passed": 0, "total": 3, "as_is": 0, "replanned": 0, "cases": []})
    h._save(folder, run)
    update = dict(run, frames=poses[2:])
    if damage == "foreign":
        update["id"] = "f" * 24
    elif damage == "finished":
        update["status"] = "passed"
    elif damage in ("stale", "stale-revalidation"):
        update["frames"] = poses[:1]
    elif damage == "wrong-task":
        update["task"] = "Other task"
    elif damage == "cancel":
        (folder / "cancel").touch()
    elif damage == "combined-size":
        run["hosted_scene"] = {"description": "a" * 2048}
        h._save(folder, run)
        update["frames"][0]["padding"] = "b" * 2048
    path = work / "progress.json"
    path.write_text("{" if damage == "incomplete" else json.dumps(update))
    if damage == "combined-size":
        cap = max(path.stat().st_size, (folder / "run.json").stat().st_size) + 256
        monkeypatch.setattr(h, "MAX_BYTES", cap)
    if damage in ("rename", "save"):
        with monkeypatch.context() as fail:
            def unavailable(*args):
                raise OSError("temporary storage failure")
            if damage == "rename":
                replace = type(path).replace

                def fail_checkpoint(source, target):
                    if source == path:
                        raise OSError("temporary checkpoint move failure")
                    return replace(source, target)
                fail.setattr(type(path), "replace", fail_checkpoint)
            else:
                fail.setattr(h, "_save", unavailable)
            assert call(tmp_path, "/" + folder.name)[0] == 503
            assert h._read_replay(folder / "run.json") == run
    code, result = call(tmp_path, "/" + folder.name)
    assert code == 200 and result["failure_code"] == ("cancelled" if damage == "cancel" else "interrupted")
    assert result["frames"] == (poses if damage in ("none", "rename", "save") else poses[:2])
    assert not (folder / "pending.json").exists()


def test_limits_and_expiry_apply_across_visitors(tmp_path, worker):
    old = archived(tmp_path, OWNER, 0, age=h.TTL + 1)
    assert call(tmp_path, "/" + old.name)[0] == 404 and not old.exists()
    for i in range(h.PERSONAL):
        archived(tmp_path, OWNER, i)
    assert call(tmp_path, "", "POST", BODY)[0] == 429
    for i in range(h.STARTS - h.PERSONAL):
        archived(tmp_path, OTHER, i)
    assert call(tmp_path, "", "POST", BODY, "c"*64)[0] == 429


def test_retention_prunes_oldest_without_touching_other_replays(tmp_path, worker, monkeypatch):
    monkeypatch.setattr(h, "PER_OWNER", 2)
    monkeypatch.setattr(h, "MAX_RUNS", 3)
    older = archived(tmp_path, OWNER, 1, age=h.WINDOW + 10)
    newer = archived(tmp_path, OWNER, 2, age=h.WINDOW + 1)
    oldest = archived(tmp_path, OTHER, 1, age=h.WINDOW + 20)
    assert wait(tmp_path, launch(tmp_path))["status"] == "passed"
    assert not older.exists() and newer.exists() and oldest.exists()
    visitor = "c" * 64
    assert wait(tmp_path, launch(tmp_path, visitor), visitor)["status"] == "passed"
    assert not oldest.exists() and newer.exists()


def test_storage_guard_runs_after_cleanup_and_allows_replay(tmp_path, worker, monkeypatch):
    from types import SimpleNamespace

    expired = archived(tmp_path, OTHER, 0, age=h.TTL + 1)
    keep = archived(tmp_path, OTHER, 1)
    monkeypatch.setattr(h, "MAX_RUNS", 1)
    free = 64 * 1024 * 1024 - 1

    def disk_usage(base):
        assert not expired.exists()
        return SimpleNamespace(free=free)

    monkeypatch.setattr(h.shutil, "disk_usage", disk_usage)
    assert call(tmp_path, "", "POST", BODY)[0] == 503
    assert call(tmp_path, "/" + keep.name, owner=OTHER)[0] == 200
    assert not (tmp_path / "discover" / OWNER).exists()
    free += 1
    assert wait(tmp_path, launch(tmp_path))["status"] == "passed"
    assert not keep.exists()


@pytest.mark.parametrize(
    "case, counts",
    [
        ({"pose_seed": 0}, {}),  # repeated the original start
        ({"pose_seed": "2"}, {}),
        ({"pose_seed": None}, {}),
        ({"pose_seed": False}, {}),
        ({"pose_seed": -1}, {}),
        ({"pose_seed": 2**32}, {}),
        ({"failure_code": "grasp_miss"}, {}),
        ({"reason": "The mug slipped."}, {}),
        ({}, {"as_is": 2}),
        ({}, {"replanned": 1}),
    ],
)
def test_three_unseen_starts_must_agree_with_frozen_evidence(tmp_path, case, counts):
    folder = archived(tmp_path, OWNER, 1)
    path = "/" + folder.name
    (folder / h.LIBRARY).write_text("{}")
    work = tmp_path / "work"
    work.mkdir()
    code, run = call(tmp_path, path)
    assert code == 200 and run["status"] == "passed"
    h._restore_skill(folder, work, INITIAL)
    (work / h.LIBRARY).unlink()

    run["revalidation"]["cases"][-1].update(case)
    run["revalidation"].update(counts)
    h._save(folder, run)
    record = folder / "run.json"
    original = record.read_bytes()
    assert call(tmp_path, path)[0] == 422
    assert call(tmp_path, path, owner=OTHER)[0] == 404
    h._restore_skill(folder, work, INITIAL)
    assert not (work / h.LIBRARY).exists()
    assert record.read_bytes() == original


@pytest.mark.parametrize("damage", [{"passed": 2}, {"cases": [None] * 3}, {"cases": [{}] * 3}])
def test_saved_success_requires_the_same_evidence_as_skill_reuse(tmp_path, damage):
    folder = archived(tmp_path, OWNER, 1)
    path = "/" + folder.name
    code, run = call(tmp_path, path)
    assert code == 200 and run["status"] == "passed"
    run["revalidation"].update(damage)
    h._save(folder, run)
    assert call(tmp_path, path)[0] == 422
    assert call(tmp_path, path, have_replay="1")[0] == 422
    assert call(tmp_path, path, owner=OTHER)[0] == 404
    assert json.loads((folder / "run.json").read_bytes()) == run


@pytest.mark.parametrize("damage", ["position", "quaternion", "geometry", "size", "time"])
def test_damaged_middle_frame_cannot_blank_replay_or_restore_a_skill(tmp_path, damage):
    folder = archived(tmp_path, OWNER, 1)
    path = "/" + folder.name
    run = call(tmp_path, path)[1]
    pose = {"pos": [0, 0, 0.8], "quat": [1, 0, 0, 0]}
    mug = dict(pose, name="mug", type="cylinder", size=[0.03] * 3, rgba=[0, 0, 1, 1])
    run["frames"] = [
        {"time": t, "geoms": [dict(pose, mesh="pelvis")], "objects": [mug.copy()]}
        for t in (0, 0.2, 0.4)
    ]
    h._save(folder, run)
    assert call(tmp_path, path) == (200, run)

    middle = run["frames"][1]
    if damage == "position":
        middle["objects"][0]["pos"] = None
    elif damage == "quaternion":
        del middle["objects"][0]["quat"]
    elif damage == "geometry":
        middle["geoms"] = [None]
    elif damage == "size":
        middle["objects"][0]["size"] = None
    else:
        middle["time"] = 1
    h._save(folder, run)
    (folder / h.LIBRARY).write_text("{}")
    original = (folder / "run.json").read_bytes()
    assert call(tmp_path, path)[0] == 422
    assert call(tmp_path, path, owner=OTHER)[0] == 404
    assert (folder / "run.json").read_bytes() == original
    work = tmp_path / "work"
    work.mkdir()
    h._restore_skill(folder, work, INITIAL)
    assert not (work / h.LIBRARY).exists()


def test_corrupt_record_cannot_disable_unrelated_visitors(tmp_path, worker):
    folder = archived(tmp_path, OTHER, 1)
    archive = folder / "run.json"
    archive.write_bytes(b"{")
    path = "/" + folder.name
    assert call(tmp_path, path)[0] == 404
    for query in ({}, {"have_replay": "1"}):
        assert call(tmp_path, path, owner=OTHER, **query) == (
            422, {"error": "This saved Chore recording cannot be opened. Start a new run."}
        )
    assert archive.read_bytes() == b"{"
    assert wait(tmp_path, launch(tmp_path))["status"] == "passed"


def test_replay_read_retries_while_a_writer_is_live_or_storage_is_unavailable(tmp_path, monkeypatch):
    folder = archived(tmp_path, OWNER, 1)
    path = "/" + folder.name
    archive = folder / "run.json"
    original = archive.read_bytes()
    with (folder / "lease").open("a") as lease:
        h.fcntl.flock(lease, h.fcntl.LOCK_EX)
        archive.write_bytes(b"{")
        assert call(tmp_path, path)[0] == 503
        h._write(archive, original)
    with monkeypatch.context() as patch:
        def unreadable(path):
            raise OSError("Storage unavailable")

        patch.setattr(h, "_read", unreadable)
        assert call(tmp_path, path)[0] == 503
    assert call(tmp_path, path) == (200, json.loads(original))


@pytest.mark.skipif(not os.getenv("MORPHEUS_DISCOVERY_PYTHON"), reason="needs offline G1 worker")
def test_real_hosted_chore_and_replay_in_fresh_interpreter(tmp_path):
    assert h.ready()
    examples = call(tmp_path, "/examples", room=h.ROOM)[1]
    assert examples["step_examples"][0] == TASK
    assert len(call(tmp_path, "/steps", "POST", {"task":TASK})[1]["steps"]) == 2
    path = launch(tmp_path)
    run = wait(tmp_path, path, timeout=h.TIMEOUT + 10)
    assert run["status"] == "passed", run.get("error")
    assert run["hosted_scene"] == examples["scene"]
    assert run["commanded_control_steps"] > 0 and len(run["frames"]) > 1
    assert [s["state"] for s in run["steps"]] == ["verified", "verified"]
    assert run["revalidation"]["passed"] == run["revalidation"]["total"] == 3
    replay = subprocess.check_output([sys.executable, "-S", "-c", """
import json, sys
from pathlib import Path
from pipeline import hosted_discovery as h
assert not h.ready()
def read(owner):
    return h.request(Path(sys.argv[1]), owner*64, h.PREFIX+sys.argv[2], 'GET', None, {})
assert read('b')[0] == 404
print(json.dumps(read('a')[1]))
""", str(tmp_path), path], cwd=h.ROOT, env={})
    assert json.loads(replay) == run
