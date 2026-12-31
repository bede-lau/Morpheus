"""Visitor-bound recovery after a hosted Chore loses its launch response."""

import errno
import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Event

import pytest
import test_hosted_discovery as demo
import test_railway_gateway as gateway

from pipeline import hosted_discovery as discovery

worker = demo.worker
backend = gateway.service
KEY = "cf40" * 8
LOOKUP = "/requests/" + KEY
BODY = {**demo.BODY, "clientRequestId": KEY}


def launch(root, body=BODY, owner=demo.OWNER):
    return demo.call(root, "", "POST", body, owner)


def test_completed_chore_can_be_found_after_restart_without_a_worker(
    tmp_path, worker, monkeypatch
):
    assert demo.call(tmp_path, LOOKUP)[0] == 404
    assert not list(tmp_path.iterdir())
    code, reply = launch(tmp_path)
    assert code == 202
    # Simulate a lost response. The visitor kept only the request key.
    replay = demo.wait(tmp_path, "/" + reply["id"])
    assert replay["status"] == "passed"
    assert KEY not in json.dumps(replay) and "clientRequestId" not in replay
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    raw = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-S",
            "-c",
            """import json, sys
from pathlib import Path
from pipeline import hosted_discovery as h
assert not h.ready()
print(json.dumps(h.request(Path(sys.argv[1]), sys.argv[2], h.PREFIX + sys.argv[3],
                           'GET', None, {})))
""",
            str(tmp_path),
            demo.OWNER,
            LOOKUP,
        ],
        cwd=discovery.ROOT,
        env={},
    )
    receipt = {"id": reply["id"], "status": "passed"}
    assert json.loads(raw) == [200, receipt]
    monkeypatch.setattr(discovery, "ready", lambda: False)
    assert demo.call(tmp_path, LOOKUP, owner=demo.OTHER)[0] == 404
    assert launch(tmp_path) == (200, receipt)
    assert launch(tmp_path, dict(BODY, task="Different task"))[0] == 409
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before


def test_concurrent_launch_has_one_receipt_and_does_not_change_control_state(
    tmp_path, worker, monkeypatch
):
    worker("wait")
    monkeypatch.setattr(discovery, "PERSONAL", 1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(launch, [tmp_path] * 4))
    code, reply = replies[0]
    assert code == 202
    path = "/" + reply["id"]
    try:
        assert all(item == replies[0] for item in replies)
        assert demo.call(tmp_path, path + "/pause", "POST")[0] == 202
        assert demo.call(tmp_path, LOOKUP) == (200, reply)
        assert launch(tmp_path) == replies[0]
        assert launch(tmp_path, dict(BODY, clientRequestId="2" * 32))[0] == 409
        assert demo.call(tmp_path, "/requests/" + "2" * 32)[0] == 404
        assert demo.call(tmp_path, path)[1]["paused"]
        assert launch(tmp_path, demo.BODY) == replies[0]  # legacy live reconnect
    finally:
        assert demo.call(tmp_path, path + "/cancel", "POST")[0] == 202
        run = demo.wait(tmp_path, path)
    assert run["failure_code"] == "cancelled"
    expected = {"id": reply["id"], "status": "failed"}
    assert demo.call(tmp_path, LOOKUP) == launch(tmp_path) == (200, expected)
    assert launch(tmp_path, dict(BODY, clientRequestId="3" * 32))[0] == 429
    assert len(list(tmp_path.rglob("run.json"))) == 1


def test_key_is_scoped_to_visitor_and_expires_with_replay(tmp_path, worker):
    ids = []
    for visitor in (demo.OWNER, demo.OTHER):
        code, reply = launch(tmp_path, owner=visitor)
        assert code == 202
        demo.wait(tmp_path, "/" + reply["id"], visitor)
        ids.append(reply["id"])
    assert ids[0] != ids[1]
    archive = tmp_path / "discover" / demo.OWNER / ids[0] / "run.json"
    expired = time.time() - discovery.TTL - 1
    os.utime(archive, (expired, expired))
    assert demo.call(tmp_path, LOOKUP)[0] == 404
    assert archive.is_file()  # lookup does not run retention
    assert demo.call(tmp_path, LOOKUP, owner=demo.OTHER)[1]["id"] == ids[1]
    code, reply = launch(tmp_path, dict(BODY, clientRequestId="b" * 32))
    assert code == 202 and reply["id"] not in ids
    demo.wait(tmp_path, "/" + reply["id"])
    assert not archive.exists()


@pytest.mark.parametrize("key", [None, 7, [], "", "../x", "A" * 32, "a" * 31, "a" * 33])
def test_invalid_key_does_not_launch_or_create_storage(tmp_path, worker, key):
    assert launch(tmp_path, dict(BODY, clientRequestId=key))[0] == 400
    assert not list(tmp_path.iterdir())


def test_lookup_after_interruption_does_not_repair_or_restart(
    tmp_path, worker, monkeypatch
):
    stopped = Event()

    def interrupt(folder, lease, initial):
        lease.close()
        stopped.set()

    monkeypatch.setattr(discovery, "_supervise", interrupt)
    code, reply = launch(tmp_path)
    assert code == 202 and stopped.wait(5)
    record = tmp_path / "discover" / demo.OWNER / reply["id"] / "run.json"
    before = record.read_bytes()
    expected = {"id": reply["id"], "status": "failed"}
    # Simulate a second reader paused during its lease probe. Only an
    # exclusive supervisor lease can establish that a worker is still live.
    with (record.parent / "lease").open("r") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH)
        assert demo.call(tmp_path, LOOKUP) == launch(tmp_path) == (200, expected)
    assert record.read_bytes() == before
    run = demo.call(tmp_path, "/" + reply["id"])[1]
    assert run["failure_code"] == "interrupted" and run["status"] == expected["status"]


def test_failed_publication_leaves_no_receipt_or_worker(tmp_path, worker, monkeypatch):
    original = discovery._write

    def no_space(path, data):
        if path.name.startswith(".request-"):
            raise OSError("Disk full")
        return original(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(discovery, "_write", no_space)
        assert launch(tmp_path)[0] == 503
        assert demo.call(tmp_path, LOOKUP)[0] == 404
        assert not list(tmp_path.rglob("run.json"))
    code, reply = launch(tmp_path)
    assert code == 202
    assert demo.wait(tmp_path, "/" + reply["id"])["status"] == "passed"


@pytest.mark.parametrize("scope", ["visitor", "global"])
@pytest.mark.parametrize("failure", ["lease", "run.json", "receipt", "thread_start"])
def test_failed_launch_preserves_unexpired_replays_at_capacity(
    tmp_path, worker, monkeypatch, scope, failure
):
    limit = discovery.PER_OWNER if scope == "visitor" else discovery.MAX_RUNS
    base = tmp_path / "discover"
    # Fill real retention slots with finished jobs outside the rate window.
    with discovery._locked(base):
        for index in range(limit):
            owner = demo.OWNER if scope == "visitor" else f"{index:064x}"
            oldest = demo.archived(
                tmp_path, owner, index, age=discovery.WINDOW + 10 + index
            )
        (oldest / (".request-" + "a" * 32)).touch()
    saved = {p: p.read_bytes() for p in base.rglob("run.json")}
    lookup = "/requests/" + "a" * 32
    open_path = Path.open

    def full(path, mode="r", *args, **kwargs):
        if (
            (failure == "lease" and mode == "x" and path.name == "lease")
            or (failure == "run.json" and path.name == "run.tmp")
            or (failure == "receipt" and path.name.startswith(".request-"))
        ):
            raise OSError(errno.ENOSPC, "No space left on device")
        return open_path(path, mode, *args, **kwargs)

    def unavailable(thread):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", full)
        if failure == "thread_start":
            patch.setattr(discovery.threading.Thread, "start", unavailable)
        assert launch(tmp_path)[0] == 503
    assert demo.call(tmp_path, LOOKUP)[0] == 404
    assert demo.call(tmp_path, lookup, owner=owner)[0] == 200
    assert {p: p.read_bytes() for p in base.rglob("run.json")} == saved
    assert len(list(base.glob("*/*"))) == limit

    # When publication succeeds it must still reclaim exactly the oldest run.
    code, reply = launch(tmp_path)
    assert code == 202
    assert demo.wait(tmp_path, "/" + reply["id"])["status"] == "passed"
    assert demo.call(tmp_path, lookup, owner=owner)[0] == 404
    assert len(list(base.rglob("run.json"))) == limit
    assert not oldest.exists()


@pytest.mark.parametrize("scope", ["visitor", "global"])
def test_next_admission_repairs_excess_slots_after_a_crash(tmp_path, worker, scope):
    limit = discovery.PER_OWNER if scope == "visitor" else discovery.MAX_RUNS
    jobs = [
        demo.archived(
            tmp_path,
            demo.OWNER if scope == "visitor" else f"{index:064x}",
            index,
            age=discovery.WINDOW + 10 + index,
        )
        for index in range(limit + 2)
    ]
    code, reply = launch(tmp_path)
    assert code == 202
    assert demo.wait(tmp_path, "/" + reply["id"])["status"] == "passed"
    assert [job for job in jobs if job.exists()] == jobs[:limit - 1]
    assert len(list(tmp_path.rglob("run.json"))) == limit


def test_new_visitor_reclaims_prior_visitors_excess_before_global_eviction(
    tmp_path, worker
):
    # Two interrupted launches published before their own oldest replays were removed.
    prior = []
    for visitor in (demo.OWNER, "c" * 64):
        jobs = [
            demo.archived(tmp_path, visitor, i, age=discovery.WINDOW + 10 + i)
            for i in range(discovery.PER_OWNER)
        ]
        demo.archived(tmp_path, visitor, 99, status="refine")
        prior.append(jobs)
    # These unrelated replays are older. Only one global slot is needed.
    unrelated = [
        demo.archived(tmp_path, f"{i:064x}", i, age=discovery.WINDOW + 100 + i)
        for i in range(discovery.MAX_RUNS - 2 * discovery.PER_OWNER)
    ]
    code, reply = launch(tmp_path, owner=demo.OTHER)
    assert code == 202
    assert demo.wait(tmp_path, "/" + reply["id"], demo.OTHER)["status"] == "passed"
    for jobs in prior:
        assert [p for p in jobs if p.exists()] == jobs[:-1]
    assert [p for p in unrelated if p.exists()] == unrelated[:-1]
    assert len(list(tmp_path.rglob("run.json"))) == discovery.MAX_RUNS


def test_eviction_failure_releases_waiting_thread_without_running_simulator(
    tmp_path, worker, monkeypatch
):
    monkeypatch.setattr(discovery, "MAX_RUNS", 1)
    oldest = demo.archived(tmp_path, demo.OTHER, 1, age=discovery.WINDOW + 10)
    remove, start = discovery._remove, discovery.threading.Thread.start
    threads, supervised = [], []

    def refuse_eviction(folder):
        if folder == oldest:
            raise OSError("failed to reclaim old replay")
        remove(folder)

    def track(thread):
        threads.append(thread)
        start(thread)

    monkeypatch.setattr(discovery, "_remove", refuse_eviction)
    monkeypatch.setattr(discovery.threading.Thread, "start", track)
    monkeypatch.setattr(discovery, "_supervise", lambda *args: supervised.append(args))
    assert launch(tmp_path)[0] == 503
    assert len(threads) == 1
    threads[0].join(timeout=3)
    assert not threads[0].is_alive() and not supervised
    assert demo.call(tmp_path, LOOKUP)[0] == 404
    assert list(tmp_path.rglob("run.json")) == [oldest / "run.json"]


def test_request_key_is_for_launch_and_lookup_only(tmp_path, worker):
    assert demo.call(tmp_path, LOOKUP, "POST", BODY)[0] == 400
    assert demo.call(tmp_path, LOOKUP, have_replay="1")[0] == 400
    assert demo.call(tmp_path, LOOKUP + "/cancel")[0] == 400
    assert demo.call(tmp_path, "/requests/../" + KEY)[0] == 400
    data = {"task": demo.TASK, "clientRequestId": KEY}
    assert demo.call(tmp_path, "/steps", "POST", data)[0] == 400
    assert not list(tmp_path.iterdir())


def test_gateway_recovers_only_for_same_visitor(tmp_path, worker, backend, monkeypatch):
    gateway.enable(monkeypatch)
    monkeypatch.setenv("MORPHEUS_WORKER_ROOT", str(tmp_path))
    route = "training/discovery"
    headers = {"HTTP_X_MORPHEUS_WORKER": "1"}
    code, _, reply = gateway.call(route, body=BODY, compressed=True, **headers)
    assert code == 202
    owner = sha256(gateway.A.encode()).hexdigest()
    demo.wait(tmp_path, "/" + reply["id"], owner)
    for visitor, expected in [(gateway.A, 200), (gateway.B, 404), (None, 401)]:
        code, _, result = gateway.call(route + LOOKUP, visitor=visitor, **headers)
        assert code == expected
        if code == 200:
            assert result == {"id": reply["id"], "status": "passed"}
        else:
            assert reply["id"] not in str(result)
    assert not gateway.MemoryBlob.sessions
