"""Hosted campaigns use durable owner-scoped files and a real worker thread."""

import csv
import io
import json
import multiprocessing
import os
import threading
from copy import deepcopy

import pytest

from pipeline import experiments, hosted_experiments

OWNER = "a" * 64
OTHER = "b" * 64
REVISION = "c" * 64


def _config():
    return {
        "environmentRevision": REVISION,
        "source": {"revision": 7, "replacements": []},
        "seed": 42,
        "repetitions": 2,
        "robots": ["stretch"],
        "tasks": ["cup"],
        "distractors": 0,
        "edgeMargin": 0.02,
        "gap": 0.01,
        "surfaces": [
            {
                "id": "desk",
                "kind": "table",
                "reviewed": True,
                "height": 0.7,
                "bounds": [0, 0, 1, 1],
            }
        ],
        "assetIds": ["cup"],
        "targetIds": {"cup": None},
        "destinationIds": {"cup": "desk"},
    }


def _sample(config, index):
    return {"index": index, "status": "valid", "objects": [], "rejections": 0}


def _trial(config, scenario, task, robot):
    return {
        "scenario": scenario["index"],
        "task": task,
        "robot": robot,
        "status": "completed",
        "duration": 2.5,
        "pathLength": 0.75,
        "minimumBaseClearance": 0.1,
        "envelope": {
            "environmentRevision": config["environmentRevision"],
            "replay": {"robot": robot, "task": task},
        },
    }


def _client(tmp_path, monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.setattr(experiments, "LOCK", threading.Lock())
    monkeypatch.setattr(experiments, "ACTIVE", {"root": None, "id": None})
    monkeypatch.setattr(
        experiments, "freeze", lambda body, scene_path=None: deepcopy(body)
    )
    monkeypatch.setattr(experiments, "sample", _sample)
    monkeypatch.setattr(
        experiments.EnvironmentStore, "snapshot", lambda self: {"revision": REVISION}
    )

    def request(suffix="", *, owner=OWNER, body=None, status=200):
        replies = []

        class Handler:
            def prepare_plan(self):
                return True

            def _json(self, code, value):
                replies.append((code, value))

            def _send(self, code, data, content_type):
                assert content_type.split(";")[0] == "text/csv"
                replies.append((code, list(csv.DictReader(io.StringIO(data.decode())))))

        hosted_experiments.dispatch(
            Handler(),
            tmp_path,
            owner,
            "/api/experiments" + suffix,
            "GET" if body is None else "POST",
            body,
            {},
        )
        (reply,) = replies
        assert reply[0] == status, reply
        return reply[1]

    return request


@pytest.fixture
def request_api(tmp_path, monkeypatch):
    yield _client(tmp_path, monkeypatch)
    _wait_for_worker()


def _wait_for_worker():
    # The state file can be terminal just before Store.run releases its lock.
    assert experiments.LOCK.acquire(timeout=5), "Experiment worker did not finish"
    experiments.LOCK.release()


def test_poll_cancel_resume_and_download(request_api, tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    evaluated = []

    def evaluate(config, scenario, task, robot):
        evaluated.append(scenario["index"])
        entered.set()
        assert release.wait(5)
        return _trial(config, scenario, task, robot)

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    config = _config()
    try:
        ident = request_api(body=config)["id"]
        path = "/" + ident
        assert entered.wait(5)
        running = request_api(path)
        assert running["status"] == "running"
        assert running["total"] == 2 and running["results"] == []
        request_api(path, owner=OTHER, status=404)
        request_api(path + "/cancel", owner=OTHER, body={}, status=404)
        assert not (tmp_path / "experiments" / OWNER / ident / "cancel").exists()
        assert request_api(path + "/cancel", body={})["status"] == "cancelling"
    finally:
        release.set()
        _wait_for_worker()

    cancelled = request_api(path)
    assert cancelled["status"] == "cancelled"
    assert [r["scenario"] for r in cancelled["results"]] == [0]
    assert request_api(path + "/resume", body={})["id"] == ident
    _wait_for_worker()
    report = request_api(path)
    assert report["status"] == "completed"
    assert evaluated == [0, 1]
    assert report["summary"]["cup/stretch"]["completed"] == 2
    assert all("envelope" not in row for row in report["results"])

    export = request_api(path + "/export")
    assert export["config"] == config
    assert export["report"] == report
    assert export["scenarios"] == [_sample(config, i) for i in range(2)]
    rows = request_api(path + "/csv")
    assert [r["scenario"] for r in rows] == ["0", "1"]
    assert all(r["status"] == "completed" and r["duration"] == "2.5" for r in rows)
    trial = request_api(path + "/trial-0001-cup-stretch")
    assert trial["scenario"] == export["scenarios"][1]
    assert trial["source"] == config["source"]
    assert trial["trial"] == _trial(config, trial["scenario"], "cup", "stretch")

    folder = tmp_path / "experiments" / OWNER / ident
    assert json.loads((folder / "state.json").read_text())["status"] == "completed"
    for suffix in ("", "/csv", "/export", "/trial-0001-cup-stretch"):
        request_api(path + suffix, owner=OTHER, status=404)
    for suffix in ("/cancel", "/resume"):
        request_api(path + suffix, owner=OTHER, body={}, status=404)
    assert not (folder / "cancel").exists()
    assert request_api(path) == report


def test_interrupted_resume_reuses_partial_scenario(request_api, tmp_path, monkeypatch):
    ident = "d" * 32
    path = "/" + ident
    folder = tmp_path / "experiments" / OWNER / ident
    config = dict(_config(), repetitions=1, robots=["stretch", "g1"])
    scenario = dict(_sample(config, 0), savedLayout="before-restart")
    finished = _trial(config, scenario, "cup", "stretch")
    experiments.write(folder / "config.json", config)
    experiments.write(folder / "scenario-0000.json", scenario)
    experiments.write(folder / "trial-0000-cup-stretch.json", finished)
    experiments.write(
        folder / "state.json", {"id": ident, "status": "running", "total": 2}
    )
    calls = []

    def evaluate(frozen, layout, task, robot):
        calls.append((frozen, layout, task, robot))
        return _trial(frozen, layout, task, robot)

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    assert request_api(path)["status"] == "interrupted"
    assert request_api(path + "/resume", body={})["id"] == ident
    _wait_for_worker()
    report = request_api(path)
    assert calls == [(config, scenario, "cup", "g1")]
    assert report["status"] == "completed"
    assert {r["robot"] for r in report["results"]} == {"g1", "stretch"}
    assert request_api(path + "/trial-0000-cup-stretch")["trial"] == finished


def _pause_after_first_trial(root, sender):
    # The second evaluation starts only after the first trial has been committed.
    second = threading.Event()
    blocked = threading.Event()

    def evaluate(config, scenario, task, robot):
        if scenario["index"] == 1:
            second.set()
            blocked.wait(60)
        return _trial(config, scenario, task, robot)

    with sender, pytest.MonkeyPatch.context() as patch:
        request = _client(root, patch)
        patch.setattr(experiments, "evaluate", evaluate)
        ident = request(body=_config())["id"]
        assert second.wait(5)
        sender.send(ident)
        blocked.wait(60)


@pytest.mark.skipif(os.name != "posix", reason="Hosted worker leases require POSIX")
def test_process_lease_and_recovery_after_worker_death(
    request_api, tmp_path, monkeypatch
):
    resumed = []

    def evaluate(config, scenario, task, robot):
        resumed.append(scenario["index"])
        return _trial(config, scenario, task, robot)

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(target=_pause_after_first_trial, args=(tmp_path, sender))
    worker.start()
    sender.close()
    try:
        assert receiver.poll(15), "Worker did not reach its second trial"
        ident = receiver.recv()
        path = "/" + ident
        running = request_api(path)
        assert running["status"] == "running"
        assert [r["scenario"] for r in running["results"]] == [0]
        request_api(path + "/resume", body={}, status=503)
        assert request_api(path) == running
        assert not resumed
    finally:
        receiver.close()
        worker.terminate()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)
    assert worker.exitcode is not None and worker.exitcode < 0
    assert request_api(path)["status"] == "interrupted"
    assert request_api(path + "/resume", body={})["id"] == ident
    _wait_for_worker()
    completed = request_api(path)
    assert resumed == [1]
    assert completed["status"] == "completed"
    assert [r["scenario"] for r in completed["results"]] == [0, 1]


@pytest.mark.parametrize("suffix", ["/bad-id", "/" + "a" * 32 + "/unknown"])
def test_invalid_campaign_or_route_cannot_start_work(request_api, suffix):
    request_api(suffix, status=400 if suffix == "/bad-id" else 404)


def _stored(root, owner, index, status="completed"):
    folder = root / "experiments" / owner / f"{index:032x}"
    experiments.write(folder / "config.json", _config())
    experiments.write(folder / "state.json", {"id": folder.name, "status": status})
    (folder / ".hosted").touch()
    os.utime(folder / "state.json", (index, index))
    return folder


def test_capacity_reclaims_oldest_completed_owner_then_global(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    monkeypatch.setattr(hosted_experiments, "MAX_PER_OWNER", 3)
    monkeypatch.setattr(hosted_experiments, "MAX_CAMPAIGNS", 4)
    other = _stored(tmp_path, OTHER, 1)
    resume = _stored(tmp_path, OWNER, 2, "cancelled")
    oldest = _stored(tmp_path, OWNER, 3)
    recent = _stored(tmp_path, OWNER, 4)
    request_api(body=_config())
    _wait_for_worker()
    assert not oldest.exists() and other.exists()
    request_api(owner=OTHER, body=_config())
    _wait_for_worker()
    assert not other.exists() and resume.exists() and recent.exists()
    assert len(list((tmp_path / "experiments").glob("*/*/config.json"))) == 4


def test_expiry_excludes_unmanaged_and_resume_target(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    resume = _stored(tmp_path, OWNER, 1, "running")
    old = _stored(tmp_path, OTHER, 2, "cancelled")
    unmanaged = _stored(tmp_path, OTHER, 3)
    (unmanaged / ".hosted").unlink()
    for path in [resume, old, unmanaged]:
        os.utime(path, (1, 1))
    request_api(f"/{resume.name}/resume", body={})
    _wait_for_worker()
    assert request_api("/" + resume.name)["status"] == "completed"
    assert not old.exists() and unmanaged.exists()


def test_disk_reservation_before_start_and_resume(request_api, tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(experiments, "evaluate", _trial)
    module = hosted_experiments
    available = SimpleNamespace(free=module.MAX_BYTES + module.RESERVE_BYTES - 1)
    monkeypatch.setattr(module.shutil, "disk_usage", lambda base: available)
    saved = _stored(tmp_path, OWNER, 1, "cancelled")
    request_api(body=_config(), status=503)
    request_api(f"/{saved.name}/resume", body={}, status=503)
    assert request_api("/" + saved.name)["status"] == "cancelled"
    assert list((tmp_path / "experiments" / OWNER).iterdir()) == [saved]
    available.free += 1
    request_api(f"/{saved.name}/resume", body={})
    _wait_for_worker()
    assert request_api("/" + saved.name)["status"] == "completed"


def test_completed_and_incompatible_resume_cannot_replace_state(request_api, tmp_path):
    for i, status in enumerate(("completed", "cancelled", "running")):
        folder = _stored(tmp_path, OWNER, i, status)
        config = _config()
        if i == 1:
            config["implementation"] = {"code": "outdated"}
        elif i == 2:
            config["hash"] = "tampered"
        experiments.write(folder / "config.json", config)
        before = (folder / "state.json").read_bytes()
        request_api(f"/{folder.name}/resume", body={}, status=400)
        assert (folder / "state.json").read_bytes() == before


def test_completed_during_poll_not_interrupted(request_api, tmp_path, monkeypatch):
    folder = _stored(tmp_path, OWNER, 1, "running")

    def finished(store, ident):
        experiments.write(folder / "state.json", {"status": "completed", "id": ident})
        return False

    monkeypatch.setattr(hosted_experiments.HostedStore, "_running", finished)
    assert request_api("/" + folder.name)["status"] == "completed"


def test_limits_and_serverless_no_mutation(request_api, tmp_path, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    paths = ("", "/" + "f" * 32 + "/cancel", "/" + "f" * 32 + "/resume")
    for path in paths:
        assert (
            request_api(path, body={}, status=503)["error"]
            == experiments.SERVERLESS_ERROR
        )
    monkeypatch.delenv("VERCEL")
    request_api(
        body=dict(_config(), repetitions=501, robots=["stretch", "g1"]), status=400
    )
    request_api(body=dict(_config(), seed=float("nan")), status=400)
    request_api(body=_config(), owner="../" + OWNER, status=400)
    request_api("/" + "../" + OWNER, status=400)
    monkeypatch.setattr(hosted_experiments, "MAX_REQUEST", 8)
    request_api(body=_config(), status=400)
    assert not list(tmp_path.rglob("config.json"))


def test_artifact_limit_reports_error_without_partial_write(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setattr(hosted_experiments, "MAX_BYTES", 2048)
    monkeypatch.setattr(experiments, "evaluate", lambda *args: {"envelope": "x" * 2048})
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    report = request_api("/" + ident)
    assert report["status"] == "error" and "storage" in report["error"]
    assert report["results"] == []
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("bad", [b"{", b"null", b"\xff", b"[" * 2000, b" " * 20000])
def test_damaged_sibling_archive_does_not_block_admission(
    request_api, tmp_path, monkeypatch, bad
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    damaged = _stored(tmp_path, OTHER, 1)
    (damaged / "state.json").write_bytes(bad)
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    assert request_api("/" + ident)["status"] == "completed"
    assert (damaged / "state.json").read_bytes() == bad


def test_occupied_lease_prevents_any_eviction(request_api, tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(hosted_experiments, "MAX_CAMPAIGNS", 1)
    active = _stored(tmp_path, OTHER, 1, "running")
    os.utime(active, (1, 1))
    with (tmp_path / "experiments" / ".worker").open("w") as worker:
        fcntl.flock(worker, fcntl.LOCK_EX)
        worker.write(f"{OTHER}/{active.name}")
        worker.flush()
        request_api(body=_config(), status=503)
        assert request_api("/" + active.name, owner=OTHER)["status"] == "running"
        assert active.exists()
