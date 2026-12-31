"""Hosted campaigns use durable owner-scoped files and a real worker thread."""

import csv
import io
import json
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor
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
            "environmentId": "kitchen",
            "task": "Experiment transfer " + task,
            "replay": {
                "robot": robot, "task": "Experiment transfer " + task,
                "version": 1, "source": "backend", "duration": 2.5,
                "frames": [
                    {"time": t, "position": [0, 0, 0], "yaw": 0, "armExtension": 0}
                    for t in (0, 2.5)
                ],
                "verdict": {"status": "completed", "summary": "Delivered",
                            "steps": [{"name": "Place", "status": "done"}]},
            },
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
                if content_type == "application/json":
                    replies.append((code, json.loads(data[:])))
                    return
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
        ident = request(body=dict(_config(), clientRequestId="e" * 32))["id"]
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
    receipt = {"id": ident, "status": "interrupted"}
    assert request_api("/requests/" + "e" * 32) == receipt
    assert request_api(body=dict(_config(), clientRequestId="e" * 32)) == receipt
    assert not resumed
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


@pytest.mark.parametrize("suffix", ["", "/export"])
@pytest.mark.parametrize("last", ["new", "prewritten", "exhausted"])
def test_reopen_during_resume_reports_the_published_results(
    request_api, tmp_path, monkeypatch, suffix, last
):
    folder = _stored(tmp_path, OWNER, 4, "running")
    key = "/" + folder.name
    first = _sample(_config(), 0)
    experiments.write(folder / "scenario-0000.json", first)
    experiments.write(
        folder / "trial-0000-cup-stretch.json",
        _trial(_config(), first, "cup", "stretch"),
    )
    if last == "prewritten":
        experiments.write(folder / "scenario-0001.json", _sample(_config(), 1))
    elif last == "exhausted":
        monkeypatch.setattr(
            experiments,
            "sample",
            lambda cfg, i: dict(_sample(cfg, i), status="generation_exhausted"),
        )

    # A new trial can appear between the layout and trial scans. A resume can
    # also finish later, while the reader validates a previously recorded row.
    module, name = (
        (experiments, "read_scenario")
        if last == "new"
        else (hosted_experiments, "_check_trial")
    )
    read = getattr(module, name)
    entered, proceed = threading.Event(), threading.Event()

    def pause_first_scan(*args):
        result = read(*args)
        if not entered.is_set():
            entered.set()
            assert proceed.wait(5)
        return result

    monkeypatch.setattr(module, name, pause_first_scan)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(request_api, key + suffix)
        try:
            assert entered.wait(5)
            request_api(key + "/resume", body={})
            _wait_for_worker()
        finally:
            proceed.set()
        result = pending.result(timeout=5)

    report = result["report"] if suffix else result
    assert report["status"] == "completed"
    assert report["generationExhausted"] == int(last == "exhausted")
    expected = [0] if last == "exhausted" else [0, 1]
    assert [row["scenario"] for row in report["results"]] == expected
    assert report == request_api(key)
    if suffix:
        assert len(result["scenarios"]) == report["sampledScenarios"] == 2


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


@pytest.mark.parametrize("budget", ["MAX_EXPORT", "MAX_BYTES"])
def test_resuming_at_exact_budget_matches_fresh_run(
    request_api, tmp_path, monkeypatch, budget
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    baseline = request_api(body=_config())["id"]
    _wait_for_worker()
    folder = tmp_path / "experiments" / OWNER / baseline
    allowance = sum(
        p.stat().st_size
        for p in folder.glob("*.json")
        if p.name != "state.json"
        and (budget == "MAX_BYTES" or not p.name.startswith("trial-"))
    )
    monkeypatch.setattr(hosted_experiments, budget, allowance)
    fresh = request_api(body=_config())["id"]
    _wait_for_worker()
    assert request_api("/" + fresh)["status"] == "completed"
    restart = _stored(tmp_path, OWNER, 42, "running")
    (restart / "config.json").write_bytes((folder / "config.json").read_bytes())
    for p in folder.glob("*-0000*.json"):
        (restart / p.name).write_bytes(p.read_bytes())
    request_api(f"/{restart.name}/resume", body={})
    _wait_for_worker()
    result = request_api("/" + restart.name)
    assert result["status"] == "completed"
    assert result["results"] == request_api("/" + fresh)["results"]


def test_partial_quota_failure_preserves_counts_and_does_not_retry(
    request_api, tmp_path, monkeypatch
):
    cfg = _config()
    calls = []

    def evaluate(config, scenario, task, robot):
        calls.append(scenario["index"])
        return _trial(config, scenario, task, robot)

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    limit = sum(
        len(json.dumps(value, separators=(",", ":")))
        for value in (cfg, _sample(cfg, 0))
    )
    monkeypatch.setattr(hosted_experiments, "MAX_EXPORT", limit)
    monkeypatch.setattr(hosted_experiments, "MAX_PER_OWNER", 1)
    job = request_api(body=cfg)["id"]
    _wait_for_worker()
    report = request_api("/" + job)
    assert report["status"] == "error" and report["resumable"] is False
    assert report["total"] == 2 and report["sampledScenarios"] == 1
    assert report["summary"]["cup/stretch"]["completed"] == 1
    assert "fewer" in report["error"] and "export" in report["error"].lower()
    assert request_api(f"/{job}/export")["report"] == report
    assert len(request_api(f"/{job}/csv")) == 1
    error = request_api(f"/{job}/resume", body={}, status=400)
    assert error["error"] == report["error"]
    assert request_api("/" + job) == report and calls == [0]
    # A terminal capacity failure cannot permanently consume the only slot.
    replacement = request_api(body=dict(cfg, repetitions=1))["id"]
    _wait_for_worker()
    assert request_api("/" + replacement)["status"] == "completed"
    assert not (tmp_path / "experiments" / OWNER / job).exists()


def test_hosted_json_preserves_values_within_compact_budget(request_api, monkeypatch):
    cfg = _config()
    records = [cfg, _sample(cfg, 0), _sample(cfg, 1)]
    budget = sum(
        len(json.dumps(row, separators=(",", ":")).encode()) for row in records
    )
    monkeypatch.setattr(hosted_experiments, "MAX_EXPORT", budget)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    job = request_api(body=cfg)["id"]
    _wait_for_worker()
    export = request_api(f"/{job}/export")
    assert export["report"]["status"] == "completed"
    assert export["config"] == cfg
    assert export["scenarios"] == records[1:]


def test_rejected_config_cannot_evict_an_existing_archive(
    request_api, tmp_path, monkeypatch
):
    saved = _stored(tmp_path, OWNER, 1)
    before = (saved / "state.json").read_bytes()
    monkeypatch.setattr(hosted_experiments, "MAX_PER_OWNER", 1)
    monkeypatch.setattr(
        hosted_experiments, "MAX_EXPORT", (saved / "config.json").stat().st_size
    )
    oversized = _config()
    oversized["source"]["note"] = "x" * 200
    error = request_api(body=oversized, status=400)
    assert "configuration" in error["error"]
    assert (saved / "state.json").read_bytes() == before


def test_interrupted_after_scenario_commit_recovers_exact_progress(
    request_api, tmp_path, monkeypatch
):
    folder = _stored(tmp_path, OWNER, 7, "running")
    cfg = dict(_config(), repetitions=3)
    experiments.write(folder / "config.json", cfg)
    first = dict(_sample(cfg, 0), rejections=7)
    experiments.write(folder / "scenario-0000.json", first)
    experiments.write(
        folder / "trial-0000-cup-stretch.json", _trial(cfg, first, "cup", "stretch")
    )
    experiments.write(
        folder / "state.json",
        {
            "id": folder.name,
            "status": "running",
            "total": 3,
            "sampledScenarios": 1,
            "generationExhausted": 0,
            "generationRejections": 7,
        },
    )
    # The worker died after publishing the second layout but before updating state.
    experiments.write(
        folder / "scenario-0001.json",
        {
            "index": 1,
            "status": "generation_exhausted",
            "rejections": 200,
            "objects": [],
        },
    )
    key = "/" + folder.name
    interrupted = request_api(key)
    assert interrupted["status"] == "interrupted"
    assert interrupted["sampledScenarios"] == 2
    assert interrupted["generationExhausted"] == 1
    assert interrupted["generationRejections"] == 207
    assert request_api(key + "/export")["report"] == interrupted

    writes, evaluated = [], []
    write = experiments.write

    def record(path, data, **kwargs):
        if path.name == "state.json" and data["status"] == "running":
            writes.append(data.get("sampledScenarios"))
        return write(path, data, **kwargs)

    def evaluate(config, scenario, task, robot):
        evaluated.append(scenario["index"])
        return _trial(config, scenario, task, robot)

    monkeypatch.setattr(experiments, "write", record)
    monkeypatch.setattr(experiments, "evaluate", evaluate)
    request_api(key + "/resume", body={})
    _wait_for_worker()
    assert writes == [2, 3]
    assert evaluated == [2]
    result = request_api(key)
    assert result["generationExhausted"] == 1 and result["generationRejections"] == 207
    assert result["summary"]["cup/stretch"]["evaluated"] == 2


@pytest.mark.parametrize("damage", ["hash", "index", "missing"])
def test_resume_rejects_damaged_layout_before_publishing_running(
    request_api, tmp_path, monkeypatch, damage
):
    folder = _stored(tmp_path, OWNER, 8, "cancelled")
    scenario = _sample(_config(), 0)
    scenario["hash"] = experiments.digest(scenario)
    if damage == "hash":
        scenario["objects"].append({"id": "changed"})
    elif damage == "index":
        scenario["index"] = 1
    if damage != "missing":
        experiments.write(folder / "scenario-0000.json", scenario)
    experiments.write(
        folder / "trial-0000-cup-stretch.json",
        _trial(_config(), _sample(_config(), 0), "cup", "stretch"),
    )
    monkeypatch.setattr(experiments, "evaluate", _trial)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    error = request_api(f"/{folder.name}/resume", body={}, status=400)
    assert "scenario" in error["error"].lower()
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_missing_trial_cannot_produce_a_complete_report(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    folder = tmp_path / "experiments" / OWNER / ident
    (folder / "trial-0001-cup-stretch.json").unlink()
    for suffix in ("", "/csv", "/export"):
        failure = request_api("/" + ident + suffix, status=400)
        assert "incomplete" in failure["error"]


def test_missing_exhausted_layout_in_legacy_export(request_api, tmp_path, monkeypatch):
    def sample(config, index):
        scene = _sample(config, index)
        if index:
            scene["status"] = "generation_exhausted"
        return scene

    monkeypatch.setattr(experiments, "sample", sample)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    folder = tmp_path / "experiments" / OWNER / ident
    state = folder / "state.json"
    previous = json.loads(state.read_bytes())
    previous.pop("sampledScenarios")
    experiments.write(state, previous)
    path = "/" + ident + "/export"
    assert len(request_api(path)["scenarios"]) == 2
    (folder / "scenario-0001.json").unlink()
    assert "scenario" in request_api(path, status=400)["error"]


def test_damaged_frozen_scenario_blocks_replay_and_export_but_preserves_rows(
    request_api, tmp_path, monkeypatch
):
    def sample(cfg, index):
        scene = _sample(cfg, index)
        return dict(scene, hash=experiments.digest(scene))

    monkeypatch.setattr(experiments, "sample", sample)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    key = "/" + ident
    replay = key + "/trial-0000-cup-stretch"
    assert request_api(replay)["scenario"] == sample({}, 0)
    assert len(request_api(key + "/export")["scenarios"]) == 2
    corrupted = dict(sample({}, 0), objects=[{"id": "wrong"}])
    experiments.write(
        tmp_path / "experiments" / OWNER / ident / "scenario-0000.json", corrupted
    )
    for path in (replay, key + "/export"):
        assert "scenario" in request_api(path, status=400)["error"].lower()
    assert len(request_api(key + "/csv")) == 2
    assert request_api(key)["summary"]["cup/stretch"]["evaluated"] == 2


@pytest.mark.parametrize("damage", ["hash", "missing", "truncated"])
def test_interrupted_layout_damage_preserves_intact_trial_rows(
    request_api, tmp_path, damage
):
    folder = _stored(tmp_path, OWNER, 14, "running")
    key = "/" + folder.name
    for i in range(2):
        scenario = _sample(_config(), i)
        scenario["hash"] = experiments.digest(scenario)
        experiments.write(
            folder / f"trial-{i:04}-cup-stretch.json",
            _trial(_config(), scenario, "cup", "stretch"),
        )
        experiments.write(folder / f"scenario-{i:04}.json", scenario)
    damaged = folder / "scenario-0001.json"
    if damage == "hash":
        payload = json.loads(damaged.read_bytes())
        payload["objects"].append({"id": "changed"})
        experiments.write(damaged, payload)
    elif damage == "missing":
        damaged.unlink()
    else:
        damaged.write_bytes(b'{"index":')
    before = {p.name: p.read_bytes() for p in folder.iterdir()}

    report = request_api(key)
    assert report["status"] == "error" and report["resumable"] is False
    assert "CSV" in report["error"]
    assert report["summary"]["cup/stretch"]["evaluated"] == 2
    assert [row["scenario"] for row in request_api(key + "/csv")] == ["0", "1"]
    assert request_api(key + "/trial-0000-cup-stretch")["scenario"]["index"] == 0
    request_api(
        key + "/trial-0001-cup-stretch", status=404 if damage == "missing" else 400
    )
    request_api(key + "/export", status=400)
    request_api(key + "/resume", body={}, status=400)
    for path in ("", "/csv", "/export", "/trial-0000-cup-stretch"):
        request_api(key + path, owner=OTHER, status=404)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_interrupted_partial_report_rejects_mismatched_trial_identity(
    request_api, tmp_path
):
    folder = _stored(tmp_path, OWNER, 11, "running")
    bad = _trial(_config(), _sample(_config(), 1), "cup", "stretch")
    experiments.write(folder / "trial-0000-cup-stretch.json", bad)
    for route in ("", "/csv", "/export"):
        request_api("/" + folder.name + route, status=400)


def test_damaged_layout_and_missing_trial_only_count_surviving_rows(
    request_api, tmp_path
):
    folder = _stored(tmp_path, OWNER, 15, "running")
    key = "/" + folder.name
    experiments.write(
        folder / "state.json", {"id": folder.name, "status": "running", "total": 2}
    )
    # Only trial 1 survived and its layout is missing. Do not invent a row for trial 0.
    experiments.write(
        folder / "trial-0001-cup-stretch.json",
        _trial(_config(), _sample(_config(), 1), "cup", "stretch"),
    )
    report = request_api(key)
    assert report["status"] == "error" and report["resumable"] is False
    assert report["total"] == 2 and report["summary"]["cup/stretch"]["evaluated"] == 1
    assert [row["scenario"] for row in request_api(key + "/csv")] == ["1"]
    assert "envelope" not in report["results"][0]
    request_api(key + "/trial-0000-cup-stretch", status=404)
    request_api(key + "/export", status=400)
    request_api(key + "/resume", body={}, status=400)


def test_validated_worker_fingerprint_can_resume(request_api, tmp_path, monkeypatch):
    folder = _stored(tmp_path, OWNER, 12, "running")
    config = _config()
    config["implementation"] = experiments.implementation_identity()
    config["hash"] = experiments.digest(config)
    experiments.write(folder / "config.json", config)
    scenario = _sample(config, 0)
    scenario["hash"] = experiments.digest(scenario)
    experiments.write(folder / "scenario-0000.json", scenario)
    experiments.write(
        folder / "trial-0000-cup-stretch.json",
        _trial(config, scenario, "cup", "stretch"),
    )
    evaluated = []

    def evaluate(cfg, layout, task, robot):
        evaluated.append(layout["index"])
        return _trial(cfg, layout, task, robot)

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    request_api(f"/{folder.name}/resume", body={})
    _wait_for_worker()
    assert evaluated == [1]
    assert request_api("/" + folder.name)["status"] == "completed"


@pytest.mark.parametrize("damage", [
    "copy", "verdict", "no_verdict", "step", "no_replay", "frames", "carried", "task", "robot", "revision",
])
def test_broken_trial_cannot_count_as_a_success_or_hide_its_neighbor(
    request_api, tmp_path, monkeypatch, damage
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    key = "/" + ident
    folder = tmp_path / "experiments" / OWNER / ident
    path = folder / "trial-0001-cup-stretch.json"
    assert request_api(key)["summary"]["cup/stretch"]["completed"] == 2
    row = json.loads(path.read_bytes())
    replay = row["envelope"]["replay"]
    if damage == "copy":
        row = json.loads((folder / "trial-0000-cup-stretch.json").read_bytes())
    elif damage == "verdict":
        replay["verdict"]["status"] = "failed"
    elif damage == "no_verdict":
        del replay["verdict"]
    elif damage == "step":
        replay["verdict"]["steps"][0]["status"] = "failed"
    elif damage == "no_replay":
        del row["envelope"]["replay"]
    elif damage == "frames":
        replay["frames"] = []
    elif damage == "carried":
        replay["carried"] = [{
            "objectId": "cup", "pickTime": 2, "placeTime": 1,
            "placeAt": [0, 0, 0], "carryOffset": [0, 0, 0],
        }]
    elif damage == "task":
        replay["task"] = "Experiment transfer bowl"
    elif damage == "robot":
        replay["robot"] = "go2"
    else:
        row["envelope"]["environmentRevision"] = "0" * 64
    experiments.write(path, row)
    before = path.read_bytes()
    report = request_api(key)
    assert report["status"] == "error" and report["resumable"] is False
    assert [r["scenario"] for r in report["results"]] == [0, 1]
    group = report["summary"]["cup/stretch"]
    assert (group["completed"], group["evaluated"], group["errors"]) == (1, 1, 1)
    assert [r["status"] for r in request_api(key + "/csv")] == ["completed", "error"]
    assert request_api(key + "/export")["report"] == report
    assert request_api(key + "/trial-0000-cup-stretch")["trial"]["status"] == "completed"
    request_api(key + "/trial-0001-cup-stretch", status=400)
    assert path.read_bytes() == before


def test_missing_trial_without_exhaustion_counter_is_not_complete(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    ident = request_api(body=_config())["id"]
    _wait_for_worker()
    folder = tmp_path / "experiments" / OWNER / ident
    state = json.loads((folder / "state.json").read_bytes())
    del state["generationExhausted"]
    experiments.write(folder / "state.json", state)
    (folder / "trial-0001-cup-stretch.json").unlink()
    for suffix in ("", "/csv", "/export"):
        assert "incomplete" in request_api("/" + ident + suffix, status=400)["error"]
    assert request_api("/" + ident + "/trial-0000-cup-stretch")["trial"]["scenario"] == 0
    (folder / "trial-0000-cup-stretch.json").unlink()
    for suffix in ("", "/csv", "/export"):
        assert "incomplete" in request_api("/" + ident + suffix, status=400)["error"]


@pytest.mark.parametrize("wrong_slot", [False, True])
def test_exhaustion_never_masks_a_missing_or_misplaced_trial(
    request_api, tmp_path, monkeypatch, wrong_slot
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    key = "/" + request_api(body=_config())["id"]
    _wait_for_worker()
    folder = tmp_path / "experiments" / OWNER / key[1:]
    (folder / "trial-0001-cup-stretch.json").unlink()
    state = json.loads((folder / "state.json").read_bytes())
    experiments.write(folder / "state.json", dict(state, generationExhausted=1))
    if wrong_slot:
        scenario = _sample({}, 0)
        scenario["status"] = "generation_exhausted"
        experiments.write(folder / "scenario-0000.json", scenario)
        request_api(key + "/trial-0000-cup-stretch", status=400)
    for suffix in ("", "/csv", "/export"):
        assert "incomplete" in request_api(key + suffix, status=400)["error"]


def test_noncanonical_copy_never_counts_twice(request_api, tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    key = "/" + request_api(body=_config())["id"]
    _wait_for_worker()
    folder = tmp_path / "experiments" / OWNER / key[1:]
    original = folder / "trial-0000-cup-stretch.json"
    (folder / "trial-0000-cup-stretch-copy.json").write_bytes(original.read_bytes())
    report = request_api(key)
    assert report["status"] == "error"
    assert report["summary"]["cup/stretch"]["completed"] == 2
    assert [r["scenario"] for r in request_api(key + "/csv")] == ["0", "1"]
    assert request_api(key + "/export")["report"] == report


def test_valid_failures_and_evaluator_errors_are_not_damaged(request_api, monkeypatch):
    def evaluate(cfg, scenario, task, robot):
        if scenario["index"]:
            raise ValueError("Evaluator unavailable")
        trial = _trial(cfg, scenario, task, robot)
        trial["status"] = "failed"
        trial["envelope"]["replay"]["verdict"] = {
            "status": "failed", "summary": "Obstructed",
            "steps": [{"name": "Place", "status": "failed"}],
        }
        return trial

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    key = "/" + request_api(body=_config())["id"]
    _wait_for_worker()
    report = request_api(key)
    assert report["status"] == "completed"
    assert [row["status"] for row in report["results"]] == ["failed", "error"]
    assert report["results"][1]["error"] == "Evaluator unavailable"
    assert request_api(key + "/export")["report"] == report


def test_overlapping_polls_share_cold_trial_validation(request_api, monkeypatch):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    key = "/" + request_api(body=_config())["id"]
    _wait_for_worker()
    validate = hosted_experiments._check_trial
    checked = []
    overlap = threading.Event()
    start = threading.Barrier(2, timeout=5)

    def validate_once(row, identity, revision):
        checked.append(identity[0])
        if identity[0] == 0:
            # Hold the first cold validation open while its peer starts.
            if checked.count(0) > 1:
                overlap.set()
            overlap.wait(0.15)
        return validate(row, identity, revision)

    def poll():
        start.wait()
        return request_api(key)

    monkeypatch.setattr(hosted_experiments, "_check_trial", validate_once)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(poll), pool.submit(poll)
        report = first.result(timeout=5)
        assert second.result(timeout=5) == report
    assert report["status"] == "completed"
    assert checked == [0, 1]


@pytest.mark.parametrize("handoff_error", [False, True])
def test_cancel_during_resume_preflight_stops_pending_trials(
    request_api, tmp_path, monkeypatch, handoff_error
):
    from pathlib import Path

    folder = _stored(tmp_path, OWNER, 4, "running")
    key = "/" + folder.name
    layout = _sample(_config(), 0)
    experiments.write(folder / "scenario-0000.json", layout)
    trial = folder / "trial-0000-cup-stretch.json"
    experiments.write(trial, _trial(_config(), layout, "cup", "stretch"))
    original = trial.read_bytes()
    (folder.parent.parent / ".worker").write_text(f"{OWNER}/{folder.name}")
    entered, proceed = threading.Event(), threading.Event()
    saved_progress = experiments.saved_progress
    evaluated = []

    def pause(root):
        entered.set()
        assert proceed.wait(5)
        return saved_progress(root)

    def evaluate(cfg, scene, task, robot):
        evaluated.append(scene["index"])
        return _trial(cfg, scene, task, robot)

    replace = Path.replace

    def transfer(path, dest):
        if handoff_error and path.name == ".cancel-on-resume" and path.exists():
            raise OSError("Storage unavailable")
        return replace(path, dest)

    monkeypatch.setattr(Path, "replace", transfer)
    monkeypatch.setattr(experiments, "evaluate", evaluate)
    monkeypatch.setattr(experiments, "saved_progress", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(request_api, key + "/resume", body={})
        try:
            assert entered.wait(5)
            before = set(folder.iterdir())
            request_api(key + "/cancel", owner=OTHER, body={}, status=404)
            with monkeypatch.context() as serverless:
                serverless.setenv("VERCEL", "1")
                request_api(key + "/cancel", body={}, status=503)
            assert set(folder.iterdir()) == before
            reply = request_api(key + "/cancel", body={})
            assert reply == {"id": folder.name, "status": "cancelling"}
        finally:
            proceed.set()
        assert pending.result(timeout=5)["id"] == folder.name
    _wait_for_worker()
    expected = "interrupted" if handoff_error else "cancelled"
    assert request_api(key)["status"] == expected
    assert not evaluated and not any(experiments.ACTIVE.values())
    request_api(key + "/resume", body={})
    _wait_for_worker()
    assert request_api(key)["status"] == "completed"
    assert evaluated == [1]
    assert trial.read_bytes() == original


def test_resume_preflight_keeps_other_owner_interrupted(
    request_api, tmp_path, monkeypatch
):
    old = _stored(tmp_path, OWNER, 1, "running")
    # Even identical run IDs must stay scoped to their respective owners.
    other = _stored(tmp_path, OTHER, 1, "running")
    (old.parent.parent / ".worker").write_text(f"{OWNER}/{old.name}")
    key = "f" * 32
    experiments.write(old / (".request-" + key), "original")
    receipt = {"id": old.name, "status": "interrupted"}
    path = "/" + old.name
    previous = request_api(path)
    assert previous["status"] == "interrupted"
    saved_progress = experiments.saved_progress
    observations = []

    def observe(folder):
        if folder == other:
            # The worker holds the lease while validating saved layouts.
            observations.append((request_api("/requests/" + key), request_api(path)))
        return saved_progress(folder)

    monkeypatch.setattr(experiments, "saved_progress", observe)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    request_api(path + "/resume", owner=OTHER, body={})
    _wait_for_worker()
    assert observations == [(receipt, previous)]
    assert request_api(path, owner=OTHER)["status"] == "completed"
    assert request_api("/requests/" + key) == receipt
    assert request_api(path) == previous


@pytest.mark.parametrize("advance", ["initial", "before_rows", "during_rows"])
def test_running_export_keeps_the_recorded_layout_boundary(
    request_api, monkeypatch, advance
):
    entered, release = threading.Event(), threading.Event()
    sampled = 0 if advance == "initial" else 1

    def sample(cfg, index):
        if index == sampled:
            entered.set()
            assert release.wait(5)
        if index == 2:
            return dict(
                _sample(cfg, index), status="generation_exhausted", rejections=8
            )
        return _sample(cfg, index)

    monkeypatch.setattr(experiments, "sample", sample)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    try:
        key = "/" + request_api(body=dict(_config(), repetitions=3))["id"]
        assert entered.wait(5)
        original = request_api(key)
        assert original["status"] == "running"
        assert original.get("sampledScenarios", 0) == sampled
        if advance != "during_rows":
            owner, name = hosted_experiments.HostedStore, "_state"
        else:
            owner, name = hosted_experiments, "_verified_row"
        read = getattr(owner, name)

        def finish_after_read(*args):
            value = read(*args)
            release.set()
            _wait_for_worker()
            return value

        with monkeypatch.context() as overlap:
            overlap.setattr(owner, name, finish_after_read)
            archive = request_api(key + "/export")
    finally:
        release.set()
        _wait_for_worker()
    assert archive["report"] == original
    assert archive["scenarios"] == [_sample({}, i) for i in range(sampled)]
    completed = request_api(key + "/export")
    assert completed["report"]["status"] == "completed"
    assert completed["report"]["generationExhausted"] == 1
    assert completed["report"]["generationRejections"] == 8
    assert len(completed["scenarios"]) == 3
    assert len(completed["report"]["results"]) == 2
