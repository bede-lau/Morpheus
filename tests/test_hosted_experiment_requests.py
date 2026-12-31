"""Durable acknowledgements for hosted experiment launches."""

import json
import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import test_hosted_experiment_lifecycle as lifecycle
import test_railway_gateway
from test_hosted_experiment_lifecycle import (
    OTHER,
    OWNER,
    _config,
    _trial,
    _wait_for_worker,
)

from pipeline import experiments, hosted_experiments

backend = test_railway_gateway.service
request_api = lifecycle.request_api
KEY = "ce01" * 8
LOOKUP = "/requests/" + KEY
PREFIX = hosted_experiments.PREFIX


def keyed(**changes):
    return {**_config(), "clientRequestId": KEY, **changes}


def test_lost_response_recovery_is_read_only_and_owner_bound(
    request_api, tmp_path, monkeypatch
):
    calls = []

    def evaluate(config, scenario, task, robot):
        assert "clientRequestId" not in config
        calls.append(scenario["index"])
        return _trial(config, scenario, task, robot)

    attempts = []

    def drop(status, result):
        attempts.append(status)
        raise BrokenPipeError

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    request_api(LOOKUP, status=404)
    assert not list(tmp_path.iterdir())
    body = keyed()
    try:
        hosted_experiments.dispatch(
            SimpleNamespace(_json=drop), tmp_path, OWNER, PREFIX, "POST", body, {}
        )
    finally:
        _wait_for_worker()
    assert attempts == [200]
    assert body == keyed()
    assert calls == [0, 1]
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    receipt = request_api(LOOKUP)
    assert set(receipt) == {"id", "status"} and receipt["status"] == "completed"
    request_api(LOOKUP, owner=OTHER, status=404)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
    archive = request_api("/" + receipt["id"] + "/export")
    assert archive["config"] == _config()
    assert KEY not in json.dumps(archive) and "clientRequestId" not in json.dumps(
        archive
    )
    assert request_api(body=dict(reversed(list(body.items())))) == receipt
    request_api(body=keyed(seed=99), status=409)
    assert calls == [0, 1]


def test_concurrent_launch_returns_one_running_campaign(request_api, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    ready = threading.Barrier(4, timeout=5)
    calls = []

    def evaluate(config, scenario, task, robot):
        calls.append(scenario["index"])
        started.set()
        assert release.wait(10)
        return _trial(config, scenario, task, robot)

    def submit(_):
        ready.wait()
        return request_api(body=keyed())

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies = list(pool.map(submit, range(4)))
        assert started.wait(5)
        assert all(reply == replies[0] for reply in replies)
        assert request_api(LOOKUP) == replies[0]
        assert replies[0]["status"] == "running"
        request_api(body=keyed(seed=99), status=409)
        assert calls == [0]
    finally:
        release.set()
        _wait_for_worker()
    assert calls == [0, 1]
    assert request_api(LOOKUP) == {"id": replies[0]["id"], "status": "completed"}


def test_lookup_and_retry_ignore_current_scene_and_collider(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    job = request_api(body=keyed())
    _wait_for_worker()
    expected = {"id": job["id"], "status": "completed"}
    for suffix, body, files in [
        (LOOKUP, None, {}),
        ("", keyed(), {"scene.json": {"damaged": True}}),
    ]:
        replies = []
        handler = SimpleNamespace(
            prepare_plan=lambda: pytest.fail("Unexpected collider preparation"),
            _json=lambda code, data, replies=replies: replies.append((code, data)),
        )
        hosted_experiments.dispatch(
            handler,
            tmp_path,
            OWNER,
            PREFIX + suffix,
            "GET" if suffix else "POST",
            body,
            files,
        )
        assert replies == [(200, expected)]


def test_recover_when_all_snapshot_and_export_slots_are_in_use(
    request_api, monkeypatch
):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    job = request_api(body=keyed())
    _wait_for_worker()
    monkeypatch.setattr(hosted_experiments, "REQUESTS", threading.BoundedSemaphore(0))
    receipt = {"id": job["id"], "status": "completed"}
    assert request_api(LOOKUP) == receipt
    assert request_api(body=keyed()) == receipt
    request_api(body=keyed(seed=99), status=409)
    request_api(body=keyed(clientRequestId="4" * 32), status=503)


def test_scope_retention_and_legacy_clients(request_api, tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "evaluate", _trial)
    monkeypatch.setattr(hosted_experiments, "MAX_PER_OWNER", 1)
    first = request_api(body=keyed())
    _wait_for_worker()
    other = request_api(body=keyed(seed=999), owner=OTHER)
    _wait_for_worker()
    assert first["id"] != other["id"]
    assert request_api(LOOKUP)["id"] == first["id"]
    next_job = request_api(body=keyed(clientRequestId="d" * 32))
    _wait_for_worker()
    assert next_job["id"] != first["id"]
    request_api(LOOKUP, status=404)
    assert request_api(LOOKUP, owner=OTHER)["id"] == other["id"]
    legacy = request_api(body=_config())
    _wait_for_worker()
    assert request_api("/" + legacy["id"])["status"] == "completed"
    request_api("/requests/" + legacy["id"], status=404)
    assert not (tmp_path / "experiments" / OWNER / first["id"]).exists()


@pytest.mark.parametrize(
    "key", [None, "", "A" * 32, "0" * 31, "0" * 33, "../x", 23, []]
)
def test_invalid_request_id_cannot_launch(request_api, tmp_path, key):
    request_api(body=keyed(clientRequestId=key), status=400)
    assert not list(tmp_path.rglob("state.json"))


def test_lookup_gateway_does_not_read_blob(backend, tmp_path, request_api, monkeypatch):
    gateway = test_railway_gateway
    gateway.enable(monkeypatch)
    monkeypatch.setenv("MORPHEUS_WORKER_ROOT", str(tmp_path))
    monkeypatch.setattr(experiments, "evaluate", _trial)
    monkeypatch.setattr(gateway.hosted.HostedHandler, "prepare_plan", lambda self: True)
    worker = {"HTTP_X_MORPHEUS_WORKER": "1"}
    code, _, job = gateway.call("experiments", body=keyed(), compressed=True, **worker)
    assert code == 200 and set(job) == {"id", "status"}
    _wait_for_worker()
    assert gateway.call("experiments", body=keyed(), **worker)[2]["id"] == job["id"]
    assert gateway.call("experiments", body=keyed(seed=43), **worker)[0] == 409
    assert not gateway.MemoryBlob.sessions
    monkeypatch.setattr(
        gateway.MemoryBlob, "load", lambda *args: pytest.fail("Unexpected Blob read")
    )
    for visitor, status in [(gateway.A, 200), (gateway.B, 404), (None, 401)]:
        code, _, result = gateway.call(
            "experiments" + LOOKUP, visitor=visitor, HTTP_X_MORPHEUS_WORKER="1"
        )
        assert code == status
        if code == 200:
            assert result == {"id": job["id"], "status": "completed"}


def _submit_from_process(root, barrier, sender):
    with sender, pytest.MonkeyPatch.context() as patch:
        submit = lifecycle._client(root, patch)
        evaluated = []

        def evaluate(cfg, scene, task, robot):
            evaluated.append(scene["index"])
            return _trial(cfg, scene, task, robot)

        patch.setattr(experiments, "evaluate", evaluate)
        barrier.wait(timeout=10)
        response = submit(body=keyed())
        _wait_for_worker()
        sender.send((response["id"], evaluated))


def test_two_processes_share_a_single_launch(request_api, tmp_path):
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    workers = []
    try:
        for _ in range(2):
            receiver, sender = context.Pipe(duplex=False)
            proc = context.Process(
                target=_submit_from_process, args=(tmp_path, barrier, sender)
            )
            proc.start()
            sender.close()
            workers.append((proc, receiver))
        assert all(receiver.poll(15) for _, receiver in workers)
        results = [receiver.recv() for _, receiver in workers]
    finally:
        for proc, receiver in workers:
            receiver.close()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
    assert {proc.exitcode for proc, _ in workers} == {0}
    assert len({ident for ident, _ in results}) == 1
    assert sorted(calls for _, calls in results) == [[], [0, 1]]
    assert request_api(LOOKUP) == {"id": results[0][0], "status": "completed"}
    assert len(list(tmp_path.rglob("config.json"))) == 1


def test_failed_launch_does_not_claim_key_or_mutate_serverless_storage(
    request_api, tmp_path, monkeypatch
):
    monkeypatch.setenv("VERCEL", "1")
    request_api(body=keyed(), status=503)
    assert not list(tmp_path.iterdir())
    monkeypatch.delenv("VERCEL")
    request_api(body=keyed(repetitions=1001), status=400)
    request_api(LOOKUP, status=404)
    request_api(LOOKUP, body={}, status=400)
    request_api("/preview", body=keyed(), status=400)
    request_api("/requests/" + "0" * 31, status=400)
    monkeypatch.setattr(experiments, "evaluate", _trial)
    receipt = request_api(body=keyed())
    _wait_for_worker()
    assert request_api(LOOKUP)["id"] == receipt["id"]
