"""Checks for archived campaigns, including the production HTTP response path."""

import hashlib
import json
from types import SimpleNamespace
from wsgiref.util import setup_testing_defaults

import pytest
import test_railway_gateway

from api import morpheus
from pipeline import experiments, hosted_experiments

backend = test_railway_gateway.service
OWNER = hashlib.sha256(test_railway_gateway.A.encode()).hexdigest()
JOB = "3" * 32


@pytest.fixture
def archive(tmp_path):
    folder = tmp_path / "experiments" / OWNER / JOB
    experiments.write(
        folder / "state.json", {"id": JOB, "status": "completed", "total": 80}
    )
    experiments.write(folder / "config.json", {"source": {"name": "café"}})
    for i in range(80):
        experiments.write(
            folder / f"scenario-{i:04}.json", {"index": i, "payload": "a" * 60_000}
        )
    return folder


def test_large_export_round_trip(archive, backend, tmp_path, monkeypatch):
    test_railway_gateway.enable(monkeypatch)
    monkeypatch.setenv("MORPHEUS_WORKER_ROOT", str(tmp_path))
    env = {}
    setup_testing_defaults(env)
    env.update(
        PATH_INFO=f"/api/experiments/{JOB}/export",
        HTTP_X_MORPHEUS_VISITOR=test_railway_gateway.A,
        HTTP_X_MORPHEUS_WORKER="1",
    )
    responses = []
    chunks = list(
        morpheus.app(
            env, lambda status, headers: responses.append((status, dict(headers)))
        )
    )
    ((status, headers),) = responses
    assert status == "200 OK"
    assert headers["Content-Type"] == "application/json"
    assert "Content-Length" not in headers and headers["Cache-Control"] == "no-store"
    assert len(chunks) > 1 and max(map(len, chunks)) <= 256_000
    data = json.loads(b"".join(chunks))
    assert data["config"] == {"source": {"name": "café"}}
    assert data["report"]["id"] == JOB
    assert len(data["scenarios"]) == 80
    for i, scenario in enumerate(data["scenarios"]):
        assert scenario == json.loads((archive / f"scenario-{i:04}.json").read_bytes())


def test_export_does_not_build_a_list_of_decoded_scenarios(
    archive, tmp_path, monkeypatch
):
    live = peak = 0
    original = json.loads

    class Scenario(dict):
        def __del__(self):
            nonlocal live
            live -= 1

    def track(raw, *args, **kwargs):
        nonlocal live, peak
        decoded = original(raw, *args, **kwargs)
        if isinstance(decoded, dict) and "index" in decoded:
            live += 1
            peak = max(peak, live)
            return Scenario(decoded)
        return decoded

    monkeypatch.setattr(json, "loads", track)
    codes = []
    handler = SimpleNamespace(
        _send=lambda code, data, mime: codes.append(code),
        _json=lambda code, data: codes.append(code),
    )
    hosted_experiments.dispatch(
        handler, tmp_path, OWNER, f"/api/experiments/{JOB}/export", "GET", None, {}
    )
    assert codes == [200]
    assert peak <= 2


@pytest.mark.parametrize("invalid", [b'{"index": 79', b'{"index": NaN}', b"[]"])
def test_invalid_last_record_never_starts_a_successful_download(
    archive, tmp_path, invalid
):
    (archive / "scenario-0079.json").write_bytes(invalid)
    replies = []
    handler = SimpleNamespace(
        _json=lambda code, data: replies.append(code),
        _send=lambda code, data, mime: replies.append(code),
    )
    hosted_experiments.dispatch(
        handler, tmp_path, OWNER, f"/api/experiments/{JOB}/export", "GET", None, {}
    )
    assert replies == [400]
