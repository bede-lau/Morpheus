"""Exercise visitor and worker boundaries over the real WSGI → HTTP transport."""
from hashlib import sha256
from types import SimpleNamespace

import pytest
import test_railway_gateway
from test_railway_gateway import A, B, MemoryBlob, call, enable

import pipeline
from pipeline import gateway, railway_proxy, worker_routes

backend_service = test_railway_gateway.service
WORKER = {"HTTP_X_MORPHEUS_WORKER": "1"}


def test_gateway_bounds_export_reads_and_rejects_short_download():
    data = b"x" * 2_100_000
    reads = []

    def archive(size):
        chunks = iter(data[i:i+size] for i in range(0, len(data), size))
        return SimpleNamespace(
            getheader=lambda _: str(len(data)),
            read=lambda n: reads.append(n) or next(chunks, b""),
        )

    body = railway_proxy._experiment_download(archive(120_000))
    try:
        assert set(reads) == {railway_proxy.EXPORT_CHUNK}
        assert b"".join(body) == data
    finally:
        body.close()
    assert body.filelike.closed

    truncated = archive(120_000)
    truncated.read(120_000)
    with pytest.raises(ValueError, match="Incomplete experiment export"):
        railway_proxy._experiment_download(truncated)


def test_without_railway_the_adapter_disables_workers(backend_service):
    assert call("workers/status")[2] == {"experiments": False, "discovery": False}
    assert call("experiments", body={}, **WORKER)[0] == 503
    assert call("training/discovery", body={})[0] == 503
    assert not MemoryBlob.sessions
    assert not backend_service


@pytest.fixture
def mount(backend_service, monkeypatch, tmp_path):
    enable(monkeypatch)
    monkeypatch.delenv("RAILWAY_VOLUME_MOUNT_PATH", raising=False)
    monkeypatch.setenv("MORPHEUS_WORKER_ROOT", str(tmp_path))
    return tmp_path


def test_no_volume_never_starts_an_ephemeral_job(mount, monkeypatch):
    monkeypatch.setenv("MORPHEUS_WORKER_ROOT", str(mount / "missing"))
    assert call("workers/status")[2] == {"experiments": False, "discovery": False}
    assert call("experiments", body={}, **WORKER)[0] == 503
    assert call("training/discovery", body={})[0] == 503
    assert not list(mount.iterdir())


def test_worker_is_bound_to_visitor_and_forwards_only_the_requested_scene(mount, backend_service, monkeypatch):
    events = []

    def dispatch(handler, root, owner, path, method, body, files):
        events.append((root, owner, path, method, body, files))
        handler._json(200, {"ok": True})

    monkeypatch.setattr(pipeline, "hosted_experiments", SimpleNamespace(dispatch=dispatch), raising=False)
    digest = sha256(A.encode()).hexdigest()
    saved = {"scene.json": {"version": 1}, "replays/g1.json": {"private": True}}
    MemoryBlob.sessions[digest] = saved, 10
    assert call("experiments", visitor=None, body={}, **WORKER)[0] == 401
    assert call("experiments", HTTP_ORIGIN="https://unrelated.invalid", body={}, **WORKER)[0] == 403
    assert call("experiments/preview", body={"seed": 42}, compressed=True, **WORKER)[0] == 200
    assert events == [(mount, digest, "/api/experiments/preview", "POST", {"seed": 42},
                       {"scene.json": {"version": 1}})]
    assert call("experiments/defaults", visitor=B, **WORKER)[0] == 200
    assert events[-1][1] == sha256(B.encode()).hexdigest() and not events[-1][-1]
    assert call("experiments/" + "c" * 32 + "/export", **WORKER)[0] == 200
    assert not events[-1][-1]
    assert MemoryBlob.sessions == {digest: (saved, 10)}
    assert all(path == gateway.ENDPOINT and "X-Morpheus-Visitor" not in h for path, h in backend_service)


def test_discovery_query_control_and_ownership(mount, monkeypatch):
    events = []

    def request(root, owner, path, method, body, query):
        events.append((root, owner, path, method, body, query))
        return 200, {"ok": True}

    monkeypatch.setattr(pipeline, "hosted_discovery", SimpleNamespace(ready=lambda: True, request=request), raising=False)
    assert call("workers/status")[2] == {"experiments": True, "discovery": True}
    route = "training/discovery"
    assert call(route + "/examples&room=sequence-demo&owner=not-used")[0] == 200
    assert events[-1][-1] == {"room": "sequence-demo"}
    ident = "1" * 24
    assert call(route + "/" + ident + "&have_replay=1")[0] == 200
    assert events[-1][-1] == {"have_replay": "1"}
    assert call(route + "/" + ident + "/cancel", method="POST")[0] == 200
    assert events[-1][3:] == ("POST", {}, {})
    assert all(event[:2] == (mount, sha256(A.encode()).hexdigest()) for event in events)
    assert not MemoryBlob.sessions


def test_relative_volume_is_never_used(monkeypatch):
    monkeypatch.setenv("MORPHEUS_WORKER_ROOT", ".")
    assert worker_routes.storage() is None
