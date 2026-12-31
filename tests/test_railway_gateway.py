"""Exercise the production WSGI gateway against a real HTTP Railway handler."""
import gzip
from http.client import HTTPConnection
import io
import json
import threading
from wsgiref.util import setup_testing_defaults
import zipfile

import pytest

from api import morpheus
from pipeline import experiments, gateway, hosted, railway_proxy, room_mesh
from pipeline.visitor_blob import SnapshotConflict
from test_vercel_adapter import MemoryBlob


A, B = "a" * 64, "b" * 64
REVISION = "e" * 40


@pytest.fixture
def service(monkeypatch):
    MemoryBlob.sessions.clear()
    monkeypatch.setattr(morpheus, "VisitorBlob", MemoryBlob)
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", REVISION)
    monkeypatch.setenv("MORPHEUS_GATEWAY_KEY", "test-secret")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MORPHEUS_RAILWAY_HOST", raising=False)
    observed = []

    class Backend(hosted.HostedHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                observed.append((self.path, dict(self.headers)))
            return parsed

        def visitor_path(self, digest):
            raise AssertionError("Gateway used the direct Railway visitor store")

    with hosted.ThreadingHTTPServer(("127.0.0.1", 0), Backend) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        monkeypatch.setattr(railway_proxy, "connect", lambda host: HTTPConnection(*server.server_address, timeout=25))
        try:
            yield observed
        finally:
            server.shutdown()
            thread.join()


def call(path, visitor=A, body=None, compressed=False, method=None, **headers):
    env = {}
    setup_testing_defaults(env)
    env.update(HTTP_HOST="app.example", HTTP_ORIGIN="https://app.example", PATH_INFO="/api/morpheus",
               QUERY_STRING=f"__morpheus_route={path}", REQUEST_METHOD=method or ("POST" if body is not None else "GET"))
    if visitor:
        env["HTTP_X_MORPHEUS_VISITOR"] = visitor
    if body is not None:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        if compressed:
            env["HTTP_X_MORPHEUS_BODY_ENCODING"] = "gzip"
            raw = gzip.compress(raw)
        env.update(CONTENT_TYPE="application/json", CONTENT_LENGTH=str(len(raw)))
        env["wsgi.input"] = io.BytesIO(raw)
    env.update(headers)
    result = []
    raw = b"".join(morpheus.app(env, lambda code, h: result.extend([int(code[:3]), dict(h)])))
    return (*result, json.loads(raw) if raw and result[1]["Content-Type"].startswith("application/json") else raw)


def enable(monkeypatch):
    monkeypatch.setenv("MORPHEUS_RAILWAY_HOST", "test.up.railway.app")


def test_experiment_preview_uses_the_local_visitor_scene(service, monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    # Clean checkouts lack the optional build-time collider. Never download it here.
    monkeypatch.setattr(hosted, "prepare_collider", lambda: None)
    scene = call("objects/scene")[2]
    scene["baseRevision"] = scene["revision"]
    scene["source"]["fileName"] = "experiment.spz"
    saved = call("objects/scene", body=scene)[2]
    enable(monkeypatch)
    assert call("experiments/defaults", visitor=None)[0] == 401
    status, _, config = call("experiments/defaults")
    assert status == 200 and config["source"] == saved
    assert call("experiments/defaults", B)[2]["source"] != saved
    for surface in config["surfaces"]:
        surface["reviewed"] = True
    status, _, error = call("experiments/preview", B, body=config, compressed=True)
    assert status == 400 and "Saved object scene changed" in error["error"]
    if room_mesh.GLB.is_file():
        status, _, preview = call("experiments/preview", body=config, compressed=True)
        assert status == 200 and preview["config"]["source"] == saved
    assert not service
    assert [tag for _, tag in MemoryBlob.sessions.values()] == [1]


@pytest.mark.parametrize("vercel", [True, False])
def test_function_refuses_background_experiments_with_gateway_enabled(service, monkeypatch, vercel):
    if vercel:
        monkeypatch.setenv("VERCEL", "1")
    else:
        monkeypatch.delenv("VERCEL", raising=False)
        monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    enable(monkeypatch)
    run = "experiments/" + "a" * 32
    for route in ("experiments", f"{run}/resume", f"{run}/cancel"):
        status, _, result = call(route, body={})
        assert status == 503 and result["error"] == experiments.SERVERLESS_ERROR
    assert call(run)[0] == 404
    assert not service and not MemoryBlob.sessions


def test_legacy_snapshot_survives_switch_and_round_trip(service, monkeypatch):
    scene = call("objects/scene")[2]
    scene.update(baseRevision=scene["revision"])
    scene["source"]["fileName"] = "preserved.spz"
    original = call("objects/scene", body=scene)[2]
    plan = dict(task="Counter reach", robot="g1")
    replay = call("tasks/plan", body=plan)[2]["results"]["g1"]
    enable(monkeypatch)
    status, headers, loaded = call("objects/scene", HTTP_COOKIE="session=private", HTTP_AUTHORIZATION="do-not-forward")
    assert status == 200 and loaded == original and headers["X-Morpheus-Revision"] == REVISION
    assert headers["X-Morpheus-Backend"] == "railway" and headers["Cache-Control"] == "no-store"
    assert call("environments/kitchen/replays/g1")[2] == replay
    assert call("objects/scene", B)[2] != original
    assert call("environments/kitchen/replays/g1", B)[2] != replay
    scene.update(baseRevision=original["revision"])
    scene["source"]["fileName"] = "after.spz"
    status, _, updated = call("objects/scene", body=json.dumps(scene).encode()+b" "*1_100_000, compressed=True)
    assert status == 200 and updated["revision"] == original["revision"] + 1
    assert call("objects/scene", body=scene)[0] == 400
    assert call("objects/scene")[2] == updated
    assert call("environments/kitchen/replays/g1")[2] == replay
    for path, sent in service:
        assert path == gateway.ENDPOINT and sent["Authorization"] == "Bearer test-secret"
        assert "X-Morpheus-Visitor" not in sent and "Cookie" not in sent
    monkeypatch.delenv("MORPHEUS_RAILWAY_HOST")
    assert call("objects/scene")[2] == updated
    assert call("environments/kitchen/replays/g1")[2] == replay


def test_private_plan_and_conflicting_write(service, monkeypatch):
    enable(monkeypatch)
    status, _, plan = call("tasks/plan", body={"task": "Go to the sink", "robot": "stretch"}, compressed=True)
    assert status == 200
    replay = plan["results"]["stretch"]
    assert call("tasks/go-to-the-sink/stretch")[2] == replay
    assert call("tasks/go-to-the-sink/stretch", B)[0] == 404
    assert call("environments/kitchen/replays/stretch")[2] == replay
    assert any(row["slug"] == plan["slug"] for row in call("tasks")[2]["tasks"])
    def conflict(*args):
        raise SnapshotConflict()
    monkeypatch.setattr(MemoryBlob, "save", conflict)
    assert call("tasks/plan", body={"task": "Counter reach", "robot": "stretch"})[0] == 409
    assert call("environments/kitchen/replays/stretch")[2] == replay


def test_read_routes_compression_and_binary(service, monkeypatch):
    enable(monkeypatch)
    assert call("health")[2]["status"] == "ready"
    assert call("health", method="HEAD")[2] == b""
    assert call("health", method="OPTIONS")[0] == 204
    assert call("tasks", None)[0] == 401
    assert call("tasks", HTTP_ORIGIN="https://wrong.example")[0] == 403
    assert call("tasks", body=b"bad", HTTP_X_MORPHEUS_BODY_ENCODING="gzip")[0] == 400
    assert call("objects/scene", body=b"x"*12_000_001, compressed=True)[0] == 400
    assert call("tasks/plan", body=b"bad", compressed=True)[0] == 400
    assert call("objects/assets/kitchenware_cup_a01/model.glb")[2][:4] == b"glTF"
    scene = call("environments/kitchen")[2]["scene"]
    raw = json.dumps(scene).encode() + b" " * 1_100_000
    status, headers, package = call("export", body=raw, compressed=True)
    assert status == 200 and "attachment" in headers["Content-Disposition"]
    assert zipfile.is_zipfile(io.BytesIO(package))
    assert service[-1][0] == gateway.ENDPOINT and service[-1][1]["Content-Type"] == "application/gzip"
    assert call("validate", body=raw, compressed=True)[2]["status"] == "passed"
    assert call("objects/status")[0] == 200
    assert not MemoryBlob.sessions


def test_unavailable_backend_does_not_fall_back_or_save(service, monkeypatch):
    enable(monkeypatch)
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA")
    assert call("tasks/plan", body={"task": "Counter reach", "robot": "g1"})[0] == 503
    assert not MemoryBlob.sessions
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", REVISION)
    connection = railway_proxy.connect("test")
    connection.request("POST", gateway.ENDPOINT, b"{}")
    assert connection.getresponse().status == 403
    connection.close()


def test_compressed_request_stops_at_wire_length(service, monkeypatch):
    enable(monkeypatch)
    wire = gzip.compress(b'{"task":"Counter reach","robot":"g1"}')
    status, _, result = call("tasks/plan", body=wire + b"next request",
                             HTTP_X_MORPHEUS_BODY_ENCODING="gzip", CONTENT_LENGTH=str(len(wire)))
    assert status == 200 and result["slug"] == "counter-reach"
    assert call("tasks/plan", body=wire, HTTP_X_MORPHEUS_BODY_ENCODING="gzip",
                CONTENT_LENGTH=str(len(wire) + 1))[0] == 400


@pytest.mark.parametrize("host", ["http://example.org", "example.org", "untrusted.up.railway.app/path"])
def test_host_is_not_a_url(host):
    with pytest.raises(ValueError):
        railway_proxy.connect(host)

def test_large_binary_response_is_streamed(service, monkeypatch):
    enable(monkeypatch)
    def binary(self):
        self._send(200, b"x" * 4_100_000, "application/zip")
    monkeypatch.setattr(hosted.HostedHandler, "do_GET", binary)
    env = {}
    setup_testing_defaults(env)
    env["PATH_INFO"] = "/api/export"
    statuses = []
    parts = list(morpheus.app(env, lambda status, headers: statuses.append((status, dict(headers)))))
    assert len(parts) > 1 and all(len(chunk) <= 256_000 for chunk in parts)
    assert sum(map(len, parts)) == 4_100_000
    assert statuses[0][0] == "200 OK" and "Content-Length" not in statuses[0][1]


def test_custom_instruction_keeps_language_planning_on_vercel(service, monkeypatch):
    enable(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "only-on-vercel")
    planner = railway_proxy.task_planner
    monkeypatch.setattr(planner, "decisions_feasibility", lambda *args: {})
    def custom(task, landmarks):
        return planner.rules_plan("Go to the sink", landmarks), "openai", "mock-model"
    monkeypatch.setattr(planner, "plan_steps", custom)
    status, _, plan = call("tasks/plan", body={"task": "Visit the basin", "robot": "stretch"})
    assert status == 200
    assert plan["results"]["stretch"]["replay"]["verdict"]["model"] == "mock-model"
    assert all("only-on-vercel" not in str(headers) for _, headers in service)
