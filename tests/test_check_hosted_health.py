"""Exercise the release smoke check without network access."""

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check-hosted-health.py"
spec = importlib.util.spec_from_file_location("check_hosted_health", SCRIPT)
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)
SHA = "abcdef12" * 5
ARGS = ["--expected-sha", SHA]


class FakeConnection:
    def __init__(self):
        self.status = 200
        self.headers = {"X-Morpheus-Revision": SHA}
        self.body = b'{"status":"ready"}'
        self.closed = False
        self.requests = []

    def request(self, method, path):
        self.requests.append((method, path))

    def getresponse(self):
        if self.status is None:
            raise TimeoutError()
        return self

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read(self, limit):
        return self.body[:limit]

    def close(self):
        self.closed = True


@pytest.fixture
def endpoints():
    railway, vercel = FakeConnection(), FakeConnection()
    vercel.headers["X-Morpheus-Backend"] = "railway"

    def connect(host, *, timeout):
        assert 0 < timeout <= 10
        return {
            "morpheus-production-0cbad816.up.railway.app": railway,
            "morpheus-swart.vercel.app": vercel,
        }[host]

    return railway, vercel, connect


def test_only_documented_endpoints_are_checked(endpoints, capsys):
    railway, vercel, connect = endpoints
    assert health.main(ARGS, connect=connect) == 0
    for server in (railway, vercel):
        assert server.requests == [("GET", "/api/health")]
        assert server.closed
    assert capsys.readouterr().out.count(SHA) == 2


@pytest.mark.parametrize("args", [[], ["--expected-sha", "abc1234"], ["--expected-sha", "g" * 40]])
def test_invalid_release_stops_before_any_requests(args, endpoints):
    railway, vercel, connect = endpoints
    with pytest.raises(SystemExit) as exc:
        health.main(args, connect=connect)
    assert exc.value.code == 2
    assert not railway.requests and not vercel.requests


@pytest.mark.parametrize("index", [0, 1])
def test_revision_must_match_at_each_endpoint(index, endpoints, capsys):
    endpoints[index].headers["X-Morpheus-Revision"] = "b" * 40
    assert health.main(ARGS, connect=endpoints[2]) == 1
    assert f"expected {SHA}" in capsys.readouterr().err


@pytest.mark.parametrize(("status", "body", "error"), [
    (None, b"", "timed out"),
    (302, b"", "HTTP 302"),
    (503, b"", "HTTP 503"),
    (200, b"not JSON", "invalid health JSON"),
    (200, b'{"status":"schema_only"}', "not ready"),
])
def test_failure_still_checks_other_endpoint(endpoints, capsys, status, body, error):
    railway, vercel, connect = endpoints
    railway.status, railway.body = status, body
    assert health.main(ARGS, connect=connect) == 1
    assert railway.closed and vercel.closed
    assert railway.requests == vercel.requests == [("GET", "/api/health")]
    assert error in capsys.readouterr().err


def test_vercel_must_report_railway_backend(endpoints, capsys):
    _, vercel, connect = endpoints
    del vercel.headers["X-Morpheus-Backend"]
    assert health.main(ARGS, connect=connect) == 1
    assert "X-Morpheus-Backend" in capsys.readouterr().err
