"""Probe the configured readiness path without a visitor or a model download."""
import json
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import pytest

from pipeline import hosted


@pytest.mark.parametrize("revision", ["e" * 40, "", "invalid\r\nInjected: true"])
def test_railway_probe(monkeypatch, revision):
    config = json.loads((Path(__file__).parents[1] / "railway.json").read_text())
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", revision)
    with hosted.ThreadingHTTPServer(("127.0.0.1", 0), hosted.HostedHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}" + config["deploy"]["healthcheckPath"]
            with urlopen(url, timeout=10) as response:
                assert response.status == 200
                assert json.load(response)["engine"] == "MuJoCo"
                assert response.headers.get("X-Morpheus-Revision") == ("e" * 40 if revision == "e" * 40 else None)
                assert "Injected" not in response.headers
        finally:
            server.shutdown()
            thread.join()
