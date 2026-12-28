"""The downloadable bridge must never expose the ordinary training server."""
import asyncio
import secrets
import socket

from aiohttp import ClientSession, web
import pytest

from pipeline.training import server, so101
from pipeline.training.connector import PRODUCTION, bridge


def test_untrusted_origin_rejected():
    with pytest.raises(ValueError):
        bridge(PRODUCTION + ".example.org", "invalid", 12345)


def test_private_arm_session(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "RUNS", tmp_path)
    monkeypatch.delenv("MORPHEUS_WORKERS", raising=False)
    monkeypatch.setenv("MORPHEUS_MODAL", "0")

    async def check():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            token = secrets.token_hex(32)
            runner = web.AppRunner(bridge(PRODUCTION, token, port))
            await runner.setup()
            try:
                await web.SockSite(runner, sock).start()
                base = f"http://127.0.0.1:{port}/api/training"
                headers = {"Origin": PRODUCTION, "Authorization": "Bearer " + token}
                async with ClientSession() as c:
                    preflight = await c.options(base, headers={"Origin": PRODUCTION,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "authorization,content-type"})
                    assert preflight.status == 204
                    assert preflight.headers["Access-Control-Allow-Origin"] == PRODUCTION
                    for h in ({}, {"Origin": PRODUCTION}, {**headers, "Origin": "https://example.org"},
                              {**headers, "Host": "example.org"}, {**headers, "Authorization": "Bearer x"}):
                        assert (await c.get(base + "/compute", headers=h)).status == 403
                    info = await c.get(base + "/compute", headers=headers)
                    assert info.status == 200 and not (await info.json())["modal"]
                    for suffix in ("/axis", "/discovery", "/asset/robot", "/" + "a"*24, "/" + "b"*24 + "/policy"):
                        assert (await c.get(base + suffix, headers=headers)).status == 403
                    task = {"robot": "so101", "task": so101.EXAMPLE}
                    for bad in ({"robot": "g1"}, {"room": "kitchen"}):
                        assert (await c.post(base, json={**task, **bad}, headers=headers)).status == 403
                    setup = {"device": "modal", "gpu": "L4"}
                    denied = await c.post(base, json={**task, "setup": setup}, headers=headers)
                    assert denied.status == 400 and "Confirm" in (await denied.json())["error"]
                    # Unsupported tasks reach the real job parser but do not need arm assets.
                    created = await c.post(base, json={**task, "task": "Wash the dishes"}, headers=headers)
                    assert created.status == 202
                    url = base + "/" + (await created.json())["id"]
                    assert (await c.get(url, headers={"Origin": PRODUCTION})).status == 403
                    for _ in range(100):
                        job = await (await c.get(url, headers=headers)).json()
                        if not job["active"]:
                            break
                        await asyncio.sleep(.02)
                    assert job["status"] == "refine"
                    assert (await c.get(url + "/policy", headers=headers)).status == 404
            finally:
                await runner.cleanup()
    asyncio.run(check())


def test_local_viewer_keeps_api_private(monkeypatch):
    from pipeline.training import connector

    fetched = []

    async def stub(origin, path):
        fetched.append((origin, path))
        return web.Response(text="public")

    monkeypatch.setattr(connector, "static_file", stub)
    with pytest.raises(ValueError):
        bridge("http://127.0.0.1:8294", "invalid", 23456, local_viewer=True)

    async def run():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            token = secrets.token_hex(32)
            local = f"http://127.0.0.1:{port}"
            runner = web.AppRunner(bridge(PRODUCTION, token, port, local_viewer=True))
            await runner.setup()
            try:
                await web.SockSite(runner, sock).start()
                async with ClientSession() as c:
                    for path in ["/?view=train", "/assets/index-X.js?ignored=1"]:
                        assert (await c.get(local + path)).status == 200
                    url = local + "/api/training/compute"
                    assert (await c.get(url)).status == 403
                    auth = {"Authorization": "Bearer " + token}
                    assert (await c.get(url, headers=auth)).status == 200
                    assert (await c.get(url, headers={**auth, "Origin": PRODUCTION})).status == 403
                    assert (await c.post(local + "/api/training", headers=auth, json={})).status == 403
                    for path in ["/api/health", "/assets/nested/file.js", "/assets/key.py", "/morpheus-connect.py"]:
                        assert (await c.get(local + path, headers=auth)).status == 403
                    assert fetched == [(PRODUCTION, "/"), (PRODUCTION, "/assets/index-X.js")]
            finally:
                await runner.cleanup()
    asyncio.run(run())
