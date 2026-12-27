"""Exercise the real inbox, stdio client, MuJoCo and downloads in disposable storage."""

import asyncio
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import zipfile
from pathlib import Path

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .store import ROOT, SAMPLE
from .test_capture import make_ply


async def smoke(home):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    inbox = home / "drop"
    env = {
        **os.environ,
        "MORPHEUS_CAPTURE_PORT": str(port),
        "MORPHEUS_CAPTURE_HOME": str(home / "library"),
        "MORPHEUS_INBOX": str(inbox),
    }
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "extensions.capture.server", env=env, cwd=ROOT
    )
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False) as web:
            for _ in range(100):
                try:
                    if (await web.get("/api")).is_success:
                        break
                except httpx.ConnectError:
                    await asyncio.sleep(0.15)
            assert (
                await web.get("/api", headers={"Origin": "https://other.example"})
            ).status_code == 403
            assert (await web.post("/api/sample", content="{}")).status_code == 415
            args = StdioServerParameters(
                command=sys.executable, args=["-m", "extensions.capture.bridge"], env=env, cwd=ROOT
            )
            async with stdio_client(args) as (r, w), ClientSession(r, w) as mcp:
                await mcp.initialize()
                print("Tools", [t.name for t in (await mcp.list_tools()).tools])

                async def call(tool, **kwargs):
                    response = await mcp.call_tool(tool, kwargs)
                    assert not response.isError, response.content
                    return response.structuredContent or json.loads(response.content[0].text)

                path = inbox / "kitchen.spz"
                path.write_bytes(SAMPLE.read_bytes()[:64])
                await asyncio.sleep(2.4)
                assert not (await call("list_captures"))["scans"]
                shutil.copyfile(SAMPLE, path)
                for _ in range(120):
                    status = await call("list_captures")
                    if status["scans"]:
                        break
                    await asyncio.sleep(1)
                print("Watcher", status)
                key = status["scans"][0]["id"]
                assert (await call("import_scan", name=path.name))["id"] == key
                scan = (await call("inspect_scan", id=key))["scene"]
                assert not scan["source"]["reviewed"]
                width = scan["objects"][0]["size"][0]
                size = scan["objects"][1]["size"]
                size[1] += 0.01
                rev = await call(
                    "confirm_measurements",
                    id=key,
                    revision=scan["revision"],
                    width=width,
                    edits={scan["objects"][1]["id"]: {"size": size}},
                    reviewed=True,
                )
                review = (await call("inspect_scan", id=key))["scene"]
                assert review["objects"][1]["size"] == size
                run = await call("train_go2", id=key, revision=rev["revision"], target="surface1")
                print("Physics", run)
                assert all(t["passed"] for t in run["trials"])
                assert len((await web.get("/api/" + key + "/actor.pt")).content) > 1000
                data = await web.get("/api/" + key + "/bundle.zip")
                with zipfile.ZipFile(io.BytesIO(data.content)) as archive:
                    assert json.loads(archive.read("scene.json"))["revision"] == rev["revision"]
                await call(
                    "confirm_measurements",
                    id=key,
                    revision=rev["revision"],
                    width=width,
                    edits={},
                    reviewed=True,
                )
                assert (await web.get("/api/" + key + "/actor.pt")).status_code == 404
                print("Stale policy hidden")
                make_ply(inbox / "desk.ply")
                desk = await call("import_scan", name="desk.ply")
                print("Gaussian PLY", desk)
                assert desk["id"] != key
                key = (await web.post("/api/desk", json={})).raise_for_status().json()["id"]
                scan = (await call("inspect_scan", id=key))["scene"]
                job = await call(
                    "train_so101",
                    id=key,
                    revision=scan["revision"],
                    target="desk2",
                    bowl="desk1",
                    mass=35,
                    instruction="Pick it up and place it in a bowl.",
                )
                assert (await call("so101_progress", id=key))["job"] == job["job"]
                await call("stop_so101", id=key, job=job["job"])
                for _ in range(100):
                    status = await call("so101_progress", id=key)
                    if status["status"] != "training":
                        break
                    await asyncio.sleep(0.2)
                assert status["status"] == "cancelled", status["status"]
                assert (await web.get("/api/" + key + "/so101.pt")).status_code == 404
                print("SO-101 job cancelled and checkpoint hidden")
    finally:
        process.terminate()
        await process.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(smoke(Path(tmp)))
