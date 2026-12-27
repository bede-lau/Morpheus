"""Local protocol, policy and HTTP checks. Never submit a paid job."""
import asyncio
import json
import os
import sys
import time

import pytest
from hypothesis import given, strategies as st

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
from aiohttp.test_utils import TestClient, TestServer

from pipeline.training import compute, server, so101, so101_ppo as ppo
from pipeline.training.prepare import ASSETS

native = pytest.mark.skipif(not (ASSETS / "so101/so101.xml").exists(), reason="prepare --so101")


def test_cpu_and_paid_gates(monkeypatch):
    monkeypatch.delenv("MORPHEUS_WORKERS", raising=False)
    monkeypatch.delenv("MORPHEUS_MODAL", raising=False)
    assert compute.options() == {"device": "cpu", "sensor": "state"}
    for opt in [{"device": "modal", "gpu": "L4", "consent": True}, {"device": "worker:nope"},
                {"device": "cpu", "image": "private"}, {"sensor": "invalid"}, "cuda"]:
        with pytest.raises(ValueError):
            compute.options(opt)
    monkeypatch.setattr(compute, "choices", lambda: dict(modal=True, cuda=True))
    for gpu in compute.GPUS:
        cfg = dict(device="modal", gpu=gpu, sensor="camera")
        with pytest.raises(ValueError, match="Confirm"):
            compute.options({**cfg, "consent": 1})
        assert compute.options({**cfg, "consent": True})["gpu"] == gpu
    with pytest.raises(ValueError):
        compute.options(dict(device="modal", gpu="anything", consent=True))


@given(st.text(max_size=24).filter(lambda s: s not in ("cpu","modal","cuda")))
def test_no_client_commands(name):
    with pytest.raises(ValueError):
        compute.options(dict(device=name, consent=True))


def test_weight_roundtrip():
    original = ppo.network()
    payload = json.loads(json.dumps(compute.policy(original, "camera")))
    restored = compute.weights(payload, "camera")
    assert all(torch.equal(v, restored[k]) for k, v in original.state_dict().items())
    with pytest.raises(ValueError):
        compute.weights(payload, "state")
    for value in [float("nan"), float("inf"), 1e25, "value", [], None]:
        payload["weights"]["0.weight"][0][0] = value
        with pytest.raises(ValueError):
            compute.weights(payload, "camera")


@pytest.mark.parametrize("line", ['{"error":"stopped"}', 'malformed', '[]', '0'*524290])
def test_bad_worker(line):
    code = "print('0'*524290)" if len(line)>500 else f"print({line!r})"
    with pytest.raises(ValueError):
        list(compute.stream([sys.executable, "-c", code], {}, lambda: None))


def test_cancel_while_worker_never_reads():
    start = time.monotonic()
    def check():
        if time.monotonic()-start > .25:
            raise server.Cancelled()
    with pytest.raises(server.Cancelled):
        list(compute.stream([sys.executable, "-c", "import time; time.sleep(60)"],
                            {"bytes":"."*260000}, check))
    assert time.monotonic() - start < 8


@native
def test_remote_predictions_are_independently_verified(tmp_path, monkeypatch):
    # A scripted worker lies about success but returns a zero actor.
    script = """
import sys,json
job=json.loads(sys.stdin.readline())
assert 'notes' not in job['initial']
for i in (0,1):
    point=dict(update=i,episodes=i*48,trials=8,lifted=8,placed=8,reward=None if i==0 else 3)
    clip=dict(update=i,frames=[[0.]*14],bowl=[.10,.115],placed=True)
    print(json.dumps(dict(clip=clip,point=point)))
print(json.dumps(dict(policy=job['initial'],best=1,placed=24,qualified=True)))
"""
    profile=tmp_path/"workers.json"
    profile.write_text(json.dumps({"lab": [sys.executable, "-c", script]}))
    monkeypatch.setenv("MORPHEUS_WORKERS", str(profile))
    actor = ppo.network()
    for param in actor.parameters():
        param.data.zero_()
    data = dict(compute.policy(actor, "state"), notes="private")
    events = []
    _, _, _, rows = compute.train(lambda pt, _:events.append(pt["update"]), lambda: None,
        dict(device="worker:lab", consent=True), initial=data, updates=1)
    assert events == [0,1] and len(rows)==24
    assert sum(r["placed"] for r in rows) < 20
    assert {r["seed"] for r in rows} == set(ppo.HOLDOUT)


@native
def test_http_axis_and_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    monkeypatch.delenv("MORPHEUS_MENAGERIE", raising=False)
    monkeypatch.setenv("MORPHEUS_MODAL","0")
    async def test():
        async with TestClient(TestServer(server.app())) as client:
            prefix="/api/training"
            assert not (await (await client.get(prefix+"/compute")).json())["modal"]
            assert (await client.post(prefix+"/axis",json=dict(model="../x"))).status == 400
            axis=await (await client.post(prefix+"/axis",json=dict(model="so101"))).json()
            assert axis["models"][0]["status"] == "verified"
            initial = compute.policy(ppo.network(), "state")
            data = dict(robot="so101", task=so101.EXAMPLE, initial=initial)
            assert (await client.post(prefix, json={**data, "initial": "not weights"})).status == 400
            assert (await client.post(prefix, json={**data, "setup":{"device":"modal"}})).status == 400
            # Use a one-iteration job to keep this endpoint test light.
            real = compute.train
            monkeypatch.setattr(compute,"train",lambda *a,**k:real(*a, **k, updates=1))
            j=await (await client.post(prefix, json=data)).json()
            path=prefix+"/"+j["id"]
            for _ in range(300):
                if not j["active"]:
                    break
                await asyncio.sleep(.05)
                j=await (await client.get(path)).json()
            assert not j["active"] and j["arm"]["imported"] and len(j["results"])==24
            policy=await client.get(path+"/policy")
            assert policy.status==200 and "attachment" in policy.headers["Content-Disposition"]
            assert compute.weights(await policy.json(),"state")
            assert j["arm"]["policyAvailable"] and server.archived(j["id"])["arm"]["policyAvailable"]
            (tmp_path / j["id"] / "policy.json").unlink()
            assert not server.archived(j["id"])["arm"]["policyAvailable"]
            assert not (await (await client.get(path)).json())["arm"]["policyAvailable"]
            assert (await client.get(path + "/policy")).status == 404
    asyncio.run(test())


@native
def test_remote_asset_manifest_is_bound_to_original_xml(tmp_path):
    from pipeline.training.prepare import arm_dependencies
    xml=ASSETS / "so101/so101.xml"
    files=arm_dependencies(xml)
    assert "LICENSE" in files and len(files)>1
    assert all((xml.parent/f).is_file() for f in files)
    fake=tmp_path/"arm.xml"
    fake.write_bytes(xml.read_bytes()+b" ")
    with pytest.raises(ValueError,match="checksum"):
        arm_dependencies(fake)


@pytest.mark.skipif(os.name != "posix", reason="POSIX worker process group")
def test_cancelling_wrapper_disposes_child_with_inherited_output(tmp_path):
    ready = tmp_path / "ready"
    child = """import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).touch()
time.sleep(12)
"""
    wrapper = """import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', *sys.argv[1:]])
time.sleep(12)
"""
    def check():
        if ready.exists():
            raise server.Cancelled()
    start = time.monotonic()
    with pytest.raises(server.Cancelled):
        list(compute.stream([sys.executable, "-c", wrapper, child, str(ready)], {}, check))
    assert time.monotonic() - start < 8


@pytest.mark.parametrize("camera", [None, {}, {"readings": [{}]},
                                   {"readings": [], "snapshots": [{}]},
                                   {"readings": [{"pickupPixels": {}, "rimPixels": 1}]}])
def test_reject_malformed_camera_before_forwarding(camera):
    point = dict(update=0, episodes=0, placed=0, lifted=0, trials=len(ppo.PROBES))
    clip = dict(update=0, frames=[[0]*14], bowl=[0, 0], placed=False)
    compute.validate_preview(point, {**clip, "camera": {"readings": [], "snapshots": []}}, 0)
    with pytest.raises(ValueError, match="camera"):
        compute.validate_preview(point, {**clip, "camera": camera}, 0)
