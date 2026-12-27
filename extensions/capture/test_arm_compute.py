"""Exercise cloud opt-in and worker cleanup using only disposable local jobs."""
import asyncio
import json
import os
import sys

import pytest

from pipeline.training import compute, so101_ppo
from pipeline.training.prepare import ASSETS

from . import arm_jobs, store
from .arm import EXAMPLE


@pytest.fixture
def desk(tmp_path, monkeypatch):
    key = "1" * 24
    folder = tmp_path / key
    folder.mkdir()
    monkeypatch.setattr(store, "HOME", tmp_path)
    monkeypatch.delenv("MORPHEUS_MODAL", raising=False)
    monkeypatch.delenv("MORPHEUS_WORKERS", raising=False)
    store.save(folder / "raw.json", dict(
        source=dict(reviewed=True, scaleConfirmed=True, desk=True),
        revision="test",
        objects=[
            dict(size=[.8, .6, .02]),
            dict(id="private-target", label="Desk toy", position=[.013, .018, .018], size=[.036] * 3),
            dict(id="private-bowl", label="Bowl", position=[-.1, .115, .021], size=[.122, .122, .042]),
        ],
    ))
    return dict(id=key, revision="test", mass=35, instruction=EXAMPLE, target="private-target",
                bowl="private-bowl")


def test_remote_setup_requires_consent_and_operator_enablement(desk):
    jobs = arm_jobs.ArmJobs()
    for device in ("modal", "worker:lab"):
        setup = dict(device=device, gpu="L4")
        with pytest.raises(ValueError, match="Confirm"):
            jobs.start(dict(desk, setup=setup))
        with pytest.raises(ValueError, match="Modal|worker"):
            jobs.start(dict(desk, setup={**setup, "consent": True}))
    initial = compute.policy(so101_ppo.network(), "camera")
    with pytest.raises(ValueError, match="matching"):
        jobs.start(dict(desk, initial=initial))
    assert jobs.active is None and jobs.status(desk["id"]) is None


def test_retrain_waits_for_previous_child_to_exit(desk):
    jobs = arm_jobs.ArmJobs()
    key = desk["id"]
    store.save(store.directory(key) / "arm.json", {
        "config": {"revision": desk["revision"]}, "status": "complete", "job": "finishing",
    })
    jobs.active = key, "finishing"
    assert jobs.status(key)["status"] == "training"
    jobs.active = None
    assert jobs.status(key)["status"] == "complete"


def test_cpu_timeout_cancels_before_any_training(desk, monkeypatch):
    monkeypatch.setattr(arm_jobs, "CPU_TIMEOUT", .001)

    async def run():
        jobs = arm_jobs.ArmJobs()
        state = jobs.start(desk)
        assert state["setup"] == dict(device="cpu", sensor="state")
        await asyncio.wait_for(jobs.task, 25)
        state = jobs.status(desk["id"])
        assert state["status"] == "failed" and "timed out" in state["error"]
        assert not state["history"] and jobs.active is None

    asyncio.run(run())


@pytest.mark.skipif(os.name != "posix" or not (ASSETS / "so101/so101.xml").is_file(),
                    reason="POSIX signal test with prepared SO-101")
def test_remote_payload_and_stop_reap_local_worker(desk, monkeypatch, tmp_path):
    signal_file = tmp_path / "stopped"
    sent = tmp_path / "sent"
    script = """
import signal, sys
from pathlib import Path
def stop(*args):
    Path(sys.argv[1]).touch()
    raise SystemExit
signal.signal(signal.SIGTERM, stop)
Path(sys.argv[2]).write_text(sys.stdin.readline())
signal.pause()
"""
    cfg = tmp_path / "workers.json"
    store.save(cfg, {"lab": [sys.executable, "-c", script, str(signal_file), str(sent)]})
    monkeypatch.setenv("MORPHEUS_WORKERS", str(cfg))

    async def run():
        jobs = arm_jobs.ArmJobs()
        initial = compute.policy(so101_ppo.network(), "camera")
        initial["extra"] = "private-note"
        setup = dict(device="worker:lab", sensor="camera", consent=True)
        state = jobs.start(dict(desk, setup=setup, initial=initial))
        try:
            for _ in range(200):
                if sent.exists() and sent.stat().st_size:
                    break
                if jobs.task.done():
                    pytest.fail(str(jobs.status(desk["id"]).get("error")))
                await asyncio.sleep(.1)
            payload = json.loads(sent.read_text())
            assert "private-" not in sent.read_text() and EXAMPLE not in sent.read_text()
            assert payload["sensor"] == "camera" and payload["desk"]["mass"] == 35
            assert payload["initial"]["weights"] == initial["weights"]
            jobs.stop(desk["id"], state["job"])
            await asyncio.wait_for(jobs.task, 25)
        finally:
            await jobs.close()
        assert signal_file.is_file()
        assert jobs.status(desk["id"])["status"] == "cancelled"
        assert jobs.active is None
        assert not list(store.directory(desk["id"]).glob("initial-*"))

    asyncio.run(run())


def test_late_stop_preserves_completed_worker(monkeypatch, tmp_path):
    class Worker:
        returncode = None

        async def communicate(self):
            await asyncio.sleep(.03)
            store.save(tmp_path / "arm.json", {"job": "test", "status": "complete"})
            self.returncode = 0
            return None, b""

    async def spawn(*args, **kwargs):
        return Worker()

    async def run():
        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        jobs = arm_jobs.ArmJobs()
        jobs.active = ("scan", "test")
        jobs.stopping = asyncio.Event()
        jobs.stopping.set()
        await jobs.monitor(tmp_path, 2)
        assert jobs.active is None
        assert store.read(tmp_path / "arm.json")["status"] == "complete"

    asyncio.run(run())
