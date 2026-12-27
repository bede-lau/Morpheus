"""Exercise the hosted arm across the Vercel adapter and a real Railway HTTP server."""
import os
import sys
import threading
import time

import pytest

from pipeline import gateway, hosted_arm as arm
from test_railway_gateway import A, B, MemoryBlob, call, enable, service

PATH = arm.PREFIX.removeprefix("/api/")
START = dict(task="Pick up the cube and place it in the bowl.", robot="so101", room="lab",
             setup=dict(device="hosted", sensor="state"))


@pytest.fixture
def backend(service, monkeypatch):
    enable(monkeypatch)
    monkeypatch.setattr(arm, "jobs", arm.Jobs())
    monkeypatch.setenv("MORPHEUS_ARM_PYTHON", sys.executable)
    return service


def wait(path, seconds=4):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        code, _, job = call(path)
        assert code == 200
        if not job["active"]:
            return job
        time.sleep(1 if seconds > 10 else .01)
    pytest.fail(f"Timed out waiting for {path}")


def test_visitor_scope_cancel_and_rate_limits(backend, monkeypatch):
    finished = threading.Event()
    monkeypatch.setattr(arm.jobs, "_process", lambda *args: finished.wait(5) and None)
    try:
        status, headers, job = call(PATH, body=START)
        assert status == 202 and headers["Cache-Control"] == "no-store"
        route = PATH + "/" + job["id"]
        assert call(route)[2]["active"]
        assert call(route + "/policy")[0] == 409
        assert call(route, body={"text": "start"})[0] == 409
        assert call(route, B)[0] == call(route + "/policy", B)[0] == 404
        assert call(route, B, body={"text": "cancel"})[0] == 404
        assert call(PATH, B, body=START)[0] == 429
        assert call(route, body={"text": "cancel"})[2]["status"] == "cancelling"
        assert not MemoryBlob.sessions
        for path, sent in backend:
            assert path == gateway.ENDPOINT and sent["Authorization"] == "Bearer test-secret"
            assert "X-Morpheus-Visitor" not in sent
    finally:
        finished.set()
    assert wait(route)["status"] == "cancelled"
    monkeypatch.setattr(arm, "TTL", 0)
    assert call(route)[0] == 404
    monkeypatch.setattr(arm, "QUOTAS", {False: (2, 1)})
    assert call(PATH, A, body=START)[0] == 429
    assert call(PATH, B, body=START)[0] == 202
    assert call(PATH, "c"*64, body=START)[0] == 429


def test_cancelling_a_new_trial_does_not_replay_the_previous_one(monkeypatch):
    jobs, finished = arm.Jobs(), threading.Event()
    monkeypatch.setattr(jobs, "_process", lambda *args: finished.wait(10) and None)
    monkeypatch.setenv("MORPHEUS_ARM_PYTHON", sys.executable)
    ident = "a"*24
    path = arm.PREFIX + "/" + ident
    previous = dict(active=False, qualified=True, status="passed",
                    arm=dict(setup=START["setup"], trial=dict(placed=True)))
    job = arm.Run(A, previous, policy={"weights": {}})
    jobs.runs[ident] = job
    try:
        code, view = jobs.request(A, path, "POST", {"text": "start"})
        assert code == 202 and "trial" not in view["arm"]
        assert previous["arm"]["trial"]["placed"]
        assert jobs.request(A, path, "POST", {"text": "cancel"})[0] == 200
    finally:
        finished.set()
    deadline = time.monotonic() + 5
    while job.view["active"] and time.monotonic() < deadline:
        time.sleep(.01)
    assert job.view["status"] == "cancelled" and "trial" not in job.view["arm"]
    assert job.view["qualified"] and job.policy


def test_rejects_cross_origin_invalid_and_unbounded_jobs(backend, monkeypatch):
    assert call(PATH, None, body=START)[0] == 401
    assert call(PATH, body=START, HTTP_ORIGIN="https://other.example")[0] == 403
    assert call(PATH, body=b" "* (arm.MAX_BODY+1))[0] == 413
    assert call(PATH, body=b'{"bad":NaN}')[0] == 400
    for change in ({"robot": "g1"}, {"room": "custom"}, {"task": "Open a drawer"}, {"seed": 99},
                   {"setup": dict(device="modal", sensor="state")}, {"initial": {"file": "other"}},
                   {"setup": dict(device="hosted", sensor="camera", updates=1000)}):
        assert call(PATH, body=dict(START, **change))[0] == 400
    monkeypatch.delenv("MORPHEUS_ARM_PYTHON")
    assert call(PATH, body=START)[0] == 503
    assert not arm.jobs.runs


def test_timeout_and_cancel_end_the_process(backend, monkeypatch):
    monkeypatch.setattr(arm, "TRAIN_TIMEOUT", .1)
    code, _, job = call(PATH, body=START)
    assert code == 202
    route = PATH + "/" + job["id"]
    outcome = wait(route)
    assert outcome["status"] == "failed" and "time limit" in outcome["logs"][0]["message"]
    assert not arm.jobs.runs[job["id"]].process
    monkeypatch.setattr(arm, "TRAIN_TIMEOUT", 20)
    _, _, job = call(PATH, body=START)
    route = PATH + "/" + job["id"]
    assert call(route, body={"text": "cancel"})[0] == 200
    assert wait(route)["status"] == "cancelled"
    assert not arm.jobs.runs[job["id"]].process
    assert call(route + "/policy")[0] == 409


@pytest.mark.skipif(os.getenv("MORPHEUS_TEST_HOSTED_TRAINING") != "1",
                    reason="Opt in for a full 1,920-episode PPO run per sensor.")
@pytest.mark.parametrize("sensor", ["state", "camera"])
def test_real_ppo_and_fresh_trial(backend, sensor):
    code, _, job = call(PATH, body=dict(START, setup=dict(device="hosted", sensor=sensor)))
    assert code == 202
    route = PATH + "/" + job["id"]
    job = wait(route, 440)
    assert job["qualified"] and job["status"] == "ready", job["logs"]
    assert len(job["results"]) == 24 and sum(r["placed"] for r in job["results"]) >= 20
    assert len(job["arm"]["history"]) == 41 and job["arm"]["history"][-1]["episodes"] == 1920
    assert len(job["arm"]["preview"]["frames"]) == 186
    assert call(route + "/policy", B)[0] == 404
    policy = call(route + "/policy")[2]
    assert policy["format"] == "morpheus.so101.ppo.v1" and policy["sensor"] == sensor
    assert call(route, body=dict(text="start"))[0] == 202
    out = wait(route, 60)
    clip = out["arm"]["trial"]
    assert clip["seed"] >= 300_000 and len(clip["frames"]) == 186
    assert clip["placed"] == (out["status"] == "passed")
    assert not MemoryBlob.sessions
