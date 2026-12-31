"""Exercise the hosted Chore contract without loading a simulator or running a worker."""
import re
import threading

import pytest

from pipeline import hosted_discovery as discovery

PATH = "/api/training/discovery"
OWNER = "a" * 64
OTHER = "b" * 64
PROMPT = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."
START = {"room": "sequence-demo", "task": PROMPT, "controller": "steps", "robot": "g1"}


def describe():
    steps = [
        {"text": text, "state": "pending", "tries": 0}
        for text in ("Put the blue mug beside the sink", "Put the sponge on the table")
    ]
    examples = {"step_examples": [PROMPT], "scene": {}, "examples": []}
    plan = {"steps": steps, "message": None, "question": False, "code": None}
    initial = {
        **START, "status": "refine", "paused": False, "frames": [],
        "kind": "steps", "progress": {"stage": "look"}, "steps": steps,
        "revalidation": {"passed": 0, "total": 3, "as_is": 0, "replanned": 0, "cases": []},
    }
    return examples, plan, initial


@pytest.fixture
def call(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "ready", lambda: True)
    monkeypatch.setattr(discovery, "_describe", describe)

    def request(path="", *, method="GET", body=None, owner=OWNER, **query):
        return discovery.request(tmp_path, owner, PATH + path, method, body, query)

    return request


@pytest.fixture
def run_path(call, monkeypatch):
    # Hold the real lease so a read sees a live run without launching a process.
    release = threading.Event()
    finished = threading.Event()

    def hold_lease(folder, lease, initial):
        with lease:
            release.wait(10)
        finished.set()

    monkeypatch.setattr(discovery, "_supervise", hold_lease)
    code, started = call(method="POST", body=START.copy())
    assert code == 202 and started["status"] == "refine"
    try:
        assert re.fullmatch("[0-9a-f]{24}", started["id"])
        yield "/" + started["id"]
    finally:
        release.set()
        assert finished.wait(5)


def test_chore_examples_and_plan_match_discover(call):
    examples, plan, _ = describe()
    assert call("/examples", room="sequence-demo") == (200, examples)
    assert call("/steps", method="POST", body={"task": PROMPT}) == (200, plan)
    code, refusal = call("/steps", method="POST", body={"task": "Pick up a red bowl."})
    assert code == 200 and refusal["steps"] == [] and refusal["message"]


@pytest.mark.parametrize("change", [
    {"room": "kitchen"}, {"room": "room-0123456789ab"}, {"robot": "so101"},
    {"controller": "vision"}, {"task": "Put the cup on the book."}, {"task": [PROMPT]},
    {"seed": 3}, {"props": ["mug"]}, {"room_digest": "synthetic-metric-v1"},
    {"command": "resume"}, {"owner": OTHER}, {"upload": "room.glb"},
])
def test_launch_only_accepts_the_fixed_chore(call, change, monkeypatch):
    monkeypatch.setattr(discovery, "_launch", lambda *args: pytest.fail("Invalid launch"))
    code, error = call(method="POST", body={**START, **change})
    assert code == 400 and error["error"]


def test_no_custom_rooms_uploads_or_unrecognized_commands(call, run_path):
    assert call("/examples", room="kitchen")[0] == 400
    assert call("/steps", method="POST", body={"task": PROMPT, "file": "room.glb"})[0] == 400
    assert call("/preview", method="POST", body={"props": ["mug"]})[0] == 404
    assert call("/uploads", method="POST", body={"file": "room.glb"})[0] == 404
    path = run_path
    assert call(path + "/answer", method="POST", body={"point": [1, 2]})[0] == 404
    assert call(path + "/pause", method="POST", body={"command": "resume"})[0] == 400
    assert not call(path)[1]["paused"]


@pytest.mark.parametrize("owner", [None, "", "a" * 63, "a" * 65, "x" * 64, "../other", [OWNER]])
def test_invalid_owner_cannot_start_a_run(call, owner, monkeypatch):
    monkeypatch.setattr(discovery, "_launch", lambda *args: pytest.fail("Invalid owner"))
    code, error = call(method="POST", body=START.copy(), owner=owner)
    assert code == 403 and error["error"]


def test_only_the_owner_can_read_or_control_a_run(call, run_path):
    path = run_path
    code, before = call(path)
    assert code == 200 and before["kind"] == "steps" and before["task"] == PROMPT
    assert call(path, owner=OTHER)[0] == 404
    assert call(path, owner=OTHER, have_replay="1")[0] == 404
    for control in ("/pause", "/resume", "/cancel"):
        assert call(path + control, method="POST", body={}, owner=OTHER)[0] == 404
    assert call(path) == (200, before)


def test_reading_a_run_does_not_require_a_worker(call, run_path, monkeypatch):
    path = run_path
    code, snapshot = call(path)
    assert code == 200
    monkeypatch.setattr(discovery, "ready", lambda: False)
    assert call(path) == (200, snapshot)
    assert call("/" + "0" * 24, have_replay="1")[0] == 404


def test_lost_launch_reply_recovers_live_owner_link_without_another_start(call, run_path):
    # If POST succeeded but the response was lost, the browser has no id.
    # A deliberate retry should reconnect even during a long pause.
    assert call(run_path + "/pause", method="POST")[0] == 202
    for _ in range(4):
        code, reply = call(method="POST", body=START)
        assert code == 202 and reply["id"] == run_path[1:] and reply["status"] == "refine"
    assert call(run_path)[1]["paused"] is True
    code, busy = call(method="POST", body=START, owner=OTHER)
    assert code == 409 and run_path[1:] not in str(busy)
    assert call(run_path + "/cancel", method="POST")[0] == 202
    assert call(method="POST", body=START)[0] == 409


def test_reconnect_never_relabels_an_older_task_or_work_cell(call, run_path, monkeypatch):
    examples, plan, initial = describe()
    examples["scene"] = {"cell": [2, 3]}
    monkeypatch.setattr(discovery, "_describe", lambda: (examples, plan, initial))
    assert call(method="POST", body=START)[0] == 409
