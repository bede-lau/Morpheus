"""A hosted experiment freezes the visitor snapshot supplied with that request."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier, Lock
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline import (
    experiments,
    hosted_experiments,
    landmarks,
    object_server,
    room_mesh,
    simready,
)

A, B = "a" * 64, "b" * 64
REAL_EVALUATE = experiments.evaluate


def scene(name):
    source = {
        "fileName": f"{name}.spz",
        "transform": {
            "matrixOrder": "column-major",
            "matrix": np.eye(4).flatten().tolist(),
        },
    }
    bowl = {
        "id": name,
        "assetId": "bowl",
        "chosenBy": "manual",
        "scale": 1,
        "position": [0, 0, 0.8],
        "quaternion": [1, 0, 0, 0],
        "selection": {"position": [0, 0, 0.8], "size": [0.1] * 3},
    }
    saved = object_server.normalize_object_scene(
        {
            "version": 1,
            "kind": "simready-replacements",
            "units": "m",
            "upAxis": "Z",
            "source": source,
            "replacements": [bowl],
        }
    )
    return dict(saved, revision=7)


@pytest.fixture
def root(monkeypatch, tmp_path):
    # Keep the real snapshot loading, freeze checks, sampling and persistence.
    mesh = tmp_path / "prepared" / "bowl" / "model.glb"
    mesh.parent.mkdir(parents=True)
    mesh.write_bytes(b"fixture")
    monkeypatch.setattr(simready, "CACHE", tmp_path)
    monkeypatch.setattr(room_mesh, "GLB", mesh)
    for module in (experiments, object_server):
        monkeypatch.setattr(
            module,
            "prepared_assets",
            lambda: [{"id": "bowl", "category": "bowl", "dimensions": [0.1] * 3}],
        )
    levels = np.full((2, 2), 0.75)
    world = SimpleNamespace(
        landmarks=[
            {"id": k, "kind": k, "position": [0, 0], "size": [2, 2, 0.75]}
            for k in ("table", "sink")
        ],
        mesh={
            "xs": np.array([-1, 1]),
            "ys": np.array([-1, 1]),
            "plane": [0, 0, 0],
            "surface": levels,
            "top": levels,
        },
    )
    monkeypatch.setattr(experiments, "World", lambda *args: world)
    monkeypatch.setattr(
        experiments.EnvironmentStore,
        "snapshot",
        lambda self: {"revision": "e" * 64, "scene": {"objects": []}},
    )
    monkeypatch.setattr(
        experiments, "implementation_identity", lambda: {"code": "fixture"}
    )
    monkeypatch.setattr(
        experiments,
        "evaluate",
        lambda cfg, sample, task, robot: {
            "scenario": sample["index"],
            "task": task,
            "robot": robot,
            "status": "completed",
            "duration": 1,
            "pathLength": 1,
            "minimumBaseClearance": 1,
        },
    )
    monkeypatch.setattr(experiments, "LOCK", Lock())
    monkeypatch.setattr(experiments, "ACTIVE", {"root": None, "id": None})
    monkeypatch.delenv("MORPHEUS_COLLIDER_PATH", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    yield tmp_path
    # A failed assertion must not leave a worker writing after fixture teardown.
    assert experiments.LOCK.acquire(timeout=5)
    experiments.LOCK.release()


def request(root, owner, snapshot, route, body=None):
    responses = []
    previous = landmarks.visitor_scene_path.get()
    handler = SimpleNamespace(
        prepare_plan=lambda: True,
        _json=lambda code, data: responses.append((code, data)),
        _send=lambda code, data, mime: responses.append((code, json.loads(data[:]))),
    )
    hosted_experiments.dispatch(
        handler,
        root,
        owner,
        "/api/experiments" + route,
        "GET" if body is None else "POST",
        body,
        {"scene.json": deepcopy(snapshot)} if snapshot is not None else {},
    )
    assert landmarks.visitor_scene_path.get() == previous
    (result,) = responses
    return result


def config(root, owner, snapshot):
    status, body = request(root, owner, snapshot, "/defaults")
    assert status == 200 and body["source"] == snapshot
    for surface in body["surfaces"]:
        surface["reviewed"] = True
    return dict(body, tasks=["bowl"], repetitions=1, distractors=0)


@pytest.mark.parametrize("other", [A, B])
def test_simultaneous_requests_freeze_separate_scenes(root, monkeypatch, other):
    first, second, third = scene("first"), scene("second"), scene("third")
    preview = config(root, other, second)
    start = config(root, A, third)
    del start[
        "source"
    ]  # The request snapshot is authoritative even without a client copy.
    saved_scene = experiments.saved_scene
    ready = Barrier(3, timeout=5)

    def read_together(path):
        # All three snapshots must exist before any request reads its scene.
        ready.wait()
        assert landmarks.visitor_scene_path.get() == path
        return saved_scene(path)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=3) as pool:
        patch.setattr(experiments, "saved_scene", read_together)
        defaults = pool.submit(request, root, A, first, "/defaults")
        sample = pool.submit(request, root, other, second, "/preview", preview)
        run = pool.submit(request, root, A, third, "", start)
        status, data = defaults.result()
        assert status == 200 and data["source"] == first
        status, data = sample.result()
        assert status == 200 and data["config"]["source"] == second
        assert data["scenario"]["objects"][0]["id"] == "second"
        status, data = run.result()
        assert status == 200

    assert experiments.LOCK.acquire(timeout=5)
    experiments.LOCK.release()
    folder = root / "experiments" / A / data["id"]
    assert json.loads((folder / "config.json").read_text())["source"] == third
    assert (
        json.loads((folder / "scenario-0000.json").read_text())["objects"][0]["id"]
        == "third"
    )
    assert request(root, A, first, "/defaults")[1]["source"] == first
    status, exported = request(root, A, None, f"/{data['id']}/export")
    assert status == 200 and exported["config"]["source"] == third


@pytest.mark.parametrize("route", ["/preview", ""])
@pytest.mark.parametrize("change", ["scene", "revision", "room", "during_freeze"])
def test_stale_config_cannot_create_artifacts(root, route, change, monkeypatch):
    snapshot = scene("current")
    body = config(root, A, snapshot)
    if change == "scene":
        # Distinct snapshots can have identical revision numbers and object IDs.
        body["source"]["replacements"][0]["position"][0] = 0.25
    elif change == "revision":
        body["source"]["revision"] -= 1
    elif change == "room":
        body["environmentRevision"] = "b" * 64
    else:
        # The room changes after defaults validation but before the room is frozen.
        revisions = iter([body["environmentRevision"], "b" * 64])
        monkeypatch.setattr(
            experiments.EnvironmentStore,
            "snapshot",
            lambda self: {"revision": next(revisions), "scene": {"objects": []}},
        )
    status, error = request(root, A, snapshot, route, body)
    assert status == 400 and "changed" in error["error"].lower()
    assert not list((root / "experiments").rglob("config.json"))
    assert not list((root / "experiments").rglob("state.json"))


def test_snapshot_cannot_redefine_prepared_geometry(root):
    snapshot = scene("saved")
    snapshot["replacements"][0]["asset"]["dimensions"][0] *= 2
    status, error = request(root, A, snapshot, "/defaults")
    assert status == 400 and "error" in error


def test_hosted_rules_replay_on_synthetic_grid(root, monkeypatch):
    """Use the production rules planner and evaluator on a small synthetic room."""
    from pipeline import task_planner

    floor = np.array([-2, -2, 2, 2])
    xs, ys = room_mesh.axes(floor)
    levels = np.full((len(ys), len(xs)), 0.75)
    info = {
        "notes": [],
        "door": {"spawn": [-1.0, -1.0], "yaw": 0},
        "floor": floor,
        "rects": np.array([[1.8, 1.8, 2.0, 2.0]]),
        "landmarks": [
            {"id": k, "kind": k, "position": [0, 0, 0], "size": [1.8, 1.8, 0.75]}
            for k in ("table", "sink")
        ],
        "mesh": {
            "xs": xs,
            "ys": ys,
            "plane": [0, 0, 0],
            "surface": levels,
            "top": levels,
            "interior": np.ones_like(levels, bool),
        },
        "meshClearance": np.full_like(levels, 3),
    }
    monkeypatch.setattr(experiments, "World", task_planner.World)
    monkeypatch.setattr(experiments, "evaluate", REAL_EVALUATE)
    monkeypatch.setattr(task_planner, "compute_landmarks", lambda scene: info)
    snapshot = scene("synthetic")
    body = config(root, A, snapshot)
    status, preview = request(root, A, snapshot, "/preview", body)
    assert status == 200 and preview["scenario"]["status"] == "valid"
    status, run = request(root, A, snapshot, "", body)
    assert status == 200
    assert experiments.LOCK.acquire(timeout=5)
    experiments.LOCK.release()
    status, data = request(root, A, None, f"/{run['id']}/trial-0000-bowl-stretch")
    assert status == 200 and data["scenario"] == preview["scenario"]
    trial = data["trial"]
    assert "error" not in trial, trial
    replay = trial["envelope"]["replay"]
    assert replay["verdict"]["planner"] == "rules" and replay["frames"]
    target = next(lm for lm in replay["landmarks"] if lm["id"] == "target-bowl")
    assert target["objectId"] == "synthetic"
    assert target["position"] == preview["scenario"]["objects"][0]["position"]


@pytest.mark.parametrize("change", ["changed", "missing"])
def test_archived_replay_requires_frozen_mesh_but_not_evaluator(
    root, monkeypatch, change
):
    snapshot = scene("saved")
    status, run = request(root, A, snapshot, "", config(root, A, snapshot))
    assert status == 200
    assert experiments.LOCK.acquire(timeout=5)
    experiments.LOCK.release()

    monkeypatch.setattr(experiments, "implementation_identity", lambda: {"code": "new"})
    path = f"/{run['id']}"
    trial = path + "/trial-0000-bowl-stretch"
    assert request(root, A, None, trial)[0] == 200
    mesh = root / "prepared" / "bowl" / "model.glb"
    if change == "changed":
        mesh.write_bytes(b"replacement")
    else:
        mesh.unlink()
    status, error = request(root, A, None, trial)
    assert status == 400 and "prepared asset" in error["error"].lower()
    assert request(root, A, None, path + "/export")[0] == 200
