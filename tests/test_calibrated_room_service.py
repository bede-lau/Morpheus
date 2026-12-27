"""Issue 34 through the worker: upload, save, reopen, edit one size, run in Discover, and never on an old version."""
import asyncio
import copy
import json
from pathlib import Path
import threading

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import mujoco as mj
import numpy as np
import pytest

from pipeline import calibrated_room as rooms, room_physics
from pipeline.training import discovery, scan_room
from pipeline.training.discovery_physics import Bench, build
from pipeline.training.discovery_requests import parse_request
from pipeline.training.discovery_service import DiscoveryJobs, public_room, register_discovery
from pipeline.training.discovery_goals import compile_goals
from pipeline.training.room_service import RoomStore, StaleRoom, register_rooms

FOLDER = Path(__file__).parent / "fixtures/rooms"
NAMES = ("galley", "reading-room")
EDITS = {"galley": ("tea-box", 1, .07), "reading-room": ("candle", 2, .085)}


def draft(name):
    return json.loads((FOLDER / f"{name}.json").read_text())


def saved(store, name):
    copy_ = store.folder / "scans" / "upload-x"
    copy_.parent.mkdir(parents=True, exist_ok=True)
    copy_.write_bytes((FOLDER / f"{name}.spz").read_bytes())
    store.add_scan(copy_, f"{name}.spz")
    return store.create(draft(name))


def test_new_uploads_evict_the_least_recent_scan(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from pipeline import room_scan
    store = RoomStore(tmp_path)
    (tmp_path / "scans").mkdir()
    monkeypatch.setattr(room_scan, "parse", lambda data, suffix: SimpleNamespace(points=[data]))

    def upload(data):
        path = tmp_path / "upload"
        path.write_bytes(data)
        return store.add_scan(path, "sample.spz")["sha256"]

    first = upload(b"first")
    upload(b"second")
    store.scan(first)
    third = upload(b"third")
    assert list(store._scans) == [first, third]


def test_swap_rejects_invalid_retained_objects(tmp_path):
    store = RoomStore(tmp_path)
    record = saved(store, "galley")
    with pytest.raises(ValueError, match="list of objects"):
        store.change(record["id"], dict(baseDigest=record["digest"], replacements=[], objects=None))


@pytest.fixture(params=NAMES)
def named(request, tmp_path):
    store = RoomStore(tmp_path / "rooms")
    return request.param, store, saved(store, request.param)


@pytest.fixture
def galley(tmp_path):
    store = RoomStore(tmp_path / "rooms")
    return store, saved(store, "galley")


def test_saved_rooms_reopen_ready_with_a_registered_camera(named):
    _, store, record = named
    again = RoomStore(store.folder)
    assert again.load(record["id"]) == record
    report = again.check(record, record["digest"])
    assert report["ready"], report["problems"]
    assert record["cameraRegistration"]["status"] == "registered"
    assert record["cameraRegistration"]["medianDepthErrorM"] < scan_room.UNEVEN_M
    assert len(report["workArea"]["examples"]) >= 2


def test_one_edit_survives_saving_and_reaches_the_discover_body(named):
    name, store, record = named
    ident, axis, metres = EDITS[name]
    edited = rooms.resize(record, ident, axis, metres)
    after = store.change(record["id"], dict(baseDigest=record["digest"], objects=edited["objects"]))
    after = RoomStore(store.folder).load(after["id"], after["digest"])
    assert after["digest"] == edited["digest"] != record["digest"] and after["revision"] == 2
    want = next(o for o in after["objects"] if o["id"] == ident)
    old = next(o for o in record["objects"] if o["id"] == ident)
    assert want["dimensions"][axis] == metres
    assert [v for i, v in enumerate(want["dimensions"]) if i != axis] == [v for i, v in enumerate(old["dimensions"]) if i != axis]
    room = store.cell(after)
    shown = next(o for o in room.objects if o.ident == ident)
    model = build(room)
    np.testing.assert_allclose(room_physics.collider_dimensions(model, "object_" + shown.name), want["dimensions"], atol=rooms.DIMENSION_TOLERANCE_M)
    goals = parse_request(room, store.check(after)["workArea"]["examples"][0])
    bench = Bench(room, *compile_goals(room, goals))
    frame = bench._frame(bench._reset(None)[0], 0, "control", 0.)
    drawn = next(o for o in frame["objects"] if o["id"] == ident)
    np.testing.assert_allclose(drawn["dimensions"], want["dimensions"], atol=rooms.DIMENSION_TOLERANCE_M)
    # The same place in the room, seen from the work area.
    cell = np.array(room.cell).reshape(4, 4).T
    np.testing.assert_allclose(cell @ [*want["position"], 1], [*drawn["pos"], 1], atol=1e-6)


def test_discover_has_no_solid_left_in_the_place_of_a_replaced_thing(named):
    _, store, record = named
    room = store.cell(record)
    model = build(room)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    for o in room.objects:
        body = model.body(o.name).id
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            hit = np.zeros(1, np.int32)
            at = np.array([o.xy[0] + dx * (o.radius + .02), o.xy[1] + dy * (o.radius + .02), room.height + .12])
            assert mj.mj_ray(model, data, at, np.array([0., 0, -1]), None, 1, body, hit) == pytest.approx(.12, abs=.002), (o.name, dx, dy)


def test_built_in_rooms_keep_their_provenance():
    """Saved skills for the demo rooms are matched by these hashes. Scan rooms must not change them."""
    from pipeline.training.discovery_rooms import ROOMS
    assert {n: discovery._provenance(r)["scene_sha256"][:16] for n, r in ROOMS.items()} == EXPECTED_SCENES


EXPECTED_SCENES = {"kitchen": "37923ede2fed79c3", "workshop": "47e24394c25cccf4", "studio": "4c79a93296b3cbf9"}


@pytest.mark.parametrize("text,ok", [("Push the tin 12 cm to the left", True), ("push tea box 0.1 m right", True), ("Push the tin 90 cm forward", False),
                                     ("Push the kettle 10 cm back", False), ("Make the tin dance", False)])
def test_requests_in_your_own_room(galley, text, ok):
    store, record = galley
    room = store.cell(record)
    if not ok:
        with pytest.raises(ValueError):
            parse_request(room, text)
        return
    goal = parse_request(room, text)[0]
    start = next(o for o in room.objects if o.name == goal["obj"]).xy
    dx, dy = goal["xy"][0] - start[0], goal["xy"][1] - start[1]
    assert (dy < 0 and abs(dx) < 1e-6) if "left" in text else (dy > 0 and abs(dx) < 1e-6)


# --- old versions ------------------------------------------------------------------------------------------------------

def test_saving_over_a_newer_version_is_refused(galley):
    store, record = galley
    store.change(record["id"], dict(baseDigest=record["digest"], objects=rooms.resize(record, "tea-box", 0, .08)["objects"]))
    with pytest.raises(StaleRoom):
        store.change(record["id"], dict(baseDigest=record["digest"], name="Other"))
    assert store.load(record["id"], record["digest"], pinned=False)["digest"] == record["digest"]       # history stays readable


def run_with(jobs, room, text, digest):
    async def go():
        jobs.launch(room, text, room_digest=digest)
        await jobs.task
        return jobs.read(jobs.current["id"])
    return asyncio.run(go())


def solved(monkeypatch, *, during=lambda: None):
    """Replace the search by an instant success, so these tests are about versions only."""
    calls = []

    def discover(room, goals, **_):
        calls.append(room.digest)
        during()
        return dict(status="passed", room=room.name, goals=goals, segments=[["hold", "", 0., 0., 0., 0., 60]], seed=0, success=True, trials=1, frames=[{}],
                    provenance=discovery._provenance(room, "camera"), metrics={})

    monkeypatch.setattr(discovery, "discover", discover)
    monkeypatch.setattr(discovery, "revalidate", lambda *a, **k: dict(success=True, passed=3, total=3, as_is=3, replanned=0))
    monkeypatch.setattr(discovery, "replay", lambda *a, **k: dict(success=True, frames=[{}], metrics={}, perception=dict(blind=False)))
    return calls


def test_a_job_cannot_start_on_an_old_version(galley, tmp_path):
    store, record = galley
    store.change(record["id"], dict(baseDigest=record["digest"], objects=rooms.resize(record, "tea-box", 1, .07)["objects"]))
    jobs = DiscoveryJobs(tmp_path / "runs", store)
    with pytest.raises(StaleRoom):
        jobs.launch(record["id"], "Push the tin 12 cm to the left", room_digest=record["digest"])
    assert jobs.current is None


def test_a_room_edited_during_a_run_fails_the_run_and_saves_nothing(galley, tmp_path, monkeypatch):
    store, record = galley
    edited = rooms.resize(record, "tea-box", 1, .07)["objects"]
    solved(monkeypatch, during=lambda: store.change(record["id"], dict(baseDigest=record["digest"], objects=edited)))
    jobs = DiscoveryJobs(tmp_path / "runs", store)
    run = run_with(jobs, record["id"], "Push the tin 12 cm to the left", record["digest"])
    assert run["status"] == "failed" and run["failure_code"] == "stale_revision"
    assert run["room_revision"]["digest"] == record["digest"]
    assert not (tmp_path / "runs/camera-skills.json").exists()


def test_a_saved_skill_is_reused_only_for_the_version_it_was_learned_in(galley, tmp_path, monkeypatch):
    store, record = galley
    calls = solved(monkeypatch)
    jobs = DiscoveryJobs(tmp_path / "runs", store)
    text = "Push the tin 12 cm to the left"
    assert run_with(jobs, record["id"], text, record["digest"])["status"] == "passed"
    assert run_with(jobs, record["id"], text, record["digest"])["progress"].get("source") == "reuse"
    assert calls == [record["digest"]]
    after = store.change(record["id"], dict(baseDigest=record["digest"], objects=rooms.resize(record, "tin", 2, .12)["objects"]))
    run = run_with(jobs, record["id"], text, after["digest"])
    assert run["status"] == "passed" and calls == [record["digest"], after["digest"]]


def test_an_unready_room_is_refused_with_what_to_fix(galley, tmp_path):
    store, record = galley
    objects = copy.deepcopy(record["objects"])
    objects[0]["reviewed"] = False
    after = store.change(record["id"], dict(baseDigest=record["digest"], objects=objects))
    with pytest.raises(ValueError, match="estimates nobody has checked.*confirm"):
        DiscoveryJobs(tmp_path / "runs", store).launch(after["id"], "Push the tin 12 cm to the left", room_digest=after["digest"])
    assert "unreviewed" in {p["code"] for p in public_room(after["id"], store)["check"]["problems"]}


def test_a_file_changed_by_hand_is_refused(galley):
    store, record = galley
    path = store.folder / record["id"] / f"{record['digest']}.json"
    data = json.loads(path.read_text())
    data["objects"][0]["dimensions"][0] = .09
    path.write_text(json.dumps(data))
    assert "stale_revision" in {p["code"] for p in store.check(store.load(record["id"]))["problems"]}


def test_shapes_that_do_not_match_the_scan_are_refused(galley):
    store, record = galley
    boxes = copy.deepcopy(record["environment"]["colliders"])
    for box in boxes:
        if box["role"] in ("wall", "obstacle") and not box["id"].startswith("column"):
            box["position"][1] += .5
        if box["id"] == "counter":
            box["position"][2] -= .10
            box["size"][2] -= .20
    objects = [dict(o, position=[*o["position"][:2], o["position"][2] - .20], replaces=None) for o in record["objects"]]
    boxes = [b for b in boxes if not b["id"].startswith("column")]
    after = store.change(record["id"], dict(baseDigest=record["digest"], environment=dict(colliders=boxes, reviewed=True), objects=objects))
    assert "scan_misaligned" in {p["code"] for p in store.check(after)["problems"]}, store.check(after)


# --- over HTTP ---------------------------------------------------------------------------------------------------------

def test_upload_save_edit_and_refuse_over_http(tmp_path):
    from pipeline.training.server import local_only
    store = RoomStore(tmp_path / "rooms")
    jobs = DiscoveryJobs(tmp_path / "runs", store)

    async def go():
        app = web.Application(middlewares=[local_only], client_max_size=512 * 1024)
        register_rooms(app, "/api/training", store)
        register_discovery(app, "/api/training", jobs, asyncio.Lock(), lambda: jobs.active)
        async with TestClient(TestServer(app)) as client:
            base = "/api/training/rooms"
            bad = await client.put(base + "/scans?name=x.spz", data=b"not a scan")
            assert bad.status == 400 and "damaged" in (await bad.json())["error"]
            sent = await client.put(base + "/scans?name=galley.spz", data=(FOLDER / "galley.spz").read_bytes())
            assert sent.status == 200 and (await sent.json())["sha256"] == draft("galley")["source"]["sha256"]
            assert list((store.folder / "scans").glob("upload-*")) == []
            made = await (await client.post(base, json=draft("galley"))).json()
            assert (await (await client.get(base)).json())[0]["id"] == made["id"]
            assert (await (await client.get(f"{base}/{made['id']}/scan")).read()) == (FOLDER / "galley.spz").read_bytes()
            assert (await (await client.post(f"{base}/{made['id']}/check", json={"digest": made["digest"]})).json())["ready"]
            shown = await (await client.get(f"/api/training/discovery/examples?room={made['id']}")).json()
            assert shown["room"]["digest"] == made["digest"] and shown["examples"]
            edit = rooms.resize(made, "tea-box", 1, .07)["objects"]
            newer = await (await client.post(f"{base}/{made['id']}", json={"baseDigest": made["digest"], "objects": edit})).json()
            assert newer["digest"] != made["digest"]
            for path, body in ((f"{base}/{made['id']}", {"baseDigest": made["digest"], "name": "x"}), (f"{base}/{made['id']}/check", {"digest": made["digest"]}),
                               ("/api/training/discovery", {"room": made["id"], "task": shown["examples"][0], "room_digest": made["digest"]})):
                refused = await client.post(path, json=body)
                assert refused.status == 409 and (await refused.json())["code"] == "stale_revision", path
            assert (await client.get(base + "/room-000000000000")).status == 404
            assert (await client.post("/api/training/discovery", json={"room": made["id"], "task": "x"})).status == 400
    asyncio.run(go())


def test_keeping_the_drawn_shapes_changes_nothing_the_robot_sees(galley):
    from pipeline.training.vision_camera import HeadCamera
    store, record = galley
    room = store.cell(record)
    model = build(room)
    data = mj.MjData(model)
    data.joint("base_x").qpos[0] = room.surface[2] + .42
    mj.mj_forward(model, data)

    def nothing(*, width, height, **_):
        return np.zeros((height, width, 3), np.uint8), np.full((height, width), np.inf)
    nothing.info = dict(room.scan.info)
    kept, plain = HeadCamera(model, visuals=room.visuals(model), scan=nothing), HeadCamera(model, visuals=room.visuals(model))
    address = model.joint(room.objects[0].name + "_free").qposadr[0]
    for step, (base, across) in enumerate(((0., 0.), (0., .05), (.0117, .05), (.0117, -.03), (0., 0.))):
        data.joint("base_x").qpos[0] = room.surface[2] + .42 + base
        data.qpos[address + 1] = room.objects[0].xy[1] + across
        mj.mj_forward(model, data)
        a, b = (camera.capture(data, step=step, phase="test") for camera in (kept, plain))
        assert (a.rgb == b.rgb).all(axis=-1).mean() > .995
        assert np.quantile(np.abs(a.depth - b.depth), .99) < .003


def test_a_room_with_nothing_to_handle_is_not_ready(galley):
    store, record = galley
    empty = store.change(record["id"], dict(baseDigest=record["digest"], objects=[]))
    report = store.check(empty)
    assert not report["ready"] and [p["code"] for p in report["problems"]] == ["no_workspace"]
    with pytest.raises(ValueError, match="nothing in this room"):
        store.ready_cell(record["id"], empty["digest"])
    assert public_room(record["id"], store)["scene"] is None


def test_a_second_room_from_the_same_scan_gets_its_own_name(galley):
    store, record = galley
    again, third = store.create(draft("galley")), store.create(draft("galley"))
    assert [again["name"], third["name"]] == [record["name"] + " 2", record["name"] + " 3"]


def test_a_push_says_why_its_search_ended_and_different_pushes_are_different(tmp_path):
    store = RoomStore(tmp_path / "rooms")
    room = store.cell(saved(store, "galley"))
    texts = scan_room.examples(room, limit=None, distances=(.06, .08, .10), every=True)
    assert len(texts) == len(set(texts)) > 8
    assert set(scan_room.examples(room)) <= set(texts)
    goals = parse_request(room, "Push the tin 10 cm to the left")
    now = iter(range(0, 10_000, 40))
    late = discovery.discover(room, goals, clock=lambda: next(now))
    assert late["status"] == "failed" and late["metrics"]["search"]["stopped"] == "time"
    assert discovery.CAMERA_BUDGET == 96 and discovery.REPLAN_BUDGET == 48 and discovery._WALL_LIMIT == 90.
    few = discovery.discover(room, goals, budget=1)
    assert few["metrics"]["search"]["stopped"] == "tries" and few["metrics"]["search"]["tries"] == 1


def test_a_push_stopped_by_the_clock_is_not_called_a_failed_push(tmp_path, monkeypatch):
    store = RoomStore(tmp_path / "rooms")
    room = store.cell(saved(store, "galley"))
    goals = parse_request(room, "Push the tin 10 cm to the left")

    def ask(stopped):
        monkeypatch.setattr(discovery, "discover", lambda *a, **k: dict(status="failed", reason="not_settled", frames=[], perception={}, metrics=dict(search=dict(stopped=stopped))))
        result = {}
        DiscoveryJobs._push(dict(room="galley", goals=goals, progress={}), result, 0, tmp_path / "skills.json", lambda: True, lambda: 0., lambda p: None, scene=(room, goals))
        return result
    assert ask("time")["failure_code"] == "ran_out_of_time" and "ran out of time" in ask("time")["error"]
    assert "failure_code" not in ask("tries") and ask("tries")["error"] == "Not settled."
