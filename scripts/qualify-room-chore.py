"""Smoke-qualify one room chore through the Discover API, with grading from simulator truth.

    python scripts/qualify-room-chore.py --out <new folder outside Git>

Needs the G1 model (python -m pipeline.training.prepare) and the vision assets
(python pipeline/training/prepare_vision.py). Two worker processes run in turn over the same storage: the
first imports the chore rooms and submits the request, the second moves the sponge and submits it again. No runtime
code is changed: the worker only wraps mujoco.mj_step to watch what the physics does.

A cell is passed, failed, unsupported (refused before motion), inconclusive, not_run or error. Nothing is passed
because the runtime says so: an accepted run also has to satisfy grade().
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures/chore_rooms"
ROOMS = ("chore-galley", "chore-reading")
PROMPT = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."
PROBE = "Put the cup on the book"           # a supported request, only to see what the robot field does
MASSES = {.17: "blue mug", .06: "sponge", .12: "soap"}
CHORE = (("blue mug", "beside", "sink"), ("sponge", "on", "table"))

LIFT = .04              # m an object must rise in the hand to count as carried
BESIDE = .15            # m horizontal gap allowed between the mug and the sink
STILL = .003            # m of movement allowed in the last second
UPRIGHT = 15.           # degrees of tilt allowed at rest
DISTURBED = .015        # m another object may move
STARTS = 4  # the original run plus three new starts
AIR = .1                # s a carried object may show no contact at all; longer is a drop or a throw
PLANNER = ("I could not read that", "does not understand that yet", "Unsupported lift request")
ONE_ROBOT = ("only the Unitree G1", "The vision policy runs on", "require the simulated Unitree G1")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify(status, message, steps, *, robot):
    """(cell status, reason) for a request that the API refused."""
    if steps:
        return "failed", f"refused, but the physics advanced {steps} steps"
    if robot == "go2":
        if status == 400 and any(words in message for words in ONE_ROBOT):
            return "passed", "refused for the robot, without motion"
        if status == 400 and any(words in message for words in PLANNER):
            return "inconclusive", "refused before the robot was considered: " + message
    if status == 400 and any(words in message for words in PLANNER + ONE_ROBOT):
        return "unsupported", message
    if status == 400 and "is a plain shape" in message:
        return "failed", message
    return "error", f"HTTP {status}: {message}"


def _gap(point, centre, half):
    return float(np.linalg.norm(np.maximum(np.abs(np.subtract(point, centre)) - half, 0.)))


def grade(trace):
    """Failures of one motion, from truth samples alone. An empty list means the chore physically happened.

    ``trace`` holds ``areas`` (name -> centre xy, half xy) and ``samples``, each with ``t`` and ``objects``
    (name -> pos, tilt in degrees, hand: touches the robot, rest: touches the world or another object).
    A sponge touching the table also records on_table, table_top and its vertical half_height.
    """
    samples, areas = trace.get("samples") or [], trace.get("areas") or {}
    if len(samples) < 2:
        return ["no_motion_recorded"]
    missing = [n for n in MASSES.values() if any(n not in s["objects"] for s in samples)]
    missing += [a for _, _, a in CHORE if a not in areas]
    if missing:
        return ["no_truth_for:" + ",".join(missing)]
    t = np.array([s["t"] for s in samples])
    tail = t >= t[-1] - 1.
    fail, legs = [], []
    for name, relation, area in CHORE:
        rows = [s["objects"][name] for s in samples]
        pos = np.array([r["pos"] for r in rows])
        hand, rest = (np.array([r[k] for r in rows], bool) for k in ("hand", "rest"))
        carried = hand & ~rest & (pos[:, 2] - pos[0, 2] >= LIFT)
        if not carried.any():
            fail.append(f"{name}:not_grasped_and_lifted")
            continue
        first, last = np.flatnonzero(carried)[[0, -1]]
        pickup = int(np.flatnonzero(hand)[0])
        released = next((k for k in range(last + 1, len(rows)) if rest[k] and not hand[k]), len(rows))
        legs.append((name, pickup, released))
        # Through to the landing, so that a drop after the last touch counts too.
        end = next((k for k in range(last + 1, len(rows)) if rest[k]), len(rows) - 1)
        span = slice(first, end + 1)
        since = np.maximum.accumulate(np.where(hand[span] | rest[span], t[span], -np.inf))
        if (t[span] - since).max() > AIR + 1e-6:
            fail.append(f"{name}:left_the_hand_in_the_air")
        if hand[tail].any() or hand[-1]:
            fail.append(f"{name}:not_released")
        if (not rest[tail].all() or np.ptp(pos[tail], axis=0).max() > STILL
                or max(r["tilt"] for r, at_end in zip(rows, tail) if at_end) > UPRIGHT):
            fail.append(f"{name}:not_stable")
        centre, half = areas[area]
        gap = _gap(pos[-1, :2], centre, half)
        if relation == "beside" and not 0. < gap <= BESIDE:
            fail.append(f"{name}:not_beside_{area}")
        if relation == "on" and (gap > 0. or any(
                not r.get("on_table") or "table_top" not in r or "half_height" not in r
                or not abs(r["pos"][2] - r["table_top"] - r["half_height"]) <= STILL
                for r, at_end in zip(rows, tail) if at_end)):
            fail.append(f"{name}:not_on_{area}")
    if len(legs) == 2 and not legs[0][2] < legs[1][1]:
        fail.append("wrong_order")
    for name in MASSES.values():
        rows = [s["objects"][name] for s in samples]
        pos = np.array([r["pos"] for r in rows])
        own = next((leg for leg in legs if leg[0] == name), None)
        if own is None:
            if any(r["hand"] for r in rows) or np.linalg.norm(pos - pos[0], axis=1).max() > DISTURBED:
                fail.append(f"{name}:disturbed")
            continue
        # Once set down, an object of the chore is preserved like any other.
        after = own[2]
        if after < len(rows) and np.linalg.norm(pos[after:] - pos[after], axis=1).max() > DISTURBED:
            fail.append(f"{name}:disturbed_after_release")
    return fail


def judge(trace):
    """Failures over every start of one request. Each episode in which the robot touched an object must pass alone."""
    episodes = [dict(areas=trace["areas"], samples=e) for e in trace["episodes"]
                if any(o["hand"] for s in e for o in s["objects"].values())]
    if not episodes:
        return ["no_motion_recorded"]
    fail = [f"start{k}:{f}" for k, episode in enumerate(episodes) for f in grade(episode)]
    if len(episodes) < STARTS:
        fail.append(f"only_{len(episodes)}_of_{STARTS}_starts")
    return fail


class Probe:
    """Watches mujoco.mj_step. It reads the physics and changes nothing."""

    def __init__(self, mj, every=10):
        self.mj, self.every, self.real = mj, every, mj.mj_step
        self.active, self.steps, self.episodes, self.areas, self.models = False, 0, [], {}, {}
        self.current = {}
        mj.mj_step = self.step

    def step(self, model, data, *args, **kwargs):
        self.real(model, data, *args, **kwargs)
        if not self.active or not model.nu:
            return
        self.steps += 1
        if self.steps % self.every == 1 or self.every == 1:
            self.sample(model, data)

    def start(self):
        self.active, self.steps, self.episodes, self.areas, self.current = True, 0, [], {}, {}

    def close(self):
        self.mj.mj_step = self.real

    def _names(self, model):
        mj = self.mj
        if id(model) not in self.models:
            props = {}
            for body in range(model.nbody):
                name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_BODY, body) or ""
                if name.startswith("prop_"):
                    mass = round(float(model.body_mass[body]), 2)
                    props[body] = MASSES.get(mass, name)
            self.models[id(model)] = model, props
        return self.models[id(model)][1]

    def sample(self, model, data):
        mj, props = self.mj, self._names(model)
        objects = {}
        def extent(g):
            """Vertical half-extent for a box in world coordinates."""
            return float(np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g])

        for body, name in props.items():
            up = float(data.xmat[body][8])
            objects[name] = dict(pos=[round(float(v), 5) for v in data.xpos[body]],
                                 tilt=round(float(np.degrees(np.arccos(np.clip(up, -1, 1)))), 2), hand=False, rest=False)
        table = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "env_table")
        for geoms in data.contact.geom:
            bodies = [int(model.geom_bodyid[g]) for g in geoms]
            for i, (mine, other) in enumerate((bodies, bodies[::-1])):
                if mine in props:
                    # Body 0 is the world; anything that is neither the world nor an object belongs to the robot.
                    objects[props[mine]]["rest" if other == 0 or other in props else "hand"] = True
                    if geoms[1-i] == table and props[mine] == "sponge":
                        # Both the sponge and the table in these fixtures are boxes.
                        objects["sponge"].update(on_table=True, table_top=float(data.geom_xpos[table, 2])+extent(table),
                                                 half_height=extent(geoms[i]))
        for area in {a for _, _, a in CHORE}:
            geom = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "env_" + area)
            if geom >= 0:
                half = np.abs(data.geom_xmat[geom].reshape(3, 3)) @ model.geom_size[geom]
                self.areas[area] = [data.geom_xpos[geom][:2].round(5).tolist(), half[:2].round(5).tolist()]
        t = round(float(data.time), 4)
        # One episode per simulator state; a reset puts its clock back.
        held = self.current.get(id(data))
        if held is None or t < held[1][-1]["t"]:
            held = self.current[id(data)] = data, []
            self.episodes.append(held[1])
        held[1].append(dict(t=t, objects=objects))


async def _worker(phase, out):
    import mujoco as mj
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    from pipeline.training.discovery_service import DiscoveryJobs, register_discovery
    from pipeline.training.room_service import RoomStore, register_rooms
    from pipeline.training.server import local_only

    probe = Probe(mj)
    store = RoomStore(out / "storage/rooms")
    jobs = DiscoveryJobs(out / "storage/discovery", store)
    app = web.Application(middlewares=[local_only], client_max_size=512 * 1024)
    register_rooms(app, "/api/training", store)
    register_discovery(app, "/api/training", jobs, asyncio.Lock(), lambda: jobs.active)
    client = TestClient(TestServer(app))
    await client.start_server()
    api, state_file, cells = "/api/training", out / "rooms.json", []

    async def call(method, path, **options):
        response = await client.request(method, api + path, **options)
        text = await response.text()
        try:
            return response.status, json.loads(text)
        except ValueError:
            return response.status, dict(error=text)

    async def submit(cell, body, *, robot, truth):
        started = time.monotonic()
        probe.start()
        status, reply = await call("POST", "/discovery", json=body)
        cell.update(request=body, http=status)
        if status == 202:
            await jobs.task
            _, run = await call("GET", "/discovery/" + reply["id"])
            probe.active = False
            trace = dict(areas=probe.areas, episodes=probe.episodes)
            failures = judge(trace) if truth else ["no_independent_truth_for_this_scene"]
            (out / f"trace-{phase}-{cell['id']}.json").write_text(json.dumps(trace))
            passed = run.get("status") == "passed" and not failures and robot != "go2"
            reason = run.get("error") or ("; ".join(failures) if failures else None)
            if run.get("status") == "passed" and failures:
                reason = "runtime reported success that truth does not confirm: " + "; ".join(failures)
            cell.update(source=run.get("source"), commands=run.get("commanded_control_steps"),
                        revalidation=run.get("revalidation"), steps=run.get("steps"), run_id=reply["id"],
                        status="passed" if passed else "failed", reason=reason, run_status=run.get("status"),
                        failure_code=run.get("failure_code"), grade=failures)
        else:
            probe.active = False
            verdict, reason = classify(status, reply.get("error", ""), probe.steps, robot=robot)
            cell.update(status=verdict, reason=reason)
        cell.update(physics_steps=probe.steps, seconds=round(time.monotonic() - started, 3))
        cells.append(cell)

    async def upload(name):
        folder = out / "fixtures"
        status, reply = await call("PUT", "/rooms/scans", params=dict(name=name + ".spz"),
                                   data=(folder / f"{name}.spz").read_bytes())
        assert status == 200, reply
        status, record = await call("POST", "/rooms", json=json.loads((folder / f"{name}.json").read_text()))
        assert status == 201, record
        return record

    try:
        if phase == "first":
            state = {name: await upload(name) for name in ROOMS}
            state = {name: dict(id=r["id"], digest=r["digest"]) for name, r in state.items()}
        else:
            state = json.loads(state_file.read_text())
            for name, room in state.items():
                _, record = await call("GET", "/rooms/" + room["id"])
                assert record["digest"] == room["digest"], "the room did not survive the restart"
                for item in record["objects"]:
                    if item["label"] == "sponge":
                        item["position"][0] -= .04
                status, changed = await call("POST", "/rooms/" + room["id"],
                                             json=dict(baseDigest=room["digest"], objects=record["objects"]))
                assert status == 200, changed
                room.update(digest=changed["digest"], old_digest=room["digest"])

        readiness = {}
        for name, room in state.items():
            status, report = await call("POST", f"/rooms/{room['id']}/check", json=dict(digest=room["digest"]))
            readiness[name] = dict(ready=status == 200 and report.get("ready"),
                                   problems=[p["message"] for p in report.get("problems", [])])

        for place in (*ROOMS, "kitchen"):
            for robot in ("g1", "so101", "go2"):
                cell = dict(id=f"{place}-{robot}", place=place, robot=robot, check="original_prompt")
                if place != "kitchen" and not readiness[place]["ready"]:
                    cells.append(dict(cell, status="error", reason="room not ready: " + "; ".join(readiness[place]["problems"]),
                                      physics_steps=0))
                    continue
                if place == "kitchen":
                    body = dict(room="kitchen", task=PROMPT, controller="steps")
                else:
                    body = dict(room=state[place]["id"], room_digest=state[place]["digest"], task=PROMPT)
                body["robot"] = robot
                await submit(cell, body, robot=robot, truth=place != "kitchen")

        if phase == "replay":
            for name, room in state.items():
                cell = dict(id=f"{name}-stale", place=name, robot="g1", check="stale_room_version")
                probe.start()
                status, reply = await call("POST", "/discovery", json=dict(room=room["id"], room_digest=room["old_digest"],
                                                                          task=PROMPT))
                probe.active = False
                ok = status == 409 and reply.get("code") == "stale_revision" and not probe.steps
                cells.append(dict(cell, status="passed" if ok else "failed", http=status, reason=reply.get("error"),
                                  physics_steps=probe.steps))
        else:
            # A supported single placement must also respect the requested robot.
            cell = dict(id="kitchen-go2-robot-field", place="kitchen", robot="go2", check="robot_field",
                        request=dict(room="kitchen", task=PROBE, controller="steps", robot="go2"))
            probe.start()
            status, reply = await call("POST", "/discovery", json=cell["request"])
            if status == 202:
                # Also the control for the probe: an accepted run has to show physics steps.
                deadline = time.monotonic() + 120
                while not probe.steps and not jobs.task.done() and time.monotonic() < deadline:
                    await asyncio.sleep(.05)
                jobs.stop(reply["id"])
                await jobs.task
                _, run = await call("GET", "/discovery/" + reply["id"])
                cell.update(status="failed", run_status=run.get("status"), run_error=run.get("error"),
                            reason="accepted: the robot field is ignored for step requests (run then cancelled)")
            else:
                ok = classify(status, reply.get("error", ""), probe.steps, robot="go2")[0] == "passed"
                cell.update(status="passed" if ok else "error", reason=reply.get("error"))
            probe.active = False
            cells.append(dict(cell, http=status, physics_steps=probe.steps))
        state_file.write_text(json.dumps(state))
        (out / f"cells-{phase}.json").write_text(json.dumps(dict(readiness=readiness, cells=cells), indent=1))
    finally:
        probe.close()
        await jobs.shutdown()
        await client.close()


def _not_run(cells):
    accepted = any(c.get("http") == 202 and c["check"] == "original_prompt" for c in cells)
    why = ("not part of this smoke pass" if accepted else
           "the original request is refused before planning, so this cell cannot be reached")
    names = ["ambiguous-object", "absent-object", "saved-skill-replay"] + ([] if accepted else ["three-starts"])
    return [dict(id=name, status="not_run", reason=why) for name in names]


def qualify(out):
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit("Choose a new, empty folder.")
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / ".morpheus/qa"):
        raise SystemExit("Keep run data outside the repository.")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fixtures").mkdir()
    runpy.run_path(str(FIXTURES / "make.py"))["build"](out / "fixtures")
    report = dict(prompt=PROMPT, phases={})
    for phase in ("first", "replay"):
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--out", str(out), "--worker", phase],
                              cwd=ROOT, capture_output=True, text=True, timeout=1800)
        (out / f"worker-{phase}.log").write_text(done.stdout + done.stderr)
        if done.returncode:
            raise SystemExit(f"The {phase} worker failed, see {out / f'worker-{phase}.log'}")
        report["phases"][phase] = json.loads((out / f"cells-{phase}.json").read_text())
    cells = [c for p in report["phases"].values() for c in p["cells"]]
    report["not_run"] = _not_run(cells)
    report["counts"] = {s: sum(c["status"] == s for c in cells + report["not_run"])
                        for s in ("passed", "failed", "unsupported", "inconclusive", "not_run", "error")}
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report["code"] = dict(commit=git("rev-parse", "HEAD"), runtime_changed=bool(git("status", "--porcelain", "--", "pipeline", "src")))
    report["thresholds"] = dict(starts=STARTS, air_s=AIR, lift_m=LIFT, beside_m=BESIDE, still_m=STILL, upright_deg=UPRIGHT, disturbed_m=DISTURBED)
    report["invocation"] = [Path(sys.executable).name, "scripts/qualify-room-chore.py", "--out", str(out)]
    inputs = [Path(__file__).resolve(), FIXTURES / "make.py", ROOT / "scripts/make-room-fixtures.py"]
    report["sha256"] = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    report["fixtures"] = {p.name: digest(p) for p in sorted((out / "fixtures").iterdir())}
    (out / "scores.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "scores.sha256").write_text(f"{digest(out / 'scores.json')}  scores.json\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--worker", choices=("first", "replay"))
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(ROOT))
        asyncio.run(_worker(args.worker, args.out.resolve()))
        return
    report = qualify(args.out)
    for phase, result in report["phases"].items():
        for c in result["cells"]:
            print(f"{phase:7} {c['id']:28} {c['status']:12} steps={c.get('physics_steps', '-')} {(c.get('reason') or '')[:90]}")
    print(report["counts"])


if __name__ == "__main__":
    main()
