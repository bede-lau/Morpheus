"""Browser verification of kitchen manipulation in the Rustic kitchen.

For each task, types it into the Discover page, submits it through the real
discovery API, and requires a passed manipulation result whose recorded frames
and evidence agree on the physical effect: the passive cupboard door opened by
handle contact and still open at the end, and the unfamiliar object lifted with
both hands, off its support, with at least a newton of force on each of two
fingers for a sustained moment. Replay must visibly move the canvas and work again
after reloading the run URL. The UI and service must be running.

The checks in check() are shared with scripts/audit-manipulation.py and
tests/test_manipulation_properties.py. Result schema (job of kind "manipulation"):
  goals        [{type: "open", joint, min_angle_deg}, {type: "lift", object, min_height, hold_s, bilateral, unsupported}]
  evidence     door_angle_max_deg, door_angle_final_deg, handle_contact_s, lift_height_max, lift_sustained_s,
               bilateral_contact_s, unsupported_s, finger_force.{left,right}.{min,mean}, object.{...}, hinge.{...}
  revalidation {passed, total, as_is, replanned, cases: [{variation, success, mode}]}
  frames       20 Hz [{time, phase, door?: {angle (radians), pos, quat}, objects?: [{name, shape, size, pos, quat}], geoms}]
Frames have no door in a lift-only run and no objects in an open-only run. Frames
carry no contacts, so grip and support come from the evidence and are
cross-checked against what the frames show.
"""
import argparse
from io import BytesIO
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


TASKS = ("Open the cupboard", "Pick up the unfamiliar object", "Open the cupboard and pick up the unfamiliar object inside")
# "refine" is a live searching status, not a failure.
TERMINAL = ("failed", "fault", "cancelled", "partial", "interrupted")
API = "/api/training/discovery"
KIND = "manipulation"
# Requirements fixed here regardless of the goal values.
MIN_FINGER_FORCE = 1.    # newtons on each finger while held
MIN_HANDLE_CONTACT = .05 # seconds the handle must be held, as the engine requires
STILL_MOVED = .001       # metres an object may drift in an open-only run
STILL_TURNED = 1.        # degrees a door may turn in a lift-only run
EPSILON = 1e-6           # metres of floating rounding only
AGREE_ANGLE = 1.         # degrees between frames and evidence, for the final angle
PEAK_ANGLE = 10.         # degrees a door may peak between two 50 ms frames
PEAK_HEIGHT = .03        # metres an object may rise between two 50 ms frames
AGREE_SECONDS = .1       # seconds between frames and evidence
FRAME_HZ = 20.


def is_poll(url, ident, api=API):
    """Only the poll of our own job is read; examples and other paths are not."""
    return urlsplit(url).path == api + "/" + ident


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


def mode_of(task, mode):
    """open, lift or both: from --mode, or inferred from the task words when auto."""
    if mode != "auto":
        return mode
    door, lift = "cupboard" in task.lower(), "pick up" in task.lower()
    assert door or lift, ("Cannot tell open from lift in this task; pass --mode", task)
    return "both" if door and lift else "open" if door else "lift"


def frames_of(job):
    """Recorded trajectory wherever the result keeps it."""
    for holder in (job, job.get("skill") or {}, job.get("manipulation") or {}):
        frames = holder.get("frames")
        if isinstance(frames, list) and frames:
            return frames
    return []


def number(value, label):
    assert isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), ("Not a finite number", label, value)
    return float(value)


def pose_ok(thing, label):
    pos, quat = thing.get("pos"), thing.get("quat")
    assert isinstance(pos, list) and len(pos) == 3 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pos), ("Bad position", label, pos)
    if "quat" in thing or quat is not None:
        assert isinstance(quat, list) and len(quat) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in quat), ("Bad quaternion", label, quat)
        assert abs(math.hypot(*quat) - 1) < 1e-3, ("Quaternion is not normalized", label, quat)


def longest_run(flags, times):
    """Longest stretch of consecutive qualifying frames, in seconds."""
    best, run, began, span = 0., 0, None, None
    for ok, t in zip(flags, times):
        if ok:
            run, began = run + 1, (began if run else t)
            if t - began >= best:
                best, span = t - began, [round(began, 2), round(t, 2)]
        else:
            run, began = 0, None
    return best, span


def check_frames(frames, minimum):
    """Shape of the record: 20 Hz, strictly increasing, same objects and door throughout."""
    assert isinstance(frames, list) and len(frames) >= minimum, ("Too few recorded frames", len(frames))
    times, names, has_door = [], None, None
    for f in frames:
        assert isinstance(f.get("time"), (int, float)) and math.isfinite(f["time"]), ("Bad frame time", f.get("time"))
        objects = f.get("objects")
        assert isinstance(objects, list), ("Frame has no objects list", f.get("time"))
        seen = [o.get("name") for o in objects]
        assert all(isinstance(n, str) and n for n in seen) and len(set(seen)) == len(seen), ("Object names", seen)
        if names is None:
            names = set(seen)
        assert set(seen) == names, ("Objects changed between frames", seen, sorted(names))
        for o in objects:
            pose_ok(o, o.get("name"))
        if has_door is None:
            has_door = "door" in f
        assert has_door == ("door" in f), ("Door comes and goes between frames", f.get("time"))
        if has_door:
            pose_ok(f["door"], "door")
            number(f["door"].get("angle"), "door.angle")
        times.append(f["time"])
    assert all(b > a for a, b in zip(times, times[1:])), "Frame times are not strictly increasing"
    # Every sample but the last is on the regular 20 Hz grid. The last is the terminal frame:
    # marked with progress exactly 1, at the end of the simulation, so possibly under 50 ms after
    # the sample before it. It is the pose the final evidence must agree with.
    assert all(abs(t - i / FRAME_HZ) <= 1e-3 for i, t in enumerate(times[:-1])), "Samples before the terminal frame are not at 20 Hz"
    assert times[-1] - times[-2] <= 1 / FRAME_HZ + 1e-3, ("Terminal frame is later than one sample", times[-2:])
    assert frames[-1].get("progress") == 1.0, ("Last frame is not the terminal frame", frames[-1].get("progress"))
    assert all(isinstance(f.get("progress"), (int, float)) and f["progress"] < 1 for f in frames[:-1]), "A frame before the end claims progress 1"
    return times, sorted(names), has_door


def door_angles(frames):
    """Door angle per frame in degrees; the record keeps radians."""
    return [math.degrees(number(f["door"]["angle"], "door.angle")) for f in frames]


def door_check(goal, evidence, frames, angles=None):
    """The passive door opened by handle contact, past the goal angle, and is still open at the end."""
    minimum = number(goal.get("min_angle_deg", 45), "min_angle_deg")
    handle = number(evidence.get("handle_contact_s"), "handle_contact_s")
    assert handle >= MIN_HANDLE_CONTACT, ("The handle was held for only %.3f s" % handle, MIN_HANDLE_CONTACT)
    angles = door_angles(frames) if angles is None else angles
    top, final = max(angles), angles[-1]
    reported_max = number(evidence.get("door_angle_max_deg"), "door_angle_max_deg")
    reported_final = number(evidence.get("door_angle_final_deg"), "door_angle_final_deg")
    # Evidence is measured every physics step, frames every 50 ms, so the evidence may show a
    # brief peak the frames miss. It may never show less, nor more than one frame's swing.
    assert 0 <= reported_max - top <= PEAK_ANGLE, \
        ("Frames and evidence disagree on the door angle", top, reported_max)
    # The record ends on the exact terminal frame, so both must show the same final angle.
    assert abs(final - reported_final) <= AGREE_ANGLE, \
        ("Frames and evidence disagree on the final door angle", final, reported_final)
    assert min(top, reported_max) >= minimum, ("Door opened only %.1f degrees" % min(top, reported_max), minimum)
    assert min(final, reported_final) >= minimum, ("Door is not still open at the end", final, reported_final, minimum)
    hinge = evidence.get("hinge")
    assert isinstance(hinge, dict) and hinge.get("side") in ("left", "right"), ("No hinge description", hinge)
    # A passive hinge resists motion; with neither damping nor friction the door would not stay put.
    damping, friction = number(hinge.get("damping", 0), "hinge.damping"), number(hinge.get("friction", 0), "hinge.friction")
    assert damping > 0 or friction > 0, ("Hinge has neither damping nor friction; the door is not passive", hinge)
    assert goal.get("joint", "cupboard_hinge") == "cupboard_hinge", ("Unexpected hinge joint", goal.get("joint"))
    return dict(joint=goal.get("joint"), openedDegrees=round(top, 1), evidenceMaxDegrees=round(reported_max, 1),
                finalDegrees=round(final, 1), minimum=minimum,
                handleContactSeconds=handle, minimumHandleContact=MIN_HANDLE_CONTACT, hinge=hinge)


def lift_heights(goal, frames):
    """Height of the lifted object above its start, per frame."""
    name = goal.get("object", "unfamiliar")
    assert any(o["name"] == name for o in frames[0]["objects"]), ("Lifted object not in the frames", name, [o["name"] for o in frames[0]["objects"]])
    start = next(o["pos"][2] for o in frames[0]["objects"] if o["name"] == name)
    return [next(o["pos"][2] for o in f["objects"] if o["name"] == name) - start for f in frames]


def lift_check(goal, evidence, frames, heights=None, times=None):
    """A sustained, unsupported lift with two fingers and a newton of force on each."""
    minimum = number(goal.get("min_height", .08), "min_height")
    hold = number(goal.get("hold_s", .5), "hold_s")
    assert goal.get("bilateral") is not False and goal.get("unsupported") is not False, ("Lift goal is not bilateral and unsupported", goal)
    heights = lift_heights(goal, frames) if heights is None else heights
    times = [f["time"] for f in frames] if times is None else times
    sustained, span = longest_run([h > minimum for h in heights], times)
    top = max(heights)
    reported_top = number(evidence.get("lift_height_max"), "lift_height_max")
    reported_sustained = number(evidence.get("lift_sustained_s"), "lift_sustained_s")
    bilateral = number(evidence.get("bilateral_contact_s"), "bilateral_contact_s")
    unsupported = number(evidence.get("unsupported_s"), "unsupported_s")
    # Evidence is measured every physics step and frames every 50 ms, so the true peak may sit between
    # two samples and show only in the evidence. It can never be lower than a sampled height.
    assert -EPSILON <= reported_top - top <= PEAK_HEIGHT, ("Frames and evidence disagree on the lift height", top, reported_top)
    assert abs(sustained - reported_sustained) <= AGREE_SECONDS, ("Frames and evidence disagree on the sustained lift", sustained, reported_sustained)
    assert min(top, reported_top) > minimum, ("Object was lifted only %.3f m" % min(top, reported_top), minimum)
    assert sustained >= hold, ("Frames show the lift sustained for only %.3f s" % sustained, hold)
    # The engine's own longest qualifying interval must also cover the hold.
    assert reported_sustained >= hold, ("Solver held the lift for only %.3f s" % reported_sustained, hold)
    # Both fingers must have held it, off its support, for at least as long as it was up.
    assert bilateral >= hold and unsupported >= hold, ("Grip was not bilateral and unsupported for the hold", bilateral, unsupported)
    assert bilateral + AGREE_SECONDS >= sustained and unsupported + AGREE_SECONDS >= sustained, \
        ("Contact time is shorter than the sustained lift", bilateral, unsupported, sustained)
    force = evidence.get("finger_force")
    assert isinstance(force, dict) and all(isinstance(force.get(side), dict) for side in ("left", "right")), ("No finger forces", force)
    weakest = {}
    for side in ("left", "right"):
        low = number(force[side].get("min"), f"finger_force.{side}.min")
        mean = number(force[side].get("mean"), f"finger_force.{side}.mean")
        assert low >= MIN_FINGER_FORCE, (f"{side} finger force fell to {low:.3f} N while held", MIN_FINGER_FORCE)
        assert mean >= low, ("Mean force below minimum force", side, mean, low)
        weakest[side] = dict(min=round(low, 3), mean=round(mean, 3))
    obj = evidence.get("object")
    assert isinstance(obj, dict) and obj.get("shape") and obj.get("mass"), ("No description of the unfamiliar object", obj)
    return dict(object=goal.get("object", "unfamiliar"), liftMetres=round(top, 4), evidenceMaxMetres=round(reported_top, 4), minimum=minimum,
                sustainedSeconds=round(sustained, 3), interval=span, bilateralSeconds=bilateral,
                unsupportedSeconds=unsupported, fingerForce=weakest, described=dict(shape=obj["shape"], mass=obj["mass"]))


def check(goals, evidence, frames, mode, minimum=2):
    """All physical requirements for one finished run. Raises AssertionError on any failure.

    `goals` are the run's goals, `evidence` and `frames` what the engine reported for it,
    and `mode` open, lift or both, which also says what had to stay still.
    """
    assert isinstance(goals, list) and goals, "No goals"
    types = [g.get("type") for g in goals]
    wanted = {"open": ["open"], "lift": ["lift"], "both": ["open", "lift"]}[mode]
    assert sorted(types) == sorted(wanted), ("Goals do not match the run", types, wanted)
    assert isinstance(evidence, dict) and evidence, "No evidence"
    times, names, has_door = check_frames(frames, minimum)
    summary = dict(mode=mode, frames=len(frames), seconds=round(times[-1], 2))
    for goal in goals:
        if goal["type"] == "open":
            summary["door"] = door_check(goal, evidence, frames)
        else:
            summary["lift"] = lift_check(goal, evidence, frames)
    # Open-only: nothing else may move. Lift-only: the door may not turn.
    if mode == "open" and names:
        drift = max(math.dist(o["pos"], next(p["pos"] for p in frames[0]["objects"] if p["name"] == o["name"]))
                    for f in frames for o in f["objects"])
        assert drift <= STILL_MOVED, ("An object moved in an open-only run", round(drift, 4))
        summary["objectDrift"] = round(drift, 5)
    if mode == "lift" and has_door:
        turned = max(door_angles(frames)) - door_angles(frames)[0]
        assert turned <= STILL_TURNED, ("The door turned in a lift-only run", round(turned, 2))
        summary["doorTurn"] = round(turned, 3)
    return summary


def evaluate(job, args, task, frames):
    """Job-level checks, then the physical ones."""
    mode = mode_of(task, args.mode)
    assert job.get("status") == "passed", (job.get("status"), job.get("error"))
    assert job.get("kind") == KIND, ("Job is not a manipulation job", job.get("kind"))
    assert job.get("task") == task, ("Job task differs from the submitted task", job.get("task"))
    assert job.get("room") == args.room, ("Job room differs", job.get("room"))
    held = job.get("revalidation")
    assert isinstance(held, dict) and held.get("total", 0) > 0, ("No revalidation", held)
    cases = held.get("cases")
    assert isinstance(cases, list) and len(cases) == held["total"], ("Revalidation cases missing", held)
    assert sum(c.get("success") is True for c in cases) == held["total"] == held.get("passed"), ("Revalidation did not all pass", held)
    # The frozen and replanned counts must add up to the cases actually recorded.
    frozen = sum(c.get("mode") == "frozen" for c in cases)
    replanned = sum(c.get("mode") == "replanned" for c in cases)
    assert frozen == held.get("as_is") and replanned == held.get("replanned") and frozen + replanned == len(cases), ("Revalidation counts disagree", held)
    summary = check(job.get("goals"), job.get("evidence"), frames, mode, args.min_frames)
    summary.update(task=task, goals=job.get("goals"), revalidation={k: held[k] for k in ("passed", "total", "as_is", "replanned")})
    return summary


def run(browser, args, task):
    name = f"manipulation-{slug(task)}"
    size = {"width": 1360, "height": 850}
    page = browser.new_page(viewport=size, record_video_dir=str(args.out), record_video_size=size)
    page.set_default_timeout(60000)
    # Scratch for replay ticks: the only folder this script ever removes.
    ticks = Path(tempfile.mkdtemp(prefix=".ticks-", dir=args.out))
    errors, posts, state, shots = [], [], {"job": {}, "id": ""}, []
    page.on("pageerror", lambda exc: errors.append(f"page: {exc}"))
    page.on("console", lambda msg: errors.append(f"console: {msg.text} {msg.location.get('url', '')}") if msg.type == "error" else None)
    page.on("requestfailed", lambda req: errors.append(f"request failed: {req.url} {req.failure}"))
    # No network is needed for text; answer the font stylesheet so its import does not error.
    page.route("https://fonts.googleapis.com/**", lambda route: route.fulfill(status=200, content_type="text/css", body=""))
    page.on("request", lambda req: posts.append(f"{req.method} {req.url}") if req.method == "POST" else None)

    def response(reply):
        if reply.request.method == "GET" and state["id"] and is_poll(reply.url, state["id"], args.api):
            state["job"] = reply.json() if reply.ok else dict(status="failed", error=reply.text()[:300])

    def snap(tag):
        page.screenshot(path=str(args.out / f"{name}-{tag}.png"), full_page=True)

    # The real scan marks its canvas once the kitchen layer is in.
    canvas = page.locator("canvas[data-kitchen=ready]" if args.room == "kitchen" else "canvas").first
    previous = [None]

    def change():
        """Mean pixel change of the canvas since the previous sample (0-255)."""
        image = np.asarray(Image.open(BytesIO(canvas.screenshot())).convert("RGB"), dtype=np.float32)
        delta = 0. if previous[0] is None else float(np.abs(image - previous[0]).mean())
        previous[0] = image
        return delta

    def replay(label):
        """Press Replay and sample the canvas until it is still again.

        A replay may last about a second, so the canvas is sampled on every
        turn and a tick is saved as soon as motion is seen."""
        changes = []
        # The first sample is the still picture before Replay, so the first change is measured against it.
        change()
        page.get_by_role("button", name=args.replay_label, exact=True).click()
        start, moving, ticked, last_motion = monotonic(), 0, False, None
        while True:
            delta = change()
            changes.append(round(delta, 3))
            if delta > args.motion:
                moving, last_motion = moving + 1, monotonic()
                if not ticked:  # one tick image per replay
                    ticked = True
                    path = ticks / f"{len(shots):04d}.png"
                    page.screenshot(path=str(path))
                    shots.append(path)
                    snap(f"{label}-start")
            # Stillness is measured on the wall clock, not per loop turn.
            if last_motion and monotonic() - last_motion >= args.still_seconds:
                assert moving >= args.min_motion, ("Replay was not visible", changes[:12])
                return changes
            assert monotonic() - start < args.replay_timeout, ("Replay showed no visible motion", changes[-10:])
            page.wait_for_timeout(30)

    page.on("response", response)
    try:
        page.goto(f"{args.url}/?view={args.view}&room={args.room}", wait_until="domcontentloaded")
        canvas.wait_for()
        field = page.locator(f'textarea[{args.task_selector}]')
        field.fill(task)
        assert field.input_value() == task
        page.wait_for_timeout(1200)
        snap("initial")
        with page.expect_response(lambda r: urlsplit(r.url).path == args.api and r.request.method == "POST") as sent:
            page.get_by_role("button", name=args.submit_label, exact=True).click()
        created = sent.value
        assert created.ok, (created.status, created.text()[:300])
        body = created.request.post_data_json
        assert body.get("task") == task and body.get("room") == args.room, body
        state["job"] = created.json()
        state["id"] = str(state["job"].get("id", ""))
        assert len(state["id"]) == 24, "Response has no job id"
        deadline = monotonic() + args.timeout
        while state["job"].get("status") != "passed":
            job = state["job"]
            found = page.locator('[role="alert"]').all_inner_texts()
            assert not errors and not found, (errors, found)
            assert monotonic() < deadline, ("Timed out waiting for the run", job.get("status"), job.get("progress"))
            assert job.get("status") not in TERMINAL, (job.get("status"), job.get("error"))
            page.wait_for_timeout(200)
        job = state["job"]
        frames = frames_of(job)
        snap("passed")
        summary = evaluate(job, args, task, frames)
        # Replay only starts on request; it is not assumed to play by itself.
        page.get_by_role("button", name=args.replay_label, exact=True).wait_for(timeout=15000)
        before = len(posts)
        changes = replay("replay")
        snap("replay-end")
        # The run URL reloads the saved result and replays again, without a new job.
        run_url = page.url
        assert state["id"] in run_url, ("Run URL does not name the job", run_url)
        page.goto(run_url, wait_until="domcontentloaded")
        canvas.wait_for()
        page.get_by_role("button", name=args.replay_label, exact=True).wait_for(timeout=30000)
        assert len(posts) == before == 1, ("Reloading the run resubmitted the task", posts)
        changes_again = replay("reload")
        snap("reload-end")
        assert not errors, errors
        # Neither replay nor the reload sent another command.
        assert len(posts) == before == 1, ("A replay or the reload submitted another job", posts)
        # One tick per replay: the first from the initial replay, the second from the replay after reload.
        assert len(shots) == 2 and shots[0] != shots[1] and all(path.is_file() for path in shots), ("Tick images", shots)
        for tag, path in (("carry", shots[0]), ("reload-carry", shots[1])):
            shutil.copyfile(path, args.out / f"{name}-{tag}.png")
        summary.update(posts=posts, replay=dict(changes=changes, reloadChanges=changes_again), runUrl=run_url)
        print(json.dumps(summary, indent=2, default=str), flush=True)
        (args.out / f"{name}.json").write_text(json.dumps(dict(summary=summary, job=job), indent=2, default=str))
        return summary
    except Exception:
        (args.out / f"{name}-failed.json").write_text(json.dumps(dict(job=state["job"], errors=errors, posts=posts), indent=2, default=str))
        snap("failure")
        print(page.locator("body").inner_text()[-800:], errors, flush=True)
        raise
    finally:
        page.close()
        if page.video:
            page.video.path().replace(args.out / f"{name}.webm")
        shutil.rmtree(ticks, ignore_errors=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--task", nargs="+", default=list(TASKS), help="One or more tasks; each gets its own run")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/manipulation"))
    parser.add_argument("--room", default="kitchen")
    parser.add_argument("--mode", default="auto", choices=["auto", "open", "lift", "both"],
                        help="Goals to require; auto reads them from the task words. One mode for every --task")
    parser.add_argument("--view", default="discover", help="Page view name in the URL")
    parser.add_argument("--api", default=API, help="Job API path; POST creates, GET /{id} polls")
    parser.add_argument("--task-selector", default='id="discovery-task"', help="Attribute selector of the task textarea")
    parser.add_argument("--submit-label", default="Discover", help="Accessible name of the submit button")
    parser.add_argument("--replay-label", default="Replay", help="Accessible name of the replay button")
    parser.add_argument("--timeout", type=float, default=600, help="Seconds for a run to reach passed")
    parser.add_argument("--replay-timeout", type=float, default=45, help="Seconds to see motion and a still end after Replay")
    parser.add_argument("--still-seconds", type=float, default=1.5, help="Still canvas that ends a replay")
    parser.add_argument("--min-motion", type=int, default=2, help="Moving canvas samples a replay must show")
    parser.add_argument("--motion", type=float, default=.2, help="Mean canvas pixel change that counts as motion")
    parser.add_argument("--min-frames", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
        outcomes = []
        # Every task gets its run, so one failure does not hide the others.
        for task in args.task:
            try:
                summary = run(browser, args, task)
                outcomes.append(dict(task=task, verdict="passed"))
            except Exception as exc:
                print(f"FAILED {task}: {str(exc)[:600]}", flush=True)
                outcomes.append(dict(task=task, verdict="failed", error=str(exc)[:600]))
            print(json.dumps(outcomes[-1]), flush=True)
        browser.close()
    failed = [o["task"] for o in outcomes if o["verdict"] != "passed"]
    print(json.dumps(dict(passed=len(outcomes) - len(failed), failed=failed), indent=1), flush=True)
    raise SystemExit(1 if failed else 0)
