"""Browser verification of the G1 pick-and-place skill in the Rustic kitchen.

Drives the normal task textarea and the Train and watch button. Learning must
end in a passed job whose skill holds the learned frames; the page then
replays the trajectory locally, with no further job command. The replay must
be visible, pause and resume, and play again. The UI and training service
must be running.
"""
import argparse
from io import BytesIO
import json
import math
import re
import shutil
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright


TASK = "Pick up the bowl and move it to the oven"
LEARNING = ("checking", "designing", "training", "testing")
PASSED = "Verified · task completed"


def dist(a, b):
    return math.dist(a[:2], b[:2])


def sustained_carry(frames, start, end, min_lift):
    first = previous = None
    for frame in frames:
        bowl = frame["bowl"]
        t, from_pick, to_place = frame["time"], dist(start, bowl), dist(end, bowl)
        if bowl[2] < start[2] + min_lift or min(from_pick, to_place) <= .1:
            first = previous = None
            continue
        if (previous is None or t - previous[0] > .15
                or from_pick < previous[1] - .005 or to_place > previous[2] + .005):
            first = (t, from_pick, to_place)
        if t - first[0] >= .25 and from_pick - first[1] >= .08 and first[2] - to_place >= .08:
            return True
        previous = (t, from_pick, to_place)
    return False


def evaluate(job, args, kitchen, frames):
    assert job.get("status") == "passed" and not job.get("active"), job.get("status")
    skill = job.get("skill")
    assert isinstance(skill, dict), "Final job has no skill"
    target, history = skill.get("target"), skill.get("history")
    metrics, params, validations = skill.get("metrics"), skill.get("params"), skill.get("validations")
    assert skill.get("passed") is True, "Skill is not marked passed"
    assert isinstance(history, list) and history, "Empty learning history"
    assert all(isinstance(row, (dict, list)) and row for row in history), history[:2]
    assert isinstance(metrics, dict) and metrics, "No learning metrics"
    assert isinstance(params, dict) and params, "No learned parameters"
    # Held-out checks: the policy must have placed the bowl at targets it was not searched on.
    assert isinstance(validations, list) and len(validations) >= args.min_validations, ("No held-out validations", validations)
    assert all(isinstance(v, dict) and (v.get("success") is True or v.get("status") in ("passed", "success")) for v in validations), validations
    assert isinstance(target, list) and len(target) == 3 and all(math.isfinite(v) for v in target), target
    assert isinstance(frames, list) and len(frames) >= 20, ("skill.frames is not a recorded trajectory", len(frames))
    for f in frames:
        assert len(f["bowl"]) == 3 and f["phase"] and f["geoms"], f
        if "quat" in f:
            assert len(f["quat"]) == 4, f
    times = [f["time"] for f in frames]
    assert all(math.isfinite(t) for t in times) and times == sorted(times), "Frame times are not ordered"

    # The free bowl starts on the mapped counter and never jumps between frames.
    start, end = frames[0]["bowl"], frames[-1]["bowl"]
    assert dist(start, kitchen["items"]["bowl"]["position"]) < .1, ("Bowl did not start at the mapped spot", start)
    for a, b in zip(frames, frames[1:]):
        assert math.dist(a["bowl"], b["bowl"]) < .2, ("Bowl teleported", a, b)
    moved = dist(start, end)
    lift = max(f["bowl"][2] for f in frames) - start[2]
    assert moved >= args.min_move, f"Bowl moved only {moved:.3f} m"
    assert lift >= args.min_lift, f"Bowl rose only {lift:.3f} m"
    assert sustained_carry(frames, start, end, args.min_lift), "No sustained elevated carry between lift and release"
    assert len({f["phase"] for f in frames}) >= 3, "Pick, carry and release phases are not distinguishable"

    # Settled: the last half second barely moves. The bowl center rests one
    # half-height above the support, so it was placed, never dropped through it.
    tail = [f for f in frames if f["time"] >= times[-1] - .5]
    assert len(tail) >= 6 and all(math.dist(f["bowl"], tail[0]["bowl"]) < .005 for f in tail), "Bowl did not settle"
    rest = abs(end[2] - (target[2] + args.bowl_half_height))
    assert rest < .03, ("Bowl center is not a half-height above the support", end, target, round(rest, 3))
    error = dist(end, target)
    assert error < args.tolerance, f"Bowl stopped {error:.3f} m from the target"
    # The target itself is checked against the oven known independently of the job.
    from_oven = dist(target, args.oven)
    assert from_oven < args.oven_radius, f"Target is {from_oven:.3f} m from the oven at {args.oven}"
    return dict(status=job["status"], request=job.get("request"), frames=len(frames), seconds=round(times[-1], 2),
                moved=round(moved, 3), lift=round(lift, 3), targetError=round(error, 3), restHeight=round(rest, 3),
                targetFromOven=round(from_oven, 3), phases=sorted({f["phase"] for f in frames}), history=len(history),
                metrics=metrics, params=params, target=target, validations=validations,
                log=[entry["message"] for entry in job.get("logs", [])])


def run(browser, args):
    name = "g1-kitchen-skill"
    ticks = args.out / "ticks"
    size = {"width": 1360, "height": 850}
    page = browser.new_page(viewport=size, record_video_dir=str(args.out), record_video_size=size)
    page.set_default_timeout(60000)
    errors, posts, seen, state = [], [], {}, {"job": {}}
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda msg: errors.append(f"console: {msg.text} {msg.location.get('url', '')}") if msg.type == "error" else None)
    page.on("requestfailed", lambda req: errors.append(f"request failed: {req.url} {req.failure}"))
    # No network is needed for text; answer the font stylesheet so its import does not error.
    page.route("https://fonts.googleapis.com/**", lambda route: route.fulfill(status=200, content_type="text/css", body=""))
    page.on("request", lambda req: posts.append(req.url) if req.method == "POST" and "/api/training" in req.url else None)

    def response(reply):
        # The page polls the job; keep the newest snapshot without touching the UI flow.
        # Only job polls carry JSON; assets and the kitchen map use other paths.
        if reply.request.method == "GET" and re.fullmatch(r"/api/training/[a-f0-9]{24}", urlsplit(reply.url).path):
            state["job"] = reply.json() if reply.ok else dict(status="failed", logs=[], error=reply.text()[:300])

    def snap(tag):
        page.screenshot(path=str(args.out / f"{name}-{tag}.png"), full_page=True)

    # Live replay controls of the recorded trajectory.
    bar = page.get_by_role("group", name="Recorded trajectory")
    clock = bar.locator("#skill-progress")
    control = bar.locator("#skill-play")
    canvas = page.locator(".train-canvas canvas").first
    previous = [None]

    def time_now():
        return float(clock.get_attribute("value"))

    def sample():
        """Mean pixel change of the simulation canvas since the previous sample (0-255)."""
        image = np.asarray(Image.open(BytesIO(canvas.screenshot())).convert("RGB"), dtype=np.float32)
        change = 0. if previous[0] is None else float(np.abs(image - previous[0]).mean())
        previous[0] = image
        return change

    def play_out(pause_at):
        """Watch one replay until its clock holds at the end; save a tick per interval.

        Returns the samples (trajectory time, canvas change, tick path). The
        first replay pauses and resumes once `pause_at` seconds in.
        """
        start, last, shots, held = monotonic(), None, [], 0.
        while True:
            t, change = time_now(), sample()
            if last is None or monotonic() - last >= args.shot_every:
                last = monotonic()
                path = ticks / f"{len(shots):04d}.png"
                page.screenshot(path=str(path))
                shots.append((t, change, path))
            if not held and pause_at is not None and t >= pause_at:
                # Pause: clock and canvas freeze, then move again on resume.
                assert control.inner_text().strip() == "Pause", control.inner_text()
                control.click()
                assert control.inner_text().strip() == "Play", control.inner_text()
                before = time_now()
                sample()  # baseline after the click; only later samples count
                frozen = [sample() for _ in range(8)]
                assert time_now() == before and max(frozen) <= args.motion, ("Replay ran while paused", frozen)
                snap("paused")
                held = monotonic() - start
                control.click()
                assert control.inner_text().strip() == "Pause", control.inner_text()
                waited = 0
                while time_now() <= before and waited < 10:
                    page.wait_for_timeout(100)
                    waited += .1
                assert time_now() > before, "Replay did not resume"
                state["paused"] = True
            if control.inner_text().strip() == "Play again" and control.get_attribute("aria-pressed") == "false":
                return shots
            assert monotonic() - start - held < args.replay_timeout, ("Replay did not reach its end", shots[-5:])
            page.wait_for_timeout(150)

    page.on("response", response)
    try:
        page.goto(f"{args.url}/?view=train&room=kitchen&robot=g1", wait_until="domcontentloaded")
        page.get_by_role("heading", name="Rustic kitchen", exact=True).wait_for()
        page.locator("canvas[data-kitchen=ready]").wait_for()
        train = page.get_by_role("button", name="Train and watch")
        ready = monotonic() + 60
        while not train.is_enabled():
            assert monotonic() < ready, "Train and watch stayed disabled"
            assert not errors and not page.locator('[role="alert"]').all_inner_texts(), (errors, page.locator('[role="alert"]').all_inner_texts())
            page.wait_for_timeout(200)
        kitchen = page.request.get(f"{args.url}/api/training/kitchen/g1").json()
        page.locator("#task").fill(args.task)
        assert page.locator("#task").input_value() == args.task
        page.wait_for_timeout(1200)
        snap("initial")
        with page.expect_response(lambda r: r.url.rstrip("/").endswith("/api/training") and r.request.method == "POST") as sent:
            train.click()
        created = sent.value
        assert created.ok, (created.status, created.text()[:300])
        body = created.request.post_data_json
        assert (body.get("robot"), body.get("room"), body.get("task")) == ("g1", "kitchen", args.task), body
        state["job"] = created.json()
        # Learning only: the final poll carries the skill and the page replays it locally.
        deadline = monotonic() + args.train_timeout
        while state["job"].get("status") != "passed" or state["job"].get("active"):
            job = state["job"]
            alerts = page.locator('[role="alert"]').all_inner_texts()
            assert not errors and not alerts, (errors, alerts)
            assert monotonic() < deadline, ("Timed out waiting for learning", job.get("status"), job.get("logs", [])[-4:])
            assert job.get("status") in LEARNING, (job.get("status"), job.get("logs", [])[-4:])
            if job.get("status") != seen.get("status"):
                seen["status"] = job.get("status")
                snap("status-" + seen["status"])
            page.wait_for_timeout(200)
        job = state["job"]
        assert isinstance((job.get("skill") or {}).get("frames"), list) and job["skill"]["frames"], "Final job has no recorded frames"
        # The status title is an h2 with role="status", so it is not exposed as a heading.
        page.locator('h2[role="status"]', has_text=PASSED).first.wait_for(timeout=10000)
        duration = job["skill"]["frames"][-1]["time"]
        bar.wait_for(timeout=15000)
        snap("passed")
        # The page starts the replay by itself; it pauses once, then runs to the end.
        first = play_out(duration * args.pause_at)
        assert state.get("paused"), "The first replay ended before the pause check"
        snap("release")  # bowl set down, before the second replay starts
        assert abs(time_now() - duration) < .1, ("Clock is not at the end", time_now(), duration)
        # Play again from the start, without a pause, for evenly timed shots.
        page.locator("#skill-replay").wait_for(timeout=15000)
        page.locator("#skill-replay").click()
        # The clock still shows the end of the earlier replay until the restart takes effect.
        reset = monotonic() + 2
        while time_now() > .1 * duration:
            assert monotonic() < reset, ("Replay did not restart the clock", time_now())
            page.wait_for_timeout(50)
        again = play_out(None)
        snap("replay")
        assert not errors, errors
        # The only job command is the one that started learning; replay is local.
        assert posts == [created.url], ("Unexpected job commands", posts)
        for label, shots in (("replay", first), ("playAgain", again)):
            times = [t for t, _, _ in shots]
            assert len(set(times)) >= 5 and max(times) - min(times) > .4 * duration, (label, "Replay clock did not run", times)
            assert sum(c > args.motion for _, c, _ in shots) >= 3, (label, "Canvas did not visibly move", [round(c, 3) for _, c, _ in shots])
        assert again[0][0] < .35 * duration, ("Replay did not restart from the beginning", again[0][0])
        frames = job["skill"]["frames"]
        summary = evaluate(job, args, kitchen, frames)
        peak = max(frames, key=lambda f: f["bowl"][2])
        middle = min(frames, key=lambda f: abs(f["time"] - duration / 2))
        picked = {}
        for tag, frame in (("lift", peak), ("carry", middle)):
            shot = min(first + again, key=lambda s: abs(s[0] - frame["time"]))
            shutil.copyfile(shot[2], args.out / f"{name}-{tag}.png")
            picked[tag] = dict(at=round(shot[0], 2), frameTime=round(frame["time"], 2))
        summary.update(replay=dict(picked=picked, pauseAt=round(duration * args.pause_at, 2), duration=round(duration, 2)), posts=posts)
        print(json.dumps(summary, indent=2, default=str), flush=True)
        (args.out / f"{name}.json").write_text(json.dumps(dict(summary=summary, job=job), indent=2, default=str))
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
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/g1-skill"))
    parser.add_argument("--train-timeout", type=float, default=330, help="Seconds for learning to reach passed")
    parser.add_argument("--replay-timeout", type=float, default=120, help="Seconds for one replay to reach its end")
    parser.add_argument("--shot-every", type=float, default=.5, help="Seconds between replay screenshots")
    parser.add_argument("--pause-at", type=float, default=.4, help="Fraction of the replay after which to pause")
    parser.add_argument("--motion", type=float, default=.2, help="Mean canvas pixel change that counts as visible motion")
    parser.add_argument("--tolerance", type=float, default=.25, help="Metres allowed between the bowl and the target")
    parser.add_argument("--min-move", type=float, default=.3)
    parser.add_argument("--min-lift", type=float, default=.08)
    parser.add_argument("--oven", type=float, nargs=2, default=[2.49, 2.91], metavar=("X", "Y"),
                        help="Kitchen XY of the oven, known independently of the job")
    parser.add_argument("--oven-radius", type=float, default=.6, help="Metres the target may sit from the oven")
    parser.add_argument("--bowl-half-height", type=float, default=.031, help="Metres the bowl center rests above its support")
    parser.add_argument("--min-validations", type=int, default=3, help="Held-out target checks that must all pass")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ticks").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
        run(browser, args)
        browser.close()
