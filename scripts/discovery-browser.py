"""Browser verification of open-ended discovery in a mapped room.

Types a task into the Discover page, submits it through the real discovery
API, and requires a passed result whose recorded frames move an object. Replay
is started from the page's Replay button, must visibly move the canvas, and
must work again after reloading the run URL without resubmitting. The UI and
training service must be running.
"""
import argparse
from io import BytesIO
import json
import math
import shutil
import tempfile
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

# "refine" is the live searching status of the v1 API, not a failure.
TERMINAL = ("failed", "fault", "cancelled", "partial", "interrupted")


def dist(a, b):
    return math.dist(a[:2], b[:2])


def is_poll(url, ident):
    """Only the poll of our own job is read; examples and other paths are not."""
    return urlsplit(url).path == "/api/training/discovery/" + ident


def frames_of(job):
    """Recorded trajectory wherever the result keeps it."""
    for holder in (job, job.get("skill") or {}, job.get("discovery") or {}):
        frames = holder.get("frames")
        if isinstance(frames, list) and frames:
            return frames
    return []


def evaluate(job, args, frames):
    assert job.get("status") == "passed", job.get("status")
    assert job.get("status") == "passed", (job.get("status"), job.get("error"))
    assert job.get("task") == args.task, ("Job task differs from the submitted task", job.get("task"))
    assert job.get("room") == args.room, ("Job room differs", job.get("room"))
    check = job.get("revalidation")
    assert isinstance(check, dict) and check.get("total", 0) > 0, ("No revalidation", check)
    assert check.get("passed") == check.get("total"), ("Revalidation did not all pass", check)
    assert isinstance(frames, list) and len(frames) >= args.min_frames, ("Too few recorded frames", len(frames))
    times, first, moved, names = [], {}, {}, None
    for f in frames:
        assert isinstance(f.get("time"), (int, float)) and math.isfinite(f["time"]), ("Bad frame time", f)
        assert isinstance(f.get("objects"), list) and f["objects"], ("Frame has no objects", f)
        # Every frame names the same distinct objects, so each is tracked over time.
        seen = [obj.get("name") for obj in f["objects"]]
        assert all(isinstance(n, str) and n for n in seen) and len(set(seen)) == len(seen), ("Object names", seen)
        if names is None:
            names = set(seen)
        assert set(seen) == names, ("Objects changed between frames", seen, sorted(names))
        for obj in f["objects"]:
            pos, quat = obj.get("pos"), obj.get("quat")
            assert isinstance(pos, list) and len(pos) == 3 and all(math.isfinite(v) for v in pos), ("Bad position", obj)
            if "quat" in obj:
                assert isinstance(quat, list) and len(quat) == 4 and all(math.isfinite(v) for v in quat), ("Bad quaternion", obj)
                assert abs(math.hypot(*quat) - 1) < 1e-3, ("Quaternion is not normalized", obj)
            first.setdefault(obj["name"], pos)
            moved[obj["name"]] = max(moved.get(obj["name"], 0.), math.dist(pos, first[obj["name"]]))
        times.append(f["time"])
    assert all(b > a for a, b in zip(times, times[1:])), "Frame times are not strictly increasing"
    # Something really moved; the best mover is reported.
    name = max(moved, key=moved.get)
    assert moved[name] > args.min_move, ("No object moved", moved)
    return dict(status=job["status"], task=job.get("task"), room=job.get("room"), frames=len(frames),
                seconds=round(times[-1], 2), movedObject=name, moved=round(moved[name], 4),
                movement={k: round(v, 4) for k, v in moved.items()}, revalidation=check,
                log=[entry.get("message", str(entry)) if isinstance(entry, dict) else str(entry) for entry in job.get("logs", [])])


def run(browser, args):
    name = f"discovery-{args.room}"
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
        if reply.request.method == "GET" and state["id"] and is_poll(reply.url, state["id"]):
            state["job"] = reply.json() if reply.ok else dict(status="failed", logs=[], error=reply.text()[:300])

    def snap(tag):
        page.screenshot(path=str(args.out / f"{name}-{tag}.png"), full_page=True)

    canvas = page.locator(".discover-canvas canvas" + ("[data-kitchen=ready]" if args.room == "kitchen" else "")).first
    previous = [None]

    def sample():
        """Mean pixel change of the canvas since the previous sample (0-255)."""
        image = np.asarray(Image.open(BytesIO(canvas.screenshot())).convert("RGB"), dtype=np.float32)
        change = 0. if previous[0] is None else float(np.abs(image - previous[0]).mean())
        previous[0] = image
        return change

    def replay(label):
        """Press Replay and sample the canvas until it is still again.

        A replay may last about a second, so the canvas is sampled on every
        turn and a tick is saved as soon as motion is seen."""
        changes = []
        # The first sample is the still picture before Replay, so the first change is measured against it.
        sample()
        page.get_by_role("button", name="Replay", exact=True).click()
        start, moving, ticked, last_motion = monotonic(), 0, False, None
        while True:
            change = sample()
            changes.append(round(change, 3))
            if change > args.motion:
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
                # The page's own clock must have reached the end of the recording.
                page.get_by_role("button", name="Replay", exact=True).wait_for(timeout=15000)
                shown, end = (part.strip() for part in page.locator(".discover-replay output").inner_text().replace("s", "").split("/"))
                assert float(end) > 0 and float(shown) >= float(end), ("Replay clock did not reach the end", shown, end)
                return changes
            assert monotonic() - start < args.replay_timeout, ("Replay showed no visible motion", changes[-10:])
            page.wait_for_timeout(30)

    def alerts():
        return page.locator('[role="alert"]').all_inner_texts()

    page.on("response", response)
    try:
        page.goto(f"{args.url}/?view=discover&room={args.room}", wait_until="domcontentloaded")
        canvas.wait_for()
        field = page.locator('textarea#discovery-task[aria-label="Task"]')
        field.fill(args.task)
        assert field.input_value() == args.task
        page.wait_for_timeout(1200)
        snap("initial")
        with page.expect_response(lambda r: urlsplit(r.url).path == "/api/training/discovery" and r.request.method == "POST") as sent:
            page.get_by_role("button", name="Discover", exact=True).click()
        created = sent.value
        assert created.ok, (created.status, created.text()[:300])
        assert created.request.post_data_json == {"room": args.room, "task": args.task}, created.request.post_data_json
        state["job"] = created.json()
        state["id"] = str(state["job"].get("id", ""))
        assert len(state["id"]) == 24, "Discovery response has no job id"
        deadline = monotonic() + args.timeout
        while state["job"].get("status") != "passed":
            job = state["job"]
            found = alerts()
            assert not errors and not found, (errors, found)
            assert monotonic() < deadline, ("Timed out waiting for discovery", job.get("status"), job.get("progress"))
            assert job.get("status") not in TERMINAL, (job.get("status"), job.get("error"))
            page.wait_for_timeout(200)
        job = state["job"]
        frames = frames_of(job)
        snap("passed")
        summary = evaluate(job, args, frames)
        # Replay only starts on request; it is not assumed to play by itself.
        page.get_by_role("button", name="Replay", exact=True).wait_for(timeout=15000)
        before = len(posts)
        changes = replay("replay")
        assert sum(c > args.motion for c in changes) >= args.min_motion, ("Replay was not visible", changes[:12])
        snap("replay-end")
        # The run URL reloads the saved result and replays again, without a new job.
        run_url = page.url
        assert state["id"] in run_url, ("Run URL does not name the job", run_url)
        page.goto(run_url, wait_until="domcontentloaded")
        canvas.wait_for()
        page.get_by_role("button", name="Replay", exact=True).wait_for(timeout=30000)
        assert len(posts) == before == 1, ("Reloading the run resubmitted the task", posts)
        changes_again = replay("reload")
        assert sum(c > args.motion for c in changes_again) >= args.min_motion, ("Replay after reload was not visible", changes_again[:12])
        snap("reload-end")
        assert not errors, errors
        # Neither replay nor the reload sent another command.
        assert len(posts) == before == 1, ("A replay or the reload submitted another job", posts)
        assert shots and len(set(shots)) == len(shots) == 2 and all(path.is_file() for path in shots), ("Tick images", shots)
        # One tick per replay: the first from the initial replay, the second from the replay after reload.
        assert shots[0] != shots[1], ("Replays share a tick image", shots)
        for tag, path in (("carry", shots[0]), ("reload-carry", shots[1])):
            shutil.copyfile(path, args.out / f"{name}-{tag}.png")
        summary.update(posts=posts, replay=dict(changes=changes, reloadChanges=changes_again), runUrl=run_url)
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
    parser.add_argument("--task", required=True)
    parser.add_argument("--room", required=True, choices=["kitchen", "workshop", "studio"])
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/discovery"))
    parser.add_argument("--timeout", type=float, default=420, help="Seconds for discovery to reach passed")
    parser.add_argument("--replay-timeout", type=float, default=30, help="Seconds to see motion and a still end after Replay")
    parser.add_argument("--still-seconds", type=float, default=1.5, help="Still canvas that counts as the end of a replay")
    parser.add_argument("--min-motion", type=int, default=2, help="Moving canvas samples a replay must show")
    parser.add_argument("--motion", type=float, default=.2, help="Mean canvas pixel change that counts as motion")
    parser.add_argument("--min-frames", type=int, default=2)
    parser.add_argument("--min-move", type=float, default=.015, help="Metres some object must move")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
        run(browser, args)
        browser.close()
