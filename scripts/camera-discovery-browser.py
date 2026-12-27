"""Browser verification of the first-person camera feed on the Discover page.

Submits tasks through the real discovery API. The default scenes require a
passed result that carries a camera record. The feed must
then show the actual decision image for the playhead, keep in step with the
3D replay while it plays and while it is scrubbed, report the same visibility
and evidence as the API, and come back after reloading the run URL without a
new job. The custom scenes verify preview, wrist replay and qualification,
or an absent target with no motion. The UI and service must be running;
this starts no services.

  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" scripts/camera-discovery-browser.py
"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import statistics
from time import monotonic
from urllib.parse import urlsplit

import numpy as np
from PIL import Image


API = "/api/training/discovery"
# Every mode: a room and a task covering the push rooms, cupboard, lift and their combination.
MODES = {
    "kitchen-push": ("kitchen", "Push the red block to (0.90, -0.33)"),
    "kitchen-open": ("kitchen", "Open the cupboard"),
    "kitchen-lift": ("kitchen", "Pick up the unfamiliar object"),
    "kitchen-both": ("kitchen", "Open the cupboard and pick up the unfamiliar object inside"),
    "kitchen-language": ("kitchen", "Pick up the avocado"),
    "kitchen-language-bottle": ("kitchen", "Pick up the water bottle"),
    "kitchen-language-pantry": ("kitchen", "Pick up the tape roll"),
    "kitchen-custom-fish": ("kitchen", "Pick up the fish"),
    "kitchen-custom-missing": ("kitchen", "Pick up the avocado"),
    "kitchen-custom-fish-16389": ("kitchen", "Pick up the fish"),
    "kitchen-custom-fish-changed": ("kitchen", "Pick up the fish"),
    "kitchen-custom-fish-missing": ("kitchen", "Pick up the fish"),
    "workshop-push": ("workshop", "Push the puck into the bin past the rail"),
    "studio-push": ("studio", "Push the cylinder into the marked zone and put the box right of the cylinder by 0.12 m"),
}
CUSTOM_SCENES = {
    "kitchen-custom-fish": (41, ["lantern","fish","truck"]),
    "kitchen-custom-missing": (41, ["lantern","fish","truck"]),
    "kitchen-custom-fish-16389": (16389, ["apple","water bottle","fish"]),
    "kitchen-custom-fish-changed": (5682, ["chair","avocado","fish"]),
    "kitchen-custom-fish-missing": (5682, ["chair","avocado","water bottle"]),
}
MISSING_MODES = {"kitchen-custom-missing","kitchen-custom-fish-missing"}
LANGUAGE_QUERIES = {"kitchen-language":"avocado","kitchen-language-bottle":"water bottle",
                    "kitchen-language-pantry":"tape roll"}
# "refine" is the live searching status, not a failure.
TERMINAL = ("failed", "fault", "cancelled", "partial", "interrupted")
STATES = ("visible", "occluded", "lost", "blackout", "unknown")
ESTIMATES = ("tracked", "coasting", "unseen", "lost")
# How the page reads a decision's status; kept identical to cameraTrace in discovery-player.ts.
SCRUB_JS = """(el,t)=>{
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(t));
  el.dispatchEvent(new Event('input',{bubbles:true}));el.dispatchEvent(new Event('change',{bubbles:true}));}"""


def decisions_of(job):
    """The run's stored camera frames, sorted by time, in the shape the page uses (see cameraTrace)."""
    camera = job.get("camera")
    rows = camera.get("frames") if isinstance(camera, dict) else None
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("k"), int) or not isinstance(row.get("t"), (int, float)):
            continue
        # Only the four states the page knows count; an estimate in another state is not shown there.
        estimates = [e for e in row.get("estimates") or [] if isinstance(e, dict) and e.get("state") in ESTIMATES]
        if row.get("blind") is True:
            status = "lost"
        elif not estimates:
            status = "unknown"
        elif any(e.get("state") == "tracked" for e in estimates):
            status = "visible"
        else:
            status = "occluded"
        base = f"{API}/{job['id']}/camera/{row['k']}"
        out.append(dict(time=float(row["t"]), status=status, image=f"{base}?channel=rgb", depth=f"{base}?channel=depth"))
    return sorted(out, key=lambda d: d["time"])


def decision_at(decisions, time):
    """Latest decision at or before the playhead, like decisionAt in the page."""
    index = -1
    for i, d in enumerate(decisions):
        if d["time"] <= time + 1e-9:
            index = i
        else:
            break
    return index


def counts(decisions):
    return {state: sum(d["status"] == state for d in decisions) for state in STATES}


def plural(count, word):
    return f"{count} {word}{'' if count == 1 else 's'}"


def validate_custom(job, mode, *, archived=False):
    progress = job["progress"]
    trial = progress["trial"]
    assert type(trial) is int and trial>=0, progress
    if mode in MISSING_MODES:
        assert job["status"]=="failed" and job["failure_code"]=="absent",job.get("error")
        assert job["recognition"]["status"]=="absent"
        steps = job.get("commanded_control_steps")
        assert type(steps) is int and steps==0, "Missing or nonzero control count for an absent target"
        assert trial==0 and not job["frames"] and job["evidence"] is None
        assert not job.get("wrist_attempts") and job["revalidation"]["passed"]==0
        return "absent"

    assert job["kind"]=="semantic-lift" and job["task"]=="Pick up the fish"
    evidence,held = job["evidence"],job["revalidation"]
    assert job["recognition"]["status"]=="selected" and evidence["identity_verified"] is True
    assert evidence["selected_fixture_category"]=="fish"
    assert held["total"]==3 and (job["status"]=="passed")== (held["passed"]==3),held
    if held["passed"]<3:
        assert mode=="kitchen-custom-fish" and job["failure_code"]=="held_starts_failed",job.get("error")

    source = progress.get("source")
    tracks = job.get("wrist_attempts",[])
    if source=="reuse":
        assert not archived, "Expected an archived fresh wrist search, not reuse"
        assert trial==0 and tracks==[], "Reuse recorded search trials or wrist attempts"
        if held["passed"]==3:
            assert job["status"]=="passed" and job.get("failure_code") is None, job.get("error")
        else:
            assert job["status"]=="failed" and job.get("failure_code")=="held_starts_failed", job.get("error")
        assert not job.get("perception",{}).get("blind")
        assert (evidence["lift_height_max"]>.08 and evidence["lift_terminal_hold_s"]+1e-9>=.56
                and evidence["bilateral_contact_s"]>0 and evidence["unsupported_s"]>0
                and evidence["distractor_contact"] is False and evidence["distractor_max_motion_m"]<.015),evidence
        yaw = [f["tool_yaw"] for f in job["frames"] if "tool_yaw" in f]
        assert (len(yaw)>=2 and all(type(v) in (int,float) and math.isfinite(v) for v in yaw)
                and max(yaw)-min(yaw)>1e-6), "Reused replay has no recorded wrist motion"
        cases = held["cases"]
        assert len(cases)==3 and all(type(c["success"]) is bool for c in cases),held
        assert all(c["mode"] in ("frozen","replanned") for c in cases if c["success"]),held
        assert held["passed"]==sum(c["success"] for c in cases),held
        assert held["as_is"]==sum(c["success"] and c["mode"]=="frozen" for c in cases) and held["replanned"]==sum(
            c["success"] and c["mode"]=="replanned" for c in cases),held
        return "reuse"
    assert source=="search" and trial>0, progress
    assert mode!="kitchen-custom-fish-changed" or archived, "Changed scene did not reuse a saved skill"
    assert any(abs(f.get("tool_yaw",0.))>.1 for t in tracks for f in t["frames"]), "Fresh replay lacks wrist attempts"
    return "fresh"


def library_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(browser, args, mode):
    room, task = MODES[mode]
    name = f"camera-{mode}"
    size = {"width": 1360, "height": 900}
    page = browser.new_page(viewport=size, record_video_dir=str(args.out), record_video_size=size)
    page.set_default_timeout(60000)
    errors, posts, state = [], [], {"job": {}, "id": ""}
    page.on("pageerror", lambda exc: errors.append(f"page: {exc}"))
    page.on("console", lambda msg: errors.append(f"console: {msg.text} {msg.location.get('url', '')}") if msg.type == "error" else None)
    page.on("requestfailed", lambda req: errors.append(f"request failed: {req.url[:160]} {req.failure}"))
    # No network is needed for text; answer the font stylesheet so its import does not error.
    page.route("https://fonts.googleapis.com/**", lambda route: route.fulfill(status=200, content_type="text/css", body=""))
    page.on("request", lambda req: posts.append(f"{req.method} {req.url}") if req.method == "POST" else None)

    def response(reply):
        path = urlsplit(reply.url).path
        if reply.request.method == "GET" and state["id"] and path == API + "/" + state["id"]:
            state["job"] = reply.json() if reply.ok else dict(status="failed", error=reply.text()[:300])

    def snap(tag):
        if pause.is_visible():
            pause.click()
        if slider.is_visible() and stage.locator(".discover-canvas canvas").count():
            previous[0] = None
            stable_since = None
            deadline = monotonic()+args.replay_timeout
            while stable_since is None or monotonic()-stable_since<args.still_seconds:
                if canvas_change()>args.motion:
                    stable_since = None
                elif stable_since is None:
                    stable_since = monotonic()
                assert monotonic()<deadline, "Paused canvas did not settle"
                page.wait_for_timeout(40)
        page.screenshot(path=str(args.out / f"{name}-{tag}.png"), full_page=True)

    def scrub(time):
        slider.evaluate(SCRUB_JS, time)

    def playhead():
        return float(slider.input_value())

    stage = page.locator(".discover-stage")
    controls = page.locator(".discover-controls")
    camera = stage.locator(".discover-camera")
    slider = stage.get_by_role("slider",name="Scrub replay")
    pause = stage.get_by_role("button",name="Pause",exact=True)
    feed = camera.locator(".discover-feed")
    chip = camera.locator(".discover-visibility")
    image = feed.locator('img[data-channel="image"]')
    canvas = stage.locator(".discover-canvas canvas").first
    previous = [None]

    def canvas_change():
        picture = np.asarray(Image.open(BytesIO(canvas.screenshot())).convert("RGB"), dtype=np.float32)
        delta = 0. if previous[0] is None else float(np.abs(picture - previous[0]).mean())
        previous[0] = picture
        return delta

    def settled(index):
        """The feed shows exactly the decision the playhead is at."""
        want = decisions[index]["time"]
        page.wait_for_function("want=>Math.abs(Number(document.querySelector('.discover-stage .discover-feed')?.dataset.decisionTime)-want)<1e-6", arg=want)
        assert chip.get_attribute("data-visibility") == decisions[index]["status"], (chip.get_attribute("data-visibility"), decisions[index])
        if decisions[index]["image"]:
            page.wait_for_function("()=>{const i=document.querySelector('.discover-stage .discover-feed img');return i?.complete&&i.naturalWidth>0;}")
            assert image.get_attribute("src") == decisions[index]["image"], "Feed shows a different image than the API"

    def replay():
        """Read playhead and feed in one DOM snapshot; capture images only after pause."""
        samples, sources, start = [], set(), monotonic()
        stage.get_by_role("button", name="Replay", exact=True).click()
        while True:
            head, shown, src = stage.evaluate("""el=>[
                el.querySelector('input[type=range]').valueAsNumber,
                Number(el.querySelector('.discover-feed').dataset.decisionTime),
                el.querySelector('.discover-feed img')?.getAttribute('src')]""")
            if shown is not None:
                samples.append((head, shown))
            if src:
                sources.add(src)
            if not pause.is_visible() and head>=end-1e-6:
                return samples, sources
            assert monotonic() - start < args.replay_timeout, ("Replay did not play to a still end", samples[-6:])
            page.wait_for_timeout(40)

    def wrist_replay():
        stage.get_by_role("button",name="Replay track",exact=True).click()
        page.get_by_role("menuitemradio",name="Wrist attempt 1",exact=True).click()
        stage.get_by_role("button",name="Replay",exact=True).click()
        page.wait_for_function("()=>document.querySelector('.discover-replay input').valueAsNumber>0")

    page.on("response", response)
    report = dict(mode=mode, room=room, task=task)
    try:
        if args.run_id:
            state["id"] = args.run_id
            with page.expect_response(lambda r: urlsplit(r.url).path==f"{API}/{args.run_id}"
                                      and r.request.method=="GET") as loaded:
                page.goto(f"{args.url}/?view=discover&room={room}&run={args.run_id}",wait_until="domcontentloaded")
            assert loaded.value.ok, (loaded.value.status, loaded.value.text()[:300])
            job = loaded.value.json()
            state["job"] = job
            assert job["id"]==args.run_id and job["status"] in ("failed","passed"),job.get("status")
            assert job["room"]==room and job["layout"]=="tabletop" and "fish" in job["props"]
            path = validate_custom(job,mode,archived=True)
            wrist_replay()
            assert not posts and not errors,(posts,errors)
            page.screenshot(path=str(args.out / f"{name}-result.png"),full_page=True)
            report.update(verdict="passed",path=path,run_id=args.run_id,trial=job["progress"]["trial"],
                          job_status=job["status"],revalidation=job["revalidation"],posts=posts)
            return report
        page.goto(f"{args.url}/?view=discover&room={room}", wait_until="domcontentloaded")
        field = controls.locator("textarea#discovery-task")
        field.fill(task)
        assert field.input_value() == task
        if mode=="kitchen-language-pantry":
            controls.get_by_role("button",name="Object layout",exact=True).click()
            page.get_by_role("menuitemradio",name="pantry",exact=True).click()
        custom = mode in CUSTOM_SCENES
        if custom:
            seed,props = CUSTOM_SCENES[mode]
            mixed = controls.get_by_role("checkbox",name="Choose the objects myself")
            mixed.check()
            controls.get_by_role("button",name="Prop 1",exact=True).wait_for()
            mixed.uncheck()
            controls.get_by_role("button",name="Prop 1",exact=True).wait_for(state="hidden")
            mixed.check()
            for i,prop in enumerate(props,1):
                controls.get_by_role("button",name=f"Prop {i}",exact=True).click()
                page.get_by_role("menuitemradio",name=prop,exact=True).click()
            controls.get_by_label("Scene seed").fill(str(seed))
            assert controls.get_by_role("button",name="Discover",exact=True).is_disabled()
            controls.get_by_role("button",name="Preview robot’s view").click()
            for alt in ("Initial head camera RGB","Initial head camera depth"):
                page.get_by_alt_text(alt).wait_for()
                page.wait_for_function("alt=>{const i=document.querySelector('img[alt='+JSON.stringify(alt)+']');return i?.complete&&i.naturalWidth===640&&i.naturalHeight===480}",arg=alt)
            assert stage.locator(".discover-canvas").count()==0
            assert "250 mm" in stage.get_by_label("Depth scale in millimeters").inner_text()
            page.screenshot(path=str(args.out / f"{name}-preview.png"),full_page=True)
        if mode=="kitchen-custom-fish-missing":
            before = library_digest(args.skill_library)
        with page.expect_response(lambda r: urlsplit(r.url).path == API and r.request.method == "POST") as sent:
            controls.get_by_role("button", name="Discover", exact=True).click()
        created = sent.value
        assert created.ok, (created.status, created.text()[:300])
        expected_request = {"room": room, "task": task}
        if mode=="kitchen-language-pantry":
            expected_request["layout"] = "pantry"
        if custom:
            expected_request.update(props=props,seed=seed,layout="tabletop")
        assert created.request.post_data_json == expected_request, created.request.post_data_json
        state["job"] = created.json()
        state["id"] = str(state["job"].get("id", ""))
        assert len(state["id"]) == 24, "Discovery response has no job id"
        deadline = monotonic() + args.timeout
        while state["job"].get("status") != "passed":
            job = state["job"]
            if custom and job.get("status")=="failed":
                break
            alerts = controls.get_by_role("alert").all_inner_texts()
            assert not errors and not alerts, (errors, alerts)
            assert monotonic() < deadline, ("Timed out waiting for discovery", job.get("status"), job.get("progress"))
            assert job.get("status") not in TERMINAL, (job.get("status"), "stage " + str(job.get("progress", {}).get("stage")), job.get("error"))
            page.wait_for_timeout(200)
        job = state["job"]
        if custom:
            assert job["props"]==props and job["seed"]==seed and job["layout"]=="tabletop"
            path = validate_custom(job,mode)
            if path=="absent":
                controls.get_by_role("heading",name="Stopped before moving",exact=True).wait_for()
                assert stage.get_by_role("button",name="Replay",exact=True).count()==0
                if mode=="kitchen-custom-fish-missing":
                    assert library_digest(args.skill_library)==before, "Missing target changed the saved skill library"
            else:
                held = job["revalidation"]
                if held["passed"]<3:
                    controls.get_by_role("heading",name="Not qualified: unseen starts").wait_for()
                    assert f"{held['passed']}/3 unseen starts" in controls.inner_text()
                if path=="fresh":
                    wrist_replay()
                else:
                    stage.get_by_role("button",name="Replay",exact=True).click()
                    page.wait_for_function("()=>document.querySelector('.discover-replay input').valueAsNumber>0")
            assert len(posts)==2 and not errors,(posts,errors)
            page.screenshot(path=str(args.out / f"{name}-result.png"),full_page=True)
            report.update(verdict="passed",path=path,run_id=job["id"],trial=job["progress"]["trial"],
                          job_status=job["status"],revalidation=job["revalidation"],posts=posts)
            return report
        if mode in LANGUAGE_QUERIES:
            query = LANGUAGE_QUERIES[mode]
            assert job["kind"]=="semantic-lift" and job["recognition"]["query"]==query
            assert job["recognition"]["status"]=="selected"
            assert (job["recognition"].get("method")=="calibrated"
                    or job["recognition"].get("confirmer",{}).get("status")=="selected"
                    or job["recognition"].get("memory"))
            assert job["layout"]==("pantry" if mode=="kitchen-language-pantry" else "tabletop")
            assert job["recognition"]["candidates"]>=2, "No distractors were considered"
            assert job["evidence"]["selected_object"] and not job["evidence"]["distractor_contact"]
            assert job["evidence"]["identity_verified"] and job["evidence"]["selected_fixture_category"]==query
            first = job["camera"]["frames"][0]["k"]
            images = [page.request.get(f"{args.url}{API}/{job['id']}/camera/{first}?channel={channel}")
                      for channel in ("rgb","depth")]
            assert all(img.ok for img in images)
            report.update(first_pixels=[sha256(img.body()).hexdigest() for img in images],
                          recognition_pixels=job["recognition"]["initial_rgbd_sha256"],
                          selected_object=job["evidence"]["selected_object"])
            assets = {o["asset"] for o in job["frames"][0]["objects"] if "asset" in o}
            assert len(assets)>=(1 if mode=="kitchen-language-pantry" else 2)
            assert all(page.request.get(f"{args.url}{API}/props/{asset}").ok for asset in assets)
        decisions = decisions_of(job)
        assert len(decisions) >= args.min_decisions, ("Run has no usable camera record", len(decisions))
        end = job["frames"][-1]["time"]
        report.update(decisions=len(decisions), visibility=counts(decisions), end=end)
        camera.wait_for(timeout=15000)
        snap("initial")

        # Scrubbed to a decision, the feed shows that decision: its time, status and actual image.
        picked = sorted({round(i * (len(decisions) - 1) / 4) for i in range(5)} |
                        {next(i for i, d in enumerate(decisions) if d["status"] == state) for state in set(d["status"] for d in decisions)})
        for index in picked:
            scrub(decisions[index]["time"])
            settled(index)
            tag = decisions[index]["status"]
            if not (args.out / f"{name}-{tag}.png").exists():
                snap(tag)
        scrub(decisions[-1]["time"])
        settled(len(decisions) - 1)
        snap("end")

        # Evidence rows agree with what the API recorded.
        evidence = dict(camera.locator(".discover-camera-evidence > div").evaluate_all(
            "rows=>rows.map(row=>[row.querySelector('dt').textContent,row.querySelector('dd').textContent])"))
        seen = counts(decisions)
        for label, expected in (("Sampled frames", f"{len(decisions)} frames over"), ("Occluded", plural(seen["occluded"], "frame")),
                                ("Camera black", f"{plural(seen['blackout'], 'frame')} in"), ("Visible", "% of frames")):
            row = evidence.get(label,"")
            assert row and expected in row, (label, expected, row)

        # The status strip jumps the playhead to the decision a cell stands for.
        cells = camera.locator(".discover-strip button")
        assert 1 <= cells.count() <= 120, ("Status strip cells", cells.count())
        cell = cells.nth(cells.count() // 2)
        at = float(cell.get_attribute("data-sample-time"))
        cell.click()
        page.wait_for_function("at=>Math.abs(document.querySelector('.discover-stage input[type=range]').valueAsNumber-at)<1e-6", arg=min(at,end))
        assert abs(float(feed.get_attribute("data-decision-time")) - decisions[decision_at(decisions, playhead())]["time"]) < 1e-6

        # Playing: the feed follows the playhead and never runs ahead of it or far behind it.
        scrub(0)
        samples, sources = replay()
        gap = statistics.median(b["time"] - a["time"] for a, b in zip(decisions, decisions[1:])) if len(decisions) > 1 else end
        ahead = [shown for head, shown in samples if shown > head + 1e-6]
        behind = max(head - shown for head, shown in samples)
        shown = [feed_time for _, feed_time in samples]
        assert not ahead, ("Feed ran ahead of the replay", ahead[:3])
        assert behind <= 2 * gap + .15, ("Feed lagged the replay", behind, gap)
        assert all(b >= a - 1e-6 for a, b in zip(shown, shown[1:])), "Feed went backwards"
        assert len(set(shown)) >= min(3, len(decisions)), ("Feed did not advance with the replay", sorted(set(shown)))
        assert len(sources) >= min(2, len(decisions)), ("Feed showed a single image throughout", len(sources))
        snap("played")
        report.update(playSamples=len(samples), distinctTimes=len(set(shown)), distinctImages=len(sources), maxLag=round(behind, 3))

        # The same stored frame can be shown as its depth image.
        camera.get_by_role("button", name="Depth", exact=True).click()
        depth = feed.locator("canvas[data-channel=depth]")
        depth.wait_for()
        assert depth.get_attribute("data-src")==decisions[decision_at(decisions,playhead())]["depth"]
        assert "mm" in feed.locator(".discover-depth-scale").inner_text()
        page.wait_for_function("""()=>{const c=document.querySelector('.discover-stage .discover-feed canvas[data-channel=depth]');
            return c?.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4===0&&v>0);}""")
        snap("depth")
        camera.get_by_role("button", name="RGB", exact=True).click()
        settled(decision_at(decisions,playhead()))

        # The feed can be hidden and brought back without touching the replay.
        camera.get_by_role("button", name="Hide feed").click()
        assert image.count() == 0, "Feed stayed visible after Hide"
        camera.get_by_role("button", name="Show feed").click()
        image.wait_for()

        # The run URL reloads the saved run with its camera record and no new job.
        run_url = page.url
        assert state["id"] in run_url, ("Run URL does not name the job", run_url)
        page.goto(run_url, wait_until="domcontentloaded")
        cells.first.wait_for(timeout=30000)
        assert len(posts) == 1, ("Reloading the run resubmitted the task", posts)
        if mode in LANGUAGE_QUERIES:
            assert query in controls.get_by_label("Camera recognition").inner_text()
            assert any(label in controls.get_by_label("Camera recognition").inner_text()
                       for label in ("OWLv2","Visual memory"))
            assert controls.get_by_text(f"{query} · identity verified",exact=True).is_visible()
        scrub(decisions[len(decisions) // 2]["time"])
        settled(len(decisions) // 2)
        snap("reload")
        stage.get_by_role("button", name="Replay", exact=True).click()
        page.wait_for_function("()=>Number(document.querySelector('.discover-stage .discover-feed')?.dataset.decisionTime)>0")
        if pause.is_visible():
            pause.click()
        assert len(posts) == 1 and not errors, ("A replay or the reload submitted another job", posts, errors)

        # A run saved before the camera was recorded shows the page exactly as before.
        if args.legacy_run:
            page.goto(f"{args.url}/?view=discover&room={room}&run={args.legacy_run}", wait_until="domcontentloaded")
            stage.get_by_role("button", name="Replay", exact=True).wait_for(timeout=30000)
            assert camera.count() == 0, "Legacy archive grew a camera feed"
            report["legacy"] = "unchanged"
        report.update(verdict="passed", posts=posts)
    except Exception as exc:
        report.update(verdict="failed", error=str(exc)[:700])
        (args.out / f"{name}-failed.json").write_text(json.dumps(dict(report=report, job=state["job"], errors=errors, posts=posts), indent=2, default=str))
        page.screenshot(path=str(args.out / f"{name}-failure.png"), full_page=True)
        print(page.locator("body").inner_text()[-600:], errors, flush=True)
    finally:
        page.close()
        if page.video:
            page.video.path().replace(args.out / f"{name}.webm")
        if mode.startswith("kitchen-custom-"):
            (args.out / f"{name}.json").write_text(json.dumps(report,indent=2,default=str))
            if report["verdict"]=="passed":
                print(json.dumps(report,default=str),flush=True)
    (args.out / f"{name}.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, default=str), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/camera"))
    parser.add_argument("--modes", nargs="+", choices=list(MODES), help="Modes to verify")
    parser.add_argument("--legacy-run", default="", help="ID of a run saved before camera records; it must look unchanged")
    parser.add_argument("--run-id", default="", help="Check an archived fresh custom fish run without submitting a job")
    parser.add_argument("--skill-library",type=Path,
                        help="Service's semantic-camera-skills.json, required for the fish-missing mode")
    parser.add_argument("--timeout", type=float, default=600, help="Seconds for a discovery to reach passed")
    parser.add_argument("--replay-timeout", type=float, default=60, help="Seconds for one replay to reach a still end")
    parser.add_argument("--still-seconds", type=float, default=1.5, help="Still canvas and feed that end a replay")
    parser.add_argument("--min-decisions", type=int, default=5, help="Camera decisions a passed run must carry")
    parser.add_argument("--motion", type=float, default=.2, help="Mean 3D canvas pixel change that counts as motion")
    args = parser.parse_args()
    for option,ident in (("--legacy-run",args.legacy_run),("--run-id",args.run_id)):
        if ident and not (len(ident)==24 and all(c in "0123456789abcdef" for c in ident)):
            parser.error(f"{option} must be a 24 character run id")
    if args.run_id and (args.modes or args.legacy_run):
        parser.error("--run-id checks only the archived fresh custom fish run")
    if args.modes is None:
        args.modes = ["kitchen-custom-fish"] if args.run_id else [m for m in MODES if m not in (
            "kitchen-custom-fish-16389","kitchen-custom-fish-changed","kitchen-custom-fish-missing")]
    if "kitchen-custom-fish-missing" in args.modes and (args.skill_library is None or not args.skill_library.is_file()):
        parser.error("kitchen-custom-fish-missing requires --skill-library pointing to the existing service library")
    args.out.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
        reports = [run(browser, args, mode) for mode in args.modes]
        browser.close()
    failed = [r["mode"] for r in reports if r.get("verdict") != "passed"]
    language = [r for r in reports if r["mode"] in ("kitchen-language","kitchen-language-bottle")
                and r["verdict"]=="passed"]
    if len(language)==2 and (language[0]["first_pixels"]!=language[1]["first_pixels"]
                             or language[0]["recognition_pixels"]!=language[1]["recognition_pixels"]
                             or language[0]["selected_object"]==language[1]["selected_object"]):
        failed.append("language pair did not lift distinct objects from identical initial pixels")
    print(json.dumps(dict(passed=len(reports) - len(failed), failed=failed), indent=1), flush=True)
    raise SystemExit(1 if failed else 0)
