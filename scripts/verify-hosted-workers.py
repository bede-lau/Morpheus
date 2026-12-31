"""Exercise a loopback hosted build backed by real simulation and experiment workers.

Run against an isolated local adapter with prepared sample assets. This submits one
Stretch cup trial and one G1 chore through the UI. No remote hosts. The optional
recovery checks discard real launch replies before the page sees the job IDs.
Example: python scripts/verify-hosted-workers.py --url http://127.0.0.1:5391 --out .morpheus/qa/workers
"""

import argparse
import csv
import json
import re
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import Error as BrowserError
from playwright.sync_api import expect, sync_playwright

TASK = "Pick up the blue mug, place it beside the sink, then bring the sponge to the table."
EXPERIMENTS = "/api/experiments"
DISCOVERY = "/api/training/discovery"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def button(root, name):
    return root.get_by_role("button", name=name, exact=True)


def read(response):
    if not response.ok:
        raise AssertionError(
            f"{response.status} {urlsplit(response.url).path}: {response.text()[:300]}"
        )
    return response.json()


def open_worker(page, url, name):
    page.goto(url, wait_until="domcontentloaded")
    capabilities = page.evaluate("""async () => {
        const res = await fetch('/api/workers/status', {cache: 'no-store'});
        if (!res.ok) throw new Error('Worker availability HTTP ' + res.status);
        return res.json();
    }""")
    require(capabilities.get(name) is True, f"Worker is unavailable: {name}")


def check_isolation(page, url):
    other = page.request.get(
        url,
        headers={"X-Morpheus-Visitor": secrets.token_hex(32), "X-Morpheus-Worker": "1"},
        max_redirects=0,
    )
    require(other.status == 404, f"Another visitor received HTTP {other.status}")


def click_api(page, control, path, method="POST"):
    with page.expect_response(
        lambda r: urlsplit(r.url).path == path and r.request.method == method
    ) as response:
        control.click()
    return read(response.value)


def playback(page, control, timeline):
    control.click()
    # The Discover timeline initially rests at the end, so require an intermediate frame.
    page.wait_for_function(
        """label => {
          const slider = document.querySelector('input[aria-label="' + label + '"]');
          return slider && !slider.disabled && slider.valueAsNumber > 0 && slider.valueAsNumber < Number(slider.max);
        }""",
        arg=timeline,
    )


def check_hidden_replay(page):
    """Headless tabs can stay visible even when another tab is active."""
    button(page, "Resume").press("Space")
    expect(button(page, "Pause")).to_be_focused()
    page.evaluate("""() => {
        Object.defineProperty(document, 'hidden', {value: true, configurable: true});
        try { document.dispatchEvent(new Event('visibilitychange')); }
        finally { delete document.hidden; }
    }""")
    expect(button(page, "Resume")).to_be_focused()


def check_replay_controls(page, *, experiment):
    """Probe real hit targets without starting another run or changing playback."""
    original = page.viewport_size
    try:
        for size in (original, {"width": 320, "height": 568}, {"width": 667, "height": 375}):
            page.set_viewport_size(size)
            page.evaluate("window.scrollTo(0, 0)")
            if experiment:
                expect(page.locator('.task-list [aria-selected="true"]')).to_have_count(0)
                controls = page.get_by_role("region", name="Robustness experiments")
                toolbar = page.get_by_role("group", name="Scene display")
                a, b = controls.bounding_box(), toolbar.bounding_box()
                require(
                    a and b and (
                        a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                        or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"]
                    ),
                    f"Experiment controls obscure the scene toolbar at {size}",
                )
                button(page, "Show experiments").click(trial=True, timeout=5000)
                button(page, "Play replay").click(trial=True, timeout=5000)
            else:
                button(page, "Replay").click(trial=True, timeout=5000)
                page.get_by_role("link", name="Link to this run").click(trial=True, timeout=5000)
            require(page.evaluate("document.documentElement.scrollWidth <= innerWidth"),
                    f"Replay overflows the viewport at {size}")
    finally:
        page.set_viewport_size(original)
        page.evaluate("window.scrollTo(0, 0)")


def open_panel(page, path):
    page.locator(".ws-setup summary").filter(has_text=re.compile("^Room")).click()
    return click_api(page, button(page, "Robustness"), path, "GET")


def recover_start(page, panel, start, url):
    """Lose the acknowledgement, then let the browser recover across reload."""
    accepted = []

    def lose_reply(route):
        # This is the only launch. Retain the worker's ID as independent evidence.
        response = route.fetch(max_redirects=0, max_retries=0)
        accepted.append((response, route.request.post_data_json))
        route.abort("failed")

    page.route(url + EXPERIMENTS, lose_reply, times=1)
    page.route(url + EXPERIMENTS + "/requests/*", lambda route: route.abort("failed"), times=1)
    start.click()
    expect(button(panel, "Check start again")).to_be_visible(timeout=60000)
    expect(start).to_be_disabled()
    (response, payload), = accepted
    ident = read(response)["id"]
    key = payload["clientRequestId"]
    require(re.fullmatch("[a-f0-9]{32}", key), "Missing experiment recovery key")
    lookup = EXPERIMENTS + "/requests/" + key
    check_isolation(page, url + lookup)
    page.reload(wait_until="domcontentloaded")
    receipt = open_panel(page, lookup)
    require(receipt["id"] == ident, "Recovered a different experiment")
    return ident


def experiments(page, args):
    open_worker(page, args.url + "/?view=workspace", "experiments")
    defaults = open_panel(page, EXPERIMENTS + "/defaults")
    panel = page.get_by_role("region", name="Robustness experiments")
    panel.get_by_label("Repetitions per task").fill("1")
    panel.get_by_label("Seed", exact=True).fill(str(args.seed))
    panel.get_by_label("Maximum added clutter").fill("0")
    for category in ("bowl", "cup", "plate"):
        panel.get_by_role(
            "checkbox", name=re.compile("^" + category + " →")
        ).set_checked(category == "cup")
    for robot in ("stretch", "go2", "g1"):
        panel.get_by_role("checkbox", name=robot, exact=True).set_checked(
            robot == "stretch"
        )

    # Check proposed geometry only for this isolated simulation fixture.
    surfaces = defaults["surfaces"]
    require(any(s["kind"] == "table" for s in surfaces), "No table destination")
    checks = panel.get_by_role("checkbox", name="I reviewed this region")
    expect(checks).to_have_count(len(surfaces))
    for index, surface in enumerate(surfaces):
        x0, y0, x1, y1 = surface["bounds"]
        require(
            x0 < x1 and y0 < y1 and 0.1 < surface["height"] < 3,
            "Invalid support region",
        )
        checks.nth(index).check()

    preview = click_api(
        page, button(panel, "Preview seed layout"), EXPERIMENTS + "/preview"
    )
    require(
        preview["scenario"]["status"] == "valid", "Seeded layout generation exhausted"
    )
    start = button(panel, "Run experiment")
    expect(start).to_be_enabled(timeout=60000)
    expect(panel.get_by_role("alert")).to_have_count(0)
    page.screenshot(path=args.out / "preview.png")
    launches = []

    def track_launch(request):
        if request.method == "POST" and urlsplit(request.url).path == EXPERIMENTS:
            launches.append(request)

    page.on("request", track_launch)
    recover = getattr(args, "drop_experiment_reply", False)
    ident = recover_start(page, panel, start, args.url) if recover else click_api(page, start, EXPERIMENTS)["id"]
    path = f"{EXPERIMENTS}/{ident}"
    print("Started experiment", ident, flush=True)
    panel.get_by_role(
        "heading", name=re.compile("^(completed|error|interrupted|cancelled|failed)$", re.IGNORECASE)
    ).wait_for(timeout=args.timeout * 1000)
    # A restart during the first reload can interrupt evaluation. The recovered
    # ID must support an explicit resume, never a new campaign.
    resumed = recover and panel.locator("h3").inner_text().lower() == "interrupted"
    if resumed:
        reply = click_api(page, button(panel, "Resume pending trials"), path + "/resume")
        require(reply["id"] == ident, "Resume changed experiment ID")
        expect(panel.locator("h3")).to_have_text(
            re.compile("^completed$", re.IGNORECASE), timeout=args.timeout * 1000
        )
    require(panel.locator("h3").inner_text().lower() == "completed", panel.inner_text())
    expect(panel.get_by_text("1 / 1 trials recorded", exact=True)).to_be_visible()
    page.reload(wait_until="domcontentloaded")
    report = open_panel(page, path)
    require(
        report["id"] == ident
        and report["status"] == "completed"
        and report["total"] == 1,
        "Wrong restored experiment",
    )
    (row,) = report["results"]
    require(
        (row["scenario"], row["task"], row["robot"]) == (0, "cup", "stretch"),
        "Wrong trial",
    )
    require(
        row["status"] in ("completed", "partial", "failed")
        and row["evidence"] == "geometric",
        f"Trial error: {row}",
    )
    panel.get_by_text("Inspect individual trials", exact=True).click()
    detail = click_api(
        page,
        button(panel, f"#0 cup / stretch: {row['status']}"),
        path + "/trial-0000-cup-stretch",
        "GET",
    )
    trial = detail["trial"]
    require(
        detail["scenario"] == preview["scenario"], "Preview and saved layout differ"
    )
    require(
        {k: v for k, v in trial.items() if k != "envelope"} == row,
        "Trial disagrees with report",
    )
    replay = trial["envelope"]["replay"]
    require(
        replay["verdict"]["status"] == row["status"] and len(replay["frames"]) > 1,
        "Missing or contradictory replay",
    )
    expect(button(page, "Play replay")).to_be_enabled(timeout=60000)
    expect(panel.get_by_role("alert")).to_have_count(0)
    button(panel, "Hide panel").click()
    check_replay_controls(page, experiment=True)
    playback(page, button(page, "Play replay"), "Replay timeline")
    page.screenshot(path=args.out / "trial.png")
    check_isolation(page, args.url + path)
    check_isolation(page, args.url + path + "/export")
    button(panel, "Show experiments").click()
    for fmt in ("JSON", "CSV"):
        with page.expect_download() as received:
            button(panel, "Export " + fmt).click()
        received.value.save_as(args.out / ("experiment." + fmt.lower()))
    exported = json.loads((args.out / "experiment.json").read_text())
    require(
        exported["report"] == report and exported["scenarios"] == [detail["scenario"]],
        "JSON export differs from restored trial",
    )
    cfg = exported["config"]
    require(
        (cfg["seed"], cfg["repetitions"], cfg["distractors"]) == (args.seed, 1, 0),
        "Wrong exported settings",
    )
    with (args.out / "experiment.csv").open(newline="") as stream:
        (line,) = csv.DictReader(stream)
    require(
        all(line[k] == str(row[k]) for k in ("scenario", "task", "robot", "status")),
        "CSV disagrees with trial",
    )
    require(len(launches) == 1, "Restoring the experiment repeated the launch")
    require("clientRequestId" not in exported["config"], "Recovery key leaked into the export")
    return {
        "id": ident,
        "launches": len(launches),
        "recovered": recover,
        "resumed": resumed,
        "seed": args.seed,
        "evidence": row["evidence"],
        "verdict": row["status"],
        "reason": row.get("failureReason"),
        "frames": len(replay["frames"]),
        "exports": ["json", "csv"],
    }


def check_recorded_positions(page, frames):
    """Reopen this same recording without WebGL, then scrub to both ends."""
    page.add_init_script("""{
        const get = HTMLCanvasElement.prototype.getContext;
        HTMLCanvasElement.prototype.getContext = function(kind, ...args) {
            return kind.startsWith('webgl') ? null : get.call(this, kind, ...args);
        };
    }""")
    page.reload(wait_until="domcontentloaded")
    table = page.get_by_role("table", name="Recorded object positions (m)")
    expect(table).to_be_visible()
    slider = page.get_by_role("slider", name="Scrub replay")
    require(
        slider.evaluate("el => Number(el.min)") == frames[0]["time"],
        "Scrubber starts before the first recorded pose",
    )
    for key, frame in (("Home", frames[0]), ("End", frames[-1])):
        slider.press(key)
        objects = frame["objects"]
        require(objects, "No recorded objects to compare")
        expect(table.get_by_role("rowheader")).to_have_text(
            [obj["name"] for obj in objects]
        )
        expected = [v for obj in objects for v in obj["pos"]]
        cells = table.get_by_role("cell").all_text_contents()
        require(
            len(cells) == len(expected)
            and all(abs(float(s) - v) <= 0.000501 for s, v in zip(cells, expected)),
            f"Displayed positions differ from the recording at {key}",
        )


def recover_chore(page, args):
    """Hide the acknowledgement until after the real simulation finishes."""
    accepted = []

    def lose_reply(route):
        response = route.fetch(max_redirects=0, max_retries=0)
        accepted.append((response, route.request))
        route.abort("failed")

    # The page cannot learn the ID from any live-run response. Only the test
    # observer may check the receipt before reloading the unconfirmed page.
    endpoint = args.url + DISCOVERY
    blocked = endpoint + "/requests/*"
    page.route(blocked, lambda route: route.abort("failed"))
    page.route(endpoint, lose_reply, times=1)
    with page.expect_event(
        "requestfailed", predicate=lambda r: r.url == endpoint and r.method == "POST"
    ):
        button(page, "Discover").click()
    (response, request), = accepted
    ident = read(response)["id"]
    key = request.post_data_json["clientRequestId"]
    require(re.fullmatch("[a-f0-9]{32}", key), "Missing Discover recovery key")
    lookup = endpoint + "/requests/" + key
    check_isolation(page, lookup)
    visitor = request.header_value("x-morpheus-visitor")
    require(visitor, "Missing visitor on Discover launch")
    deadline = time.monotonic() + args.timeout
    while True:
        receipt = read(page.request.get(
            lookup, headers={"X-Morpheus-Visitor": visitor}, max_redirects=0
        ))
        require(receipt["id"] == ident, "Discover receipt changed job ID")
        if receipt["status"] != "refine":
            break
        require(time.monotonic() < deadline, "Discover receipt stayed active")
        page.wait_for_timeout(1500)
    require(receipt["status"] == "passed", "Unconfirmed chore failed")
    require("run" not in parse_qs(urlsplit(page.url).query), "Page already knew the run")
    page.unroute(blocked)
    with page.expect_response(lambda r: r.url == lookup and r.request.method == "GET") as found:
        page.reload(wait_until="domcontentloaded")
    require(read(found.value) == receipt, "Reload did not recover the completed chore")
    return ident


def check_paused_chore(page):
    """Exercise the existing recording without submitting another simulation."""
    slider = page.get_by_role("slider", name="Scrub replay")
    expect(slider).to_have_accessible_description(re.compile("seconds"))
    expect(page.locator(".discover-replay output")).to_have_attribute("aria-live", "off")
    # Restarting while paused disables Replay. Space must reach Pause without a Tab.
    button(page, "Replay").press("Enter")
    expect(button(page, "Pause")).to_be_focused()
    page.keyboard.press("Space")
    expect(button(page, "Resume")).to_be_focused()
    instant = slider.input_value()

    canvas = page.locator(".discover-stage canvas").first
    before = canvas.screenshot()
    supported = canvas.evaluate("""canvas => {
        const extension = canvas.getContext('webgl2')?.getExtension('WEBGL_lose_context');
        if (!extension) return false;
        delete canvas.dataset.restored;
        canvas.addEventListener('restore-for-test', () => extension.restoreContext(), {once:true});
        canvas.addEventListener('webglcontextrestored', () => {
            requestAnimationFrame(() => requestAnimationFrame(() => canvas.dataset.restored = 'yes'));
        }, {once:true});
        extension.loseContext();
        return true;
    }""")
    if supported:
        positions = page.get_by_role("table", name="Recorded object positions (m)")
        expect(positions).to_be_visible()
        expect(button(page, "Resume")).to_be_focused()
        canvas.dispatch_event("restore-for-test")
        expect(canvas).to_have_attribute("data-restored", "yes")
        expect(positions).to_have_count(0)
        require(canvas.screenshot() == before, "Paused Chore frame changed after WebGL recovery")
        require(slider.input_value() == instant, "WebGL recovery moved the playhead")
        expect(button(page, "Resume")).to_be_focused()
    return supported


def discovery(page, args):
    open_worker(page, args.url + "/?view=discover&room=sequence-demo", "discovery")
    expect(page.get_by_text(TASK, exact=True).first).to_be_visible(timeout=30000)
    plan = page.locator("ol[aria-label=Plan] li strong")
    expect(plan).to_have_count(2)
    steps = plan.all_inner_texts()
    require(
        "mug" in steps[0]
        and "sink" in steps[0]
        and "sponge" in steps[1]
        and "table" in steps[1],
        steps,
    )
    page.screenshot(path=args.out / "plan.png")
    launches = []

    def track_launch(request):
        if request.method == "POST" and urlsplit(request.url).path == DISCOVERY:
            launches.append(request)

    page.on("request", track_launch)
    recover = getattr(args, "drop_discovery_reply", False)
    ident = recover_chore(page, args) if recover else click_api(page, button(page, "Discover"), DISCOVERY)["id"]
    print("Started discovery", ident, flush=True)
    page.locator(
        ".discover-verdict[data-tone=ok],.discover-verdict[data-tone=bad]"
    ).wait_for(timeout=args.timeout * 1000)
    require(
        parse_qs(urlsplit(page.url).query).get("run") == [ident],
        "Missing run permalink",
    )
    progress = page.get_by_role("region", name="Discovery progress")
    require(
        progress.get_by_role("heading", name="Verified", exact=True).is_visible(),
        progress.inner_text(),
    )
    page.screenshot(path=args.out / "verified.png")
    with page.expect_response(
        lambda r: urlsplit(r.url).path == f"{DISCOVERY}/{ident}"
    ) as response:
        page.reload(wait_until="domcontentloaded")
    run = read(response.value)
    require(
        (run["id"], run["task"], run["robot"], run["room"], run["status"])
        == (ident, TASK, "g1", "sequence-demo", "passed"),
        "Wrong archived run",
    )
    require(
        [s["text"] for s in run["steps"]] == steps
        and all(s["state"] == "verified" for s in run["steps"]),
        "Steps unverified",
    )
    starts = run["revalidation"]
    require(
        starts["passed"] == starts["total"] == len(starts["cases"]) == 3
        and all(c["success"] for c in starts["cases"]),
        "Unseen starts failed",
    )
    require(
        run["commanded_control_steps"] > 0 and len(run["frames"]) > 1,
        "No recorded motion",
    )
    expect(
        progress.get_by_role("img", name="3 of 3 unseen starts passed")
    ).to_be_visible()
    expect(progress.locator("li[data-state=verified]")).to_have_count(2)
    page.locator(".discover-stage canvas").first.wait_for()
    check_replay_controls(page, experiment=False)
    playback(page, button(page, "Replay"), "Scrub replay")
    button(page, "Pause").click()
    expect(button(page, "Resume")).to_be_visible()
    check_hidden_replay(page)
    page.screenshot(path=args.out / "chore.png")
    checked_webgl_restore = check_paused_chore(page)
    check_isolation(page, f"{args.url}{DISCOVERY}/{ident}")
    check_recorded_positions(page, run["frames"])
    require(len(launches) == 1, "Restoring the chore repeated the launch")
    require("clientRequestId" not in run, "Recovery key leaked into saved chore")
    return {
        "id": ident,
        "launches": len(launches),
        "recovered": recover,
        "checked_webgl_restore": checked_webgl_restore,
        "task": TASK,
        "steps": steps,
        "source": run["source"],
        "starts": starts["passed"],
        "commands": run["commanded_control_steps"],
        "frames": len(run["frames"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--only", choices=("experiments", "discovery", "both"), default="both"
    )
    parser.add_argument("--chromium")
    parser.add_argument("--drop-experiment-reply", action="store_true",
                        help="Lose a successful launch acknowledgement and recover on reload")
    parser.add_argument("--drop-discovery-reply", action="store_true",
                        help="Recover a lost chore launch after the simulation finishes")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--timeout", type=int, default=480, help="Maximum worker run time in seconds"
    )
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if (
        not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", args.url)
        or not 0 < int(args.url.rsplit(":", 1)[1]) <= 65535
    ):
        parser.error("Use an isolated loopback origin such as http://127.0.0.1:5391")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chromium,
            args=["--use-angle=metal", "--enable-gpu"]
            if sys.platform == "darwin"
            else ["--enable-unsafe-swiftshader"],
        )
        context = browser.new_context(
            viewport={"width": 1580, "height": 1000}, service_workers="block"
        )
        context.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith(args.url + "/")
                else route.abort()
            ),
        )
        for flow in (experiments, discovery):
            name = flow.__name__
            if args.only not in (name, "both"):
                continue
            page = context.new_page()
            page.set_default_timeout(60000)
            errors = []
            page.on("pageerror", lambda exc, log=errors: log.append(str(exc)))
            try:
                result = flow(page, args)
                require(not errors, errors)
                report[name] = dict(ok=True, **result)
            except (
                BrowserError,
                AssertionError,
                KeyError,
                TypeError,
                ValueError,
                OSError,
            ) as error:
                report[name] = {"ok": False, "error": str(error), "page_errors": errors}
                try:
                    page.screenshot(
                        path=args.out / f"{name}-failure.png", timeout=10000
                    )
                    (args.out / f"{name}-failure.txt").write_text(
                        page.locator("body").inner_text(timeout=5000)
                    )
                except BrowserError as capture_error:
                    report[name]["capture_error"] = str(capture_error)
            print(name, json.dumps(report[name]), flush=True)
            (args.out / "report.json").write_text(json.dumps(report, indent=2))
            page.close()
        browser.close()
    return int(any(not row["ok"] for row in report.values()))


if __name__ == "__main__":
    sys.exit(main())
