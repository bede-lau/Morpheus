"""Exercise a real obstacle beyond the current camera-guided stop."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from vision_fixtures import camera_packet, through_bottle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import SIDE_OFFSETS, layout


TASK = ("Go to the cup, wait one second, stop 1.45 m short of the avocado, "
        "wait two seconds, approach the avocado, then wait one second.")
HELD = {"blocked", "unverified", "confirming", "stale", "lost", "review", "replayed"}
BOTTLE = (2.18, 1.05)


def checkpoint(row):
    return [row[key] for key in ("seconds", "robotXY", "goalY", "replans", "completed")]


def run(browser, robot, args):
    page = browser.new_page(viewport={"width": args.width, "height": 900})
    rows, errors = [], []
    masks = {}
    surveys = {}
    sample_tag = None
    delay_next = False
    false_floor = False
    plane = layout()["plane"]

    def record(response, packet, masked=()):
        if response.url.endswith(("/vision/start", "/vision/frame")):
            if not response.ok:
                errors.append(str(response.status))
                return
            if response.url.endswith("/vision/frame"):
                assert camera_packet(packet)
            row = response.json()
            row.pop("ticket")
            row["maskedRays"] = masked
            rows.append(row)

    def capture(response):
        if response.url.endswith(("/vision/start", "/vision/frame")):
            packet = response.request.post_data_json
            prior = rows[-1] if rows else None
            record(response, packet, masks.pop(packet.get("ticket"), ()))
            if (sample_tag and prior and response.ok and response.url.endswith("/vision/frame")
                    and len(surveys.get(sample_tag, ())) < 3):
                frame = rows[-1]
                if sample_tag != "stale" or frame["state"] == "stale":
                    surveys.setdefault(sample_tag, []).append(dict(
                        pose=prior["pose"], robotXY=prior["robotXY"], workerState=frame["state"],
                        sensorSequence=frame["seq"], packet={k:v for k,v in packet.items() if k != "ticket"}))

    def mask_range(route):
        nonlocal delay_next
        if delay_next:
            delay_next = False
            time.sleep(1.18)
        if not false_floor or not rows:
            route.continue_()
            return
        packet = route.request.post_data_json
        pose = rows[-1]["pose"]
        masked = [through_bottle(packet, pose, plane, fault="blind", location=BOTTLE)]
        for index, offset in enumerate(SIDE_OFFSETS):
            side = {"depthMm": packet["sideDepthMm"][index]}
            eye = [center + offset * right for center, right in zip(pose["eye"], pose["right"], strict=True)]
            masked.append(through_bottle(side, dict(pose, eye=eye), plane, fault="blind", location=BOTTLE))
            packet["sideDepthMm"][index] = side["depthMm"]
        masks[packet["ticket"]] = masked
        route.continue_(post_data=json.dumps(packet))

    def wait(condition, description, *, review=False):
        deadline = time.monotonic() + (150 if args.survey else 90)
        reviewed = None
        while time.monotonic() < deadline:
            page.wait_for_timeout(50)
            assert not errors, errors
            if rows and condition(rows[-1]):
                return rows[-1]
            if rows and rows[-1]["state"] in ("failed", "fault", "passed"):
                break
            if review and rows and rows[-1]["state"] == "review" and rows[-1]["seq"] != reviewed:
                reviewed = rows[-1]["seq"]
                confirm_original()
        raise AssertionError((robot, description, [(r["step"], r["state"], r["seconds"],
                              r["goalY"], r.get("routeLimit")) for r in rows[-8:]]))

    def set_range(control, value):
        page.locator(control).evaluate("""(el, value) => {
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, value);
          el.dispatchEvent(new Event('input', {bubbles: true}));
        }""", str(value))

    def command(text):
        page.locator("#camera-command").fill(text)
        page.get_by_role("button", name="Send command").click()

    def sample(tag, expected=3):
        nonlocal sample_tag
        sample_tag = tag
        wait(lambda _: len(surveys.get(tag, ())) >= expected, "capture registered "+tag+" views")
        sample_tag = None

    def confirm_original():
        page.get_by_role("button", name="Review object").click()
        page.get_by_role("img", name="Last tracked view").wait_for()
        page.get_by_role("button", name="Confirm original").click()

    page.on("response", capture)
    page.on("pageerror", lambda error: errors.append(str(error)))
    if args.false_floor or args.survey:
        page.route("**/vision/frame", mask_range)
    try:
        page.goto(args.url + "/?view=train&room=kitchen", wait_until="domcontentloaded")
        page.locator("#robot").select_option(robot)
        page.locator("#task").fill(TASK)
        page.get_by_text("Use the robot’s camera instead", exact=True).click()
        page.get_by_role("button", name="Check camera-guided task").click()
        preview = page.get_by_role("region", name="Camera task preview").get_by_role("listitem")
        preview.last.wait_for()
        assert preview.count() == 6
        page.get_by_role("button", name="Open first-person view").click()
        page.locator("canvas[data-kitchen=ready]").wait_for()
        set_range("#move", 1.9)
        bottle = page.locator("#distractor")
        bottle.select_option("WaterBottle")
        page.locator("#placement:enabled").click()
        set_range("#second-position", BOTTLE[1])
        set_range("#crossing", BOTTLE[0] - 2.02)
        bottle.select_option("")

        page.get_by_role("button", name="Run kitchen task").click()
        walking = wait(lambda row: row["step"] == 3 and row["state"] == "tracking"
                       and row["robotXY"][1] > .02, "moving on the shorter leg", review=args.survey)
        bottle.select_option("WaterBottle")
        early = wait(lambda row: row["step"] in (3, 4) and any(
            detection["label"] == "water bottle" and detection["xy"][1] > .90
            for detection in row["detections"]), "saw the new bottle during the shorter leg", review=args.survey)
        assert early["goalY"] == walking["goalY"] and early["replans"] == walking["replans"]
        print(robot, "bottle seen on step", early["step"], "at", early["seconds"], flush=True)
        false_floor = args.false_floor
        blocked = wait(lambda row: row["step"] == 5 and row["state"] in ("blocked", "unverified"),
                       "held before entering the future leg")
        handoff = next(row for row in rows if row["step"] == 5)
        assert [step["action"] for step in handoff["completed"]] == ["cup", "wait1", "visual1", "wait2"]
        assert blocked["goalY"] == walking["goalY"]
        maintained = wait(lambda row: row["seq"] >= blocked["seq"] + 10, "held for ten more frames")
        for row in rows:
            if handoff["seq"] < row["seq"] <= maintained["seq"]:
                assert row["state"] in HELD and checkpoint(row) == checkpoint(handoff), row["seq"]
        if args.false_floor:
            assert any(all(row["maskedRays"]) and row["maskedRays"] for row in rows
                       if early["seq"] < row["seq"] < handoff["seq"])
            assert sum(bool(row["maskedRays"]) and all(row["maskedRays"]) for row in rows
                       if handoff["seq"] < row["seq"] <= maintained["seq"]) >= 8
        page.screenshot(path=str(args.out / (robot + "-held.png")), full_page=True)
        false_floor = False
        if args.false_floor:
            wait(lambda row: row["seq"] > maintained["seq"] and not row["maskedRays"]
                 and row["state"] in ("blocked", "unverified"), "still held after depth recovery")
        if args.survey:
            command("pause")
            frozen = wait(lambda row: row["operatorPaused"], "operator pauses at the handoff")
            sample("right")
            sequence = rows[-1]["seq"]
            set_range("#crossing", -.16)
            wait(lambda row: row["seq"] >= sequence+5 and row["state"] not in ("stale", "replayed"),
                 "refresh the range images after moving the bottle left")
            sample("left")
            assert surveys["left"][0]["packet"]["depthMm"] != surveys["right"][0]["packet"]["depthMm"]
            bottle.select_option("")
            sequence = rows[-1]["seq"]
            wait(lambda row: row["seq"] >= sequence+6 and row["state"] not in ("stale", "lost", "replayed")
                 and not any(d["label"] == "water bottle" for d in row["detections"]), "see the cleared aisle")
            sample("target-only")
            page.get_by_role("button", name="Hide object").click()
            sequence = rows[-1]["seq"]
            wait(lambda row: row["seq"] >= sequence+4 and not row["detections"], "capture the empty aisle")
            sample("clear")
            page.get_by_role("button", name="Show object").click()
            wait(lambda row: any(d["label"] == "avocado" for d in row["detections"]), "restore the original target")
            delay_next = True
            sample("stale", expected=1)
            print(robot, "survey snapshots captured without motion", flush=True)
            stale_sequence = surveys["stale"][0]["sensorSequence"]
            recovered = wait(lambda row: row["seq"] > stale_sequence and row["state"] in ("review", "paused"),
                             "recover the current view before sending a resume command")
            if recovered["state"] == "review":
                confirm_original()
                wait(lambda row: row["state"] == "paused", "identity confirmed with the operator pause still set")
            for row in rows:
                if row["seq"] >= frozen["seq"]:
                    assert checkpoint(row) == checkpoint(frozen)
            command("resume")
        else:
            bottle.select_option("")

        done = wait(lambda row: row["state"] == "passed", "finished after clearing the later leg", review=args.survey)
        assert done["completed"][:4] == handoff["completed"] and len(done["completed"]) == 6
        assert not any(step["contact"] for step in done["completed"])
        assert math.dist(done["robotXY"], done["completed"][-1]["goalXY"]) <= .145
        assert done["replans"] == walking["replans"]
        page.get_by_role("status").filter(has_text="Task completed").wait_for()
        print(robot, "completed all six steps after", done["seconds"], "simulated seconds", flush=True)
    finally:
        page.remove_listener("response", capture)
        if args.false_floor or args.survey:
            page.unroute_all(behavior="wait")
        (args.out / (robot + ".json")).write_text(json.dumps(rows))
        if args.survey:
            (args.out / (robot + ".sensors")).write_text(json.dumps(surveys))
        page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--robots", nargs="+", default=["g1", "go2"])
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--width", type=int, default=390)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--false-floor", action="store_true")
    modes.add_argument("--survey", action="store_true", help="Save paused, ticket-free registered RGB-D views")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/vision/future-leg"))
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        for selected in options.robots:
            run(browser, selected, options)
        browser.close()
