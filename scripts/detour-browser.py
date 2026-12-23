"""Playwright checks of a real moving pass in the registered kitchen.

Ground truth is read from responses for scoring only. The page runs the entire
control loop. The harness never sends positions, detections or gait commands.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import monotonic

from playwright.sync_api import sync_playwright


def evaluate(name, rows, side):
    """Score the first physical crossing, independently of the pilot's labels."""
    assert rows[-1]["status"] == "passed" and rows[-1]["mode"] == "arrived"
    assert all(not r["contact"] and not r["fault"] for r in rows)
    assert all(r["speed"] == r["turn"] == r.get("lateral", 0) == 0 for r in rows
               if r["mode"] in ("stopped", "yielding"))
    sign = 1 if side == "right" else -1
    expected = "left" if sign == 1 else "right"
    center = rows[0]["beacon"][0]
    i = next(i for i, r in enumerate(rows) if r["pose"]["eye"][1] >= r["box"][1])
    assert 3 <= i < len(rows)-3
    before, after = rows[i-1], rows[i]
    x0, y0 = before["pose"]["eye"][:2]
    x1, y1 = after["pose"]["eye"][:2]
    t = (after["box"][1]-y0)/(y1-y0)
    deviation = sign*(center-(x0+t*(x1-x0)))
    assert deviation >= .15, f"Only {deviation:.3f} m in the passing direction"
    assert any(r["mode"]=="rejoining" for r in rows[i:])
    assert any(r.get("forecast") is not None for r in rows[i-2:i+3]), "Lost track beside the cart"
    assert any(r.get("side") == expected for r in rows[:i]), "No correct side decision"
    # A pass after the cart parked, or after it stopped, does not count.
    cart = [r["box"][0] for r in rows[i-3:i+4]]
    assert 0 < sign*(cart[3]-center) <= .315, cart
    assert min(max(cart[:4])-min(cart[:4]), max(cart[3:])-min(cart[3:])) > .004, cart
    residual = abs(rows[-1]["pose"]["eye"][0]-center)
    assert residual < deviation and residual < .15, f"Failed to rejoin, residual {residual:.3f} m"
    assert .48 <= rows[-1]["gap"] <= .92
    # Each response contains the decision on the previous image, followed by
    # the state 60 ms later. Compare 600 ms forecasts to the tenth new state.
    errors = []
    for j, r in enumerate(rows[:i]):
        if r.get("forecast") is None:
            continue
        assert all(math.isfinite(r[k]) for k in ("forecast", "velocity", "uncertainty"))
        assert r["uncertainty"] >= 0
        if j+9 < len(rows):
            truth = center-rows[j+9]["box"][0]
            errors.append(abs(truth-r["forecast"]))
    assert errors and errors[0] < .20 and median(errors) < .10, errors[:10]
    return dict(name=name, frames=len(rows), wall=round(rows[-1]["wall"], 2), sim=rows[-1]["sim"],
                fps=round((len(rows)-1)/(rows[-1]["wall"]-rows[0]["wall"]), 2),
                forecasts=len(errors), firstError=round(errors[0], 3),
                medianError=round(median(errors), 3), side=expected, passTime=after["sim"],
                passOffset=round(deviation, 3), cartOffset=round(abs(cart[3]-center), 3),
                residual=round(residual, 3), gap=round(rows[-1]["gap"], 3),
                minBaseToCart=round(min(r["clearance"] for r in rows), 3))


def run(browser, robot, side, args):
    name = f"{robot}-{side}" + ("-interventions" if args.interventions else "-block" if args.block else "")
    size = {"width": 390, "height": 844} if args.mobile else {"width": 1390, "height": 930}
    video = {"record_video_dir": str(args.out), "record_video_size": size} if args.video else {}
    page = browser.new_page(viewport=size, **video)
    page.set_default_timeout(20000)
    rows, errors = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("https://**/*", lambda route: route.abort())
    last_motion = 0.

    def response(reply):
        nonlocal last_motion
        if not reply.url.endswith("/crossing/frame"):
            return
        if not reply.ok:
            errors.append(reply.text())
            return
        payload = reply.json()
        state = payload["state"]
        row = dict(**payload["decision"], sim=state["time"], pose=state["pose"],
                   box=state["box"], beacon=state["beacon"], travel=state["travel"],
                   contact=state["contact"], fault=state["fault"], clearance=state["clearance"],
                   status=payload["status"], wall=monotonic()-start,
                   gap=math.dist(state["pose"]["eye"][:2], state["beacon"][:2]))
        if not rows or row["mode"] != rows[-1]["mode"]:
            x, y = row["pose"]["eye"][:2]
            print(name, row["sim"], row["mode"], row["reason"], f"xy=({x:.3f},{y:.3f})",
                  "cart", round(row["box"][0], 3), "forecast", row.get("forecast"),
                  "side", row.get("side"), flush=True)
        rows.append(row)
        if row["speed"] or row.get("lateral") or row["turn"]:
            last_motion = row["sim"]

    def snap(tag):
        page.screenshot(path=str(args.out/f"{name}-{tag}.png"), full_page=True)

    def click(button):
        page.locator("#crossing-"+button).click()

    def until(condition, timeout=20):
        deadline = monotonic()+timeout
        while not rows or not condition(rows[-1]):
            assert not errors and monotonic() < deadline, (errors, rows[-1:])
            if rows:
                assert rows[-1]["status"] == "running", rows[-1]
                if not (args.interventions or args.block) and rows[-1]["sim"]-last_motion >= 3:
                    raise AssertionError(("Stopped for 3 simulation seconds", rows[-1]))
            page.wait_for_timeout(35)

    page.on("response", response)
    try:
        page.goto(f"{args.url}/?view=crossing&detour={side}&robot={robot}", wait_until="domcontentloaded")
        page.locator("#crossing-status[data-status=idle]").wait_for()
        start = monotonic()
        click("start")
        until(lambda r: r.get("forecast") is not None)
        snap("forecast")
        if args.block:
            until(lambda r:r["sim"]>=1.14)
            click("block")
            until(lambda r:abs(r["box"][0]-r["beacon"][0])<.001 and r["mode"]=="yielding")
            held = len(rows)-1
            until(lambda r:len(rows)>=held+12)
            assert all(r["speed"]==r.get("lateral",0)==0 for r in rows[held:])
            snap("blocked")
            click("cross")
            until(lambda r:r["speed"]>0)
        if args.interventions:
            until(lambda r: r["sim"] >= 2.16)
            prior = len(rows)-1
            click("reverse")
            until(lambda r: len(rows) >= prior+6)
            assert ((rows[prior]["box"][0]-rows[prior-4]["box"][0]) *
                    (rows[-1]["box"][0]-rows[-4]["box"][0])) < 0, "Cart did not reverse"
            until(lambda r: r["speed"] > 0 or abs(r.get("lateral", 0)) > .02)
            click("cover")
            until(lambda r: r["mode"] == "stopped" and "unavailable" in r["reason"].lower())
            held = len(rows)-1
            until(lambda r: len(rows) >= held+5)
            snap("covered")
            assert all(r["mode"] == "stopped" for r in rows[held:])
            click("cover")
            until(lambda r: r["speed"] > 0 or abs(r.get("lateral", 0)) > .02)
        until(lambda r: r["pose"]["eye"][1] >= r["box"][1]-.04, 35)
        snap("pass")
        until(lambda r: r["status"] != "running", 35)
        page.locator("#crossing-status[data-status=passed]").wait_for(timeout=3000)
        snap("passed")
        assert not errors, errors
        summary = evaluate(name, rows, side)
        print(summary, flush=True)
        (args.out/f"{name}.json").write_text(json.dumps(dict(summary=summary, frames=rows), indent=2))
    except Exception:
        (args.out/f"{name}-failed.json").write_text(json.dumps(rows, indent=2))
        snap("failure")
        print(page.locator("body").inner_text()[-550:], errors, flush=True)
        raise
    finally:
        page.close()
        if page.video:
            page.video.path().replace(args.out/f"{name}.webm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/detours"))
    parser.add_argument("--robots", nargs="+", choices=["g1", "go2"], default=["g1", "go2"])
    parser.add_argument("--sides", nargs="+", choices=["right", "left"], default=["right", "left"])
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--mobile", action="store_true")
    challenge = parser.add_mutually_exclusive_group()
    challenge.add_argument("--interventions", action="store_true")
    challenge.add_argument("--block", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
        for robot in args.robots:
            for side in args.sides:
                run(browser, robot, side, args)
        browser.close()
