"""Ask for every kind of action in the two measured rooms through the Discover page, and keep a picture of each result.

Needs the page server and a training worker whose rooms folder (MORPHEUS_ROOMS) is --rooms. Simulation only.
    python scripts/measured-room-actions-browser.py --url http://127.0.0.1:5174 --rooms output/room-actions/rooms --out output/room-actions
"""
import argparse
import json
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).parent))
from measured_room_actions import store_with

KINDS = ("lift", "move", "on", "beside", "open")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5174")
    parser.add_argument("--rooms", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kinds", nargs="+", default=list(KINDS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report, errors = [], []
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=dict(width=1440, height=900))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(20000)
        for name in ("galley", "reading-room"):
            ident = store_with(name, args.rooms)[1]["id"]
            page.goto(f"{args.url}/?view=discover&room={ident}")
            page.locator(".discover-stage canvas[data-room=ready]").wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(args.out / f"{name}-0-start.png"))
            actions = page.request.get(f"{args.url}/api/training/discovery/examples?room={ident}").json()["actions"]
            offered = page.get_by_label("Suggested tasks").get_by_role("button").all_inner_texts()
            assert offered and not {a["text"] for a in actions if not a["ready"]} & set(offered), offered
            for kind in args.kinds:
                ready = [a for a in actions if a["ready"] and a["action"] == kind]
                if not ready:
                    report.append(dict(room=name, action=kind, status="not offered", reason=next((a["reason"] for a in actions if a["action"] == kind), None)))
                    continue
                page.goto(f"{args.url}/?view=discover&room={ident}")
                page.locator(".discover-stage canvas[data-room=ready]").wait_for(timeout=60000)
                page.get_by_role("textbox").first.fill(ready[0]["text"])
                page.locator("button[type=submit][form=discovery-form]").click()
                page.get_by_role("button", name="Stop run").wait_for()
                page.get_by_role("button", name="Stop run").wait_for(state="hidden", timeout=460000)
                page.wait_for_timeout(3000)
                slider = page.get_by_role("slider")
                if slider.count():                      # look at the end of the replay, where the result shows
                    slider.first.focus()
                    page.keyboard.press("End")
                    page.wait_for_timeout(1500)
                page.screenshot(path=str(args.out / f"{name}-{kind}.png"))
                run = page.request.get(f"{args.url}/api/training/discovery/" + page.url.split("run=")[1].split("&")[0]).json()
                report.append(dict(room=name, action=kind, text=run["task"], status=run["status"], code=run.get("failure_code"), error=run.get("error"), frames=len(run["frames"]),
                                   starts=[run["revalidation"]["passed"], run["revalidation"]["total"]], shown=page.locator(".discover-verdict").inner_text()))
                print(json.dumps(report[-1]), flush=True)
            page.goto(f"{args.url}/?view=discover&room={ident}")
            page.locator(".discover-stage canvas[data-room=ready]").wait_for(timeout=60000)
            page.get_by_role("textbox").first.fill("Open the fridge door and pick up the mug")
            page.locator("button[type=submit][form=discovery-form]").click()
            alert = page.get_by_role("alert").first
            alert.wait_for()
            report.append(dict(room=name, action="mixed", shown=alert.inner_text()))
            page.screenshot(path=str(args.out / f"{name}-mixed.png"))
        browser.close()
    (args.out / "report.json").write_text(json.dumps(dict(runs=report, pageErrors=errors), indent=2))
    print(json.dumps(dict(runs=report, pageErrors=errors), indent=2))
    sys.exit(bool(errors) or any(r["status"] not in ("passed", "not offered") for r in report if "status" in r))


if __name__ == "__main__":
    main()
