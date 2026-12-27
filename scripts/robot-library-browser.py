"""Browser check of SO-101 playback in the robot library: play, pause, resume, completion and an early first timestamp."""
import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

TRACE = json.loads((Path(__file__).resolve().parents[1] / "src/catalog/arm-motion.json").read_text())
# A first animation frame may carry a timestamp from before the click. Make every first callback 40 ms early.
EARLY = """(() => { const raf = window.requestAnimationFrame.bind(window); let armed = false;
  window.earlyFrame = () => { armed = true; };
  window.requestAnimationFrame = f => raf(t => { const now = armed ? t - 40 : t; if (armed && /trace|frames/.test(String(f))) armed = false; f(now); }); })()"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5174")
    parser.add_argument("--channel", help="installed browser to use, such as chrome")
    args = parser.parse_args()
    seconds = TRACE["dt"] * (len(TRACE["frames"]) - 1)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(EARLY)
        page.goto(args.url + "/?view=robots")
        button = lambda name: page.get_by_role("button", name=name)
        joints = lambda: page.locator(".lib-joints input").evaluate_all("all => all.map(e => Number(e.value))")
        button("Play arm motion").wait_for(timeout=30000)
        still = joints()

        page.evaluate("earlyFrame()")
        button("Play arm motion").click()
        page.wait_for_timeout(1500)
        assert not errors, ("Playback failed", errors)
        assert joints() != still, "The arm did not move"

        button("Pause motion").click()
        paused = joints()
        page.wait_for_timeout(500)
        assert joints() == paused, "The arm moved while paused"

        page.evaluate("earlyFrame()")
        button("Resume motion").click()
        started = page.evaluate("performance.now()")
        page.wait_for_timeout(60)
        first = joints()
        assert max(abs(a - b) for a, b in zip(first, paused)) < .35, ("Resume jumped", paused, first)

        # It plays the rest once, stops on the last frame and offers the start again.
        expect(button("Play arm motion")).to_be_visible(timeout=int(seconds * 1000) + 5000)
        left = (page.evaluate("performance.now()") - started) / 1000
        assert seconds - 3.5 < left < seconds, ("Resume restarted from the beginning or skipped ahead", left)
        end = dict(zip(TRACE["names"], TRACE["frames"][-1]))
        shown = {n: page.get_by_label(n, exact=True).input_value() for n in end if page.get_by_label(n, exact=True).count()}
        assert len(shown) >= 5 and all(abs(float(v) - end[n]) < .01 for n, v in shown.items()), ("Wrong last pose", shown, end)

        button("Play arm motion").click()
        page.wait_for_timeout(500)
        assert button("Pause motion").is_visible() and not errors, ("Replay failed", errors)
        browser.close()
    print(f"SO-101 playback passed: play, pause, resume, completion, replay ({seconds:.1f} s recording)")


if __name__ == "__main__":
    main()
