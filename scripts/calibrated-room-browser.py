"""Drive a calibrated room through the real pages: measure by clicking, save, swap in an object, review it, teach a push, edit, and reopen.

Needs the page server, the training worker and the object service. Simulation only; uses the synthetic reading room, which is not a kitchen.
    python scripts/calibrated-room-browser.py --url http://127.0.0.1:5174 --out output/room-browser [--demo output/room-demo]
With --demo it also opens the rooms made by calibrated-room-demo.py and reads back the sizes that are really drawn.
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SCAN = ROOT / "tests/fixtures/rooms/reading-room.spz"
TOLERANCE_M = .001


class Tour:
    def __init__(self, page, url, out):
        self.page, self.url, self.out, self.errors, self.report = page, url, out, [], {}
        page.on("pageerror", lambda e: self.errors.append(str(e)))
        page.set_default_timeout(20000)

    def shot(self, name):
        self.page.wait_for_timeout(700)
        self.page.screenshot(path=str(self.out / f"{name}.png"))

    def button(self, name, exact=True):
        return self.page.get_by_role("button", name=name, exact=exact)

    def api(self, path, body=None):
        answer = self.page.request.get(self.url + path) if body is None else self.page.request.post(self.url + path, data=body)
        return answer.status, answer.json()

    def measure(self, name, metres, one, two):
        """Two clicks in the canvas, as fractions of its size, then the tape value."""
        page = self.page
        page.locator(".measure-steps button.primary").click()
        box = page.locator(".builder-view canvas").bounding_box()
        for x, y in (one, two):
            page.mouse.click(x, y)
            page.wait_for_timeout(200)
        assert box["x"] < one[0] and box["y"] < one[1]
        page.get_by_label("What is it?").fill(name)
        page.get_by_label("Real length (m)").fill(str(metres))
        self.button("Use this length").click()

    def build(self):
        page = self.page
        page.goto(self.url + "/?view=builder")
        page.locator("input[type=file][multiple]").set_input_files(str(SCAN))
        self.button("Next: set the scale").wait_for()
        page.get_by_text("Which way is up").click()
        page.locator("select#source-up").select_option("y-up", force=True)
        page.wait_for_timeout(2500)
        self.button("Next: set the scale").click()
        self.button("Top view").click()
        page.wait_for_timeout(1000)
        zoom = lambda way: [(page.mouse.wheel(0, way * 240), page.wait_for_timeout(80)) for _ in range(9)] and page.wait_for_timeout(900)
        page.mouse.move(880, 482)
        zoom(-1)                                                                # sharp clicks need a close look
        self.measure("Table length", 1.0, (950, 197), (950, 848))
        self.measure("Table width", .70, (652, 600), (1108, 600))
        page.mouse.move(880, 482)
        zoom(1)
        self.shot("1-measure")
        self.measure("Sofa length", 1.7, (668, 372), (668, 689))
        self.shot("2-measured")
        self.report["measured"] = page.locator(".measure-steps").inner_text()
        self.button("Next: make it solid").click()
        self.button("Generate collision shapes").last.click()
        self.button("Next: save your room").wait_for()
        self.shot("3-shapes")
        self.button("Next: save your room").click()
        page.get_by_label("I’ve reviewed the collision shapes").check()
        self.button("Save to my rooms").click()
        page.get_by_role("heading", name="Your room is saved").wait_for()
        self.shot("4-saved")
        ident = page.url.split("room=")[1]
        self.report["room"] = self.api("/api/training/rooms/" + ident)[1]["calibration"]
        return ident

    def discover(self, ident, name, solid=True):
        page = self.page
        page.goto(f"{self.url}/?view=discover&room={ident}")
        page.locator(".discover-own + .notice").wait_for(timeout=60000)
        if page.locator(".discover-stage canvas[data-room=ready]").count() == 0 and page.locator(".stage-message").count():
            self.shot(name)
            return None
        canvas = page.locator(".discover-stage canvas[data-room=ready]")
        canvas.wait_for(timeout=60000)
        page.wait_for_timeout(1500)
        self.shot(name)
        if solid:
            before = self.pixels(canvas)
            self.button("Show what is solid").click()
            self.shot(name + "-solid")
            self.report.setdefault("solid", {})[name] = self.all_tinted(ident, before, self.pixels(canvas))
        return json.loads(canvas.get_attribute("data-drawn-sizes"))

    @staticmethod
    def pixels(canvas):
        return np.asarray(Image.open(io.BytesIO(canvas.screenshot())).convert("RGB")).astype(int)

    def all_tinted(self, ident, before, after):
        """Every fixed shape in the physics that is in view must change colour, over at least 90 % of what is seen of it."""
        scene = self.api("/api/training/discovery/examples?room=" + ident)[1]["scene"]
        tall, wide = before.shape[:2]
        changed = np.abs(after - before).max(axis=2) > 5
        west, south, east, north = scene["surface"]
        target = np.array([(west + east) / 2, (south + north) / 2, scene["height"] + .08])
        eye = np.array([target[0] + .75, target[1] - 1.15, scene["height"] + .95])       # the first view in discovery-scene.ts
        ahead = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(ahead, [0, 0, 1.])
        right /= np.linalg.norm(right)
        up, focal = np.cross(right, ahead), tall / 2 / (np.tan(np.pi / 8) / min(1, wide / tall))
        grid, seen = np.linspace(-.45, .45, 9), {}
        for name, position, (w, x, y, z), size, *_ in scene["statics"]:
            turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            points = []
            for axis in range(3):
                for side in (-.5, .5):
                    a, b = np.meshgrid(grid, grid)
                    face = np.insert(np.stack([a.ravel(), b.ravel()], 1), axis, side, axis=1)
                    points.append(face)
            offset = (np.concatenate(points) * size) @ turn.T + position - eye
            depth = offset @ ahead
            offset, depth = offset[depth > .05], depth[depth > .05]
            u, v = wide / 2 + focal * (offset @ right) / depth, tall / 2 - focal * (offset @ up) / depth
            clear = (u > 5) & (u < wide - 5) & (v > 110) & (v < tall - 110)                # keep away from the labels and buttons
            if clear.sum() >= 8:
                seen[name] = round(float(changed[v[clear].astype(int), u[clear].astype(int)].mean()), 3)
        assert seen and min(seen.values()) >= .9, ("Shapes that are solid but not shown", seen)
        return seen

    def swap(self, ident, at, size, category):
        """Replace one thing in the scan with a real model, then confirm its estimates."""
        page = self.page
        page.goto(f"{self.url}/?view=objects&room={ident}")
        self.button("Swap an object").wait_for()
        page.wait_for_timeout(1500)
        self.button("Swap an object").click()
        self.button("Top").click()
        page.wait_for_timeout(1000)
        page.mouse.click(*at)
        for axis, value in zip(("Width", "Depth", "Height"), size):
            page.get_by_label(axis, exact=True).fill(str(value))
        self.shot("6-picked")
        self.button("Or choose from the library yourself").click()
        page.locator("select[aria-label='Asset category']").select_option(category, force=True)
        page.locator(".object-asset").first.click()
        self.button("Replace selected splats").wait_for()
        self.shot("7-fit")
        self.button("Replace selected splats").click()
        self.button("Save changes").click()
        page.get_by_text("To check").first.wait_for()
        page.get_by_text("To check").first.click()
        self.shot("8-estimates")
        page.get_by_label("These look right to me").check()
        self.button("Save changes").click()
        page.get_by_text("Teach a skill in this room").wait_for(timeout=60000)
        self.shot("9-ready")

    def teach(self, direction="to the left"):
        """Ask for a push with a click on the page, wait for the result and watch the replay."""
        page = self.page
        page.get_by_label("Suggested tasks").get_by_role("button").first.click()
        page.locator("button[type=submit][form=discovery-form]").click()
        self.button("Stop run").wait_for()
        self.button("Stop run").wait_for(state="hidden", timeout=240000)
        page.wait_for_timeout(2500)
        self.shot("11-learned")
        return page.locator(".discover-verdict").inner_text()

    def edit(self, ident, axis, metres):
        """The size editor belongs to another change, so the new size goes straight to the worker."""
        record = self.api("/api/training/rooms/" + ident)[1]
        item, before = record["objects"][0], record["objects"][0]["dimensions"][:]
        item["dimensions"][axis] = metres
        status, saved = self.api("/api/training/rooms/" + ident, dict(baseDigest=record["digest"], objects=record["objects"], rest=item["id"]))
        assert status == 200, saved
        after = saved["objects"][0]["dimensions"]
        assert all(after[k] == before[k] for k in range(3) if k != axis) and after[axis] == metres, (before, after)
        status, body = self.api("/api/training/discovery", dict(room=ident, task="Push the mug 10 cm to the left", room_digest=record["digest"]))
        assert status == 409 and body["code"] == "stale_revision", (status, body)
        return dict(before=before, after=after, staleJob=[status, body])

    def reopen(self, ident):
        """The Room builder shows the same measurements and shapes it saved."""
        record, page = self.api("/api/training/rooms/" + ident)[1], self.page
        page.goto(f"{self.url}/?view=builder&room={ident}")
        page.get_by_text(f"{len(record['environment']['colliders'])} shapes").first.wait_for()
        page.get_by_role("button", name="Scale").first.click()
        shown = page.locator(".measure-steps").inner_text()
        self.shot("13-reopened")
        for length in (*record["calibration"]["references"], record["calibration"]["check"]):
            assert length["name"] in shown and f"{length['metres']:.3f} m" in shown, shown
        return shown

    def compare(self, ident, drawn):
        record = self.api("/api/training/rooms/" + ident)[1]
        errors = {o["label"]: max(abs(a - b) for a, b in zip(o["dimensions"], drawn[o["label"]])) for o in record["objects"] if o["label"] in drawn}
        assert errors and max(errors.values()) <= TOLERANCE_M, errors
        return dict(revision=record["revision"], drawn=drawn, errorM=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:5174")
    parser.add_argument("--out", type=Path, default=ROOT / "output/room-browser")
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--room", help="Skip measuring and carry on with this saved room")
    parser.add_argument("--pick", type=float, nargs=2, default=(888, 518), help="Where the yellow candle is on the screen")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal", "--enable-gpu"])
        tour = Tour(browser.new_page(viewport=dict(width=1360, height=860)), args.url, args.out)
        try:
            if args.demo:
                for path in sorted(args.demo.glob("*/result.json")):
                    result = json.loads(path.read_text())
                    drawn = tour.discover(result["id"], f"demo-{result['room']}")
                    tour.report[result["room"]] = tour.compare(result["id"], drawn)
                    status, body = tour.api("/api/training/discovery", dict(room=result["id"], task="Push the thing", room_digest=result["before"]["digest"]))
                    tour.report[result["room"]]["staleJob"] = [status, body]
                    assert status == 409 and body["code"] == "stale_revision"
            ident = args.room or tour.build()
            tour.discover(ident, "5-not-ready", solid=False)
            tour.swap(ident, args.pick, (.10, .10, .10), "mug")
            tour.report["own room"] = tour.compare(ident, tour.discover(ident, "10-ready"))
            tour.report["verdict"] = tour.teach()
            tour.report["edit"] = tour.edit(ident, 1, .11)
            tour.report["own room after"] = tour.compare(ident, tour.discover(ident, "12-edited"))
            tour.report["reopened"] = tour.reopen(ident)
        finally:
            tour.report["pageErrors"] = tour.errors
            (args.out / "result.json").write_text(json.dumps(tour.report, indent=1))
            print(json.dumps(tour.report, indent=1))
            tour.page.screenshot(path=str(args.out / "last.png"))
            browser.close()
        assert not tour.errors, tour.errors


if __name__ == "__main__":
    main()
