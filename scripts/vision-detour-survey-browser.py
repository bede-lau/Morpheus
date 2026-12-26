"""Render additional calibrated survey views from a held robot pose."""

import argparse
import json
import math
from pathlib import Path

from playwright.sync_api import sync_playwright

from vision_fixtures import camera_packet


SCENES = {'clear': (None,1.05), 'right': (2.18,1.05), 'left': (1.86,1.05),
          'near-right': (2.29,.57), 'near-left': (1.76,.57)}


def orientations(frame, robot, plane, diagnostic_mounts=False):
    front = frame["pose"]
    x, y = frame["robotXY"]
    yaw = math.atan2(-front["look"][0], front["look"][1])
    back_x, back_y = x-.33*math.sin(yaw), y+.33*math.cos(yaw)
    delta_height = .21 if robot == "go2" else 0.
    back_z = front["eye"][2]+delta_height+(back_x-front["eye"][0])*plane[0]+(back_y-front["eye"][1])*plane[1]

    def view(name, turn, pitch, fov=92, eye=front["eye"]):
        angle, tilt = yaw+math.radians(turn), math.radians(pitch)
        look = [-math.sin(angle)*math.cos(tilt), math.cos(angle)*math.cos(tilt), -math.sin(tilt)]
        return dict(name=name, pose=dict(eye=eye, look=look, right=[math.cos(angle), math.sin(angle), 0.], fov=fov))

    rear = [back_x, back_y, back_z]
    poses = [dict(name="forward", pose=front), view("rear", 180, 50, eye=rear),
             view("level", 0, 0), view("left", 90, 25), view("right", -90, 25),
             view("left-floor", 90, 70), view("right-floor", -90, 70),
             view("rear-level", 180, 0, 105, rear), view("rear-floor", 180, 75, 105, rear),
             view("down", 0, 83, 105), view("left-up", 90, -15, 100), view("right-up", -90, -15, 100)]
    if diagnostic_mounts:
        def low_eye(distance):
            px, py = x-distance*math.sin(yaw), y+distance*math.cos(yaw)
            return [px, py, plane[0]*px+plane[1]*py+plane[2]+.18]
        poses.extend((view("ceiling-forward", 0, -78, 100), view("ceiling-side", 90, -78, 100),
                      view("low-forward", 0, 24, 105, low_eye(-.24)),
                      view("low-rear", 180, 24, 105, low_eye(.38))))
    return poses


def survey(browser, robot, frame, url, diagnostic_mounts=False, *, scenes=SCENES,
           view_names=None, mounted=None):
    page = browser.new_page(viewport={"width": 520, "height": 520})
    stub = url+"/__morpheus_survey"
    page.route(stub, lambda route: route.fulfill(content_type="text/html", body="<!doctype html><div id='camera'></div>"))
    try:
        page.goto(stub, wait_until="domcontentloaded")
        room = page.request.get(url+"/api/training/vision/room")
        assert room.ok
        kitchen = room.json()
        views = orientations(frame, robot, kitchen["plane"], diagnostic_mounts) if mounted is None else mounted
        if view_names is not None:
            views = [view for view in views if view["name"] in view_names]
            if len(views) != len(view_names):
                raise ValueError("The sampled orientations need to match the selected camera set.")
        labels = [[label,*SCENES[label]] for label in scenes]
        result = page.evaluate("""async ({map, views, labels, offsets}) => {
          const {createView} = await import('/src/vision-scene.ts');
          const host = document.querySelector('#camera');
          let error;
          const camera = createView(host, map, message => { error = message; });
          await camera.prop('Avocado');
          camera.place(1.90, true);
          const wait = () => new Promise(resolve => requestAnimationFrame(resolve));
          for (let i = 0; i < 600 && !host.querySelector('canvas[data-kitchen="ready"]'); i++) {
            if (error) throw Error(error);
            await wait();
          }
          const output = {};
          for (const [label, x, y] of labels) {
            if (x !== null) await camera.prop('WaterBottle', undefined, 1);
            camera.place(y, x === null, 1, x ?? 2.02);
            camera.pose(views[0].pose);
            if (!camera.capture(offsets)) throw Error(error ?? 'Depth is not ready.');
            const started = performance.now();
            const samples = views.map(({name, pose}) => {
              camera.pose(pose);
              const packet = camera.capture(offsets);
              if (!packet) throw Error(error ?? 'Camera survey was interrupted.');
              return {name, pose, packet, capturedMs: performance.now()-started};
            });
            output[label] = samples;
          }
          camera.dispose();
          return output;
        }""", dict(map=kitchen,views=views,labels=labels,offsets=[-.15,.15] if mounted is None else []))
        for captures in result.values():
            assert len(captures) == len(views)
            for capture in captures:
                packet = capture["packet"]
                assert "ticket" not in packet and camera_packet(dict(ticket="survey", **packet))
        return dict(mapRevision=kitchen["revision"], robotXY=frame["robotXY"], staticSurvey=result)
    finally:
        page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(".morpheus/training/browser/vision/detour-camera-survey-final"))
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/detour/virtual-survey"))
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--robots", nargs="+", choices=("g1", "go2"), default=["g1", "go2"])
    parser.add_argument("--diagnostic-mounts", action="store_true", help="Add simulated upward and low oblique views")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        for robot in args.robots:
            frames = json.loads((args.source/(robot+".sensors")).read_text())
            captured = survey(browser, robot, frames["clear"][0], args.url, args.diagnostic_mounts)
            (args.out/(robot+".json")).write_text(json.dumps(captured))
            print(robot, "survey spans ms", {label: round(frames[-1]["capturedMs"], 1)
                                             for label, frames in captured["staticSurvey"].items()}, flush=True)
        browser.close()
