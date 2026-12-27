"""Render the registered static kitchen to prepare the optional floor color map."""
import argparse
import base64
from pathlib import Path
import sys
import tempfile

import numpy as np
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import CameraRun, SIDE_OFFSETS, camera, decode_color, decode_depth, layout
from pipeline.training.vision_floor import (
    FLOOR_COLOR_ROBOTS, FloorWatch, floor_color_key, floor_color_path, scanned_aisle_floor,
)


def walking_poses(robot):
    run = CameraRun(robot, "avocado")
    trial = run.trial
    trial.room.targets[trial.action] = 1.6-trial.room.origin[1]
    trial.replan("floor survey")
    trial.phase = "outbound"
    poses = [run.pose]
    distances = iter(np.arange(.25, 2.01, .25))
    advance = next(distances)
    settled = False
    while trial.status == "running":
        trial.tick()
        pose = camera(trial.room, trial.w.d)
        if not settled and trial.elapsed >= .55:
            poses.append(pose)
            settled = True
        if pose["eye"][1] >= poses[0]["eye"][1]+advance:
            poses.append(pose)
            advance = next(distances, None)
            if advance is None:
                return poses
    raise RuntimeError(f"Could not finish the clear {robot} floor survey. {trial.reason}")


def collect(page, url, watch):
    stub = url + "/__morpheus_floor_color"
    page.route(stub, lambda route: route.fulfill(content_type="text/html", body="<!doctype html><div id='camera'></div>"))
    page.goto(stub)
    response = page.request.get(url + "/api/training/vision/room")
    if not response.ok:
        raise RuntimeError(f"Kitchen room API returned HTTP {response.status}")
    room = response.json()
    if any(room[key] != layout()[key] for key in ("revision", "matrix", "plane", "scan")):
        raise ValueError("The browser is using a different registered kitchen.")
    page.evaluate("""async map => {
      const {createView} = await import('/src/vision-scene.ts');
      const host = document.querySelector('#camera');
      let error;
      const camera = createView(host, map, message => {error = message});
      await camera.prop('Avocado');
      camera.place(0, true);
      for (let i=0; i<600 && !host.querySelector('canvas[data-kitchen="ready"]'); i++) {
        if (error) throw Error(error);
        await new Promise(resolve => requestAnimationFrame(resolve));
      }
      window.sampleFloor = async pose => {
        camera.pose(pose);
        let previous, repeats=0;
        // Let the asynchronous splat renderer settle after each change of
        // eye. Synchronized depth can be ready before RGB sorting catches up.
        for (let i=0; i<60; i++) {
          await new Promise(resolve => requestAnimationFrame(resolve));
          if (error) throw Error(error);
          if (i<7) continue;
          const packet = camera.capture([]);
          if (!packet) continue;
          repeats=packet.jpeg===previous ? repeats+1 : 0;
          if (repeats===2) return packet;
          previous=packet.jpeg;
        }
        throw Error('The registered floor color did not settle');
      };
    }""", room)
    groups, centers, masks = [], [], []
    for robot in FLOOR_COLOR_ROBOTS:
        colors, poses, coverage = [], [], []
        for pose in walking_poses(robot):
            frames = []
            for offset in (0., SIDE_OFFSETS[1]):
                origin = np.asarray(pose["eye"]) + offset*np.asarray(pose["right"])
                shifted = dict(pose, eye=origin.tolist())
                packet = page.evaluate("p => window.sampleFloor(p)", shifted)
                color = decode_color(base64.b64decode(packet["jpeg"]))
                depth = decode_depth(base64.b64decode(packet["depthMm"]))
                frames.append(watch.sample(shifted, np.asarray(color), depth, surveyed=True))
            center,right = frames
            paired = center.visible & right.visible
            if np.count_nonzero(paired) < 200:
                raise RuntimeError(f"Too little of the aisle is visible from {robot} at {pose['eye'][1]:.2f} m.")
            colors.append((center.rgb+right.rgb)*.5)
            coverage.append(paired)
            poses.append(pose["eye"])
        groups.append(colors)
        centers.append(poses)
        masks.append(coverage)
    return np.asarray(centers), np.asarray(groups), np.asarray(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    args = parser.parse_args()
    watch = FloorWatch(layout()["plane"], scan_surface=scanned_aisle_floor())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        eyes, rgb, visible = collect(browser.new_page(viewport={"width": 520, "height": 520}), args.url, watch)
        browser.close()
    path = floor_color_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory)/path.name
        np.savez_compressed(staged, key=floor_color_key(), eyes=eyes, rgb=rgb, visible=visible)
        staged.replace(path)
    print(f"Saved {2*eyes.shape[0]*eyes.shape[1]} static renders and calibrated poses to {path}.")


if __name__ == "__main__":
    main()
