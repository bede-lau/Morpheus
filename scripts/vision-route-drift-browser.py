"""Exercise shared depth errors on the kitchen's live forward route."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

import numpy as np
from playwright.sync_api import sync_playwright
from trimesh.creation import box

from vision_fixtures import choose_menu_option, shade_floor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import SIDE_OFFSETS, camera_rays, decode_depth, layout

LID_XY = np.array([2.14, .70])


def checkpoint(row):
    return tuple(row[key] for key in ("robotXY", "seconds", "goalY", "replans"))


def lid_rays(depth, pose, floor, valid, *, low=.015):
    rows, cols = np.nonzero(valid)
    eye, rays = camera_rays(pose, rows, cols)
    points = eye + rays * depth[rows, cols, None] * .001
    height = points[:, 2] - points[:, :2] @ floor[:2] - floor[2]
    near = (np.abs(points[:, :2] - LID_XY) < [.20, .15]).all(axis=1)
    selected = near & (height > low) & (height < .075)
    mask = np.zeros_like(valid)
    mask[rows[selected], cols[selected]] = True
    return mask


def reference_view(browser, url):
    page = browser.new_page(viewport={"width": 520, "height": 520})
    stub = url + "/__morpheus_depth_reference"
    page.route(stub, lambda route: route.fulfill(content_type="text/html", body="<!doctype html><div id='camera'></div>"))
    try:
        page.goto(stub)
        response = page.request.get(url + "/api/training/vision/room")
        assert response.ok
        page.evaluate("""async map => {
          const {createView} = await import('/src/vision-scene.ts');
          const host = document.querySelector('#camera');
          let error;
          const camera = createView(host, map, message => { error = message; });
          camera.place(1.90, false);
          await camera.prop('Avocado');
          for (let i = 0; i < 600 && !host.querySelector('canvas[data-kitchen="ready"]'); i++) {
            if (error) throw Error(error);
            await new Promise(resolve => requestAnimationFrame(resolve));
          }
          window.referenceDepth = ({pose, offsets}) => {
            camera.pose(pose);
            const frame = camera.capture(offsets);
            if (!frame) throw Error(error ?? 'Reference depth unavailable');
            return [frame.depthMm, ...frame.sideDepthMm];
          };
        }""", response.json())
        return page
    except Exception:
        page.close()
        raise


def verify(browser, url, robot, scenario, lid, output, *, obstacle_patch=False, floor_echo=False, colored_shadow=False):
    page = browser.new_page(viewport={"width": 1100, "height": 850})
    page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
    replies, errors = [], []
    issued, saved = {}, {}
    bias = 0
    recovery_packet = None
    copied_confirmation = False
    starts_held = scenario in ("startup", "side")
    localized = obstacle_patch or floor_echo
    floor = np.asarray(layout()["plane"]) if localized else None
    reference = None
    rendered = {}

    def forward(route, packet, evidence=None):
        response = route.fetch(post_data=json.dumps(packet))
        try:
            row = None
            if response.ok:
                row = response.json()
                # A fast frame loop can request its next ticket before a
                # Playwright response listener has recorded the pose.
                issued[row.pop("ticket")] = row
                row.update(evidence or {})
                replies.append(row)
            else:
                errors.append(response.status)
            route.fulfill(response=response)
            return row
        finally:
            response.dispose()

    def control(route):
        forward(route, route.request.post_data_json)

    def inject(route):
        nonlocal recovery_packet, copied_confirmation
        packet = route.request.post_data_json
        before = issued[packet["ticket"]]
        if colored_shadow:
            delta = .06*np.sin(.11*before["seq"])
            packet["jpeg"] = shade_floor(packet["jpeg"],before["pose"],floor,0.,"shadow",delta,.47,.59)
            if "sideJpeg" in packet:
                packet["sideJpeg"] = shade_floor(packet["sideJpeg"],before["pose"],floor,
                                                 before["colorOffset"],"shadow",delta,.47,.59)
        if not bias:
            test_replay = scenario == "side" and bool(saved) and not copied_confirmation
            if test_replay and recovery_packet and before["state"] == "confirming":
                previous, fov = recovery_packet
                assert before["pose"]["fov"] != fov and previous.keys() == packet.keys()
                copied_confirmation = True
                forward(route, dict(previous, ticket=packet["ticket"]),
                        dict(copiedConfirmation=True, before=checkpoint(before)))
                return
            reply = forward(route, packet)
            if test_replay and reply and reply["state"] == "confirming":
                recovery_packet = packet, before["pose"]["fov"]
            return
        eye_depths = [packet["depthMm"], *packet["sideDepthMm"]]
        ranges = [decode_depth(base64.b64decode(value)) for value in eye_depths]
        affected = (2,) if scenario == "side" else tuple(range(len(ranges)))
        masks, occupied = {}, {}
        pose = before["pose"]
        for eye in affected:
            depth = ranges[eye]
            valid = (depth >= 100) & (depth <= 5000)
            if floor is not None:
                offset = (0., *SIDE_OFFSETS)[eye]
                shifted = dict(pose, eye=np.asarray(pose["eye"]) + offset * np.asarray(pose["right"]))
                if floor_echo:
                    occupied[eye] = lid_rays(depth, shifted, floor, valid, low=-.02)
                valid = lid_rays(depth, shifted, floor, valid)
            masks[eye] = valid
        counts = {eye: int(mask.sum()) for eye, mask in masks.items()}
        if localized and sum(n >= 50 for n in counts.values()) < 2:
            # A few floor rays pass the height filter. Wait until the lid
            # reaches the renderer before injecting the localized fault.
            return forward(route, packet)
        clean, remaining = None, None
        if floor_echo:
            key = json.dumps(pose)
            if key not in rendered:
                clean = reference.evaluate("args => window.referenceDepth(args)", dict(pose=pose, offsets=SIDE_OFFSETS))
                rendered[key] = [decode_depth(base64.b64decode(x)) for x in clean]
            clean = rendered[key]
            masks = {eye: mask & (clean[eye] >= 100) & (clean[eye] <= 5000)
                     & (clean[eye].astype(np.int32) > ranges[eye] + 1) for eye, mask in occupied.items()}
            counts = {eye: int(mask.sum()) for eye, mask in masks.items()}
            assert min(counts.values()) >= 100, counts
            remaining = [int(np.count_nonzero((b.astype(np.int32) - a > 2) & ~masks[eye]))
                         for eye, (a, b) in enumerate(zip(ranges, clean, strict=True))]
            assert not any(remaining), ("unmatched reference pose or prop placement", remaining)
        for eye, mask in masks.items():
            depth = ranges[eye]
            replacement = clean[eye] if floor_echo else np.minimum(depth.astype(np.int32) + bias, 5000)
            changed = np.where(mask, replacement, depth)
            eye_depths[eye] = base64.b64encode(changed.astype("<u2").tobytes()).decode()
        packet["depthMm"], packet["sideDepthMm"] = eye_depths[0], eye_depths[1:]
        sample = str(before["seq"])
        if len(saved) < (60 if floor_echo else 12):
            saved[sample] = np.stack(ranges)
            if floor_echo:
                saved[sample + "-reference"] = np.stack(clean)
                saved[sample + "-masks"] = np.stack(list(masks.values()))
                for name in ("jpeg", "sideJpeg"):
                    if name in packet:
                        saved[sample + "-" + name] = np.frombuffer(base64.b64decode(packet[name]), np.uint8)
        evidence = dict(biasMm=None if floor_echo else bias, cameras=affected, before=checkpoint(before),
                        capturePose=before["pose"], rangeSample=sample, rangePixels=counts)
        if floor_echo:
            evidence["differentBeyondLid"] = remaining
        forward(route, packet, evidence)

    def wait(condition, description, *, review=False):
        limit = time.monotonic() + 35
        reviewed = None
        while time.monotonic() < limit:
            page.wait_for_timeout(40)
            assert not errors, errors
            if not replies:
                continue
            row = replies[-1]
            if condition(row):
                return row
            if row["state"] in ("passed", "fault", "failed"):
                break
            if review and row["state"] == "review" and row["seq"] != reviewed:
                reviewed = row["seq"]
                page.get_by_role("button", name="Review object", exact=True).click()
                page.get_by_role("button", name="Confirm original", exact=True).click()
        raise AssertionError((robot, scenario, description, [(r["seq"], r["state"], checkpoint(r)) for r in replies[-6:]]))

    def slider(control, value):
        page.locator("#" + control).evaluate("""(el,v)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""", value)

    page.on("pageerror", lambda error: errors.append(str(error)))
    page.route("**/vision/start", control)
    page.route("**/vision/resolve", control)
    page.route("**/vision/frame", inject)
    try:
        if floor_echo:
            reference = reference_view(browser, url)
        page.goto(url + "/?view=vision", wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        choose_menu_option(page, "#vision-robot", robot)
        if scenario != "side":
            page.get_by_label("Import a second GLB", exact=True).set_input_files(lid)
            page.get_by_role("button", name="Move into the path", exact=True).click()
            slider("crossing", .12)
            slider("second-position", .70)
            if not starts_held:
                choose_menu_option(page, "#distractor", "")
        slider("move", 1.25 if scenario == "extension" else 1.90)
        fault = 50 if robot == "g1" else 120
        if starts_held:
            bias = fault
        page.get_by_role("button", name="Start tracking", exact=True).click()
        if not starts_held:
            wait(lambda r: r["state"] == "tracking" and r["seconds"] >= .10, "start walking")
            bias = fault
            if localized and scenario == "extension":
                # Give the renderer both changes before it takes the next frame.
                page.evaluate("""() => {
                  const prop = document.querySelector('#distractor');
                  prop.value = 'local-second';
                  prop.dispatchEvent(new Event('change', {bubbles:true}));
                  const target = document.querySelector('#move');
                  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(target,'1.90');
                  target.dispatchEvent(new Event('input', {bubbles:true}));
                }""")
            else:
                choose_menu_option(page, "#distractor", "local-second")
                if scenario == "extension":
                    slider("move", 1.90)

        def fresh_fault(row):
            return "biasMm" in row and (not floor_echo or row["state"] not in ("stale","replayed"))

        wait(lambda _: sum(map(fresh_fault,replies)) >= 10, "sample ten fresh fault packets")
        biased = [r for r in replies if "biasMm" in r]
        assert all(checkpoint(r) == r["before"] for r in biased), [(r["seq"], checkpoint(r), r["before"]) for r in biased]
        assert all(checkpoint(r) == checkpoint(biased[0]) for r in biased), biased
        if starts_held:
            assert biased[0]["seconds"] == 0 and biased[0]["goalY"] is None
        if floor_echo:
            reasons = [r.get("routeLimit") or "" for r in biased if fresh_fault(r)]
            assert not any("A raised surface" in message for message in reasons), reasons
            if scenario=="startup":
                assert any("change on the scanned floor" in message for message in reasons), reasons
        elif obstacle_patch:
            assert any("A raised surface" in (r.get("routeLimit") or "") for r in biased), biased
        elif starts_held:
            assert any("Depth readings fall below" in (r.get("routeLimit") or "") for r in biased), biased

        bias = 0
        if scenario != "side":
            def clean_with_lid():
                return [r for r in replies if r["seq"] > biased[-1]["seq"] and "biasMm" not in r]

            wait(lambda _: len(clean_with_lid()) >= 5, "hold after clean ranges return with the lid still present")
            assert all(checkpoint(r) == checkpoint(biased[0]) for r in clean_with_lid()), clean_with_lid()
            choose_menu_option(page, "#distractor", "")
        final = wait(lambda r: r["state"] == "passed", "verified stop after fresh ranges return", review=True)
        if scenario == "side":
            replay = next(r for r in replies if r.get("copiedConfirmation"))
            assert replay["state"] == "replayed" and checkpoint(replay) == replay["before"], replay
        assert final["replans"] == int(scenario == "extension"), final
        assert abs(final["robotXY"][1] + final["standoff"] - 1.90) <= .12, final
        if colored_shadow:
            assert any(r["shadowVerified"] and r["state"]=="tracking" for r in replies), final
        print(robot, scenario, "held", len(biased), "frames and completed", flush=True)
    finally:
        page.unroute_all(behavior="wait")
        output.with_suffix(".json").write_text(json.dumps(replies, indent=2))
        if saved:
            np.savez_compressed(output.with_suffix(".npz"), **saved)
        page.close()
        if reference is not None:
            reference.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--lid", type=Path, help="Override the generated 36 × 5 × 22 cm Y-up lid")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/vision/route-drift"))
    parser.add_argument("--robots", nargs="+", choices=("g1", "go2"), default=["g1", "go2"])
    parser.add_argument("--cases", nargs="+", choices=("startup", "extension", "intrusion", "side"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--obstacle-patch", action="store_true", help="Bias only depth rays that hit the lid")
    modes.add_argument("--floor-echo", action="store_true", help="Substitute matched clear depth at the lid pixels")
    parser.add_argument("--colored-shadow", action="store_true", help="Keep a moving warm shadow during the floor echo test")
    args = parser.parse_args()
    cases = args.cases or (["startup", "intrusion"] if args.floor_echo else ["startup", "extension", "intrusion"] if args.obstacle_patch
                          else ["startup", "extension", "intrusion", "side"])
    if args.obstacle_patch and "side" in cases:
        parser.error("--obstacle-patch needs a case with a lid")
    if args.floor_echo and any(case not in ("startup", "intrusion") for case in cases):
        parser.error("--floor-echo needs a fixed target placement")
    if args.colored_shadow and not args.floor_echo:
        parser.error("--colored-shadow requires --floor-echo")
    lid = args.lid or dict(name="lid-05.glb", mimeType="model/gltf-binary",
                          buffer=box(extents=(.36,.05,.22)).export(file_type="glb"))
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        for model in args.robots:
            for case in cases:
                verify(browser, args.url, model, case, lid, args.out / f"{model}-{case}",
                       obstacle_patch=args.obstacle_patch, floor_echo=args.floor_echo, colored_shadow=args.colored_shadow)
