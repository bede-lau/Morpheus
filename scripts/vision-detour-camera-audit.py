"""Measure which parts of native sidesteps the live browser lenses can observe."""

import argparse
import base64
import json
import math
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.detour_vision import CELL, assess_increment, assess_volume, registered_views, support_tiles, swept_cells
from pipeline.training.vision import MAX_AGE, camera_rays, decode_depth, layout


def candidate_volumes(probe, robot, anchor, yaw, plan, seeds, padding, sample_padding, plane):
    room = probe["ProbeRoom"](robot, open_floor=True)
    world = probe["World"](robot, "bowl", room=room)
    movements, near, new, footprints = [], [], [], []
    for seed in seeds:
        points = probe["waypoints"](plan["offset"], plan["entry"])
        trial, bounds = probe["route"](world, points, mode="sidestep", seed=seed,
                                      capture_bounds=True, start=anchor, yaw=yaw)
        if trial["error"] is not None:
            raise ValueError(f"Unable to reproduce the sidestep from the held pose: {trial['error']}")
        registered = probe["registered_sweep"](room, bounds, plane)
        movements.append(swept_cells(registered, plane, padding))
        first = swept_cells(registered[:26], plane, padding)
        near.append(first)
        footprints.append(support_tiles(registered[:26],plane,sample_padding))
        start_cells = set(map(tuple, swept_cells(registered[:1], plane, padding)))
        new.append(np.asarray([cell for cell in first if tuple(cell) not in start_cells], dtype=int).reshape(-1, 3))
    return {name: np.unique(np.vstack(frames), axis=0)
            for name, frames in (("complete", movements), ("firstHalfSecond", near), ("newlyEntered", new),
                                 ("floorSupport", footprints))}


def decode(frame):
    packet = frame["packet"]
    image = decode_depth(base64.b64decode(packet["depthMm"], validate=True))
    if "sideDepthMm" not in packet:
        return [(frame["pose"],image)]
    sides = [decode_depth(base64.b64decode(raw, validate=True)) for raw in packet["sideDepthMm"]]
    return registered_views(frame["pose"], image, sides)


def bottle_returns(frame, plane, location):
    counts = []
    x, y = location
    for pose, depth in decode(frame):
        rows, columns = np.nonzero((depth >= 100) & (depth <= 5000))
        eye, rays = camera_rays(pose, rows, columns)
        points = eye+rays*(depth[rows, columns, None]*.001)
        height = points[:, 2]-points[:, :2]@plane[:2]-plane[2]
        near = ((np.abs(points[:, 0]-x)<.105) & (np.abs(points[:, 1]-y)<.105) & (height > .09) & (height < .36))
        counts.append(int(np.count_nonzero(near)))
    return max(counts)


def facts_for(assessed, cells, frame):
    facts = assessed.counts()
    unknown = ~(assessed.free | assessed.occupied)
    facts["unseenNearEye"] = int(np.count_nonzero(unknown & ((cells[:, 1]+.5)*CELL < frame["pose"]["eye"][1])))
    if unknown.any():
        facts["unseenBounds"] = np.round(np.stack((cells[unknown].min(axis=0), cells[unknown].max(axis=0)+1))*CELL, 3).tolist()
    return facts


def assess_snapshot(volumes, plane, views, frame):
    status = frame["workerState"]
    # Live captures retain the worker's freshness result. Simulated surveys
    # also carry the known elapsed time of the render burst.
    age = MAX_AGE+1. if status == "stale" else frame.get("age", 0.)
    replayed = status == "replayed"
    started = time.perf_counter()
    pulse = assess_increment(volumes["firstHalfSecond"], volumes["floorSupport"], plane, views, age=age, replayed=replayed)
    findings = dict(increment=dict(state=pulse.state, ms=round(1000*(time.perf_counter()-started),1)),
                    firstHalfSecond=facts_for(pulse.volume, volumes["firstHalfSecond"], frame),
                    floorSupport=facts_for(pulse.floor, volumes["floorSupport"], frame))
    for name in ("complete", "newlyEntered"):
        started = time.perf_counter()
        cells = volumes[name]
        result = assess_volume(cells, plane, views, age=age, replayed=replayed)
        findings[name] = facts_for(result, cells, frame)
        findings[name]["ms"] = round(1000*(time.perf_counter()-started),1)
    return findings


def static_coverage(volumes, plane, survey):
    results = {}
    for label, captures in survey.items():
        results[label] = {}
        groups = [("forward", captures[:1]), ("forwardAndRear", captures[:2]), ("sevenDirections", captures[:7])]
        if len(captures) > 7:
            groups.append(("expanded", captures[:12]))
        if len(captures) > 12:
            groups.append(("diagnosticMounts", captures))
        for name, selected in groups:
            views = [view for frame in selected for view in decode(frame)]
            current = dict(pose=selected[0]["pose"], workerState="static", age=selected[-1]["capturedMs"]*.001)
            findings = assess_snapshot(volumes, plane, views, current)
            results[label][name] = dict(spanMs=round(selected[-1]["capturedMs"], 1), **findings)
    return results


def audit(source, preflight, virtual, robots):
    plan = json.loads(preflight.read_text())
    kitchen = layout()
    if plan["mapRevision"] != kitchen["revision"]:
        raise ValueError("The measured plan and camera survey need the same registered kitchen.")
    probe = runpy.run_path(str(Path(__file__).with_name("vision-detour-probe.py")))
    plane = kitchen["plane"]
    reports = []
    for robot in robots:
        path = source/(robot+".sensors")
        frames = json.loads(path.read_text())
        reference = frames["clear"][0]
        survey = json.loads((virtual/(robot+".json")).read_text()) if virtual else None
        if survey and (survey["mapRevision"] != kitchen["revision"] or survey["robotXY"] != reference["robotXY"]):
            raise ValueError("The additional survey needs the same registered kitchen and held pose.")
        yaw = math.atan2(-reference["pose"]["look"][0], reference["pose"]["look"][1])
        locations = {"right": (2.18, 1.05), "left": (1.86, 1.05)}
        movement = {label: [bottle_returns(frame, plane, locations[label]) for frame in frames[label]]
                    for label in locations}
        for label, location in locations.items():
            if max(movement[label], default=0) < 10 or max(bottle_returns(frame, plane, location) for frame in frames["clear"]) > 5:
                raise ValueError(f"The registered range snapshots did not verify the {robot} bottle intervention on the {label}.")
        plans = [scene for scene in plan["scenes"] if scene["robot"] == robot and scene["layout"] in ("left", "right")]
        for candidate in plans:
            chosen = candidate["selected"]
            if chosen is None:
                continue
            volumes = candidate_volumes(probe, robot, reference["robotXY"], yaw, chosen,
                                        plan["calibrationSeeds"], plan["padding"]+plan["required"], plan["padding"], plane)
            snapshots = {}
            for label, sequence in frames.items():
                snapshots[label] = []
                for frame in sequence:
                    views = decode(frame)
                    findings = assess_snapshot(volumes, plane, views, frame)
                    snapshots[label].append(dict(sequence=frame["sensorSequence"], workerState=frame["workerState"], **findings))
            reports.append(dict(robot=robot, anchor=reference["robotXY"], offset=chosen["offset"],
                                plannedForBottle=candidate["layout"], movedBottleReturns=movement, snapshots=snapshots))
            if survey:
                reports[-1]["virtual"] = static_coverage(volumes, plane, survey["staticSurvey"])
    if not reports:
        raise ValueError("Capture at least one registered browser survey before auditing a sidestep.")
    return dict(mapRevision=kitchen["revision"], measuredCell=CELL, reports=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(".morpheus/training/browser/vision/detour-camera-survey-final"))
    parser.add_argument("--preflight", type=Path, default=Path(".morpheus/training/detour/preflight.json"))
    parser.add_argument("--virtual", type=Path)
    parser.add_argument("--robots", nargs="+", choices=("g1", "go2"), default=["g1", "go2"])
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/detour/camera-coverage.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = audit(args.source, args.preflight, args.virtual, args.robots)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    for item in report["reports"]:
        label = item["plannedForBottle"]
        clean = item["snapshots"]["clear"][0]
        obstacle = item["snapshots"]["left" if label == "right" else "right"][0]
        print(item["robot"], "bottle", label, "offset", item["offset"],
              "clear scene", clean["complete"], "new cells", clean["newlyEntered"],
              "obstacle on the chosen side", obstacle["complete"]["occupied"])
        if "virtual" in item:
            for kind, summary in item["virtual"]["clear"].items():
                print(" ", kind, "new cells", summary["newlyEntered"], "floor", summary["floorSupport"],
                      "increment", summary["increment"], "survey duration", summary["spanMs"], "ms")
