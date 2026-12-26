"""Measure swept envelopes and compare detour commands with native kitchen contacts."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.detour_clearance import swept_clearance
from pipeline.training.kitchen import Kitchen, layout
from pipeline.training.physics import DT, World


AISLE_X = 2.02
START = (AISLE_X, .23)
FINISH = (AISLE_X, 1.83)
BOTTLE_Y = 1.05
BOTTLE_RADIUS = .076  # Browser GLB scaled to .36 m height has a .151 m diameter.
SCENES = {"center": (AISLE_X, BOTTLE_Y, BOTTLE_RADIUS),
          "right": (AISLE_X+.16, BOTTLE_Y, BOTTLE_RADIUS),
          "left": (AISLE_X-.16, BOTTLE_Y, BOTTLE_RADIUS),
          "blocked": (AISLE_X+.04, BOTTLE_Y, .43, .16)}


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float
    half_length: float | None = None


class ProbeRoom(Kitchen):
    def __init__(self, robot, *, open_floor=False, obstacle=None):
        super().__init__(robot)
        self.open_floor = open_floor
        self.obstacle = obstacle

    def native(self, point):
        x, y = point
        return np.array([y-self.origin[1], self.origin[0]-x])

    def add_geometry(self, scene):
        if not self.open_floor:
            super().add_geometry(scene)
        if self.obstacle is None:
            return
        prop = self.obstacle
        u, v = self.native((prop.x, prop.y))
        if prop.half_length is None:
            kind, size = "cylinder", f"{prop.radius} .18"
        else:
            kind, size = "box", f"{prop.half_length} {prop.radius} .18"
        ET.SubElement(scene, "geom", name="kitchen_test_obstacle", type=kind,
                      pos=f"{u} {v} .18", size=size, friction=".8")


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading(world):
    return math.atan2(world.d.xmat[1, 3], world.d.xmat[1, 0])


class Measurement:
    """Sample collision model bounds at 50 Hz and name native contact pairs."""

    def __init__(self, world, capture_bounds=False):
        self.world = world
        model = world.m
        identifiers = np.arange(model.ngeom)
        solid = (model.geom_bodyid > 0) & ((model.geom_contype != 0) | (model.geom_conaffinity != 0))
        self.robot_geoms = identifiers[solid]
        self.boxes = model.geom_aabb[solid]
        self.sizes = model.geom_size[solid]
        self.spheres = model.geom_type[solid] == mj.mjtGeom.mjGEOM_SPHERE
        self.cylinders = model.geom_type[solid] == mj.mjtGeom.mjGEOM_CYLINDER
        self.room_geoms = sorted(world.room_geoms)
        self.obstacle = next((idx for idx in self.room_geoms if model.geom(idx).name == "kitchen_test_obstacle"), None)
        self.low = np.full(2, np.inf)
        self.high = np.full(2, -np.inf)
        self.left = self.right = self.max_width = self.max_drift = 0.
        self.wall_clearance = self.prop_clearance = .4
        self.trace = []
        self.bounds = [] if capture_bounds else None
        self.start = world.d.qpos[:2].copy()

    def sample(self, *, log=False, clearance=False):
        world = self.world
        data = world.d
        rotations = data.geom_xmat[self.robot_geoms].reshape(-1, 3, 3)
        centers = data.geom_xpos[self.robot_geoms] + (rotations @ self.boxes[:, :3, None])[:, :, 0]
        extents = (np.abs(rotations) @ self.boxes[:, 3:, None])[:, :, 0]
        extents[self.spheres] = self.sizes[self.spheres, :1]
        axis = np.abs(rotations[self.cylinders, :, 2])
        radius, half_height = self.sizes[self.cylinders, :2].T
        extents[self.cylinders] = radius[:, None]*np.sqrt(np.maximum(1.-axis**2, 0.))+half_height[:, None]*axis
        low, high = centers-extents, centers+extents
        lower, upper = low.min(axis=0)[:2], high.max(axis=0)[:2]
        if self.bounds is not None:
            self.bounds.append(np.stack((low, high), axis=1))
        self.low = np.minimum(self.low, lower)
        self.high = np.maximum(self.high, upper)
        self.left = max(self.left, upper[1]-data.qpos[1])
        self.right = max(self.right, data.qpos[1]-lower[1])
        self.max_width = max(self.max_width, upper[1]-lower[1])
        self.max_drift = max(self.max_drift, float(np.linalg.norm(data.qpos[:2]-self.start)))
        if clearance:
            self.measure_clearance(lower, upper)
        if log:
            self.trace.append([round(float(data.time), 3), *world.room.xy(data.qpos), heading(world)])

    def measure_clearance(self, lower, upper):
        world = self.world
        for index in self.room_geoms:
            geom = world.m.geom(index)
            # Cabinet boxes are axis aligned. The same extents are a
            # conservative planar prefilter for the upright test cylinder.
            half = geom.size[:2] if index != self.obstacle or world.room.obstacle.half_length else np.repeat(geom.size[0], 2)
            if np.any((geom.pos[:2]+half < lower-.4) | (geom.pos[:2]-half > upper+.4)):
                continue
            margin = min(mj.mj_geomDistance(world.m, world.d, int(robot), index, .4, None)
                         for robot in self.robot_geoms)
            if index == self.obstacle:
                self.prop_clearance = min(self.prop_clearance, margin)
            else:
                self.wall_clearance = min(self.wall_clearance, margin)

    def contacts(self):
        world = self.world
        return [world.m.geom(int(index)).name for first, second in world.d.contact.geom
                for index in (first, second) if index in world.room_geoms]

    def report(self):
        return dict(width=float(self.max_width), sweptWidth=float(self.high[1]-self.low[1]),
                    leftOfBase=float(self.left), rightOfBase=float(self.right), drift=self.max_drift,
                    minWallClearance=self.wall_clearance, minObstacleClearance=self.prop_clearance,
                    trace=self.trace)


def reset(world, seed, start=START, yaw=0.):
    rng = np.random.default_rng(seed)
    world.reset(yaw=yaw+rng.uniform(-.065, .065))
    world.d.qpos[:2] = world.room.native(start)+rng.uniform(-.025, .025, size=2)
    world.m.geom("floor").friction[0] = rng.uniform(.75, 1.05)
    mj.mj_forward(world.m, world.d)
    for _ in range(40):
        world.step()


def command(world, target_yaw, position=None, *, substep_observer=None):
    yaw = heading(world)
    turn = float(np.clip(2*wrap(target_yaw-yaw)-.16*world.d.qvel[5], -.68, .68))
    if position is None:
        world.step(turn=turn, substep_observer=substep_observer)
        return
    forward, lateral = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]]) @ (
        position-world.d.qpos[:2])
    bias = .028 if world.robot == "g1" else 0.
    world.step(speed=float(np.clip(1.6*forward, -.18, .26)), turn=turn,
               lateral=float(np.clip(1.8*lateral+bias, -.17, .17)), substep_observer=substep_observer)


def turn_in_place(world, angle, seed):
    reset(world, seed)
    measurement = Measurement(world)
    measurement.sample(log=True)
    desired = wrap(heading(world)+math.radians(angle))
    stable = 0
    error = None
    try:
        for tick in range(350):
            command(world, desired)
            measurement.sample(log=tick % 5 == 0)
            stable = stable+1 if abs(wrap(heading(world)-desired)) < .08 and abs(world.d.qvel[5]) < .18 else 0
            if stable == 20:
                break
        else:
            error = "Heading did not settle within seven seconds."
    except ValueError as exc:
        error = str(exc)
    return dict(robot=world.robot, seed=seed, yawChange=angle, error=error,
                yawError=abs(math.degrees(wrap(heading(world)-desired))), **measurement.report())


def route(world, waypoints, *, mode, seed, capture_bounds=False, start=START, yaw=0.):
    reset(world, seed, start, yaw)
    measurement = Measurement(world, capture_bounds)
    measurement.sample(log=True, clearance=True)
    prior = world.room.native(start)
    error, reached = None, 0
    try:
        for waypoint in waypoints:
            destination = world.room.native(waypoint)
            delta = destination-prior
            yaw = math.atan2(delta[1], delta[0]) if mode == "turn" else 0.
            for tick in range(385):
                command(world, yaw, destination)
                measurement.sample(log=tick % 5 == 0, clearance=tick % 3 == 0)
                if np.linalg.norm(destination-world.d.qpos[:2]) <= .064 and abs(wrap(heading(world)-yaw)) < .16:
                    break
            else:
                raise ValueError("The waypoint did not settle within 7.7 seconds.")
            prior = destination
            reached += 1
        for tick in range(35):
            command(world, 0., prior)
            measurement.sample(log=tick % 5 == 0, clearance=tick % 3 == 0)
        if np.linalg.norm(prior-world.d.qpos[:2]) > .10 or abs(heading(world)) > .16:
            raise ValueError("The robot did not finish upright at the final stop and heading.")
    except ValueError as exc:
        error = str(exc)
    measurement.sample(log=True, clearance=True)
    report = dict(robot=world.robot, mode=mode, seed=seed, reached=reached, error=error,
                  contacts=measurement.contacts(), endpoint=world.room.xy(world.d.qpos),
                  seconds=round(float(world.d.time), 3), **measurement.report())
    return (report, np.asarray(measurement.bounds)) if capture_bounds else report


def waypoints(offset, entry=.68):
    if offset == 0.:
        return [FINISH]
    x = AISLE_X+offset
    return [(x, entry), (x, 1.46), FINISH]


def stationary_geometry(room):
    scene = ET.Element("worldbody")
    room.add_geometry(scene)
    bounds, cylinders = [], []
    for geom in scene.findall("geom"):
        position = np.fromstring(geom.attrib["pos"], sep=" ")
        size = np.fromstring(geom.attrib["size"], sep=" ")
        if geom.attrib["type"] == "cylinder":
            cylinders.append([position[0], position[1], size[0], position[2]-size[1], position[2]+size[1]])
        else:
            bounds.append([position-size, position+size])
    return np.asarray(bounds).reshape(-1, 2, 3), cylinders


def registered_sweep(room, bounds, plane):
    """Translate the locomotion-frame bounds to the sloped kitchen floor."""
    origin_x, origin_y = room.origin
    low, high = bounds[:, :, 0], bounds[:, :, 1]
    result = np.stack((np.stack((origin_x-high[..., 1], origin_y+low[..., 0], low[..., 2]), axis=-1),
                       np.stack((origin_x-low[..., 1], origin_y+high[..., 0], high[..., 2]), axis=-1)), axis=2)
    slope = np.asarray(plane[:2])
    first, last = result[:, :, 0, :2], result[:, :, 1, :2]
    result[:, :, 0, 2] += np.where(slope >= 0, first, last)@slope+plane[2]
    result[:, :, 1, 2] += np.where(slope >= 0, last, first)@slope+plane[2]
    return result


def preflight(seeds, robots, offsets, scenes, entries):
    """Use open-floor calibration trajectories to select a route before native contact tests."""
    calibration_seeds = (42, 43, 44)
    if set(seeds).intersection(calibration_seeds):
        raise ValueError("Use test seeds outside the three calibration seeds.")
    padding, required = .012, .050
    results = []
    for robot in robots:
        open_world = World(robot, "bowl", room=ProbeRoom(robot, open_floor=True))
        trajectories = {}
        paths = [(offset, entry) for offset in offsets for entry in (entries if offset else (.68,))]
        for offset, entry in paths:
            frames = []
            for seed in calibration_seeds:
                report, bounds = route(open_world, waypoints(offset, entry), mode="sidestep", seed=seed, capture_bounds=True)
                if report["error"] is None:
                    frames.append(bounds)
            if len(frames) == len(calibration_seeds):
                trajectories[offset, entry] = frames
        for scene in scenes:
            room = ProbeRoom(robot, obstacle=Obstacle(*SCENES[scene]))
            boxes, cylinders = stationary_geometry(room)
            margins = [dict(offset=path[0], entry=path[1], clearance=min(
                swept_clearance(bounds, boxes, padding, upright_cylinders=cylinders) for bounds in frames))
                       for path, frames in trajectories.items()]
            ranked = sorted(margins, key=lambda candidate: (-candidate["clearance"], abs(candidate["offset"])))
            best = ranked[0] if ranked else None
            chosen = best if best and best["clearance"] >= required else None
            print(robot, scene, "preflight", chosen, "best margin", round(best["clearance"], 3) if best else None, flush=True)
            trials = []
            if chosen is not None:
                world = World(robot, "bowl", room=room)
                points = waypoints(chosen["offset"], chosen["entry"])
                trials = [route(world, points, mode="sidestep", seed=seed) for seed in seeds]
            results.append(dict(robot=robot, layout=scene, selected=chosen, candidates=ranked, trials=trials))
    return dict(mapRevision=layout()["revision"], scaleConfirmed=layout()["scaleConfirmed"], outputInterval=DT,
                mujoco=mj.__version__, calibrationSeeds=calibration_seeds, testSeeds=seeds,
                padding=padding, required=required, scenes=results)


def experiment(seeds, robots, offsets, modes, scenes):
    turns, routes = [], []
    for robot in robots:
        open_world = World(robot, "bowl", room=ProbeRoom(robot, open_floor=True))
        for seed in seeds:
            for angle in (-90, -45, 45, 90):
                turns.append(turn_in_place(open_world, angle, seed))
        for scene in scenes:
            world = World(robot, "bowl", room=ProbeRoom(robot, obstacle=Obstacle(*SCENES[scene])))
            for seed in seeds:
                for offset in offsets:
                    for mode in (("sidestep",) if offset == 0. else modes):
                        result = route(world, waypoints(offset), mode=mode, seed=seed)
                        routes.append(dict(layout=scene, offset=offset, **result))
    return dict(mapRevision=layout()["revision"], scaleConfirmed=layout()["scaleConfirmed"],
                outputInterval=DT, mujoco=mj.__version__, turns=turns, routes=routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--robots", nargs="+", choices=("g1", "go2"), default=["g1", "go2"])
    parser.add_argument("--offsets", nargs="+", type=float)
    parser.add_argument("--modes", nargs="+", choices=("sidestep", "turn"), default=["sidestep", "turn"])
    parser.add_argument("--scenes", nargs="+", choices=tuple(SCENES), default=list(SCENES))
    parser.add_argument("--preflight", action="store_true", help="Select fixed-heading sidesteps before the contact trials")
    parser.add_argument("--entries", nargs="+", type=float, default=[.55, .68])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.preflight:
        seeds = args.seeds or list(range(90, 98))
        offsets = args.offsets or [0., -.23, -.25, -.28, -.30, -.32, -.35, .18, .23, .25, .27, .30, .35]
        report = preflight(seeds, args.robots, offsets, args.scenes, args.entries)
        filename = "preflight.json"
    else:
        seeds = args.seeds or [42, 43, 44, 45]
        report = experiment(seeds, args.robots, args.offsets or [0., -.40, .40], args.modes, args.scenes)
        filename = "measurements.json"
    output = args.out or Path(".morpheus/training/detour")/filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    for robot in (() if args.preflight else args.robots):
        turns = [row for row in report["turns"] if row["robot"] == robot]
        routes = [row for row in report["routes"] if row["robot"] == robot]
        print(robot, "turns", sum(row["error"] is None for row in turns), "/", len(turns),
              "maximum swept width", round(max(row["sweptWidth"] for row in turns), 3),
              "native routes", sum(row["error"] is None for row in routes), "/", len(routes))
