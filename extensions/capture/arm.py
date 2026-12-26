"""Build a grasp in the reviewed scan frame. Only the proposed mount is synthetic."""

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

PICK = np.array([0.213, 0.018])
DROP = np.array([0.1, 0.115])
PIVOT = np.array([0.0388353, -0.000099])
EXAMPLE = "Pick it up and place it in the bowl."


def rot(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def angle(vec):
    return math.atan2(vec[1], vec[0])


def plan(scene, target, bowl, instruction, mass):
    if not scene["source"].get("reviewed") or not scene["source"].get("scaleConfirmed"):
        raise ValueError("Measure and compile the desk first.")
    if not scene["source"].get("desk"):
        raise ValueError("Reimport the scan in Desk mode first.")
    items = {o["id"]: o for o in scene["objects"][1:] if o.get("enabled", True)}
    if target not in items or target == bowl or (bowl and bowl not in items):
        raise ValueError("Select separate, enabled pickup and bowl objects.")
    obj = items[target]
    label = re.escape(obj["label"].lower().rstrip("?"))
    if not isinstance(instruction, str) or len(instruction) > 500:
        raise ValueError("Enter a short pick and place instruction.")
    text = " ".join(instruction.lower().split()).rstrip(".!?")
    if not re.fullmatch(
        rf"(?:please )?(?:pick(?: up)?|grab|lift) (?:the |a )?(?:selected )?(?:it|this|object|item|block|cube|{label})(?: up)?,? (?:and |then |and then )?(?:place|put|drop) (?:it )?(?:in|into|inside) (?:a |the )?(?:blue )?bowl",
        text,
    ):
        raise ValueError("Choose the object, then try “Pick it up and place it in the bowl.”")
    if type(mass) not in (float, int) or not 5 <= mass <= 120:
        raise ValueError("Enter object mass between 5 and 120 grams.")
    size = np.array(obj["size"])
    if np.any(size < 0.015) or max(size[:2]) > 0.05 or size[2] > 0.064:
        raise ValueError(
            "Choose a small rigid object, 15–50 mm across and 15–64 mm tall. Check measurements."
        )
    if abs(obj["position"][2] - size[2] / 2) > 0.006:
        raise ValueError("The pickup must rest on the desktop. Check its centre height.")
    xy = np.array(obj["position"][:2])
    half = np.array(scene["objects"][0]["size"][:2]) / 2
    if np.any(abs(xy) + size[:2] / 2 > half):
        raise ValueError("Pickup lies outside the measured desk.")
    radius, height = 0.061, 0.042
    # Intersect two reach circles to keep the learned grasp and carry primitives
    # near their nominal radii. Select the elbow branch with positive local Y.
    if bowl:
        b = items[bowl]
        goal = np.array(b["position"][:2])
        radius = min(b["size"][:2]) / 2
        height = b["size"][2]
        if (
            abs(b["position"][2] - height / 2) > 0.008
            or not 0.035 <= radius <= 0.10
            or not 0.018 <= height <= 0.072
        ):
            raise ValueError("Choose a bowl on the desk, 70–200 mm across and 18–72 mm tall.")
        if np.linalg.norm(size[:2]) / 2 + 0.009 >= radius:
            raise ValueError("The selected item may not fit through the opening.")
        delta = goal - xy
        d = np.linalg.norm(delta)
        r, t = np.linalg.norm(PICK - PIVOT), np.linalg.norm(DROP - PIVOT)
        if not max(0.095, radius + np.linalg.norm(size[:2]) / 2 + 0.01) <= d <= 0.255:
            raise ValueError(
                "Place the bowl 10–25 cm from the pickup, with a clear gap, or use the virtual bowl."
            )
        sweep = math.acos((r * r + t * t - d * d) / (2 * r * t))
        local_goal = PIVOT + rot(angle(PICK - PIVOT) + sweep) @ np.array([t, 0])
        angles = [angle(delta) - angle(local_goal - PICK)]
    else:
        local_goal = DROP
        # A nearby scan component can block all four cardinal mounts. Sweep
        # around the pickup without relaxing any clearance tests.
        angles = [math.radians(a) for a in range(0, 360, 5)]
    for yaw in angles:
        origin = xy - rot(yaw) @ PICK
        goal = origin + rot(yaw) @ local_goal
        if np.any(abs(origin) + 0.055 > half) or np.any(abs(goal) + radius > half):
            continue
        obstacles = []
        for key, other in items.items():
            if key in (target, bowl):
                continue
            pos = np.array(other["position"])
            bounds = np.array(other["size"])

            def gap(pt, pos=pos, bounds=bounds):
                return np.linalg.norm(np.maximum(0, abs(pt - pos[:2]) - bounds[:2] / 2))

            if (
                gap(origin) < 0.064
                or gap(goal) < radius + 0.004
                or gap(xy) < np.linalg.norm(size[:2]) / 2
            ):
                break
            if gap(origin) < 0.55:
                obstacles.append(
                    {
                        "id": key,
                        "size": bounds.tolist(),
                        "position": [*(rot(-yaw) @ (pos[:2] - origin)), pos[2]],
                    }
                )
        else:
            return {
                "target": target,
                "bowl": bowl,
                "instruction": instruction,
                "label": obj["label"],
                "size": size.tolist(),
                "mass": mass,
                "origin": origin.tolist(),
                "yaw": yaw,
                "goal": local_goal.tolist(),
                "radius": radius,
                "height": height,
                "obstacles": obstacles,
                "desk": (half * 2).tolist(),
                "position": obj["position"],
                "revision": scene["revision"],
            }
    raise ValueError(
        "No clear mount on the scanned desk. Check nearby boxes and leave 25 cm of working space."
    )


def make_table(config):
    import mujoco as mj

    from pipeline.training.so101 import HIGH, Table

    def nums(values):
        return " ".join(map(str, values))

    def configure(world):
        geom = world.find(".//geom[@name='cube']")
        geom.set("size", nums(np.array(config["size"]) / 2))
        geom.set("mass", str(config["mass"] / 1000))
        yaw = -config["yaw"]
        q = nums([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        floor = world.find("geom[@name='table']")
        floor.attrib.update(
            type="box",
            size=nums([*(np.array(config["desk"]) / 2), 0.02]),
            pos=nums([*(-rot(yaw) @ config["origin"]), -0.02]),
            quat=q,
        )
        for o in config["obstacles"]:
            ET.SubElement(
                world,
                "geom",
                name="desk_" + o["id"],
                type="box",
                size=nums(np.array(o["size"]) / 2),
                pos=nums(o["position"]),
                quat=q,
            )
        r, h = config["radius"], config["height"]
        body = world.find("body[@name='bowl']")
        body.find("geom[@name='bottom']").set("size", nums([r, 0.003]))
        for i, wall in enumerate(body.findall("geom")[1:]):
            a = math.tau * i / 24
            wall.set("size", nums([0.003, (r - 0.003) * math.tan(math.pi / 24) + 0.0005, h / 2]))
            wall.set("pos", nums([(r - 0.003) * math.cos(a), (r - 0.003) * math.sin(a), h / 2]))

    class Desk(Table):
        def __init__(self):
            super().__init__(configure=configure)
            self.half = np.array(config["size"]) / 2
            self.obstacles = {
                i for i in range(self.m.ngeom) if self.m.geom(i).name.startswith("desk_")
            }
            self.drop = -0.95 - (angle(np.array(config["goal"]) - PIVOT) - angle(DROP - PIVOT))

        def reset(self, seed, capture=False):
            rng = np.random.default_rng(seed)
            d = self.d
            mj.mj_resetData(self.m, d)
            d.qpos[:6] = d.ctrl[:] = HIGH
            # The displayed probe uses the exact reviewed placement.
            sigma = 0 if seed == 100000 else 0.002
            a = -config["yaw"] + rng.normal(0, 3 * sigma)
            d.qpos[6:] = [
                *(PICK + rng.normal(0, sigma, 2)),
                self.half[2],
                math.cos(a / 2),
                0,
                0,
                math.sin(a / 2),
            ]
            d.mocap_pos[0, :2] = np.array(config["goal"]) + rng.normal(0, 1.5 * sigma, 2)
            self.m.geom_friction[self.cube, 0] = 1 if not sigma else rng.uniform(0.8, 1.2)
            mj.mj_forward(self.m, d)
            self.seed, self.capture, self.frames = seed, capture, []
            self.lifted = self.grasped = self.collision = False
            self.peak = self.held = self.settled = self.stage = 0
            self.record()
            return self.observe(0)

        def observe(self, phase):
            obs = super().observe(phase)
            obs[5] = (self.d.mocap_pos[0, 0] - config["goal"][0]) / 0.01
            obs[6] = (self.d.qpos[8] - self.half[2]) / 0.05
            return obs

        def move(self, stage, target, ticks):
            if stage >= 3:
                target = target.copy()
                target[0] += self.drop + 0.95
            super().move(stage, target, ticks)

        def record(self):
            super().record()
            if self.obstacles and any(
                a in self.obstacles or b in self.obstacles for a, b in self.d.contact.geom
            ):
                self.collision = True

        def stable(self, z, touching, others):
            d = self.d
            # Project all corners of the rotating box into the bowl plane.
            orientation = d.geom_xmat[self.cube].reshape(3, 3)
            corners = SIGNS * self.half @ orientation.T
            radial = np.linalg.norm(corners[:, :2] + d.qpos[6:8] - d.mocap_pos[0, :2], axis=1)
            return (
                self.bottom in others
                and not touching
                and radial.max() < config["radius"] - 0.006
                and abs(z + corners[:, 2].min() - 0.006) < 0.003
                and np.linalg.norm(d.qvel[6:9]) < 0.025
                and np.linalg.norm(d.qvel[9:]) < 0.45
            )

        def result(self):
            return {**super().result(), "collision": self.collision}

        @property
        def success(self):
            return super().success and not self.collision

    return Desk()


SIGNS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
