"""Train the existing Go2 student on a captured approach, then test full dynamics."""

import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage as ndi

STEP = 0.05


def corridor(scene, floor, target=None):
    """Largest straight segment on observed level ground, optionally near a target."""
    if not scene["source"].get("reviewed") or not scene["source"].get("scaleConfirmed"):
        raise ValueError("Measure and review the scene before training.")
    sx, sy = scene["objects"][0]["size"][:2]
    if max(sx, sy) > 25:
        raise ValueError("Crop the scan to one room, at most 25 m per side.")
    edges = [np.arange(-s / 2, s / 2, STEP) for s in (sx, sy)]
    centers = [(v[1:] + v[:-1]) / 2 for v in edges]
    x, y = np.meshgrid(*centers, indexing="ij")
    support = floor * scene["source"]["transform"]["unitsPerSourceUnit"]
    free = np.histogram2d(*support.T, bins=edges)[0] > 0
    free = ndi.binary_closing(free, iterations=2)
    destination = None
    for o in scene["objects"][1:]:
        if not o.get("enabled", True):
            continue
        u, v, z = o["position"]
        w, h, d = o["size"]
        if o["id"] == target:
            destination = o
        if z - d / 2 < 0.65 and z + d / 2 > 0:
            free[(abs(x - u) <= (w + STEP) / 2) & (abs(y - v) <= (h + STEP) / 2)] = False
    if target and not destination:
        raise ValueError("Choose an enabled destination obstacle.")
    clearance = ndi.distance_transform_edt(free) * STEP
    safe = clearance >= 0.43
    best = None
    for axis in (0, 1):
        for k, row in enumerate(safe if axis else safe.T):
            for a, b in zip(*[np.where(np.diff(np.r_[0, row, 0]) == s)[0] for s in (1, -1)]):
                if b - a < 14:
                    continue
                for sign in (-1, 1):
                    for end in range(a + 13, b) if sign == 1 else range(b - 14, a - 1, -1):
                        start = max(a, end - 36) if sign == 1 else min(b - 1, end + 36)
                        i, j = (k, end) if axis else (end, k)
                        stop = np.array([x[i, j], y[i, j]])
                        distance = float(abs(start - end) * STEP)
                        score = distance + 0.2 * clearance[i, j]
                        if destination:
                            delta = (
                                abs(stop - destination["position"][:2])
                                - np.array(destination["size"][:2]) / 2
                            )
                            gap = np.linalg.norm(delta.clip(min=0))
                            if gap > 0.85:
                                continue
                            score -= 3 * gap
                        if best is None or score > best[0]:
                            origin = stop.copy()
                            origin[axis] -= sign * distance
                            best = (
                                score,
                                {
                                    "origin": origin.tolist(),
                                    "stop": stop.tolist(),
                                    "distance": distance,
                                    "yaw": axis * math.pi / 2 + (math.pi if sign < 0 else 0),
                                    "target": target,
                                },
                            )
    if not best:
        raise ValueError(
            "No observed Go2 corridor with 43 cm centre clearance. Check the scale and boxes or rescan more floor."
        )
    return best[1]


class Room:
    arm = False
    table = 0.0

    def __init__(self, scene, route, margin):
        self.scene, self.route, self.margin = scene, route, margin

    def add_geometry(self, world):
        a = self.route["yaw"]
        r = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        for o in self.scene["objects"][1:]:
            if not o.get("enabled", True):
                continue
            u, v, z = o["position"]
            x, y = r @ (np.array([u, v]) - self.route["origin"])
            w, h = abs(r) @ o["size"][:2]
            # The native controller already supplies a floor and checks kitchen_ contacts.
            ET.SubElement(
                world,
                "geom",
                name="kitchen_" + o["id"],
                type="box",
                pos=f"{x} {y} {z}",
                size=f"{w / 2 + self.margin} {h / 2 + self.margin} {o['size'][2] / 2}",
            )


def run(scene, floor, target, out):
    import torch

    from pipeline.training.learning import Program, train
    from pipeline.training.physics import World

    torch.set_num_threads(2)
    route = corridor(scene, floor, target)
    length = route["distance"]
    logs = []
    program = Program(
        length + 0.53,
        0.8,
        0.055,
        48,
        10,
        0.0004,
        {"progress": 5.0, "distance": -0.4, "effort": -0.025, "settled": 0.55},
    )
    actor = train("go2", program, 17, logs.append, lambda: None)
    results, frames = [], []
    for i, (margin, angle, friction, bias, lag) in enumerate(
        [(0, 0, 0.9, 0, 0), (0.02, 0.035, 0.7, 0.015, 1), (0.035, -0.035, 0.6, -0.02, 2)]
    ):
        w = World("go2", "bowl", room=Room(scene, route, margin))
        w.m.geom_friction[w.m.geom("floor").id, 0] = friction
        w.reset(length, yaw=angle)
        held = 0
        pending = [np.zeros(2) for _ in range(lag)]
        reason = "Timed out"
        for step in range(500):
            d = w.d
            delta = [length - d.qpos[0], -d.qpos[1]]
            yaw = math.atan2(d.xmat[1, 3], d.xmat[1, 0])
            with torch.inference_mode():
                observed = [delta[0] + bias, delta[1] - bias * 0.5, yaw]
                pending.append(actor(torch.tensor(observed, dtype=torch.float32)).clamp(-1, 1).numpy())
                action = pending.pop(0)
            if not np.isfinite(action).all():
                raise ValueError("Non-finite policy output.")
            try:
                if step < 40:
                    w.step()
                else:
                    w.step(0.44 * float(action[0]), 0.8 * float(action[1]))
            except ValueError as exc:
                reason = str(exc)
                break
            if i == 0 and step % 2 == 0:
                frames.append(w.frame())
            if abs(d.qpos[1]) > 0.13 or d.qpos[0] < -0.13 or d.qpos[0] > length + 0.13:
                reason = "Left reviewed corridor"
                break
            held = (
                held + 1 if np.linalg.norm(delta) < 0.11 and np.linalg.norm(d.qvel[:2]) < 0.16 else 0
            )
            if held >= 25:
                reason = "Reached and stopped"
                break
        results.append(
            {
                "margin": margin,
                "yaw": angle,
                "friction": friction,
                "poseBias": bias,
                "delayMs": lag * 20,
                "passed": held >= 25,
                "error": float(np.hypot(length - w.d.qpos[0], w.d.qpos[1])),
                "reason": reason,
            }
        )
    torch.save(
        {"actor": actor.state_dict(), "width": 48, "route": route, "revision": scene["revision"]},
        out / "actor.pt",
    )
    return {
        "route": route,
        "trials": results,
        "frames": frames,
        "log": logs,
        "revision": scene["revision"],
        "simulationOnly": True,
        "robot": "go2",
    }
