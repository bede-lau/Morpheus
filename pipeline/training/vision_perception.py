"""Estimate and track landmarks from visible RGB-D samples only."""
from dataclasses import dataclass, replace

import numpy as np


MAX_COAST = 6
# Appearance vocabulary for the unlit RGB camera image.
PALETTE = {
    "red": (224, 41, 38), "green": (36, 189, 59), "blue": (31, 79, 240),
    "cylinder": ((242, 158, 38), (163, 61, 212)),
    "puck": (232, 143, 31), "box": (31, 181, 204),
    "unfamiliar": (59, 122, 191), "handle": (76, 82, 87),
    "door": (176, 115, 64),
}
WORK_VOLUMES = {
    "kitchen": ((.15,-.65,-.25),(1.25,.65,.50)),
    "workshop": ((.15,-.65,-.20),(1.35,.65,.50)),
    "studio": ((.15,-.65,-.50),(1.25,.65,.50)),
    "so101": ((.075,-.42,-.16),(.52,.42,.065)),     # the arm's base frame, from just before its block, below its hand at rest
    "manipulation": ((.13,-.55,-.25),(1.05,.55,.52)),
}


@dataclass(frozen=True)
class Estimate:
    label: str
    pos_base: tuple | None = None
    extent: tuple | None = None
    visible_px: int = 0
    confidence: float = 0.
    state: str = "unseen"


def visible_points(rgb, depth, calibration, label):
    color = np.asarray(calibration.get("palette",PALETTE)[label]).reshape(-1, 3)
    mask = np.zeros(depth.shape, bool)
    for c in color:
        mask |= np.all(rgb == c, axis=2)
    mask &= (np.isfinite(depth) & (depth >= calibration["depth_min"])
             & (depth <= calibration["depth_max"]))
    y, x = np.nonzero(mask)
    z = depth[y, x]
    local = np.column_stack(((x-calibration["cx"])*z/calibration["fx"],
                             (y-calibration["cy"])*z/calibration["fy"], z))
    transform = np.asarray(calibration["T_mount_camera"]).reshape(4, 4)
    points = local @ transform[:3, :3].T + transform[:3, 3]
    lo,hi = calibration["work_volume"]
    return points[np.all((points>=lo) & (points<=hi),axis=1)]


class Tracker:
    def __init__(self, labels, calibration):
        self.labels = tuple(labels)
        self.calibration = calibration
        self.estimates = {label: Estimate(label) for label in labels}
        self.missing = dict.fromkeys(labels, 0)
        self.first_seen = {}

    def update(self, rgb, depth, time):
        for label in self.labels:
            prior = self.estimates[label]
            points = visible_points(rgb, depth, self.calibration, label)
            if len(points) >= 4:
                low, high = points.min(axis=0), points.max(axis=0)
                extent = high-low
                center = (low+high)*.5
                if label != "door":
                    # Surface midpoint is biased toward the sensor. Correct by a
                    # fraction of the visible transverse span, not a model radius.
                    origin = np.asarray(self.calibration["T_mount_camera"])[[3, 7, 11]]
                    ray = center-origin
                    center += ray/np.linalg.norm(ray)*min(.032, max(extent[1:])*.28)
                if prior.state in ("tracked", "coasting"):
                    delta = center-prior.pos_base
                    distance = np.linalg.norm(delta)
                    if distance > .12:
                        center = prior.pos_base + delta*(.12/distance)
                estimate = Estimate(label, tuple(map(float,center)), tuple(map(float,extent)),
                                    len(points), min(1., len(points)/24.), "tracked")
                self.missing[label] = 0
                self.first_seen.setdefault(label, float(time))
            else:
                misses = self.missing[label] + 1
                self.missing[label] = misses
                if prior.state == "unseen":
                    estimate = prior
                elif misses <= MAX_COAST:
                    estimate = replace(prior, visible_px=0, confidence=prior.confidence*.7, state="coasting")
                else:
                    estimate = Estimate(label, state="lost")
            self.estimates[label] = estimate
        return tuple(self.estimates.values())
