"""Headless, calibrated RGB-D observations for the SO-101 tabletop curriculum.

The synthetic camera projects color-marked surfaces via MuJoCo ray intersections.
The estimator takes pixels, calibration and dimensions, never body positions.
"""
from __future__ import annotations

import base64
import zlib

import mujoco as mj
import numpy as np

from .so101 import rotate


# Off-axis pinhole camera. Each ray points through one pixel of the calibrated
# desk plane, in the arm base frame. Include the arm's collision proxies to
# preserve occlusions without needing the high-poly visual meshes or OpenGL.
EYE = np.array([.53, .06, .51])
GRID_X, GRID_Y = np.meshgrid(np.arange(-.20, .32, .004), np.arange(.268, -.10, -.004))
RAYS = np.stack((GRID_X, GRID_Y, np.zeros_like(GRID_X)), axis=-1) - EYE
RAYS /= np.linalg.norm(RAYS, axis=2, keepdims=True)
GROUPS = np.array([1, 0, 0, 1, 1, 0], dtype=np.uint8)


class PerceptionError(ValueError):
    """A required target is missing or cannot be localized."""


class Camera:
    def __init__(self, table):
        self.table = table
        self.ids = np.empty(GRID_X.size, dtype=np.int32)
        self.depth = np.empty(GRID_X.size)
        # Flat synthetic albedo: a painted pickup and rim against a neutral
        # background. No instance IDs cross the camera/estimator boundary.
        self.palette = np.full((table.m.ngeom + 1, 3), 120, dtype=np.uint8)
        self.palette[table.cube] = [245, 115, 30]
        rim = np.flatnonzero(table.m.geom_bodyid == table.m.geom_bodyid[table.bottom])
        rim = rim[rim != table.bottom]
        self.palette[rim] = [30, 115, 245]
        self.palette[-1] = 0
        self.rim_height = 2 * table.m.geom_size[rim[0], 2]

    def begin(self, seed):
        self.seed = seed
        rng = np.random.default_rng([seed, 728])
        self.jitter = rng.normal(0, .00035, 3)
        self.gain = rng.uniform(.78, 1.02)
        self.dropout = rng.uniform(0, .04)

    def read(self, phase):
        """Return RGB and radial range images. Invalid pixels have zero range."""
        # A batched simulator can revisit a phase out of order on readback.
        rng = np.random.default_rng([self.seed, 730, phase])
        mj.mj_multiRay(self.table.m, self.table.d, EYE + self.jitter, RAYS.ravel(),
                       GROUPS, True, -1, self.ids, self.depth, None, self.ids.size, 1.2)
        rgb = (self.palette * self.gain).astype(np.uint8)[self.ids]
        depth = self.depth + rng.normal(0, .00045, self.depth.shape)
        depth[(self.ids < 0) | (rng.random(len(depth)) < self.dropout)] = 0
        return rgb.reshape(RAYS.shape), depth.reshape(GRID_X.shape)


def localize(rgb, depth, rim_height, half_height):
    """Locate the pickup and fit a circle to visible points on the bowl lip."""
    if rgb.shape != RAYS.shape or depth.shape != GRID_X.shape:
        raise PerceptionError("RGB-D frame does not match the camera calibration.")
    red, green, blue = np.moveaxis(rgb, -1, 0)
    valid = np.isfinite(depth) & (depth > 0) & (depth <= 1.2)
    orange = valid & (red > 155) & (green > 60) & (blue < 60)
    azure = valid & (blue > 155) & (green > 60) & (red < 60)
    pickup = EYE + RAYS[orange] * depth[orange, None]
    rim = EYE + RAYS[azure] * depth[azure, None]
    if len(pickup) < 6 or len(rim) < 12:
        raise PerceptionError("Missing pickup or bowl in RGB-D image.")
    lip = rim[np.abs(rim[:, 2] - rim_height) < .0016, :2]
    if len(lip) < 10:
        raise PerceptionError("Bowl lip is occluded.")
    # ||p - c||² = r². Solve for the two center coordinates and r² - ||c||².
    fit, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2 * lip, np.ones(len(lip)))), (lip ** 2).sum(axis=1), rcond=None
    )
    radii = np.linalg.norm(lip - fit[:2], axis=1)
    if (rank < 3 or radii.std() > .004 or not .025 < radii.mean() < .105
            or np.ptp(lip, axis=0).min() < radii.mean()):
        raise PerceptionError("Unreliable bowl estimate.")
    top = np.quantile(pickup[:, 2], .95)
    face = pickup[pickup[:, 2] > top - .002]
    xy = (face.max(axis=0)[:2] + face.min(axis=0)[:2]) / 2
    return np.array([*xy, top - half_height]), fit[:2], len(pickup), len(lip)


def preview(rgb, depth):
    """One byte per pixel. Shade background by range and preserve observed markers."""
    shade = np.clip((1.2-depth)*190, 1, 240).astype(np.uint8)
    shade[rgb[:, :, 0] > 155] = 254
    shade[rgb[:, :, 2] > 155] = 255
    shade[depth <= 0] = 0
    return base64.b64encode(zlib.compress(shade.tobytes(), 1)).decode("ascii")


class CameraTable:
    """Wrap a native Table or capture Desk while preserving physical scoring."""
    camera_mode = True

    def __init__(self, table):
        self.table = table
        self.camera = Camera(table)
        self.friction = table.m.geom_friction.copy()
        self.failure = None
        self.readings = []
        self.bowl_offset, self.bowl_scale = .085, .035
        if hasattr(table, "drop"):
            # Desk mounts have their own calibrated nominal goal.
            self.bowl_offset = rotate([.100, .115], table.drop + .95)[0]
            self.bowl_scale = .01

    def __getattr__(self, name):
        return getattr(self.table, name)

    def reset(self, seed, capture=False):
        self.failure = None
        self.readings = []
        self.camera.begin(seed)
        self.table.m.geom_friction[:] = self.friction
        self.snapshots = []
        self.table.reset(seed, capture)
        # The gripper has higher contact priority than the free object. Vary
        # its sliding friction too. Always restore the baseline before scaling.
        rng = np.random.default_rng([seed, 729])
        self.grip_scale = float(rng.uniform(.9, 1.1))
        self.table.m.geom_friction[list(self.table.jaw_geoms), 0] *= self.grip_scale
        return self.observe(0)

    def observe(self, phase):
        try:
            rgb, depth = self.camera.read(phase)
            if self.table.capture:
                self.snapshots.append(preview(rgb, depth))
            pickup, bowl, visible, lip = localize(
                rgb, depth, self.camera.rim_height, self.table.rest_z
            )
        except PerceptionError as exc:
            self.failure = str(exc)
            return np.zeros(9, dtype=np.float32)
        self.readings.append(dict(pickup=pickup.tolist(), bowl=bowl.tolist(),
                                  pickupPixels=visible, rimPixels=lip))
        pan, jaw = self.table.d.qpos[[0, 5]]
        return np.array([
            *np.eye(3)[phase], (pickup[1] - .018) / .025, (pickup[0] - .213) / .006,
            (bowl[0] - self.bowl_offset) / self.bowl_scale,
            (pickup[2] - self.table.rest_z) / .05, pan / .2, jaw - .5,
        ], dtype=np.float32)

    def step(self, phase, action):
        if self.failure:
            return np.zeros(9, dtype=np.float32), -1.
        _, reward = self.table.step(phase, action)
        if phase == 2:
            return np.zeros(9, dtype=np.float32), reward
        obs = self.observe(phase + 1)
        return obs, -1. if self.failure else reward

    @property
    def success(self):
        return self.failure is None and self.table.success

    def result(self):
        result = self.table.result()
        result.update(placed=self.success, camera=dict(
            failure=self.failure, readings=self.readings, gripScale=self.grip_scale,
            snapshots=self.snapshots,
        ))
        return result


def camera_table(table):
    return CameraTable(table)
