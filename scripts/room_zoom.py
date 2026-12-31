"""Registered RGB-D inspection with virtual, higher-resolution sensor tiles.

The C draw function validates fixed-size image buffers, so each tile keeps
the original resolution. A tile changes the projection before rasterization.
"""

from numbers import Integral

import numpy as np


def _plane(x0, x1, y0, y1, z, color):
    vertices = np.array(
        [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float32
    )
    return vertices[[[0, 1, 2], [2, 3, 0]]], np.array([color, color], dtype=np.uint8)


def raster(
    draw,
    pieces,
    t,
    width,
    height,
    intrinsics,
    plane,
    *,
    tile=False,
    camera=None,
    motion_order=None,
):
    # A lateral pass, a screen in the foreground, two empty observations,
    # database restart, full return, then a permutation of the first 80.
    # A camera revisit must not rewind the objects to their earlier slots.
    if motion_order is not None and (
        len(motion_order) != 80
        or any(type(j) is not int or i == j for i, j in enumerate(motion_order))
        or set(motion_order) != set(range(80))
    ):
        raise ValueError("Expected a permutation moving all 80 objects")
    pose = t if camera is None else camera
    if isinstance(pose, np.ndarray):
        from pipeline.training.room_inventory import _View

        # The renderer accepts a registered virtual camera, never a change
        # to the scene timestamp or to any mesh pose.
        view = _View(None, intrinsics, pose)
        matrix = pose.astype(float, copy=True)
        rot, eye = view.rotation, view.origin
    elif type(pose) is not int or not 0 <= pose <= 7:
        raise ValueError("Invalid inspection camera pose")
    else:
        eye = np.array([[0, 0.082, -0.042, 0, 0, 0, 0, -0.065][pose], -0.055, 2.63])
        pitch = [0, 0.041, -0.025, 0, 0, 0, 0, -0.035][pose]
        a, b = np.cos(pitch), np.sin(pitch)
        rot = np.array([[1.0, 0, 0], [0, -a, b], [0, -b, -a]])
        matrix = np.eye(4)
        matrix[:3, :3] = rot
        matrix[:3, 3] = eye
    proj = intrinsics @ rot.T
    rgb = np.full((height, width, 3), 39, np.uint8)
    z = np.full((height, width), np.inf, np.float32)
    owner = np.full((height, width), -1, np.int32)

    def put(mesh, index, pos):
        tri, color = mesh
        transform = np.column_stack((proj, proj @ (pos - eye)))
        draw(width, height, len(tri), index, tri, color, transform, z, rgb, owner)

    put(plane(-3, 3, -3, 3, 0, [91, 93, 85]), -1, 0.0)
    for x0, x1, elevation, color in [
        (-1.18, -0.01, 0.62, [146, 125, 95]),
        (0.01, 1.18, 0.84, [157, 153, 143]),
    ]:
        put(plane(x0, x1, -0.91, 0.91, elevation, color), -1, 0.0)
    bounds = {}
    for i, (mesh, jitter, low, high) in enumerate(pieces):
        if t in (4, 5) and i < 80:
            continue
        slot = i
        if t == 7 and i < 80:
            slot = (i + 31) % 80 if motion_order is None else motion_order[i]
        x = (slot % 20 - 9.5) * 0.11
        pos = np.array(
            [
                x + np.sign(x) * 0.02 + jitter[0],
                (slot // 20 - 7.5) * 0.11 + jitter[1],
                0.62 if x < 0 else 0.84,
            ]
        )
        if tile:
            # A perspective projection reaches extrema at a corner of a
            # camera-facing cuboid. Reject only wholly off-sensor meshes.
            corners = np.where(_CORNERS, high, low) + pos
            rays = (corners - eye) @ proj.T
            if np.all(rays[:, 2] > 0):
                xy = rays[:, :2] / rays[:, 2:]
                if (xy.max(axis=0) < 0).any() or (
                    xy.min(axis=0) > [width - 1, height - 1]
                ).any():
                    continue
        put(mesh, i, pos)
        bounds[i] = (pos + low, pos + high)
    if t == 3:
        put(plane(-1.6, 1.6, -1.3, -0.39, 1.09, [65, 73, 78]), -2, 0.0)
    return rgb, z, owner, matrix, bounds


_CORNERS = np.indices((2, 2, 2), dtype=bool).reshape(3, -1).T


class Zoom:
    """One immutable exposure, reusable for multiple independent RGB crops."""

    def __init__(self, draw, pieces, stamp, *, factor=3, camera=None):
        if type(factor) is not int or not 1 <= factor <= 4:
            raise ValueError("Expected an integer magnification from 1 to 4")
        if type(stamp) is not int or not 0 <= stamp <= 7:
            raise ValueError("Expected a clutter frame from 0 to 7")
        self._factor = factor
        self._width, self._height = 1600, 1200
        w, h = self._width, self._height
        # Integer image coordinates refer to pixel centres. A source pixel
        # at x covers the half-open interval [x*f,(x+1)*f) in the result.
        intrinsics = np.array(
            [
                [1010.0 * factor, 0, (w * factor - 1) / 2],
                [0, 1010.0 * factor, (h * factor - 1) / 2],
                [0, 0, 1.0],
            ]
        )
        rgb = np.empty((h * factor, w * factor, 3), np.uint8)
        depth = np.empty((h * factor, w * factor), np.float32)
        for i in range(factor):
            for j in range(factor):
                x, y = j * w, i * h
                k = intrinsics.copy()
                k[:2, 2] -= [x, y]
                colour, z, _, pose, _ = raster(
                    draw, pieces, stamp, w, h, k, _plane, tile=True, camera=camera
                )
                z[~np.isfinite(z)] = 0
                rgb[y : y + h, x : x + w] = colour
                depth[y : y + h, x : x + w] = z
        self._frame = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": intrinsics,
            "world_from_camera": pose,
            "stamp": stamp,
        }
        for a in (rgb, depth, intrinsics, pose):
            a.flags.writeable = False

    def capture(self):
        """Return a fresh mapping to read-only camera arrays."""
        return self._frame.copy()

    def crop(self, box):
        """Take an independent RGB copy from a half-open source-pixel box."""
        if len(box) != 4 or any(
            not isinstance(x, Integral) or isinstance(x, (bool, np.bool_)) for x in box
        ):
            raise ValueError("Expected four integer image coordinates")
        x, y, u, v = map(int, box)
        if not (0 <= x < u <= self._width and 0 <= y < v <= self._height):
            raise ValueError("Inspection outside the source sensor")
        f = self._factor
        return self._frame["rgb"][y * f : v * f, x * f : u * f].copy()

    __call__ = capture
