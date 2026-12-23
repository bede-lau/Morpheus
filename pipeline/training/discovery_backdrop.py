"""Registered kitchen surroundings for the first-person policy camera.

`kitchen_background` renders the scanned Rustic kitchen (the same 500k splat the viewer
shows) from a camera in world metres: an RGB image and the optical-axis depth of what is
seen, with `inf` where nothing is. Splats inside the active work area are left out, so the
caller composites the simulated board, cupboard or gripper in front of the result.

This is only the backdrop. A policy that sees it is seeing the room around its work; it is
not a statement about what the policy can see of the task itself.

Coordinates are the repository's world frame (Z up, metres), reached from the splat's raw
frame through the kitchen matrix the viewer uses (`pipeline.training.kitchen.layout()`).
The rasteriser uses no rotation quaternions: each splat is drawn as a disc of its largest
scale, which keeps geometry and depth faithful and edges soft only to a few pixels.

File format: SPZ version 2 (legacy gzip container), decoded as in nianticlabs/spz
`load-spz.cc`: attribute streams positions (24-bit fixed point), alphas, colors, scales,
rotations (load-spz.cc, the version 2 branch): scale = exp(byte / 16 - 10); opacity =
byte / 255; linear colour = 0.5 + 0.282095 * ((byte / 255 - 0.5) / 0.15), which is the DC
term from the stored degree-0 coefficient, so it can run above 1.0 on highlights.
"""
from __future__ import annotations

from collections import OrderedDict
import gzip
import math
from pathlib import Path
import struct
import threading

import numpy as np

from . import kitchen
from .discovery_rooms import ROOMS

ROOT = Path(__file__).resolve().parents[2]
SPLAT = ROOT / "public/samples/rustic-kitchen-500k.spz"
# Same crop of the scan as createSplatCrop in src/training-kitchen.ts: the room itself.
CROP_LOW, CROP_HIGH = np.array([.69, -2.6, -.2]), np.array([3.47, 3.43, 2.6])
CACHE_ENTRIES = 32          # fixed viewpoints kept; a roaming camera re-renders
MAX_RADIUS_PX = 4           # cap on a splat's disc, so cost is bounded at any resolution
SOLID_OPACITY = .5          # splats at least this opaque take every pixel; fainter ones fill what is left
MAGIC, VERSION = 0x5053474e, 2


def work_area_masks(manipulating: bool):
    """World boxes (low, high) the simulation fills, in metres.

    They are the boxes the viewer clears from the scan: `clearBoxes` in
    src/discovery-scene.ts, with the push board inset from the kitchen discovery surface.
    """
    if manipulating:
        return [(_box(.89, .69, 1.43, 1.03, .68, 1.24)), (_box(.846, .70, .90, 1.02, .82, 1.22)),
                (_box(1.43, .75, 1.61, .97, .80, 1.47))]
    west, south, east, north = ROOMS["kitchen"].surface
    height = ROOMS["kitchen"].height
    return [_box(max(.89, west + .025), south + .025, east - .025, north - .025, height + .012, height + .11),
            _box(.89, -.18, 1.15, .13, height + .08, 1.36)]


def _box(x0, y0, x1, y1, z0, z1):
    return np.array([x0, y0, z0], float).round(9), np.array([x1, y1, z1], float).round(9)


def _inside(points, boxes):
    out = np.zeros(len(points), bool)
    for low, high in boxes:
        out |= ((points >= low) & (points <= high)).all(axis=1)
    return out


def load_splat(path: Path = SPLAT):
    """The kitchen splat in world metres: positions (n, 3), scales (n,), linear colours (n, 3),
    opacities (n,). None only when the file is missing."""
    if not path.is_file():
        return None
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        if _LOADED.get("key") == key:
            return _LOADED["data"]
        raw = gzip.decompress(path.read_bytes())
        magic, version, count, degree, fractional, flags, _ = struct.unpack("<IIIBBBB", raw[:16])
        if magic != MAGIC or version != VERSION or degree or flags:
            raise ValueError("The kitchen splat is not the SPZ version 2 file without harmonics that this renderer reads")
        need = count * 19
        if len(raw) < 16 + need:
            raise ValueError("The kitchen splat is truncated")
        body = np.frombuffer(raw, dtype=np.uint8, count=need, offset=16)
        packed = body[:9 * count].reshape(count, 3, 3).astype(np.int32)
        fixed = packed[..., 0] | (packed[..., 1] << 8) | (packed[..., 2] << 16)
        fixed = (fixed ^ (1 << 23)) - (1 << 23)
        positions = fixed.astype(np.float32) / float(1 << fractional)
        opacity = body[9 * count:10 * count].astype(np.float32) / 255.
        stored = body[10 * count:13 * count].reshape(count, 3).astype(np.float32) / 255.
        colour = .5 + .282095 * ((stored - .5) / .15)
        scale = np.exp(body[13 * count:16 * count].reshape(count, 3).astype(np.float32) / 16. - 10.).max(axis=1)
        matrix = np.array(kitchen.layout()["matrix"], np.float64).reshape(4, 4).T
        rotation, translation = matrix[:3, :3], matrix[:3, 3]
        # Same check the mesh grid makes: the kitchen matrix is the [x, z, -y] convention.
        raw_rotation = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
        if not np.allclose(rotation, raw_rotation, atol=1e-6):
            raise ValueError("The kitchen matrix is not the [x, z, -y] raw-to-world convention")
        world = positions @ rotation.astype(np.float32).T + translation.astype(np.float32)
        keep = ((world >= CROP_LOW) & (world <= CROP_HIGH)).all(axis=1)
        data = (np.ascontiguousarray(world[keep]), np.ascontiguousarray(scale[keep]), np.ascontiguousarray(colour[keep]),
                np.ascontiguousarray(opacity[keep]))
        _LOADED.update(key=key, data=data)
        return data


_LOCK = threading.Lock()
_LOADED: dict = {}


def raster(positions, scales, colours, opacities, *, eye, right, down, forward, width, height, fx, fy, cx, cy):
    """Depth-buffered image and optical-axis depth of discs, for splats already in world metres."""
    eye, right, down, forward = (np.asarray(v, np.float64).reshape(3) for v in (eye, right, down, forward))
    relative = positions.astype(np.float64) - eye
    depth = relative @ forward
    visible = depth > 1e-3
    index = np.flatnonzero(visible)
    relative, depth = relative[visible], depth[visible]
    # Pixel (row, column) covers [column, column + 1) x [row, row + 1), so a centre at cx is in
    # pixel floor(cx): cx = width / 2 - 0.5 puts the optical axis at the centre of the middle pixel.
    u = fx * (relative @ right) / depth + cx
    v = fy * (relative @ down) / depth + cy
    focal = .5 * (fx + fy)
    # A disc of the nearest whole pixel radius; a splat narrower than half a pixel covers one pixel.
    radius = np.clip(np.floor(scales[index] * focal / depth + .5), 0, MAX_RADIUS_PX).astype(np.int64)
    on_image = (u > -radius - 1) & (u < width + radius) & (v > -radius - 1) & (v < height + radius)
    index, u, v, depth, radius = index[on_image], u[on_image], v[on_image], depth[on_image], radius[on_image]
    zbuffer = np.full(height * width, np.inf)
    colour = np.zeros((height * width, 3), np.float32)
    solid = opacities[index] >= SOLID_OPACITY
    # Solid splats take every pixel they cover. Faint ones fill only what is left, so haze in
    # front of a surface never hides it.
    for faint in (False, True):
        group = ~solid if faint else solid
        if not group.any():
            continue
        u_, v_, z_, r_ = u[group], v[group], depth[group], radius[group]
        for r in np.unique(r_):
            take = r_ == r
            ux, vx, zx = u_[take], v_[take], z_[take]
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if dx * dx + dy * dy > r * r:
                        continue
                    px = ux.astype(np.int64) + dx
                    py = vx.astype(np.int64) + dy
                    ok = (px >= 0) & (px < width) & (py >= 0) & (py < height)
                    flat = py[ok] * width + px[ok]
                    zz = zx[ok]
                    if faint:
                        empty = np.isinf(zbuffer[flat])
                        flat, zz = flat[empty], zz[empty]
                        if not len(flat):
                            continue
                    closer = zz < zbuffer[flat]
                    np.minimum.at(zbuffer, flat[closer], zz[closer])
    # Second sweep: colour the winner of each pixel.
    for r in np.unique(radius):
        take = radius == r
        ux, vx, zx, ix = u[take], v[take], depth[take], index[take]
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                px = ux.astype(np.int64) + dx
                py = vx.astype(np.int64) + dy
                ok = (px >= 0) & (px < width) & (py >= 0) & (py < height)
                flat = py[ok] * width + px[ok]
                hit = np.abs(zx[ok] - zbuffer[flat]) <= 1e-9
                colour[flat[hit]] = colours[ix[ok][hit]]
    return colour.reshape(height, width, 3), zbuffer.reshape(height, width).astype(np.float32)


def _srgb(linear):
    linear = np.clip(linear, 0., 1.)
    return np.where(linear <= .0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - .055)


def _axes(eye, right, down, forward):
    vectors = [np.asarray(v, np.float64).reshape(-1) for v in (eye, right, down, forward)]
    if any(len(v) != 3 or not np.isfinite(v).all() for v in vectors):
        raise ValueError("Camera position and axes must be three finite numbers each")
    eye, right, down, forward = vectors
    frame = np.stack([right, down, forward])
    if not np.allclose(frame @ frame.T, np.eye(3), atol=2e-3):
        raise ValueError("Camera axes must be unit length and at right angles")
    # Standard camera frame: x to the right of the image, y toward its bottom, z along the optical axis.
    if np.dot(np.cross(right, down), forward) <= 0:
        raise ValueError("Camera axes must form the usual image frame: right, down, then forward")
    return eye, right, down, forward


def kitchen_background(*, eye, right, down, forward, width, height, fx, fy, cx, cy, manipulating: bool):
    """RGB (uint8 HxWx3) and optical-axis depth in metres (float32 HxW, inf where nothing is seen)
    of the registered kitchen around the work area, or None if the splat file is missing.

    `eye` is in world metres; `right`, `down`, `forward` are unit axes with `down` toward the
    bottom of the image; `fx`, `fy`, `cx`, `cy` are in pixels. Fixed viewpoints are cached,
    up to CACHE_ENTRIES of them; the arrays returned are read-only.
    """
    eye, right, down, forward = _axes(eye, right, down, forward)
    if width != int(width) or height != int(height):
        raise ValueError("Image width and height must be whole pixels")
    width, height = int(width), int(height)
    intrinsics = [float(v) for v in (fx, fy, cx, cy)]
    if width < 1 or height < 1 or not all(math.isfinite(v) for v in intrinsics) or fx <= 0 or fy <= 0:
        raise ValueError("Image size and intrinsics must be positive")
    key = (tuple(np.round(eye, 6)) + tuple(np.round(np.concatenate([right, down, forward]), 6)) + tuple(np.round(intrinsics, 6)),
           width, height, bool(manipulating))
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            return cached
    splat = load_splat(SPLAT)
    if splat is None:
        return None
    positions, scales, colours, opacities = splat
    keep = ~_inside(positions, work_area_masks(bool(manipulating)))
    linear, depth = raster(positions[keep], scales[keep], colours[keep], opacities[keep], eye=eye, right=right, down=down,
                           forward=forward, width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)
    seen = np.isfinite(depth)
    linear[~seen] = 0.
    rgb = (_srgb(linear) * 255. + .5).astype(np.uint8)
    for array in (rgb, depth):
        array.flags.writeable = False
    result = (rgb, depth)
    with _LOCK:
        _CACHE[key] = result
        while len(_CACHE) > CACHE_ENTRIES:
            _CACHE.popitem(last=False)
    return result


_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()


def cache_clear():
    """Forget every rendered viewpoint."""
    with _LOCK:
        _CACHE.clear()
