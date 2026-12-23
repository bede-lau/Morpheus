"""Desk-only scans use the tabletop as the reference plane."""

import math

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation


def segment(xyz, up):
    from .geometry import ROTATIONS

    rot = np.array(ROTATIONS[up], float)
    p = xyz @ rot.T
    lo, hi = np.quantile(p, [0.005, 0.995], axis=0)
    span = max((hi - lo)[:2])
    if span < 0.001 or span > 10000:
        raise ValueError("Scan the entire desk with its top visible.")
    # Fit a nearly level plane with RANSAC, including tilted phone captures.
    rng = np.random.default_rng(34)
    sample = p[rng.choice(len(p), min(8000, len(p)), replace=False)]
    best = 0
    for _ in range(90):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if abs(normal[2]) < 1e-10 or np.linalg.norm(normal[:2]) > 0.32 * abs(normal[2]):
            continue
        inliers = abs((sample - a) @ (normal / np.linalg.norm(normal))) < span * 0.006
        if inliers.sum() > best:
            best = inliers.sum()
            support = sample[inliers]
    if best < max(80, len(sample) * 0.12):
        raise ValueError("No clear desktop. Check the up axis and include more bare desk.")
    plane = np.linalg.lstsq(np.c_[support[:, :2], np.ones(best)], support[:, 2], rcond=None)[0]
    n = np.r_[-plane[:2], 1.0]
    rot = Rotation.align_vectors([0.0, 0.0, 1.0], n / np.linalg.norm(n))[0].as_matrix() @ rot
    p = xyz @ rot.T
    pz = plane[2] / np.linalg.norm(n)
    bare = abs(p[:, 2] - pz) < span * 0.008
    lo, hi = np.quantile(p[bare, :2], [0.002, 0.998], axis=0)
    size = hi - lo
    if min(size) < span * 0.15:
        raise ValueError("Desk plane too narrow. Try another orientation.")
    matrix = np.eye(4)
    matrix[:3, :3] = rot
    matrix[:3, 3] = -np.r_[(lo + hi) / 2, pz]
    p += matrix[:3, 3]
    objects = [
        {
            "id": "floor",
            "type": "box",
            "role": "floor",
            "label": "Desktop",
            "size": [*size, span * 0.035],
            "position": [0, 0, -span * 0.0175],
        }
    ]
    cell = span / 240
    valid = (p[:, 2] > span * 0.009) & (p[:, 2] < span * 0.55) & (abs(p[:, :2]) < size / 2).all(1)
    points = p[valid]
    shape = np.ceil(size / cell).astype(int)
    ij = ((points[:, :2] + size / 2) / cell).astype(int)
    hist = np.zeros(shape, int)
    np.add.at(hist, tuple(ij.T), 1)
    mask = ndi.binary_closing(ndi.binary_dilation(hist > 0), iterations=2)
    groups, _ = ndi.label(mask, np.ones((3, 3)))
    index = groups[tuple(ij.T)]
    candidates = []
    for k, sl in enumerate(ndi.find_objects(groups), 1):
        if min(s.stop - s.start for s in sl) < 3:
            continue
        region = points[index == k]
        if len(region) < 20:
            continue
        low, high = np.quantile(region, [0.005, 0.995], axis=0)
        low[2] = 0
        if min(high - low) < cell:
            continue
        candidates.append(
            {
                "role": "surface-item",
                "type": "box",
                "size": (high - low).tolist(),
                "position": ((low + high) / 2).tolist(),
                "points": len(region),
                "label": "Desk object",
            }
        )
    if not candidates:
        raise ValueError(
            "No distinct desk objects. Rescan closer with space around the item and bowl."
        )
    for i, obj in enumerate(sorted(candidates, key=lambda o: -o["points"]), 1):
        objects.append(dict(obj, id="desk" + str(i)))
    return objects, p[bare, :2], matrix, p


def example(path):
    """Generate a labelled synthetic Gaussian PLY for the same importer used by phone scans."""
    from plyfile import PlyData, PlyElement

    rng = np.random.default_rng(33)
    layers = []

    def add(p, color, s):
        layers.append((p, np.broadcast_to(color, p.shape), s))

    x, y = np.mgrid[-0.4:0.401:0.0035, -0.27:0.271:0.0035]
    top = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    grain = (rng.normal(0, 3, x.size) + 4 * np.sin(top[:, 1] * 340 + np.sin(top[:, 0] * 15)))[:, None]
    add(top, [192, 163, 132] + grain, 0.0028)
    for x, y, w, h, color in [
        (0.065, -0.05, 0.036, 0.036, [241, 86, 38]),
        (0.215, 0.13, 0.032, 0.034, [59, 157, 97]),
    ]:
        p = rng.uniform(-0.5, 0.5, (3200, 3))
        side = rng.integers(3, size=len(p))
        p[np.arange(len(p)), side] = rng.choice([-0.5, 0.5], len(p))
        add(p * [w, w, h] + [x, y, h / 2], color, 0.00135)
    a = rng.uniform(0, math.tau, 8500)
    r = rng.uniform(0.055, 0.061, len(a))
    z = rng.uniform(0.001, 0.042, len(a))
    r[:3500] = rng.uniform(0, 0.06, 3500)
    z[:3500] = 0.006
    add(np.c_[np.cos(a) * r - 0.048, np.sin(a) * r + 0.047, z], [42, 149, 179], 0.0018)
    names = [
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    ]
    rows = []
    for pos, color, scale in layers:
        v = np.zeros(len(pos), dtype=[(key, "f4") for key in names])
        v["x"], v["y"], v["z"] = pos.T
        v["f_dc_0"], v["f_dc_1"], v["f_dc_2"] = ((color - 127.5) / 71.94).T
        v["opacity"] = 3
        v["rot_0"] = 1
        for key in names[7:10]:
            v[key] = math.log(scale)
        rows.append(v)
    PlyData([PlyElement.describe(np.concatenate(rows), "vertex")], text=False).write(str(path))
