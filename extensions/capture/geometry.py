"""Decode a processed scan, retain alignment, and propose reviewable static solids."""

import gzip
import json
import struct

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from pipeline.export import validate_manifest

ROTATIONS = {
    "y-down": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
    "y-up": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    "z-up": np.eye(3).tolist(),
}
MAX_POINTS = 3_000_000


def load_cloud(path):
    if path.suffix == ".spz":
        import spz

        with path.open("rb") as f:
            legacy = f.read(2) == b"\x1f\x8b"
        with (gzip.open if legacy else open)(path, "rb") as f:
            magic, version, count = struct.unpack("<4sII", f.read(12))
        if magic != b"NGSP" or not 1 <= count <= MAX_POINTS or version not in (1, 2, 3, 4):
            raise ValueError("Expected an SPZ scan with up to 3 million splats.")
        c = spz.load_spz(str(path))
        if c.num_points != count:
            raise ValueError("Incomplete SPZ file.")
        xyz = c.positions.reshape(-1, 3)
        rgb = c.colors.reshape(-1, 3)
        keep = c.alphas > -1.4
    else:
        from plyfile import PlyData

        with path.open("rb") as f:
            head = f.read(16384).split(b"end_header")[0].decode("ascii")
        elements = [line.split() for line in head.splitlines() if line.startswith("element ")]
        if (
            len(elements) != 1
            or elements[0][1] != "vertex"
            or not 1 <= int(elements[0][2]) <= MAX_POINTS
            or "property list" in head
        ):
            raise ValueError("Export Gaussian PLY with only splat vertices, up to 3 million.")
        v = PlyData.read(path)["vertex"]

        def columns(keys):
            return np.column_stack([v[k] for k in keys]).astype("f")

        xyz = columns("xyz")
        rgb = columns(["f_dc_0", "f_dc_1", "f_dc_2"])
        columns(["scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
        keep = v["opacity"] > -1.4
    if not np.isfinite(xyz).all() or not np.isfinite(rgb).all() or keep.sum() < 200:
        raise ValueError("Need at least 200 visible splats and finite coordinates.")
    return xyz[keep], np.clip(127.5 + 71.94 * rgb[keep], 0, 255).astype("uint8")


def mesh_points(path, cloud):
    import trimesh

    with path.open("rb") as f:
        magic, version, length, size, kind = struct.unpack("<4sIIII", f.read(20))
        if (
            magic != b"glTF"
            or version != 2
            or length != path.stat().st_size
            or kind != 0x4E4F534A
            or size > 8_000_000
        ):
            raise ValueError("Expected a self-contained GLB 2 collider.")
        info = json.loads(f.read(size))
        if any("uri" in item for k in ("buffers", "images") for item in info.get(k, [])):
            raise ValueError("External GLB resources are disabled.")
    mesh = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    points, _ = trimesh.sample.sample_surface(mesh, 300_000, seed=71)
    if not np.isfinite(points).all():
        raise ValueError("Invalid collider vertices.")
    extent = np.linalg.norm(np.ptp(np.quantile(cloud, [0.02, 0.98], axis=0), axis=0))
    residual = cKDTree(cloud[:: max(1, len(cloud) // 150000)]).query(points[::15])[0]
    if np.median(residual) > 0.025 * extent or np.quantile(residual, 0.8) > 0.09 * extent:
        raise ValueError("Mesh appears misaligned. Supply a co-registered GLB or remove it.")
    return points, float(np.median(residual))


def align(xyz, up):
    rotation = np.array(ROTATIONS[up], float)
    p = xyz @ rotation.T
    lo, hi = np.quantile(p, [0.008, 0.992], axis=0)
    if min(hi - lo) < 0.001 or max(hi - lo) > 10000:
        raise ValueError("Scan needs a room with a visible floor.")
    counts, edges = np.histogram(p[:, 2], bins=120, range=(lo[2], hi[2]))
    i = ndi.gaussian_filter1d(counts.astype(float), 1)[:25].argmax()
    base = (edges[i] + edges[i + 1]) / 2
    floor = np.median(p[np.abs(p[:, 2] - base) < 2 * (edges[1] - edges[0]), 2])
    # Fit a restrained tilt to the dominant near-floor inliers. Keep the
    # original axes for weak support, sloped ramps or implausible fits.
    near = p[abs(p[:, 2] - floor) < 0.055 * (hi[2] - lo[2])]
    if len(near) >= 500:
        for _ in range(3):
            design = np.column_stack((near[:, :2], np.ones(len(near))))
            plane = np.linalg.lstsq(design, near[:, 2], rcond=None)[0]
            keep = abs(near[:, 2] - design @ plane) < 0.016 * (hi[2] - lo[2])
            if keep.sum() < 250:
                break
            near = near[keep]
        if (
            keep.sum() >= 250
            and np.linalg.norm(plane[:2]) < 0.12
            and (np.ptp(near[:, :2], axis=0) > 0.25 * (hi - lo)[:2]).all()
        ):
            from scipy.spatial.transform import Rotation

            normal = np.r_[-plane[:2], 1.0]
            tilt = Rotation.align_vectors([0.0, 0.0, 1.0], normal / np.linalg.norm(normal))[
                0
            ].as_matrix()
            rotation = tilt @ rotation
            p = xyz @ rotation.T
            lo, hi = np.quantile(p, [0.008, 0.992], axis=0)
            floor = np.median(near @ tilt[2])
    offset = -np.r_[(lo[:2] + hi[:2]) / 2, floor]
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, offset
    return p + offset, matrix, hi - lo


def regions(points, extent):
    # Grid resolution follows scan units so scale edits never renumber objects.
    cell = max(extent[2] / 28, max(extent[:2]) / 190)
    shape = np.ceil(extent[:2] / cell).astype(int)
    origin = -shape * cell / 2
    z = points[:, 2]
    valid = (np.abs(points[:, :2]) < -origin).all(1)
    floor = points[valid & (abs(z) < 0.045 * extent[2]), :2]
    p = points[valid & (z > 0.055 * extent[2]) & (z < 0.86 * extent[2])]
    if len(floor) < 50 or len(p) < 30:
        raise ValueError("Insufficient floor or obstacle evidence. Check the up axis.")
    ij = ((p[:, :2] - origin) / cell).astype(int)
    hist = np.zeros(shape, int)
    high = np.zeros(shape)
    np.add.at(hist, tuple(ij.T), 1)
    np.maximum.at(high, tuple(ij.T), p[:, 2])
    occupied = hist >= max(2, int(np.median(hist[hist > 0]) * 0.07))
    smooth = ndi.median_filter(high, 3)
    height = np.where(smooth > 0, smooth, high)
    levels = np.digitize(height / extent[2], [0.17, 0.30, 0.48, 0.68])
    boxes = []

    # Partition the footprint into connected height bands. Split L-shaped
    # regions recursively so the box hull cannot span the entire aisle.
    def split(cells):
        low, upper = cells.min(0), cells.max(0) + 1
        size = upper - low
        if len(cells) < 0.72 * np.prod(size) and max(size) > 3:
            ax = size.argmax()
            mask = cells[:, ax] < low[ax] + size[ax] // 2
            split(cells[mask])
            split(cells[~mask])
            return
        top = float(np.max(high[tuple(cells.T)]))
        boxes.append(
            (
                len(cells),
                {
                    "position": [*(origin + (low + upper) * cell / 2), top / 2],
                    "size": [*(size * cell), top],
                    "role": "obstacle",
                },
            )
        )

    for level in range(5):
        labels, _n = ndi.label(occupied & (levels == level))
        for k, sl in enumerate(ndi.find_objects(labels), 1):
            cells = np.argwhere(labels[sl] == k) + [s.start for s in sl]
            split(cells)
    if not boxes or len(boxes) > 2500:
        raise ValueError("Room segmentation failed. Crop the scan to one room.")
    objects = [
        {
            "id": "floor",
            "label": "Floor",
            "type": "box",
            "role": "floor",
            "position": [0, 0, -cell / 2],
            "size": [*extent[:2], cell],
        }
    ]
    for count, b in sorted(boxes, key=lambda pair: -pair[0]):
        name = "Tall surface" if b["size"][2] > 0.62 * extent[2] else "Obstacle"
        objects.append(dict(id=f"item{len(objects)}", type="box", label=name, supportCells=count, **b))
    return objects, floor


def on_surface(p, extent):
    """Find separate clusters raised above a dominant horizontal work surface."""
    unit = extent[2]
    z = p[:, 2] / unit
    hist, edges = np.histogram(z, bins=110, range=(0.18, 0.52))
    k = ndi.gaussian_filter1d(hist.astype(float), 1).argmax()
    if hist[k] < max(100, np.median(hist) * 2.5):
        return []
    level = (edges[k] + edges[k + 1]) / 2
    # Only accept small elevated components surrounded by returns at the
    # supporting height. Reject tall vertical continuations and wall strips.
    step = max(0.008 * unit, max(extent[:2]) / 520)
    shape = np.ceil(extent[:2] / step).astype(int)
    origin = -shape * step / 2

    def grid(mask):
        xy = p[mask, :2]
        return np.histogram2d(
            *xy.T, bins=[np.arange(n + 1) * step + a for n, a in zip(shape, origin)]
        )[0]

    surface = ndi.binary_closing(grid(abs(z - level) < 0.01) > 0, iterations=2)
    above = (z > level + 0.017) & (z < level + 0.155)
    high = ndi.binary_dilation(grid((z >= level + 0.155) & (z < level + 0.21)) > 0, iterations=1)
    raised = (grid(above) >= 2) & ~high
    labs, _n = ndi.label(ndi.binary_closing(raised), np.ones((3, 3)))
    objects = []
    for i, sl in enumerate(ndi.find_objects(labs), 1):
        size = np.array([s.stop - s.start for s in sl])
        if min(size) < 3 or max(size) * step > 0.2 * unit or max(size) > 4 * min(size):
            continue
        component = labs == i
        ring = ndi.binary_dilation(component, iterations=3) & ~component
        if surface[ring].mean() < 0.42 or high[ring].mean() > 0.12:
            continue
        low = origin + np.array([s.start for s in sl]) * step
        sample = p[above & (p[:, :2] >= low).all(1) & (p[:, :2] < low + size * step).all(1)]
        if len(sample) < 35:
            continue
        lo, hi = np.quantile(sample, [0.015, 0.985], axis=0)
        lo[2] = level * unit
        if min(hi - lo) < step:
            continue
        objects.append(
            {
                "type": "box",
                "role": "surface-item",
                "label": "Raised object",
                "position": ((lo + hi) / 2).tolist(),
                "size": (hi - lo).tolist(),
                "points": len(sample),
            }
        )
    return sorted(objects, key=lambda o: -o["points"])[:16]


def reconstruct(path, mesh=None, up="y-down", recognize=True, desk=False):
    xyz, rgb = load_cloud(path)
    if desk:
        from .desk import segment

        objects, floor, matrix, visual = segment(xyz, up)
        residual = None
    else:
        points, residual = mesh_points(mesh, xyz) if mesh else (xyz, None)
        p, matrix, extent = align(points, up)
        objects, floor = regions(p, extent)
        visual = xyz @ matrix[:3, :3].T + matrix[:3, 3]
        raised = on_surface(visual, extent)
        for n, o in enumerate(raised, 1):
            o["id"] = "surface" + str(n)
        objects[1:1] = raised
    recognition = "geometry only"
    if recognize:
        from .recognition import annotate

        recognition = annotate(objects, visual, rgb)
    source = {
        "kind": "upload",
        "fileName": path.name,
        "up": up,
        "scaleConfirmed": False,
        "reviewed": False,
        "desk": desk,
        "geometrySource": "desk splats" if desk else "registered GLB" if mesh else "splat centres",
        "recognition": recognition,
        "medianMeshResidualSourceUnits": residual,
        "transform": {
            "matrix": matrix.T.ravel().tolist(),
            "matrixOrder": "column-major",
            "unitsPerSourceUnit": 1,
        },
    }
    scene = validate_manifest(
        {
            "version": 1,
            "name": path.stem,
            "units": "m",
            "upAxis": "Z",
            "objects": objects,
            "source": source,
        }
    )
    return scene, floor


def calibrate(raw, width, edits):
    if (
        type(width) not in (int, float)
        or not (0.3 if raw["source"].get("desk") else 0.5) <= width <= 100
        or not isinstance(edits, dict)
    ):
        raise ValueError("Enter a measured X span (0.3–100 m for desks, 0.5–100 m for rooms).")
    scene = validate_manifest(raw)
    scale = width / scene["objects"][0]["size"][0]
    source = scene["source"]
    matrix = np.array(source["transform"]["matrix"]).reshape(4, 4).T
    matrix[:3] *= scale
    source.update(
        scaleConfirmed=True,
        reviewed=True,
        measuredWidth=width,
        transform={
            "matrix": matrix.T.ravel().tolist(),
            "matrixOrder": "column-major",
            "unitsPerSourceUnit": scale,
        },
    )
    ids = {o["id"] for o in scene["objects"][1:]}
    if edits.keys() - ids:
        raise ValueError("Unknown object or floor edit.")
    for o in scene["objects"]:
        for field in ("position", "size"):
            o[field] = (np.asarray(o[field]) * scale).tolist()
        if o["id"] in edits:
            patch = edits[o["id"]]
            if not isinstance(patch, dict) or patch.keys() - {"size", "position", "label", "enabled"}:
                raise ValueError("Only position, size, enabled and label can be edited.")
            if "label" in patch and (
                not isinstance(patch["label"], str) or not 0 < len(patch["label"].strip()) <= 80
            ):
                raise ValueError("Invalid object label.")
            if "size" in patch and "position" not in patch:
                size = patch["size"]
                if not isinstance(size, list) or len(size) != 3 or type(size[2]) not in (int, float):
                    raise ValueError("Expected three dimensions.")
                o["position"][2] += (size[2] - o["size"][2]) / 2
            o.update(patch, manual=True)
    scene = validate_manifest(scene)
    if any(max(o["size"]) > 120 or max(map(abs, o["position"])) > 120 for o in scene["objects"]):
        raise ValueError("Check the room scale or object bounds.")
    return scene
