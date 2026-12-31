"""Validate a second, higher-resolution exposure for geometry preview."""

from collections.abc import Mapping

import numpy as np

from .room_inventory import _View


def _frame(frame, *, snapshot):
    fields = ("stamp", "rgb", "depth", "intrinsics", "world_from_camera")
    if not isinstance(frame, Mapping) or not all(k in frame for k in fields):
        raise ValueError("Expected a complete registered RGB-D frame")
    stamp = np.asarray(frame["stamp"])
    rgb, depth = frame["rgb"], frame["depth"]
    if (
        stamp.ndim
        or stamp.dtype.kind not in "iuf"
        or not np.isfinite(stamp)
        or not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or not isinstance(depth, np.ndarray)
        or depth.dtype not in (np.float32, np.float64)
        or depth.ndim != 2
        or not 0 < depth.size <= 12_000_000
        or rgb.shape != (*depth.shape, 3)
    ):
        raise ValueError("Expected finite stamp and registered RGB-D up to 12 MP")
    # Bound calibration copies too, even if a caller supplied a broadcast view.
    result = {"stamp": stamp.item()}
    for key, shape in (("intrinsics", (3, 3)), ("world_from_camera", (4, 4))):
        matrix = np.asarray(frame[key])
        if matrix.shape != shape:
            raise ValueError(f"Expected {key} shape {shape}")
        result[key] = matrix.copy(order="C")
    result["depth"] = np.asarray(depth)
    _View(result["depth"], result["intrinsics"], result["world_from_camera"])
    result["rgb"] = np.asarray(rgb)
    if snapshot:
        result["rgb"] = result["rgb"].copy(order="C")
        result["depth"] = result["depth"].copy(order="C")
    return result


def _check_samples(low, high, scale):
    # Compare measured rays near native pixel centres. A silhouette may
    # legitimately land on a different surface at either resolution.
    y, x = (np.linspace(0, n - 1, min(n, 80), dtype=int) for n in low["depth"].shape)
    native = np.ix_(y, x)
    centre = np.ix_(*[((axis + 0.5) * scale).astype(int) for axis in (y, x)])
    a, b = low["depth"][native], high["depth"][centre]
    valid_a = np.isfinite(a) & (a > 0)
    valid_b = np.isfinite(b) & (b > 0)
    matched = valid_a & valid_b
    count = int(matched.sum())
    if count < 16 or count < 0.85 * np.count_nonzero(valid_a | valid_b):
        raise ValueError("Insufficient common measured depth")
    if np.mean(np.isclose(a[matched], b[matched], atol=0.006, rtol=0.005)) < 0.85:
        raise ValueError("Inconsistent registered depth")
    rgb = low["rgb"][native]
    difference = np.abs(rgb.astype(np.int16) - high["rgb"][centre])
    if np.mean(difference[matched].max(axis=1) <= 24) < 0.85:
        raise ValueError("Inconsistent registered RGB")

    # A nearest-neighbour enlargement carries no independent observations.
    # Probe a second subpixel ray too: odd factors preserve centre rays.
    corner = np.ix_(*[np.ceil(axis * scale - 0.5).astype(int) for axis in (y, x)])
    if all(
        np.array_equal(high["rgb"][sample], rgb)
        and np.array_equal(high["depth"][sample], a, equal_nan=True)
        for sample in (centre, corner)
    ):
        raise ValueError("No additional measured detail")


def registered_detail(native, detail):
    """Return a private five-field camera snapshot or raise ValueError.

    Inputs must be simultaneous registered RGB and optical-axis depth in metres.
    Sample agreement can expose mismatches, but cannot certify sensor provenance.
    No interpolated pixels or depths enter the returned frame.
    """
    low = _frame(native, snapshot=False)
    high = _frame(detail, snapshot=True)
    if high["stamp"] != low["stamp"] or not np.allclose(
        high["world_from_camera"], low["world_from_camera"], rtol=0, atol=1e-6
    ):
        raise ValueError("Expected the same camera stamp and pose")
    h, w = low["depth"].shape
    rows, cols = high["depth"].shape
    if not h < rows <= 4 * h or rows * w != cols * h:
        raise ValueError("Expected uniform detail scale above 1 and at most 4")
    s = rows / h
    offset = (s - 1) / 2
    transform = np.array([[s, 0, offset], [0, s, offset], [0, 0, 1]])
    if not np.allclose(
        high["intrinsics"], transform @ low["intrinsics"], rtol=1e-7, atol=1e-5
    ):
        raise ValueError("Detail intrinsics must preserve pixel centres")
    _check_samples(low, high, s)
    return high


def return_poses(frame):
    """Request a short lateral sweep in simulation, without moving hardware.

    Plan about seven native pixels of parallax at the median measured depth.
    Keep the optical axes parallel so the three views share most of the room.
    """
    base = _frame(frame, snapshot=False)
    depth = base["depth"]
    measured = depth[np.isfinite(depth) & (depth > 0)]
    if measured.size < 16:
        return None
    distance = np.clip(
        7 * float(np.median(measured)) / base["intrinsics"][0, 0], 0.01, 0.045
    )
    left = base["world_from_camera"].astype(float)
    right = left.copy()
    offset = distance * left[:3, 0]
    left[:3, 3] -= offset
    right[:3, 3] += offset
    return right, left


def return_captures(captures, *, previous=(), requested=None):
    """Snapshot and check a bounded sweep before offering any of it to workers."""
    from itertools import islice

    required = 3 if requested is None else 1
    checked = []
    try:
        items = islice(iter(captures), required + 1)
    except TypeError as error:
        raise ValueError("Expected registered return captures") from error
    for pair in items:
        if (
            len(checked) == required
            or not isinstance(pair, (list, tuple))
            or len(pair) != 2
        ):
            raise ValueError(
                "Expected three primary camera pairs or one requested side pair"
            )
        native = _frame(pair[0], snapshot=True)
        detail = registered_detail(native, pair[1])
        pose = native["world_from_camera"]
        if requested is not None and not np.allclose(
            pose, requested, rtol=0, atol=1e-6
        ):
            raise ValueError("Side camera did not reach the requested pose")
        for earlier in (*previous, *checked):
            if native["stamp"] <= earlier[0]["stamp"]:
                raise ValueError("Expected increasing return stamps")
            origin = earlier[0]["world_from_camera"][:3, 3]
            if np.linalg.norm(pose[:3, 3].astype(float) - origin) < 0.001:
                raise ValueError("Expected distinct camera poses")
            for a, b in zip(earlier, (native, detail), strict=True):
                if a["depth"].shape != b["depth"].shape or not np.allclose(
                    a["intrinsics"], b["intrinsics"], rtol=1e-7, atol=1e-5
                ):
                    raise ValueError("Return camera calibration changed")
        checked.append((native, detail))
    if len(checked) != required:
        raise ValueError("Incomplete return sequence")
    return checked


def unsplit_patches(patches, native_shape, detail):
    """Veto merged native proposals using only concurrent registered RGB-D.

    The caller has already checked registration. A second scale can expose
    two separate objects that touched at native resolution. No high-res ID,
    label or measurement may enter the native inventory.
    """
    from .room_supports import regions

    if not patches:
        return []
    view = _View(detail["depth"], detail["intrinsics"], detail["world_from_camera"])
    fine = regions(detail["rgb"], view, separate_surfaces=True) or []
    if len(fine) < 2:
        return list(patches)
    labels = np.zeros(view.depth.shape, np.int32)
    for i, patch in enumerate(fine, 1):
        if patch["partial"]:
            continue
        x, y, u, v = patch["box"]
        tile = labels[y:v, x:u]
        mask = patch["mask"]
        tile[mask] = np.where(tile[mask] == 0, i, -1)
    scale = view.depth.shape[0] / native_shape[0]
    keep = []
    for patch in patches:
        x, y, _, _ = patch["box"]
        dy, dx = np.nonzero(patch["mask"])
        observed = labels[
            ((dy + y + 0.5) * scale).astype(int), ((dx + x + 0.5) * scale).astype(int)
        ]
        counts = np.bincount(observed[observed > 0])
        if np.count_nonzero(counts >= max(12, 0.2 * len(dx))) < 2:
            keep.append(patch)
    return keep
