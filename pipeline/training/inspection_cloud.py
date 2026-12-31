"""Historical RGB-D surface reconstructions for frozen simulated inspections.

Every stored colour comes from a real ray corroborated by at least one other
camera location. Unobserved areas remain empty. These are preview IDs only.
"""

import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from .angle_survey import _LIMIT, _POINTS, _Capture, _separated
from .preview_detail import _frame
from .preview_memory import _stamp
from .room_inventory import _View

_POINT = np.dtype(
    [
        ("preview_id", "<i4"),
        ("xyz", "<f4", 3),
        ("rgb", "u1", 3),
        ("view", "u1"),
        ("pixel", "<i4", 2),
        ("witness", "u1"),
    ]
)
_MAX = 8 * _LIMIT * _POINTS
_GAP_M = 0.012  # Physical separation threshold shared with _separated.
_TABLE = """CREATE TABLE IF NOT EXISTS inspection_cloud_v1 (
 room TEXT NOT NULL, digest TEXT NOT NULL, stamp NUMERIC NOT NULL,
 n INTEGER NOT NULL, checksum BLOB NOT NULL, data BLOB NOT NULL,
 PRIMARY KEY(room,digest,stamp)) WITHOUT ROWID"""


def _scope(room, digest, stamp):
    if (
        not isinstance(room, str)
        or not room.strip()
        or not isinstance(digest, str)
        or len(digest) != 64
        or bytes.fromhex(digest).hex() != digest
    ):
        raise ValueError("Invalid room or preview reference")
    return room, digest, _stamp(stamp)


def _checksum(scope, data):
    # Accidentally moving a BLOB to another room or stamp must invalidate it.
    # SQLite NUMERIC can read an integral floating timestamp back as int.
    room, digest, stamp = scope
    tag = f"{digest}/{stamp.as_integer_ratio()}/{room}".encode()
    check = sha256(len(tag).to_bytes(8, "little") + tag)
    check.update(data)
    return check.digest()


def _project(view, xyz):
    cam = (xyz - view.origin) @ view.rotation
    uv = cam @ view.k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        # Keep each axis contiguous for the visibility mask and indexed reads.
        x = np.rint(uv[:, 0] / uv[:, 2])
        y = np.rint(uv[:, 1] / uv[:, 2])
    h, w = view.depth.shape
    take = np.flatnonzero((cam[:, 2] > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
    return take, x[take].astype(np.intp), y[take].astype(np.intp), cam[take, 2]


@dataclass(frozen=True)
class InspectionCloud:
    """Detached partial surfaces. A saved snapshot can never assert visibility."""

    room_id: str
    reference_digest: str
    stamp: int | float
    points: np.ndarray

    def __post_init__(self):
        scope = _scope(self.room_id, self.reference_digest, self.stamp)
        object.__setattr__(self, "stamp", scope[2])
        p = self.points
        if (
            not isinstance(p, np.ndarray)
            or p.dtype != _POINT
            or p.ndim != 1
            or len(p) > _MAX
            or not np.isfinite(p["xyz"]).all()
            or np.any(p["preview_id"] <= 0)
            or np.any(p["pixel"] < 0)
            or np.any(p["view"] >= 8)
            or np.any(p["witness"] >= 8)
            or np.any(p["view"] == p["witness"])
        ):
            raise ValueError("Invalid inspection points")
        # Immutable storage, including after a callback reuses its buffers.
        object.__setattr__(self, "points", np.frombuffer(p.tobytes(), dtype=_POINT))

    def surfaces(self):
        """Visible world-axis bounds in metres. No extrapolation through occlusion."""
        p = self.points
        order = np.argsort(p["preview_id"], kind="stable")
        keys, first, counts = np.unique(
            p["preview_id"][order], return_index=True, return_counts=True
        )
        xyz = p["xyz"][order]
        lo = np.minimum.reduceat(xyz, first, axis=0)
        hi = np.maximum.reduceat(xyz, first, axis=0)
        return [
            {
                "preview_id": int(k),
                "samples": int(n),
                "lower_m": a.tolist(),
                "upper_m": b.tolist(),
                "visible_span_m": (b - a).tolist(),
            }
            for k, n, a, b in zip(keys, counts, lo, hi, strict=True)
        ]

    def render(self, intrinsics, world_from_camera, shape):
        """Project historical rays to a virtual view. Zero IDs mean no data."""
        h, w = shape
        if (
            type(h) is not int
            or type(w) is not int
            or min(h, w) <= 0
            or h * w > 12_000_000
        ):
            raise ValueError("Invalid image size")
        rgb = np.zeros((h, w, 3), np.uint8)
        depth = np.zeros((h, w), np.float32)
        labels = np.zeros((h, w), np.int32)
        view = _View(depth, intrinsics, world_from_camera)
        take, x, y, z = _project(view, self.points["xyz"])
        # A nearer sample owns the pixel regardless of input order.
        order = np.lexsort((z, y * w + x))
        flat = (y * w + x)[order]
        front = order[np.flatnonzero(np.diff(flat, prepend=-1))]
        dst = y[front], x[front]
        p = self.points[take[front]]
        rgb[dst], depth[dst], labels[dst] = p["rgb"], z[front], p["preview_id"]
        return rgb, depth, labels

    def save(self, path):
        """Append one immutable observation to a separate local SQLite archive."""
        data = self.points.tobytes()
        with closing(sqlite3.connect(Path(path).absolute())) as db, db:
            db.execute(_TABLE)
            db.execute(
                "INSERT INTO inspection_cloud_v1 VALUES (?,?,?,?,?,?)",
                (
                    self.room_id,
                    self.reference_digest,
                    self.stamp,
                    len(self.points),
                    _checksum(
                        _scope(self.room_id, self.reference_digest, self.stamp), data
                    ),
                    data,
                ),
            )

    @classmethod
    def load(cls, path, *, room_id, reference_digest, stamp):
        scope = _scope(room_id, reference_digest, stamp)
        with closing(
            sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)
        ) as db:
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX * _POINT.itemsize + 65536)
            row = db.execute(
                "SELECT n,checksum,data FROM inspection_cloud_v1 WHERE room=? AND digest=? AND stamp=?",
                scope,
            ).fetchone()
        if row is None:
            raise KeyError("No reconstruction for this inventory")
        n, checksum, data = row
        if (
            type(n) is not int
            or not 0 <= n <= _MAX
            or not isinstance(data, bytes)
            or len(data) != n * _POINT.itemsize
            or _checksum(scope, data) != checksum
        ):
            raise ValueError("Damaged reconstruction")
        return cls(*scope, np.frombuffer(data, dtype=_POINT))


def _include_missing_sides(capture):
    """Offer one measured pixel per lateral extreme skipped by the survey cap.

    Row-major sampling always includes the first and last occupied scanlines.
    A curved or protruding side, however, can fall entirely between samples.
    Only extend the private archive capture, leaving its sampling offsets as
    the boundary between the original rays and these optional candidates.
    """
    extra = []
    for i in np.flatnonzero(np.diff(capture.offsets) == _POINTS):
        start, end = capture.offsets[i : i + 2]
        sampled = capture.pixels[start:end, 0]
        left, top, right, bottom = capture.rows[i]["box"]
        for x in (left, right - 1):
            if np.any(sampled == x):
                continue
            rows = np.flatnonzero(capture.labels[top:bottom, x] == i)
            if len(rows):
                extra.append((x, top + rows[len(rows) // 2]))
    if not extra or len(capture.pixels) + len(extra) > _LIMIT * _POINTS:
        return False
    pixels = np.asarray(extra, dtype=np.intp)
    x, y = pixels.T
    view = capture.view
    depth = view.depth[y, x]
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        return False
    rays = np.column_stack((x, y, np.ones(len(x)))) @ view.rays.T
    world = view.origin + rays[valid] * depth[valid, None]
    capture.pixels = np.concatenate((capture.pixels, pixels[valid]))
    capture.world = np.concatenate((capture.world, world))
    capture.colors = np.concatenate((capture.colors, capture.rgb[y, x][valid]))
    return True


def _owners(capture, rows, active, side):
    field = "relocated_side_box" if side else "box"
    entries = [
        (r["preview_id"], tuple(r[field]))
        for r in rows
        if r.get("preview_id") in active
        and type(r["preview_id"]) is int
        and r.get("partial") is False
        and r.get("depth_proposal") is True
        and not any(
            r.get(k) for k in ("uncertain", "identity_disputed", "recently_moved")
        )
        and (not side or "relocated_surface" in r)
    ]
    keys = Counter(k for k, b in entries)
    boxes = Counter(b for k, b in entries)
    proposals = Counter(tuple(r["box"]) for r in capture.rows)
    accepted = {b: k for k, b in entries if boxes[b] == proposals[b] == keys[k] == 1}
    lookup = np.array(
        [accepted.get(tuple(r["box"]), 0) for r in capture.rows] + [0, 0], np.int32
    )
    # Labels -2 and -1 denote overlaps and background. Check the original
    # proposal labels for rivals, including those without a live preview ID.
    labels = lookup[capture.labels]
    x, y = capture.pixels.T
    ids = labels[y, x]
    kernel = np.ones((3, 3), np.uint8)
    grid = labels.astype(np.float32)
    inside = (
        (ids > 0)
        & (cv2.erode(grid, kernel)[y, x] == ids)
        & (cv2.dilate(grid, kernel)[y, x] == ids)
    )
    edge = np.flatnonzero((ids > 0) & ~inside)
    if len(edge):
        proposals = np.pad(capture.labels, 1, constant_values=-1)
        ex, ey = x[edge] + 1, y[edge] + 1
        owner = proposals[ey, ex]
        support = np.ones(len(edge), np.uint8)
        rival = np.zeros(len(edge), bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                neighbor = proposals[ey + dy, ex + dx]
                same = neighbor == owner
                support += same
                rival |= ~same & (neighbor != -1)
        boundary = inside.copy()
        boundary[edge] = (support >= 4) & ~rival
        src = np.flatnonzero(boundary)
    else:
        src = np.flatnonzero(inside)
    return labels, src, inside[src]


def _attached_tips(capture, sources, points, split):
    """Require local 3-D continuity to an original corroborated source ray."""
    body, tips = points[:split], points[split:]
    keep = np.zeros(len(tips), bool)
    depth = capture.view.depth
    for i, tip in enumerate(tips):
        x, y = tip["pixel"]
        proposal = capture.labels[y, x]
        # Only the original samples in this proposal and camera can anchor
        # a tip. Other supplements must never support one another.
        start, end = np.searchsorted(
            sources[:split], capture.offsets[proposal : proposal + 2]
        )
        patch = body[start:end]
        adjacent = np.all(np.abs(patch["pixel"] - tip["pixel"]) <= 1, axis=1)
        near = patch[adjacent & (patch["preview_id"] == tip["preview_id"])]
        u, v = near["pixel"].T
        # A matching silhouette can hide a second surface. Require the
        # witness depth tolerance locally and the physical gap limit in 3-D.
        keep[i] = np.any(
            (np.abs(depth[v, u] - depth[y, x]) <= 0.002)
            & (np.linalg.norm(near["xyz"] - tip["xyz"], axis=1) < _GAP_M)
        )
    return tips[keep]


def _points(views, index, *, supplements=None):
    a, labels, src, core = views[index]
    x, y = a.pixels[src].T
    ids = labels[y, x]
    xyz = a.world[src]
    colors = a.colors[src]
    confirmed = np.full(len(src), -1, np.int16)
    conflict = np.zeros(len(src), bool)
    for j, (b, other, _, _) in enumerate(views):
        if j == index or np.linalg.norm(a.view.origin - b.view.origin) < 0.001:
            continue
        take, u, v, z = _project(b.view, xyz)
        seen = b.view.depth[v, u]
        valid = np.isfinite(seen) & (seen > 0)
        delta = seen - z
        agrees = valid & (np.abs(delta) <= 0.002)
        target_ids = other[v, u]
        match = target_ids == ids[take]
        # Gather contiguous RGB triples, keeping the signed source colours.
        pixels = v * b.rgb.shape[1] + u
        observed = b.rgb.reshape(-1, 3).take(pixels, axis=0)
        difference = observed - colors.take(take, axis=0)
        red, green, blue = np.abs(difference).T
        similar = (red <= 25) & (green <= 25) & (blue <= 25)
        # A nearer object may occlude this sample. Measured free space or a
        # conflicting ID at the same depth contradicts it.
        conflict[take] |= (valid & (delta > 0.003)) | (
            agrees & ~match & (target_ids > 0)
        )
        confirmed[take[agrees & match & similar]] = j
    valid = (confirmed >= 0) & ~conflict
    p = np.empty(valid.sum(), dtype=_POINT)
    p["preview_id"], p["xyz"], p["rgb"] = ids[valid], xyz[valid], colors[valid]
    p["view"], p["pixel"], p["witness"] = index, a.pixels[src[valid]], confirmed[valid]
    if supplements is not None and len(a.pixels) > a.offsets[-1]:
        # Appended rays stay last through the two stable source filters.
        sources = src[valid]
        split = np.searchsorted(sources, a.offsets[-1])
        if split < len(p):
            tips = _attached_tips(a, sources, p, split)
            if len(tips):
                supplements.append(tips)
            return p[:split], core[valid][:split]
    return p, core[valid]


def reconstruct(frames, reports, inventory, *, sides=()):
    """Called with snapshots owned by one RoomMapper inspection only."""
    primary = len(reports)
    if (
        not 1 <= primary <= 4
        or len(sides) > 4
        or len(frames) != primary + len(sides)
        or not inventory["live"]
    ):
        raise ValueError("Expected one live inventory sweep")
    scope = _scope(
        inventory["room_id"], inventory["reference_digest"], inventory["stamp"]
    )
    active = {
        r["preview_id"]
        for r in inventory["records"]
        if r["current"] and r["last_seen"] == scope[2]
    }
    views = []
    extended = False
    last = None
    for i, (frame, r) in enumerate(zip(frames, [*reports, *sides], strict=True)):
        f = _frame(frame, snapshot=False)
        stamp = _stamp(f["stamp"])
        side = i >= primary
        if (
            (last is not None and stamp <= last)
            or r["reference_stamp"] != reports[0]["reference_stamp"]
            or r["stamp"] != (scope[2] if side else stamp)
            or (i == primary - 1 and stamp != scope[2])
        ):
            raise ValueError("Inconsistent inspection stamps")
        if side and any(
            row.get("relocated_side_stamp") != stamp
            for row in r["regions"]
            if "relocated_surface" in row
        ):
            raise ValueError("Mismatched side observation")
        last = stamp
        capture = _Capture(f, geometry_only=True)
        extended |= _include_missing_sides(capture)
        views.append((capture, *_owners(capture, r["regions"], active, side)))
    options = {"supplements": []} if extended else {}
    points, core = zip(
        *(_points(views, i, **options) for i in range(len(views))), strict=True
    )
    kept = _connected_samples(
        np.concatenate(points),
        views[primary - 1][0].view,
        core=np.concatenate(core),
        **options,
    )
    return InspectionCloud(*scope, kept)


def _coherent(view, xyz):
    if _separated(view, xyz):
        return False
    # A diagonal split can leave overlapping X and Y ranges. Check the
    # horizontal footprint too. Dilate at half the 12 mm split distance,
    # or 1.5 pixels when sampling is coarse. Bounded row-major sampling
    # can skip every second ray, leaving a diagonal stride of sqrt(8).
    # This mask is only a veto. It cannot introduce interpolated points.
    depth = (xyz - view.origin) @ view.rotation[:, 2]
    pitch = depth.max() / min(view.k[0, 0], view.k[1, 1])
    # Reduce over contiguous coordinate rows in both core and edge checks.
    xy = xyz[:, :2].T.copy()
    cells = np.rint((xy - xy.min(axis=1, keepdims=True)) / max(0.001, pitch / 4))
    if cells.max() > 2048:
        return False
    x, y = cells.astype(np.int32)
    grid = np.zeros((y.max() + 1, x.max() + 1), np.uint8)
    grid[y, x] = 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    n, labels = cv2.connectedComponents(cv2.dilate(grid, kernel), connectivity=8)
    if n <= 2:
        return True
    # A single disconnected speck must not cause a second object claim.
    # Apply the same 24-ray evidence minimum to each competing group.
    return np.count_nonzero(np.bincount(labels[y, x]) >= 24) <= 1


def _anchored_layers(points, sampled, core, tips):
    """Reject height bands separated from every interior ray by a 12 mm gap."""
    z = points["xyz"][sampled, 2]
    if np.ptp(z) < _GAP_M:
        return sampled, tips
    # XY coherence cannot distinguish stacked surfaces in one silhouette.
    # Split only at a physical gap, so a measured slope can span many layers.
    heights = np.sort(z)
    cuts = heights[1:][np.diff(heights) >= _GAP_M]
    if not len(cuts):
        return sampled, tips
    band = np.searchsorted(cuts, z, side="right")
    anchored = np.zeros(len(cuts) + 1, dtype=bool)
    anchored[band[core[sampled]]] = True
    attached = anchored[band]
    if len(tips) and not attached.all():
        # A tip could have relied on a discarded sample only within the
        # 3-D attachment radius. Never let tips bridge an ordinary gap.
        height = points["xyz"][tips, 2]
        uncertain = np.any(np.abs(height[:, None] - z[~attached]) < _GAP_M, axis=1)
        tips = tips[~uncertain]
    return sampled[attached], tips


def _connected_samples(points, view, *, core=None, supplements=()):
    """Require a coherent core before accepting any corroborated edges."""
    original = len(points)
    if supplements:
        # Stable grouping leaves optional extrema last within each ID.
        points = np.concatenate((points, *supplements))
    order = np.argsort(points["preview_id"], kind="stable")
    first, counts = np.unique(
        points["preview_id"][order], return_index=True, return_counts=True
    )[1:]
    keep = np.zeros(len(points), bool)
    for start, count in zip(first, counts, strict=True):
        indices = order[start : start + count]
        sampled = indices
        if supplements and indices[-1] >= original:
            sampled = indices[: np.searchsorted(indices, original)]
        interior = sampled if core is None else sampled[core[sampled]]
        if len(interior) < 24 or not _coherent(
            view, points["xyz"][interior].astype(float)
        ):
            continue
        if len(sampled) > len(interior):
            if not _coherent(view, points["xyz"][sampled].astype(float)):
                keep[interior] = True
                continue
            attached, tips = _anchored_layers(
                points, sampled, core, indices[len(sampled) :]
            )
            if len(attached) < len(sampled):
                # Pruning an edge may expose a horizontal split.
                if not _coherent(view, points["xyz"][attached].astype(float)):
                    keep[interior] = True
                    continue
                sampled = attached
                indices = np.concatenate((attached, tips))
        # An optional tip can neither rescue a vetoed surface nor displace
        # a previously accepted edge. Only affected IDs need a third check.
        if len(indices) > len(sampled) and not _coherent(
            view, points["xyz"][indices].astype(float)
        ):
            keep[sampled] = True
        else:
            keep[indices] = True
    return points[keep]
