"""Synthetic, stationary archive sweeps for PR #55. No model or scans needed.

All cameras see the same thin horizontal plates. A repeatable band at one
edge of some plates returns RGB but no depth. Full analytic bounds stay in
the grader, so unobservable edges contribute to both span and centre error.
"""

from hashlib import sha256

import numpy as np

from pipeline.training.angle_survey import _Capture

# Synthetic pinholes (fx, fy, cx, cy), in pixels at 640 x 480.
PROFILES = {
    "normal": (505.0, 510.0, 320.0, 240.0),
    "wide": (416.0, 401.0, 312.0, 243.0),
    "coarse": (340.0, 352.0, 326.0, 235.0),
}
# The mapper grader expects three earlier observations before the four views
# in the reconstruction. Each entry is a distinct camera translation in mm.
_OFFSETS = ((0, 0), (2, -3), (-3, 4), (1, 2), (-6, -3), (7, 1), (3, -5))


def _layout():
    rng = np.random.default_rng(55)
    y, x = np.indices((16, 20)).reshape(2, -1)
    centres = np.column_stack(((x - 9.5) * 0.058, (7.5 - y) * 0.053, np.full(320, 0.1)))
    # Randomize the grader's owner order independently of detector traversal.
    rng.shuffle(centres)
    half = rng.uniform([0.045, 0.038, 0], [0.049, 0.042, 0], centres.shape) / 2
    bounds = list(zip(centres - half, centres + half, strict=True))
    # 100 clean plates, 180 moderate and 40 severe gaps, alternating sides.
    gaps = np.r_[np.zeros(100), rng.uniform(4, 9, 180), rng.uniform(17, 19, 40)]
    gaps[::2] *= -1
    rng.shuffle(gaps)
    return bounds, gaps * 0.001


def gap_groups():
    """Withheld missing-depth groups in truth owner order for scoring only."""
    _, gaps = _layout()
    return np.select(
        [gaps == 0, np.abs(gaps) < 0.010], ["clean", "moderate"], default="severe"
    )


def _render(profile, stamp, bounds, gaps):
    fx, fy, cx, cy = PROFILES[profile]
    dx, dy = np.multiply(_OFFSETS[stamp], 0.001)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[:3, 3] = dx, dy, 1.1
    depth = np.full((480, 640), 1.1, np.float32)
    rgb = np.zeros((*depth.shape, 3), np.uint8)
    owners = np.full(depth.shape, -1, np.int32)
    boxes = []
    # At a depth of exactly 1 m the world coordinates project affinely.
    for i, ((lo, hi), gap) in enumerate(zip(bounds, gaps, strict=True)):
        x, u = np.ceil((np.array([lo[0], hi[0]]) - dx) * fx + cx).astype(int)
        y, v = np.ceil((dy - np.array([hi[1], lo[1]])) * fy + cy).astype(int)
        boxes.append((x, y, u, v))
        owners[y:v, x:u] = i
        rgb[y:v, x:u] = (96, 140, 80)
        depth[y:v, x:u] = 1.0
        if gap:
            edge = lo[0] if gap > 0 else hi[0]
            cut = int(np.ceil((edge + gap - dx) * fx + cx))
            band = slice(x, cut) if gap > 0 else slice(cut, u)
            depth[y:v, band] = 0
    frame = {
        "stamp": stamp,
        "world_from_camera": pose,
        "intrinsics": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
        "rgb": rgb,
        "depth": depth,
    }
    for array in (rgb, depth, frame["intrinsics"], pose, owners):
        array.setflags(write=False)
    return frame, boxes, owners


def _match(positions, anchors, view):
    depth = (positions - view.origin) @ view.rotation[:, 2]
    pitch = depth / min(view.k[0, 0], view.k[1, 1])
    near = np.linalg.norm(positions[:, None] - anchors, axis=2) <= 3 * pitch[:, None]
    i, j = np.nonzero(near & (near.sum(0) == 1) & (near.sum(1)[:, None] == 1))
    return dict(zip(i.tolist(), (j + 1).tolist(), strict=True))


def _reports(frames):
    """Bind only unique static depth proposals within three pixels of an anchor.

    The archive comparison freezes these observations. This association is
    intentionally limited to static plates and does not grade live tracking.
    """
    reports = []
    for frame in frames:
        capture = _Capture(frame, geometry_only=True)
        rows = capture.rows
        positions = np.array([row["position"] for row in rows]).reshape(-1, 3)
        if not reports:
            anchors = positions
        ids = _match(positions, anchors, capture.view)
        regions = [
            {
                "box": row["box"],
                "position": row["position"],
                "partial": row["partial"],
                "depth_proposal": True,
                "preview_id": ids.get(index),
            }
            for index, row in enumerate(rows)
        ]
        reports.append(
            {"stamp": frame["stamp"], "reference_stamp": 0, "regions": regions}
        )
    return reports


def scene(profile):
    """Return grade_cloud inputs and the last inspection's live inventory."""
    bounds, gaps = _layout()
    samples = [_render(profile, t, bounds, gaps) for t in range(len(_OFFSETS))]
    frames = [s[0] for s in samples]
    reports = _reports(frames)
    last_seen = {
        r["preview_id"]: report["stamp"]
        for report in reports
        for r in report["regions"]
        if r["preview_id"] is not None
    }
    stamp = reports[-1]["stamp"]
    inventory = {
        "room_id": f"synthetic-{profile}",
        "reference_digest": sha256(frames[0]["depth"].tobytes()).hexdigest(),
        "stamp": stamp,
        "live": True,
        "records": [
            {"preview_id": k, "last_seen": t, "current": t == stamp}
            for k, t in last_seen.items()
        ],
    }
    return samples, reports, inventory, bounds
