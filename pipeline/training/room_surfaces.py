"""Conservative visible surface bounds from registered RGB-D observations.

An envelope is advisory. Its axes are fixed to the room. It does not measure
hidden backs, infer orientation, or replace a trusted physical dimension.
"""

import numpy as np

from .room_reprojection import N

MAX_VIEWS = 6


def _encode(projection, i):
    raw = projection.capture(i)
    if raw is None:
        return None
    view = projection.view
    item = projection.detections[i]
    points = np.frombuffer(raw, dtype="<f4").reshape(N, 6)
    sample = np.column_stack((points[:, :3], points[:, 3] >= 0))
    matrix = view.k @ view.rotation.T
    return (
        np.concatenate((matrix.ravel(), view.origin, item["box"], sample.ravel()))
        .astype("<f4")
        .tobytes()
    )


def _decode(blob):
    data = np.frombuffer(blob, dtype="<f4")
    if data.size != 16 + 4 * N or not np.isfinite(data).all():
        raise ValueError("Invalid measured room surface")
    table = data[16:].reshape(N, 4)
    valid = table[:, 3]
    if not np.isin(valid, (0, 1)).all() or valid.sum() < N * 0.6:
        raise ValueError("Invalid measured room samples")
    return data[:9].reshape(3, 3), data[9:12], data[12:16], table[valid > 0, :3]


def _inside(points, view):
    matrix, origin, box, _ = view
    q = (points - origin) @ matrix.T
    z = q[:, 2]
    xy = q[:, :2] / np.maximum(z, 1e-6)[:, None]
    return (z > 0.01) & (xy >= box[:2] - 1).all(1) & (xy < box[2:] + 1).all(1)


def estimate(blobs):
    """Require parallax, mutual support and overlapping image footprints."""
    views = [_decode(blob) for blob in blobs]
    if len(views) < 2:
        return None
    latest = views[-1]
    centre = np.median(latest[3], axis=0)
    compatible = [latest]
    for prior in reversed(views[:-1]):
        # Once an object moves, never combine its old and new footprints.
        if (
            _inside(latest[3], prior).mean() < 0.25
            or _inside(prior[3], latest).mean() < 0.25
        ):
            break
        compatible.append(prior)
    if len(compatible) < 2:
        return None
    rays = centre - np.stack([v[1] for v in compatible])
    norms = np.linalg.norm(rays, axis=1)
    if np.min(norms) < 0.05:
        return None
    rays /= norms[:, None]
    separation = np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1, 1)))
    if separation < 15:
        return None
    points = np.concatenate([v[3] for v in compatible])
    support = np.logical_and.reduce([_inside(points, v) for v in compatible])
    if support.sum() < max(60, len(points) * 0.25):
        return None
    low, high = np.quantile(points[support], [0.025, 0.975], axis=0)
    if np.min(high - low) < 0.002:
        return None
    return {
        "min_xyz_m": low.tolist(),
        "max_xyz_m": high.tolist(),
        "span_m": (high - low).tolist(),
        "views": len(compatible),
        "separation_deg": float(separation),
        "samples": int(support.sum()),
    }


def store(db, room, revision, projection, answers):
    db.execute(
        "CREATE TABLE IF NOT EXISTS room_surfaces_v1("
        "room TEXT NOT NULL,id INTEGER NOT NULL,revision INTEGER NOT NULL,"
        "sample BLOB NOT NULL,PRIMARY KEY(room,id,revision))"
    )
    for i, key in enumerate(answers):
        if key is None:
            continue
        data = _encode(projection, i)
        if data is None:
            if not projection.detections[i]["partial"]:
                db.execute(
                    "DELETE FROM room_surfaces_v1 WHERE room=? AND id=?", (room, key)
                )
            continue
        previous = db.execute(
            "SELECT revision,sample FROM room_surfaces_v1 WHERE room=? AND id=? "
            "ORDER BY revision DESC LIMIT 1",
            (room, key),
        ).fetchone()
        if previous:
            old = _decode(previous[1])
            new = _decode(data)
            moved = (
                _inside(new[3], old).mean() < 0.25 or _inside(old[3], new).mean() < 0.25
            )
            if moved:
                db.execute(
                    "DELETE FROM room_surfaces_v1 WHERE room=? AND id=?", (room, key)
                )
            elif np.linalg.norm(old[1] - new[1]) < 0.01:
                db.execute(
                    "DELETE FROM room_surfaces_v1 WHERE room=? AND id=? AND revision=?",
                    (room, key, previous[0]),
                )
        db.execute(
            "INSERT INTO room_surfaces_v1 VALUES(?,?,?,?)",
            (room, key, revision, data),
        )
        db.execute(
            "DELETE FROM room_surfaces_v1 WHERE room=? AND id=? AND revision IN "
            "(SELECT revision FROM room_surfaces_v1 WHERE room=? AND id=? "
            "ORDER BY revision DESC LIMIT -1 OFFSET ?)",
            (room, key, room, key, MAX_VIEWS),
        )


def attach(db, room, records):
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_surfaces_v1'"
    ).fetchone():
        return
    groups = {}
    for key, sample in db.execute(
        "SELECT id,sample FROM room_surfaces_v1 WHERE room=? ORDER BY id,revision",
        (room,),
    ):
        groups.setdefault(key, []).append(sample)
    for record in records:
        if record["id"] in groups:
            record["surface_estimate"] = estimate(groups[record["id"]])
