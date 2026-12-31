"""A bounded RGB-D observation of a verified relocation, scoped to a room ID.

The original descriptor stays immutable. Only an independently registered
move can write this observation. Later matches never train on themselves.
"""

from collections import Counter

import numpy as np

_LIMIT = 192
_MIN = 24


def _sample(camera, row):
    x, y, u, v = row["box"]
    mask = row.get("mask")
    if mask is None or row["partial"] or row.get("surface_reused"):
        return None
    view = camera.view
    depth = view.depth[y:v, x:u]
    dy, dx = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(dx) < _MIN:
        return None
    if len(dx) > _LIMIT:
        keep = np.linspace(0, len(dx) - 1, _LIMIT, dtype=int)
        dx, dy = dx[keep], dy[keep]
    px, py = x + dx, y + dy
    rays = np.column_stack((px, py, np.ones(len(px)))) @ view.rays.T
    xyz = view.origin + rays * depth[dy, dx, None]
    return np.column_stack((xyz, camera.rgb[py, px])).astype("<f4")


def _project(camera, patch):
    view = camera.view
    q = (patch[:, :3] - view.origin) @ view.rotation @ view.k.T
    z = q[:, 2]
    x, y = np.rint(q[:, :2] / np.maximum(z[:, None], 0.01)).astype(int).T
    h, w = view.depth.shape
    valid = (z > 0.01) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    observed = view.depth[y, x]
    valid &= np.isfinite(observed) & (observed > 0)
    same = valid & (np.abs(z - observed) < 0.003)
    color = np.abs(camera.rgb[y, x] - patch[:, 3:]).max(1) <= 18
    return x, y, same, color, valid & (observed > z + 0.008)


def _agrees(row, samples):
    mask = row.get("mask")
    if mask is None or row["partial"]:
        return False
    x, y, same, color = samples
    l, t, r, b = row["box"]
    inside = same & (x >= l) & (x < r) & (y >= t) & (y < b)
    inside[inside] &= mask[y[inside] - t, x[inside] - l]
    matched = inside & color
    if matched.sum() < max(16, 0.45 * len(x), 0.80 * inside.sum()):
        return False

    # The fresh silhouette must also be supported. Evaluate coverage on
    # a coarse grid because stored rays are sampled, never a full image.
    def cell(px, py):
        return (py * 4 // (b - t)) * 4 + px * 4 // (r - l)

    covered = np.bincount(cell(x[matched] - l, y[matched] - t), minlength=16) > 0
    dy, dx = np.nonzero(mask)
    return bool(
        covered[cell(dx, dy)].mean() >= 0.65
        and np.ptp(x[matched]) >= 0.5 * (r - l - 1)
        and np.ptp(y[matched]) >= 0.5 * (b - t - 1)
    )


class ReturnViews:
    def __init__(self, db, room, camera):
        self.room, self.camera = room, camera
        self.verified = {}
        self.cleared = set()
        self.saved = {}
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_return_views_v1'"
        ).fetchone():
            return
        cursor = db.execute(
            "SELECT id,points,embedding FROM room_return_views_v1 WHERE room=?", (room,)
        )
        while batch := cursor.fetchmany(64):
            self._load(batch)

    def _load(self, batch):
        # Keep the projection buffer bounded independently of room size.
        clouds, keys, vectors = [], [], []
        for key, data, vector in batch:
            if data is None and vector is None:
                self.cleared.add(key)
                continue
            if not isinstance(data, bytes) or not isinstance(vector, bytes):
                raise TypeError("Invalid registered view")
            points = np.frombuffer(data, dtype="<f4").reshape(-1, 6)
            embedding = np.frombuffer(vector, dtype="<f4")
            if not (_MIN <= len(points) <= _LIMIT and embedding.shape == (768,)):
                raise ValueError("Invalid registered view")
            keys.append(key)
            clouds.append(points)
            vectors.append(embedding)
        if not keys:
            return
        all_points = np.concatenate(clouds)
        features = np.stack(vectors)
        norms = np.einsum("ij,ij->i", features, features)
        if not np.isfinite(all_points).all() or not (np.abs(norms - 1) < 0.002).all():
            raise ValueError("Invalid registered view")
        *samples, free = _project(self.camera, all_points)
        offsets = np.cumsum([0, *map(len, clouds)])
        vacant = np.add.reduceat(free, offsets[:-1]) / np.diff(offsets)
        for n, key in enumerate(keys):
            if vacant[n] >= 0.60:
                self.cleared.add(key)
                continue
            sl = slice(offsets[n], offsets[n + 1])
            projection = tuple(a[sl] for a in samples)
            if vacant[n] > 0.35:
                # The fresh mask could cover only a surviving fragment.
                # Require at least 65% of the original surface to remain
                # plausible too. Unknown and nearer rays are not free space.
                x, y, same, color = projection
                projection = x, y, np.zeros_like(same), color
            self.saved[key] = (projection, vectors[n])

    def compare(self, supports, records, scores, current):
        if not self.saved:
            return
        rows = self.camera.detections if supports is None else supports.detections
        if any("embedding" not in d for d in rows):
            return
        embeddings = np.stack([d["embedding"] for d in rows])
        owners = Counter()
        choices = []
        ids = [j for j, r in enumerate(records) if r["id"] in self.saved]
        boxes = np.array([row["box"] for row in rows])
        for start in range(0, len(ids), 64):
            group = ids[start : start + 64]
            patches, vectors = zip(
                *(self.saved[records[j]["id"]] for j in group), strict=True
            )
            similar = np.stack(vectors) @ embeddings.T >= 0.86
            for j, projection, candidates in zip(group, patches, similar, strict=True):
                # Avoid a full box scan for a single visual match. For
                # crowded sets, eliminate spatially impossible candidates.
                if np.count_nonzero(candidates) > 1:
                    x, y, _, _ = projection
                    candidates &= (
                        (boxes[:, 0] <= x.max())
                        & (boxes[:, 2] > x.min())
                        & (boxes[:, 1] <= y.max())
                        & (boxes[:, 3] > y.min())
                    )
                matches = [
                    i
                    for i in np.flatnonzero(candidates)
                    if _agrees(rows[i], projection)
                ]
                owners.update(matches)
                if len(matches) == 1:
                    choices.append((matches[0], j))
        # Collect both directions before modifying any score so iteration
        # order can never break a tie between two remembered surfaces.
        for i, j in choices:
            if owners[i] != 1:
                continue
            old = records[j]
            key = old["id"]
            self.verified[key] = i
            if (
                not current
                or supports is None
                or rows[i].get("surface_reused")
                or old["name"]
                or old["dimensions"]
                or old["misses"]
                or scores[i, j] == np.float32(0.80)
                or i in supports.conflicts
                or supports.relocation is None
                or (i, key) in supports.relocation.blocked
                or supports._similarities is None
                or supports._similarities[i, j] < 0.84
                or "support_signature" not in rows[i]
            ):
                continue
            if np.count_nonzero(scores[i] >= 0.92) > int(
                scores[i, j] >= 0.92
            ) or np.count_nonzero(scores[:, j] >= 0.92) > int(scores[i, j] >= 0.92):
                continue
            scores[i, j] = max(scores[i, j], 0.98)

    def veto(self, matched, disputed, supports):
        for i, key in list(matched.items()):
            if supports is not None and (i, key) in supports.registered:
                continue
            if key in self.cleared or key in self.saved and self.verified.get(key) != i:
                self.camera.detections[i]["identity_disputed"] = True
                disputed.add(matched.pop(i))

    def store(self, db, supports, matched):
        if self.cleared:
            db.executemany(
                "UPDATE room_return_views_v1 SET points=NULL,embedding=NULL WHERE room=? AND id=? AND points IS NOT NULL",
                ((self.room, k) for k in self.cleared),
            )
        if supports is None:
            return
        for i, key in supports.registered:
            if matched.get(i) != key:
                continue
            row = supports.detections[i]
            points = _sample(self.camera, row)
            if points is None:
                continue
            db.execute(
                "CREATE TABLE IF NOT EXISTS room_return_views_v1(room TEXT NOT NULL,id INTEGER NOT NULL,points BLOB,embedding BLOB,PRIMARY KEY(room,id))"
            )
            db.execute(
                "INSERT OR REPLACE INTO room_return_views_v1 VALUES(?,?,?,?)",
                (
                    self.room,
                    key,
                    points.tobytes(),
                    row["embedding"].astype("<f4").tobytes(),
                ),
            )
