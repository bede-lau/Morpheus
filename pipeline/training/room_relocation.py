"""Reciprocal association of displaced, measured foregrounds in a Z-up room.

The reference uses the orientation of the room, without its absolute position.
It is only evidence for translations. A rotation can make a match inconclusive.
"""

import math

import cv2
import numpy as np

_WIDTH = 3 + 12 * 12 * 5
_BLANK = np.zeros(_WIDTH, dtype="<f4")


def separate(view, patch):
    """Split a connected silhouette only across a measured gap on the worktop."""
    x, y, u, v = patch["box"]
    if max(u - x, v - y) < 20:
        return [patch]
    b, a = np.nonzero(patch["mask"])
    if len(a) < 200:
        return [patch]
    z = view.depth[y + b, x + a]
    xy = (view.rays[:2] @ np.stack([a + x, b + y, np.ones_like(a)])) * z
    # Ignore holes smaller than four projected pixels. Keep at least 20%
    # of the samples on each side, so a few bad rays cannot cut an object.
    k = max(100, len(a) // 5)
    pitch = float(z.max()) / min(view.k[0, 0], view.k[1, 1])
    # A subset spanning each axis has gaps at least as large as the
    # complete sorted cloud. Only skip the full sort if even this bound
    # rules out both splitting and a narrow-gap veto on either axis.
    if len(a) >= 512:
        coarse = np.sort(xy[:, ::8], axis=1)
        limit = min(max(0.01, 4 * pitch), max(0.012, 2 * pitch))
        if (
            (coarse[:, 0] - xy.min(axis=1)).max() < limit
            and (xy.max(axis=1) - coarse[:, -1]).max() < limit
            and np.diff(coarse, axis=1).max() < limit
        ):
            return [patch]
    axis_values = np.sort(xy, axis=1)
    gaps = np.diff(axis_values[:, k - 1 : len(a) - k + 1], axis=1)
    axis, offset = np.unravel_index(gaps.argmax(), gaps.shape)
    gap = gaps[axis, offset]
    if gap < max(0.01, 4 * pitch):
        # A narrow break cannot justify creating two instances. But an
        # anchor jumping across it may now describe a neighbouring item.
        # Carry this frame's measured interval as a veto, never a match.
        if gap >= max(0.012, 2 * pitch):
            line = axis_values[axis] + view.origin[axis]
            cut = k - 1 + offset
            interval = (int(axis), line[0], line[cut], line[cut + 1], line[-1])
            return [{**patch, "surface_gap": interval}]
        return [patch]
    left = xy[axis] <= axis_values[axis, k - 1 + offset]
    parts = []
    for subset in (left, ~left):
        px, py = a[subset], b[subset]
        l, r = int(px.min()), int(px.max()) + 1
        t, h = int(py.min()), int(py.max()) + 1
        if min(r - l, h - t) < 6 or len(px) < 0.1 * (r - l) * (h - t):
            return [patch]
        mask = np.zeros((h - t, r - l), bool)
        mask[py - t, px - l] = True
        parts.append(
            {
                "box": (x + l, y + t, x + r, y + h),
                "mask": mask,
                "partial": False,
                "support_z": patch.get("support_z"),
            }
        )
    return parts


def top_heights(view, patch):
    """Two robust upper heights relative to the observed horizontal support."""
    level = patch.get("support_z")
    if level is None or patch.get("partial"):
        return None
    x, y, _, _ = patch["box"]
    b, a = np.nonzero(patch["mask"])
    if len(a) < 100:
        return None
    a += x
    b += y
    rays = view.rays[2]
    z = (rays[0] * a + rays[1] * b + rays[2]) * view.depth[b, a]
    lo, hi = np.percentile(z + view.origin[2] - level, [95, 99])
    if 0.010 <= lo <= hi <= 0.28:
        return float(lo), float(hi)
    return None


def profile(rgb, view, p):
    """Pool occupancy, relative height and colour on an object-centred XY grid."""
    x, y, _, _ = p["box"]
    b, a = np.nonzero(p["mask"])
    if len(a) < 100:
        return None
    skip = max(1, (len(a) + 1535) // 1536)
    a, b = a[::skip] + x, b[::skip] + y
    xyz = (view.rays @ np.stack([a, b, np.ones_like(a)])) * view.depth[b, a]
    if not np.isfinite(xyz).all():
        return None
    low, high = np.percentile(xyz, [2, 98], axis=1)
    spans = high - low
    m = max(spans[:2])
    if m < 0.018 or max(spans) > 5:
        return None
    ix, iy = np.clip(
        ((xyz[:2] - (low[:2] + high[:2])[:, None] / 2) * 10 / m + 6).astype(int), 0, 11
    )
    k = iy * 12 + ix
    z = (xyz[2] - low[2]) / m
    color = rgb[b, a].astype("f") / 255
    data = (
        np.stack(
            [
                np.bincount(k, weights=c, minlength=144)
                for c in [np.ones(len(k)), z, *color.T]
            ],
            axis=1,
        )
        .astype("f")
        .reshape(12, 12, 5)
    )
    data = cv2.GaussianBlur(data, (5, 5), 0.8, borderType=cv2.BORDER_CONSTANT)
    data[:, :, 1] *= 2
    flat = data.flatten()
    return np.r_[spans, flat / np.linalg.norm(flat)].astype("<f4")


class Relocation:
    """Immutable per-ID measurements and single-frame candidate links."""

    def __init__(self, *, check_height=False, match_height=False):
        self.prior = {}
        self.match_height = match_height
        self.heights = {} if check_height or match_height else None
        self.links = set()
        self.blocked = set()

    def load(self, db, room):
        if self.heights is not None:
            db.execute(
                "CREATE TABLE IF NOT EXISTS room_top_v1(room TEXT NOT NULL,id INTEGER NOT NULL,p95 REAL NOT NULL,p99 REAL NOT NULL,PRIMARY KEY(room,id))"
            )
            for key, lo, hi in db.execute(
                "SELECT id,p95,p99 FROM room_top_v1 WHERE room=?", (room,)
            ):
                if not 0.010 <= lo <= hi <= 0.28:
                    raise ValueError("Invalid support-relative heights")
                self.heights[key] = (lo, hi)
        db.execute(
            "CREATE TABLE IF NOT EXISTS room_profile_v1(room TEXT NOT NULL,id INTEGER NOT NULL,data BLOB NOT NULL,PRIMARY KEY(room,id))"
        )
        for key, blob in db.execute(
            "SELECT id,data FROM room_profile_v1 WHERE room=?", (room,)
        ):
            vec = np.frombuffer(blob, dtype="<f4")
            if (
                vec.shape != (_WIDTH,)
                or not np.isfinite(vec).all()
                or (vec[:3] < 0).any()
                or max(vec[:3]) > 5
                or abs(vec[3:] @ vec[3:] - 1) > 0.002
            ):
                raise ValueError("Invalid room surface profile")
            self.prior[key] = vec

    def store(self, db, room, detections, answer, novel):
        if self.heights is not None:
            db.executemany(
                "INSERT INTO room_top_v1 VALUES (?,?,?,?)",
                (
                    (room, answer[i], *detections[i]["top_heights"])
                    for i in novel
                    if answer[i] is not None and "top_heights" in detections[i]
                ),
            )
        db.executemany(
            "INSERT INTO room_profile_v1 VALUES(?,?,?)",
            (
                (room, answer[i], detections[i]["profile"].tobytes())
                for i in novel
                if answer[i] is not None and "profile" in detections[i]
            ),
        )

    def height_conflict(self, row, old):
        """Withhold a translation when the upper surface changed consistently."""
        if self.heights is None or "top_heights" not in row or row.get("partial"):
            return False
        prior = self.heights.get(old["id"])
        if prior is None or row["position"] is None or old["position"] is None:
            return False
        current = row["top_heights"]
        lo, hi = current[0] - prior[0], current[1] - prior[1]
        if self.match_height and min(abs(lo), abs(hi)) > 0.001:
            # A near-identical normalized surface can be a differently sized
            # copy occupying the very same spot. Compare relative heights
            # symmetrically and only when both quantiles show the same scale.
            now = row.get("profile")
            then = self.prior.get(old["id"])
            if now is not None and then is not None and now[3:] @ then[3:] >= 0.95:
                a, b = (math.log(x / y) for x, y in zip(current, prior, strict=True))
                if min(abs(a), abs(b)) > 0.015 and abs(a - b) < 0.015:
                    return True
        if math.dist(row["position"], old["position"]) <= 0.10:
            return False
        margin = max(0.002, 0.05 * min(current[1], prior[1]))
        return lo * hi > 0 and min(abs(lo), abs(hi)) > margin and abs(lo - hi) < 0.001

    def scale_conflict(self, row, old):
        """Reject an apparent translation between differently scaled copies."""
        now = row.get("profile")
        then = self.prior.get(old["id"])
        if (
            now is None
            or then is None
            or row["position"] is None
            or old["position"] is None
            or math.dist(row["position"], old["position"]) <= 0.10
            or now[3:] @ then[3:] < 0.95
        ):
            return False
        # The descriptor grid is normalized for size. Only compare extents
        # on similarly oriented, well measured surfaces. A single shrinking
        # axis can be caused by viewpoint or occlusion.
        a, b = now[:3], then[:3]
        if min(a.min(), b.min()) < 0.01:
            return False
        small, large = (a, b) if a[0] < b[0] else (b, a)
        return bool(
            np.all(large - small > 0.003)
            and np.all(large > 1.08 * small)
            and np.ptp(large / small) < 0.05
        )

    def _height_matches(
        self, detections, records, quality, shape, colors, visual, extent
    ):
        """Compare registered, upright objects. Missing heights never weaken rivals."""
        current = np.asarray(
            [d.get("top_heights", (0, 0)) for d in detections], dtype=np.float32
        )
        prior = np.asarray(
            [self.heights.get(r["id"], (0, 0)) for r in records], dtype=np.float32
        )
        measured = (current[:, 0, None] > 0) & (prior[:, 0] > 0)
        error = np.maximum(
            np.abs(current[:, 0, None] - prior[:, 0]),
            np.abs(current[:, 1, None] - prior[:, 1]),
        )
        # Discount an inconsistent pair by at most 0.12. Do not let geometry
        # alone create a candidate or remove a close unmeasured competitor.
        adjusted = quality - np.where(measured, np.minimum(0.12, 20 * error), 0)
        ok = (
            measured
            & (error < 0.001)
            & (shape >= 0.90)
            & (colors >= 0.85)
            & (visual >= 0.80)
            & (extent <= 0.18)
            & (quality >= 0.88)
        )
        for values, mask in ((adjusted, ok), (adjusted.T, ok.T)):
            if values.shape[1] > 1:
                mask &= values >= np.partition(values, -2, axis=1)[:, -2, None] + 0.025
        return ok

    def propose(self, detections, records, signatures, visual, scores):
        """Score all competitors before excluding protected or unavailable owners."""
        self.links.clear()
        self.blocked.clear()
        if (
            not self.prior
            or visual is None
            or not any("profile" in d for d in detections)
        ):
            return
        a = np.stack([d.get("profile", _BLANK) for d in detections])
        b = np.stack([self.prior.get(r["id"], _BLANK) for r in records])
        shape = a[:, 3:] @ b[:, 3:].T
        blank = np.zeros(219, dtype=np.float32)
        colors = (
            np.stack([d.get("support_signature", blank)[:-3] for d in detections])
            @ np.stack([signatures.get(r["id"], blank)[:-3] for r in records]).T
        )
        # A cloudy view or legacy identity must still be allowed to block a twin.
        incomplete = (shape == 0) | (colors == 0)
        uncertain = incomplete & (visual >= 0.87)
        extent = np.zeros_like(shape)
        for axis in range(3):
            x, y = a[:, axis, None], b[None, :, axis]
            np.maximum(extent, np.abs(x - y) / (0.015 + np.maximum(x, y)), out=extent)
        quality = 0.46 * shape + 0.22 * visual + 0.17 * colors + 0.15 * (1 - extent)
        # Size varies with the visible face. Only use it to veto an existing
        # strong texture match when there is an actual visual competitor.
        similar = (visual >= 0.90) & ((colors >= 0.80) | (visual >= 0.94))
        ok = (
            (shape >= 0.95)
            & (colors >= 0.93)
            & (extent <= 0.08)
            & (visual >= 0.84)
            & (quality >= 0.925)
        )
        # Keep a margin in each direction even for otherwise ineligible matches.
        for values, mask in ((quality, ok), (quality.T, ok.T)):
            if values.shape[1] > 1:
                mask &= values >= np.partition(values, -2, axis=1)[:, -2, None] + 0.025
        if self.match_height:
            extra = self._height_matches(
                detections, records, quality, shape, colors, visual, extent
            )
            # Preserve the original reciprocal winners and ambiguity vetoes.
            reserved = ok | (scores >= 0.90)
            ok |= extra & ~reserved.any(axis=1)[:, None] & ~reserved.any(axis=0)
        # The previous occupant can resemble the arriving item, and the
        # proposed owner may still be at home. Check both ends of each move
        # against every observed position, including unresolved detections.
        for i, j in zip(*np.nonzero(ok | (scores >= 0.95)), strict=True):
            row, old = detections[i], records[j]
            x, y = row["position"], old["position"]
            if x is None or y is None or math.dist(x, y) <= 0.10:
                continue
            occupied = any(
                detections[k]["position"] is not None
                and math.dist(detections[k]["position"], y) < 0.06
                for k in np.flatnonzero(visual[:, j] >= 0.84)
            ) or any(
                records[k]["position"] is not None
                and math.dist(records[k]["position"], x) < 0.06
                for k in np.flatnonzero(visual[i] >= 0.84)
            )
            alias = np.count_nonzero(similar[i]) > int(
                similar[i, j]
            ) or np.count_nonzero(similar[:, j]) > int(similar[i, j])
            # An occupied location only challenges continuity if the old
            # owner was actually visible last time. After a gap a new
            # occupant is expected. Preserve independent visual returns,
            # but do not let this rescue override the uncertainty.
            if occupied or (alias and not ok[i, j]):
                if old.get("status", "visible") != "visible":
                    continue
                self.blocked.add((i, old["id"]))
                continue
            if (
                ok[i, j]
                and alias
                and len(records) >= 96
                and old.get("status", "visible") != "visible"
            ):
                # A gap breaks continuity. In dense clutter even a reciprocal
                # winner can just be the better-lit copy. Leave both owners
                # in competition for independent registration instead.
                continue
            if (
                not ok[i, j]
                or old["name"]
                or old["dimensions"]
                or row["partial"]
                or row.get("surface_reused")
                or uncertain[i].any()
                or uncertain[:, j].any()
                or scores[i, j] == np.float32(0.80)
                or np.count_nonzero(scores[i] >= 0.90) > int(scores[i, j] >= 0.90)
                or np.count_nonzero(scores[:, j] >= 0.90) > int(scores[i, j] >= 0.90)
            ):
                continue
            # This only proposes a match. Reprojection, reciprocal identity
            # checks, stale revisions and cache-owner checks still run.
            self.links.add((i, old["id"]))
            scores[i, j] = max(scores[i, j], 0.965)
