"""Discover objects above several measured horizontal surfaces in a Z-up room.

The floor may be the largest plane even when the items are on a desk. Keep
the live boxes, supplement them with isolated regions, and retain an immutable
colour and shape reference for uncertain cross-position matches.
"""

import math

import cv2
import numpy as np

from .dense_rgb import _describe_many

_BINS = 6
_WIDTH = _BINS**3 + 3


def _depth_noise(z):
    """Estimate substantial depth jitter in metres, cancelling linear slopes."""
    h, w = z.shape
    if min(h, w) < 5:
        return 0.0
    rows = slice(None, None, max(1, h // 48))
    step = max(1, w // 64)
    a, b, c = (z[rows, i : w - 2 + i : step] for i in range(3))
    valid = (
        (a > 0) & (b > 0) & (c > 0) & np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    )
    if np.count_nonzero(valid) < max(32, a.size // 2):
        return 0.0
    # Independent Gaussian samples give the second difference a standard
    # deviation of sqrt(6) times the sensor noise. Ignore isolated edges.
    residual = a[valid].astype(float) - 2.0 * b[valid].astype(float) + c[valid]
    absolute = np.abs(residual)
    if np.count_nonzero(absolute > 0.003) <= len(residual) / 2:
        return 0.0
    return float(np.median(absolute)) / (0.67449 * math.sqrt(6))


def levels(view, *, depth=None):
    """Find recurring world heights on a sparse grid, independently of RGB."""
    z = view.depth if depth is None else depth
    sy, sx = max(1, z.shape[0] // 60), max(1, z.shape[1] // 80)
    y, x = np.mgrid[sy // 2 : z.shape[0] : sy, sx // 2 : z.shape[1] : sx]
    depth = z[y, x]
    valid = np.isfinite(depth) & (depth > 0)
    a, b, c = view.rays[2]
    values = ((a * x[valid] + b * y[valid] + c) * depth[valid]) + view.origin[2]
    if len(values) < max(32, depth.size * 0.3):
        return []
    # Pick peaks, not every millimetre bin of one noisy surface.
    centers, counts = np.unique(np.round(values, 3), return_counts=True)
    peaks = []
    for j in counts.argsort()[::-1]:
        if counts[j] < depth.size * 0.04 or len(peaks) >= 6:
            break
        level = centers[j]
        if level < view.origin[2] - 0.02 and all(abs(v - level) > 0.03 for v in peaks):
            peaks.append(float(level))
    return peaks


def _height_intervals(levels, origin):
    """Convert strict world-space bounds to inclusive float32 ray heights.

    Reject ill-conditioned origins. Compare both sides of every endpoint
    using the original double addition and subtraction, in that order.
    """
    target = np.array([0.003, 0.28, -0.0025, 0.0025])
    direction = np.array([1, -1, 1, -1])
    plane = np.array(levels)[:, None]
    with np.errstate(all="ignore"):
        near = (target + plane - origin).astype(np.float32)
        inside = (near.astype(float) + origin - plane - target) * direction > 0
        side = np.where(inside, -direction, direction)
        other = np.nextafter(near, (side * np.inf).astype(np.float32))
        opposite = (other.astype(float) + origin - plane - target) * direction > 0
        if (
            np.all(inside != opposite)
            and np.isfinite(other).all()
            and np.isfinite(near).all()
        ):
            return np.where(inside, near, other).tolist()
    return None


def regions(rgb, view, *, separate_surfaces=False, _geometry_only=False):
    """Return None if there is no supported horizontal interpretation."""
    z = view.depth
    valid = np.isfinite(z) & (z > 0)
    filtered = None
    noise = _depth_noise(z)
    if noise:
        # Use consensus only to find levels and candidate foreground. A hole
        # or an unsupported raw pixel must never become surface evidence.
        filtered = cv2.medianBlur(np.where(valid, z, 0).astype("f4"), 5)
        filtered[~valid] = 0
    heights = levels(view, depth=filtered)
    if not heights:
        return None
    h, w = z.shape
    a, b, c = view.rays[2].astype(np.float32)
    rays = a * np.arange(w, dtype="f4") + b * np.arange(h, dtype="f4")[:, None] + c
    heights.sort(reverse=True)
    bounds = None
    if (
        filtered is None
        and z.dtype == np.float32
        and np.result_type(z, view.origin[2]) == np.float64
    ):
        bounds = _height_intervals(heights, view.origin[2])
    if bounds is not None:
        # Keep relative heights compact across multiple support levels.
        # NaN lies outside both inclusive OpenCV intervals.
        if not valid.all():
            rays[~valid] = np.nan
        np.multiply(z, rays, out=rays)
    else:
        world = np.where(valid, z, 0) * rays + view.origin[2]
        smooth = filtered * rays + view.origin[2] if filtered is not None else None
    found = []
    small = []
    claimed = np.zeros((h, w), np.uint8)
    for i, level in enumerate(heights):
        # Exclude protrusions well outside a tabletop search. Missing and
        # nearer depth cannot supply evidence for the support ring.
        if bounds is not None:
            lo, hi, lower, upper = bounds[i]
            mask = cv2.inRange(rays, lo, hi)
            support = cv2.inRange(rays, lower, upper)
        else:
            delta = world - level
            mask = (valid & (delta > max(0.003, noise)) & (delta < 0.28)).astype(
                np.uint8
            )
            if smooth is not None:
                mask &= (
                    (filtered > 0) & (smooth > level + 0.003) & (smooth < level + 0.28)
                )
        # Preserve narrow gaps. Closing these masks fuses adjacent physical
        # instances on crowded tables, even with a clear depth boundary.
        for contour in cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            x, y, width, height = cv2.boundingRect(contour)
            u, v = x + width, y + height
            tiny = width * height < 100
            if (
                min(width, height) < (4 if tiny else 6)
                or width * height < 32
                or (tiny and (not separate_surfaces or noise))
                or min(x, y, w - u, h - v) < 3
                or width * height > z.size * 0.45
            ):
                continue
            around = (slice(y - 3, v + 3), slice(x - 3, u + 3))
            plane = (
                support[around]
                if bounds is not None
                else (np.abs(delta[around]) < 0.0025) & valid[around]
            )
            ring = plane.size - width * height
            # Small disconnected bits of a large foreground are common in
            # clutter. Require the entire outer three-pixel ring on the
            # original support plane, including corners and depth holes.
            measured = np.count_nonzero(plane) - np.count_nonzero(plane[3:-3, 3:-3])
            if measured < (ring if tiny else 0.30 * ring):
                continue
            local = np.zeros((height, width), np.uint8)
            cv2.drawContours(local, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
            local &= mask[y:v, x:u]
            area = cv2.countNonZero(local)
            if area < max(32, 0.10 * local.size):
                continue
            # A protrusion can be above several levels. Its closest
            # supporting surface gets first claim on its measured pixels.
            used = claimed[y:v, x:u]
            if cv2.countNonZero(local & used) > 0.1 * area:
                continue
            used |= local
            (small if tiny else found).append(
                {
                    "box": (x, y, u, v),
                    "mask": local.astype(bool),
                    "partial": False,
                    "support_z": float(level),
                    **({"small_region": True} if tiny else {}),
                }
            )
    if separate_surfaces:
        from .room_relocation import separate
        from .survey_votes import connected

        skip = connected(view, found) if _geometry_only else None
        parts = []
        for index, patch in enumerate(found):
            if skip is not None and skip[index]:
                parts.append(patch)
            else:
                parts.extend(separate(view, patch))
        found = parts
        # A small patch has fewer than 200 pixels and cannot be split.
        # Preserve the existing regions under the 512-region survey cap.
        if small:
            small.sort(key=lambda patch: -np.count_nonzero(patch["mask"]))
            found.extend(small[: max(0, 512 - len(found))])
    found.sort(key=lambda row: (row["box"][1], row["box"][0]))
    if found and not _geometry_only:
        crops = [rgb[y:v, x:u] for x, y, u, v in (r["box"] for r in found)]
        for row, feat in zip(found, _describe_many(crops), strict=True):
            row["feature"] = feat
    return found


def _signature(rgb, view, patch):
    x, y, u, v = patch["box"]
    mask = patch["mask"]
    colors = cv2.calcHist(
        [rgb[y:v, x:u]], [0, 1, 2], mask.astype("uint8"), [_BINS] * 3, [0, 256] * 3
    ).ravel()
    # Hellinger affinity and robust world-axis extents of the measured foreground.
    b, a = np.nonzero(mask)
    stride = max(1, (len(a) + 511) // 512)
    a, b = a[::stride] + x, b[::stride] + y
    xyz = (view.rays @ np.stack((a, b, np.ones_like(a)))) * view.depth[b, a]
    lo, hi = np.percentile(xyz, [3, 97], axis=1)
    return np.concatenate((np.sqrt(colors / colors.sum()), np.sort(hi - lo))).astype(
        "<f4"
    )


def attach(rgb, view, detections, patches, *, relocate=False, check_height=False):
    """Associate masks with boxes only when overlap is unambiguous both ways."""
    if not detections or not patches:
        return
    boxes = np.array([d["box"] for d in detections])
    low, high = boxes[:, :2], boxes[:, 2:]
    area = np.prod(high - low, axis=1)
    pairs = {}
    for p in patches:
        x, y, u, v = p["box"]
        widths = np.minimum(high, [u, v]) - np.maximum(low, [x, y])
        inter = np.maximum(widths, 0).prod(1)
        matches = np.flatnonzero(inter >= 0.5 * (area + (u - x) * (v - y) - inter))
        if len(matches) == 1:
            pairs.setdefault(int(matches[0]), []).append(p)
    for i, options in pairs.items():
        d = detections[i]
        if len(options) == 1 and not d["partial"] and d["position"] is not None:
            d["support_signature"] = _signature(rgb, view, options[0])
            if relocate:
                from .room_relocation import profile

                measured = profile(rgb, view, options[0])
                d["support_box"] = options[0]["box"]
                if "surface_gap" in options[0]:
                    d["surface_gap"] = options[0]["surface_gap"]
                if measured is not None:
                    d["profile"] = measured
                    if check_height:
                        from .room_relocation import top_heights

                        heights = top_heights(view, options[0])
                        if heights is not None:
                            d["top_heights"] = heights


class SupportMemory:
    """One measurement per enrolled identity. Never transfer a trusted edit."""

    def __init__(
        self, detections, *, relocate=False, check_height=False, match_height=False
    ):
        self.relocation = None
        if relocate:
            from .room_relocation import Relocation

            self.relocation = Relocation(
                check_height=check_height, match_height=match_height
            )
        self.detections = detections
        self.prior = {}
        self._similarities = None
        self.conflicts = {}
        self.registered = set()
        self.registered_return = None

    def load(self, db, room):
        if self.relocation is not None:
            self.relocation.load(db, room)
        db.execute(
            "CREATE TABLE IF NOT EXISTS room_support_v1(room TEXT NOT NULL,id INTEGER NOT NULL,data BLOB NOT NULL,PRIMARY KEY(room,id))"
        )
        for key, blob in db.execute(
            "SELECT id,data FROM room_support_v1 WHERE room=?", (room,)
        ):
            vec = np.frombuffer(blob, dtype="<f4")
            if (
                vec.shape != (_WIDTH,)
                or not np.isfinite(vec).all()
                or np.any(vec < 0)
                or abs(vec[:-3] @ vec[:-3] - 1) > 0.002
            ):
                raise ValueError("Invalid support descriptor")
            self.prior[key] = vec

    def compare(self, records, scores):
        self.conflicts.clear()
        if not self.prior:
            return
        current = np.stack([d["embedding"] for d in self.detections])
        anchors = np.stack([r["feature"][256:] for r in records])
        cosines = (current @ anchors.T) * np.float32(2**0.5)
        self._similarities = cosines
        for i, j in enumerate(cosines.argmax(axis=1)):
            row = self.detections[i]
            rec = records[j]
            best = cosines[i, j]
            if (
                best < 0.90
                or scores[i, j] >= 0.95
                or scores[i, j] == np.float32(0.80)
                or rec["name"]
                or rec["dimensions"]
                or row.get("surface_reused")
                or row["partial"]
                or np.count_nonzero(cosines[i] >= best - 0.04) > 1
                or np.count_nonzero(cosines[:, j] >= best - 0.04) > 1
                or np.count_nonzero(scores[i] >= 0.90) > int(scores[i, j] >= 0.90)
                or np.count_nonzero(scores[:, j] >= 0.90) > int(scores[i, j] >= 0.90)
            ):
                continue
            a = row.get("support_signature")
            b = self.prior.get(rec["id"])
            if a is None or b is None or a[:-3] @ b[:-3] < 0.93:
                continue
            small = np.minimum(a[-3:], b[-3:])
            large = np.maximum(a[-3:], b[-3:])
            if small[1] < 0.008 or (large > 1.35 * small + 0.003).any():
                continue
            if self.relocation is not None:
                current_profile = row.get("profile")
                prior_profile = self.relocation.prior.get(rec["id"])
                if (
                    current_profile is not None
                    and prior_profile is not None
                    and rec["position"] is not None
                    and math.dist(row["position"], rec["position"]) > 0.10
                    and current_profile[3:] @ prior_profile[3:] < 0.50
                ):
                    # A histogram discards spatial layout. Keep the competing
                    # score until all rescue passes finish so the disagreement
                    # cannot promote a weaker match instead.
                    self.conflicts[i] = rec["id"]
            scores[i, j] = 0.96
        if self.relocation is not None:
            self.relocation.propose(
                self.detections, records, self.prior, cosines, scores
            )

    def corroborated(self, index, key):
        return self.relocation is not None and (index, key) in self.relocation.links

    @staticmethod
    def _crossed_gap(row, old):
        gap = row.get("surface_gap")
        if gap is None or old.get("position") is None or row.get("position") is None:
            return False
        axis, start, left, right, end = gap
        a, b = sorted((old["position"][axis], row["position"][axis]))
        # Only a switch between the two observed lobes is in scope.
        # Allow rounding error between the two ray-projection paths.
        return start - 1e-6 <= a <= left + 1e-6 and right - 1e-6 <= b <= end + 1e-6

    def disputed_assignments(self, matched, by_id, *, resumed=False):
        if self.relocation is None:
            return {}
        disputed = self.conflicts.copy()
        for i, key in matched.items():
            row, old = self.detections[i], by_id[key]
            # A distant return in a crowded room can have almost identical
            # SigLIP and texture evidence to a different copy. Require an
            # independent reciprocal support/shape match after a gap. Veto
            # only after competition, so the runner-up cannot inherit the ID.
            unverified_return = (
                len(by_id) >= 96
                and (resumed or old.get("status", "visible") != "visible")
                and old.get("position") is not None
                and row.get("position") is not None
                and math.dist(row["position"], old["position"]) > 0.10
                and not self.corroborated(i, key)
                and (i, key) not in self.registered
            )
            if (
                unverified_return
                or self._crossed_gap(row, old)
                or self.relocation.scale_conflict(row, old)
                or self.relocation.height_conflict(row, old)
            ):
                disputed.setdefault(i, key)
        for i in disputed:
            self.detections[i]["identity_disputed"] = True
        return disputed

    def veto_aliases(self, records, scores):
        """Do not relocate a lookalike on a category-level match alone.

        Apply after every rescue. Changing viewing angles can make another
        copy of the same product look more similar than the original.
        """
        if self._similarities is None:
            return
        for i, j in zip(*np.nonzero(scores >= 0.95), strict=True):
            row, old = self.detections[i], records[j]
            if (
                self.relocation is not None
                and (i, old["id"]) in self.relocation.blocked
                # A losing distant copy cannot be assigned. Leave its
                # score intact so it still competes with the actual winner.
                and scores[i, j] >= scores[i].max()
            ):
                np.minimum(scores[i], 0.80, out=scores[i])
                continue
            sig = row.get("support_signature")
            if (
                sig is None
                or self.corroborated(i, old["id"])
                or old["position"] is None
                or math.dist(row["position"], old["position"]) <= 0.10
                or 2 * (row["feature"][:256] @ old["feature"][:256]) >= 0.80
            ):
                continue
            for k in np.flatnonzero(self._similarities[i] >= 0.90):
                if k == j:
                    continue
                other = self.prior.get(records[k]["id"])
                if other is not None and sig[:-3] @ other[:-3] >= 0.90:
                    # Keep the whole observation unresolved, never promote
                    # the runner-up just because the first link was vetoed.
                    np.minimum(scores[i], 0.80, out=scores[i])
                    break

    def store(self, db, room, answer, novel):
        if self.relocation is not None:
            self.relocation.store(db, room, self.detections, answer, novel)
        db.executemany(
            "INSERT INTO room_support_v1 VALUES(?,?,?)",
            (
                (room, key, d["support_signature"].tobytes())
                for i in novel
                for d, key in [(self.detections[i], answer[i])]
                if key is not None and "support_signature" in d
            ),
        )
