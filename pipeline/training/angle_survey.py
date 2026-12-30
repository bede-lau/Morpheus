"""Read-only oblique surveys anchored to one calibrated RGB-D exposure.

Only measured foreground samples vote. A missing link does not mean missing
inventory. The poses are optical requests in simulation, never motion commands.
"""

from collections import Counter

import cv2
import numpy as np

from .room_inventory import _detection, _View
from .room_supports import regions

_LIMIT = 512
_POINTS = 512
_MIN_SUPPORTED_HEIGHT = 0.010


class _Capture:
    def __init__(
        self, frame, *, patches=None, geometry_only=False, check_contrast=False
    ):
        self.check_contrast = check_contrast
        self.geometry_only = geometry_only and patches is None
        self.view = view = _View(
            frame["depth"].copy(),
            np.array(frame["intrinsics"], copy=True),
            np.array(frame["world_from_camera"], copy=True),
        )
        rgb = frame["rgb"]
        if (
            rgb.shape != (*view.depth.shape, 3)
            or rgb.dtype != np.uint8
            or view.depth.ndim != 2
        ):
            raise ValueError("Expected registered RGB-D")
        self.rgb = rgb.copy()
        # Allow a pixel of projection error at a silhouette. Missing depth
        # inside the neighborhood cannot provide free-space evidence.
        valid = np.isfinite(view.depth) & (view.depth > 0)
        near = (
            view.depth
            if self.geometry_only and valid.all()
            else np.where(valid, view.depth, 0)
        )
        self.near = cv2.erode(
            near.astype(np.float32, copy=False), np.ones((3, 3), np.uint8)
        )
        packed = None
        self.rows = []
        self.small = set()
        points = []
        anchors = []
        # Exclude support planes and background even for concave objects.
        generated = patches is None
        if self.geometry_only:
            patches = (
                regions(rgb, view, separate_surfaces=True, _geometry_only=True) or []
            )
        elif generated:
            patches = regions(rgb, view, separate_surfaces=True) or []
        if self.geometry_only and len(patches) >= 96:
            from .survey_votes import sample_pixels

            packed = sample_pixels(patches[:_LIMIT], view.depth.shape)
        if packed is not None:
            self.labels, pixels, self.offsets, anchors = packed
            for i, p in enumerate(patches[:_LIMIT]):
                if p.get("small_region"):
                    self.small.add(i)
                self.rows.append(
                    {
                        "box": p["box"],
                        "mask": p["mask"],
                        "partial": False,
                        "position": None,
                        "visible_span": None,
                        "support_z": p.get("support_z"),
                    }
                )
        else:
            self.labels = np.full(view.depth.shape, -1, np.int32)
            for p in patches[:_LIMIT]:
                if p["partial"]:
                    continue
                x, y, u, v = p["box"]
                dy, dx = np.nonzero(p["mask"])
                if len(dx) < 25:
                    continue
                dst = self.labels[y:v, x:u]
                dst[dy, dx] = np.where(dst[dy, dx] == -1, len(self.rows), -2)
                if p.get("small_region"):
                    self.small.add(len(self.rows))
                if self.geometry_only:
                    # Internally generated boxes already exclude the image border.
                    # Compute geometry in _surfaces and retain actual RGB for votes.
                    # Native or caller-supplied masks always use full validation.
                    self.rows.append(
                        {
                            "box": p["box"],
                            "mask": p["mask"],
                            "partial": False,
                            "position": None,
                            "visible_span": None,
                        }
                    )
                else:
                    self.rows.append(_detection(rgb, p, None if generated else view))
                self.rows[-1]["support_z"] = p.get("support_z")
                # Generated masks already contain only measured depth. Reuse
                # their foreground pixels but retain _View.surface's stride for
                # anchor selection separately from bounded correspondence rays.
                coords = np.column_stack((dx + x, dy + y))
                if generated:
                    stride = (len(dx) + 1023) // 1024
                    anchors.append(np.ascontiguousarray(coords[::stride]))
                if len(dx) > _POINTS:
                    take = np.linspace(0, len(dx) - 1, _POINTS, dtype=int)
                    coords = coords[take]
                points.append(coords)
            pixels = np.concatenate(points) if points else np.empty((0, 2), int)
            self.offsets = np.cumsum([0, *map(len, points)])
        self.pixels = pixels
        self.independent = None
        x, y = pixels.T
        self.source = self.labels[y, x]
        rays = np.column_stack((x, y, np.ones(len(x)))) @ view.rays.T
        self.world = view.origin + rays * view.depth[y, x, None]
        self.colors = (
            self.rgb.reshape(-1, 3)
            .take(y * self.rgb.shape[1] + x, axis=0)
            .astype(np.int16)
        )
        if generated and self.rows:
            self._surfaces(anchors)

    def _surfaces(self, anchors):
        """Reuse measured pixels, including shared boundary samples."""
        lengths = list(map(len, anchors))
        offsets = np.cumsum([0, *lengths])
        starts = offsets[:-1]
        parts = [slice(a, b) for a, b in zip(starts, offsets[1:], strict=True)]
        # Match _View.surface's contiguous per-region matrix shape and mean.
        # A transposed or concatenated BLAS projection on a rotated view can
        # round differently and break ties between adjacent anchor rays.
        x, y = np.concatenate(anchors).T
        pixels = np.stack((x, y, np.ones_like(x)))
        rays = np.concatenate(
            [self.view.rays @ pixels[:, part].copy() for part in parts], axis=1
        )
        cloud = rays * self.view.depth[y, x] + self.view.origin[:, None]
        centres = np.stack([cloud[:, part].mean(1) for part in parts], axis=1)
        delta = cloud - np.repeat(centres, lengths, axis=1)
        distances = np.einsum("ij,ij->j", delta, delta)
        spans = np.maximum.reduceat(cloud, starts, axis=1) - np.minimum.reduceat(
            cloud, starts, axis=1
        )
        for i, row in enumerate(self.rows):
            if row["position"] is None:
                anchor = starts[i] + distances[parts[i]].argmin()
                row["position"] = tuple(cloud[:, anchor])
                row["visible_span"] = tuple(spans[:, i])

    def cloud(self, i):
        part = slice(self.offsets[i], self.offsets[i + 1])
        owned = self.source[part] == i
        if owned.all():
            # _profiles partitions its private copy in place.
            return self.world[part].copy()
        return self.world[part][owned]

    def _bare_support(self, other, source, totals, good, depth, near, dest, x, y):
        """A thin item can uncover a support without an 8 mm depth change.

        Require direct sight of the same measured support through almost
        the entire former silhouette. An occluder, missing depth or a
        surviving match is not evidence that the old location is clear.
        """
        height, width = other.labels.shape
        possible = (
            (dest == -1)
            & (near > depth + 0.003)
            & (x >= 1)
            & (x < width - 1)
            & (y >= 1)
            & (y < height - 1)
        )
        minimum = np.maximum(48, totals * 0.9)
        n = len(self.rows)
        eligible = np.bincount(source[possible], minlength=n) >= minimum
        eligible[source[good]] = False
        if not eligible.any():
            return ()
        selected = possible & eligible[source]
        u, v = x[selected].astype(int), y[selected].astype(int)
        ids = source[selected]
        levels = np.asarray([row.get("support_z") for row in self.rows], float)
        view = other.view
        a, b, c = view.rays[2]
        observed = view.depth[v, u] * (a * u + b * v + c) + view.origin[2]
        clean = np.abs(observed - levels[ids]) <= 0.001
        enough = np.bincount(ids[clean], minlength=n) >= minimum
        return map(int, np.flatnonzero(enough))

    def matches(self, other, *, cleared=None, overlaps=None):
        """Project foreground points and count depth and colour agreement per pair."""
        n, m = len(self.rows), len(other.rows)
        if not n or (not m and cleared is None):
            return {}
        camera = (self.world - other.view.origin) @ other.view.rotation
        projected = camera @ other.view.k.T
        z = projected[:, 2]
        fast = None
        if self.geometry_only and other.geometry_only and n >= 96:
            from .survey_votes import projected as reduce_counts

            fast = reduce_counts(self, other, projected)
        if fast is None:
            pixels, votes, totals, count, contradictions = self._counts(
                other, projected, z, cleared
            )
        else:
            pixels = None
            votes, totals, count, contradictions, clean = fast
            if cleared is not None:
                cleared.update(
                    map(
                        int,
                        np.flatnonzero(
                            (clean >= np.maximum(48, totals * 0.9)) & ~votes.any(axis=1)
                        ),
                    )
                )
        if cleared is not None:
            cleared.update(
                map(int, np.flatnonzero(count >= np.maximum(24, totals * 0.6)))
            )
            if not m:
                return {}
        winner = votes.argmax(1)
        best = votes[np.arange(n), winner]
        # Reject fragments competing for the same projected surface.
        ok = (best >= 12) & (best >= totals * 0.18) & (votes.sum(1) <= best * 1.12)
        # Even a near-identical replacement can expose free space where
        # the previous surface would have blocked every ray in this patch.
        ok &= contradictions <= np.maximum(2, totals * 0.02)
        if overlaps is not None and ok.any():
            self._overlaps(other, pixels, z, totals, winner, ok, overlaps, projected)
        return {int(i): int(winner[i]) for i in np.flatnonzero(ok)}

    def _counts(self, other, projected, z, cleared):
        n, m = len(self.rows), len(other.rows)
        scale = np.maximum(z, 0.01)
        pixels = np.empty((2, len(z)), dtype=projected.dtype)
        np.divide(projected[:, 0], scale, out=pixels[0])
        np.divide(projected[:, 1], scale, out=pixels[1])
        pixels = pixels.T
        x, y = np.rint(pixels).T
        h, w = other.labels.shape
        valid = (
            (self.source >= 0) & (z > 0.01) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
        )
        if valid.all():
            source, depth, colors = self.source, z, self.colors
        else:
            indices = np.flatnonzero(valid)
            x, y = x[indices], y[indices]
            source, depth = self.source[indices], z[indices]
            colors = self.colors.take(indices, axis=0)
        address = y.astype(int) * w + x.astype(int)
        dest = other.labels.ravel()[address]
        near = other.near.ravel()[address]
        residual = np.abs(other.view.depth.ravel()[address] - depth)
        rgb = other.rgb.reshape(-1, 3).take(address, axis=0)
        r, g, b = np.abs(rgb - colors).T
        good = (dest >= 0) & (residual < 0.003) & (r <= 18) & (g <= 18) & (b <= 18)
        totals = np.bincount(self.source + 2, minlength=n + 2)[2:]
        count = None
        if cleared is not None:
            count = np.bincount(source[near > depth + 0.008], minlength=n)
            if n >= 96:
                cleared.update(
                    self._bare_support(
                        other, source, totals, good, depth, near, dest, x, y
                    )
                )
        clear = near > depth + 0.004
        contradictions = np.bincount(source[clear], minlength=n)
        votes = np.bincount(source[good] * m + dest[good], minlength=n * m).reshape(
            n, m
        )
        return pixels, votes, totals, count, contradictions

    def _overlaps(self, other, pixels, z, totals, winner, ok, output, projected):
        # Reuse the unrounded ray projections. The anchor and at least 85%
        # of the owned samples must fall inside the expanded destination.
        # Keep the original matches for the separate merged-silhouette pass.
        targets = np.asarray([row["box"] for row in other.rows])
        boxes = targets[winner]
        x, y, u, v = boxes.T

        def inside(points, depth, ids):
            px, py = points.T
            return (
                (depth > 0.01)
                & (px >= x[ids] - 2)
                & (px < u[ids] + 2)
                & (py >= y[ids] - 2)
                & (py < v[ids] + 2)
            )

        if pixels is None:
            from .survey_votes import inside as tally

            mask, count = tally(projected, self.source, winner, targets)
        else:
            mask = (self.source >= 0) & inside(pixels, z, self.source)
            count = np.bincount(self.source[mask], minlength=len(ok))
        candidates = np.flatnonzero(ok & (100 * count >= 85 * totals))
        if not len(candidates):
            return
        anchors = np.asarray(
            [
                self.rows[i]["position"]
                if self.rows[i]["position"] is not None
                else (np.nan,) * 3
                for i in candidates
            ],
            dtype=float,
        )
        view = other.view
        q = (anchors - view.origin) @ view.rotation @ view.k.T
        good = inside(q[:, :2] / np.maximum(q[:, 2:], 0.01), q[:, 2], candidates)
        for i in candidates[good]:
            sl = slice(self.offsets[i], self.offsets[i + 1])
            output[i] = self.world[sl][mask[sl]]


def _depth_bridge(view, row):
    """Look for two substantial lobes joined by one discontinuous pixel."""
    mask = row.get("mask")
    if mask is None:
        return False
    x, y, u, v = row["box"]
    depth = view.depth[y:v, x:u]
    area = np.count_nonzero(mask)
    minimum = max(32, area // 5)
    for bits, z in ((mask, depth), (mask.T, depth.T)):
        counts = np.count_nonzero(bits, axis=0)
        ends = np.cumsum(counts)
        necks = (counts == 1) & (ends > minimum) & (area - ends >= minimum)
        for col in np.flatnonzero(necks):
            i = bits[:, col].argmax()
            centre = z[i, col]
            if not np.isfinite(centre) or centre <= 0:
                continue
            # Contours use eight neighbours. A single continuous diagonal
            # link across a cut rules out that cut as separation evidence.
            band = slice(max(0, i - 1), i + 2)
            for adjacent in (col - 1, col + 1):
                values = z[band, adjacent][bits[band, adjacent]]
                if not len(values) or not (np.isfinite(values) & (values > 0)).all():
                    continue
                if values.min() - centre >= 0.012 or centre - values.max() >= 0.012:
                    return True
    return False


def _contrasting_seam(z, rgb, left, right):
    """Require two substantial foregrounds separated at every contact."""
    smaller = min(np.count_nonzero(left), np.count_nonzero(right))
    if 3 * smaller < np.count_nonzero(left | right):
        return False
    # A sloping seam can have overlapping depth ranges across the whole
    # contour. Compare each pixel only to its actual eight-neighbours.
    for near, far in ((left, right), (right, left)):
        deepest = cv2.dilate(np.where(near, z, 0), None)
        contact = far & (deepest > 0)
        if not contact.any() or not np.all(z[contact] - deepest[contact] >= 0.012):
            continue
        # Even a continuous stepped object can have a depth jump. Require
        # disjoint colour ranges across BOTH full lobes, with room for the
        # 25-level RGB vote tolerance on either side.
        a, b = rgb[left].astype(np.int16), rgb[right].astype(np.int16)
        return bool(
            np.any(a.min(0) - b.max(0) >= 50) or np.any(b.min(0) - a.max(0) >= 50)
        )
    return False


def _competing_lobe(view, row, axis, cut, pitch, rgb=None):
    """Veto an anchor opposed by a full-sized, disconnected box candidate."""
    mask = row.get("mask")
    if mask is None or row.get("position") is None or mask.size < 2 * _POINTS:
        return False
    x, y, u, v = row["box"]
    z = view.depth[y:v, x:u]
    a, b, c = view.rays[axis]
    coords = (a * np.arange(x, u) + b * np.arange(y, v)[:, None] + c) * z + view.origin[
        axis
    ]
    left = mask & (coords < cut)
    right = mask & (coords >= cut)
    # Each lobe must independently fill the survey ray budget. Verify the
    # gap on every measured foreground pixel, not just the sampled cloud.
    if (
        min(np.count_nonzero(left), np.count_nonzero(right)) < _POINTS
        or coords[right].min() - coords[left].max() < 2 * pitch
    ):
        return False
    rival = right if row["position"][axis] < cut else left
    _, _, width, height = cv2.boundingRect(rival.view(np.uint8))
    full_box = 2 * width * height >= mask.size
    if not full_box and rgb is None:
        return False
    # Compare both sides of the entire eight-connected seam. A continuous
    # path, even at a corner, could instead be part of one stepped object.
    if full_box:
        one = z[left & (cv2.dilate(right.view(np.uint8), None) != 0)]
        two = z[right & (cv2.dilate(left.view(np.uint8), None) != 0)]
        if (
            len(one)
            and len(two)
            and (one.min() - two.max() >= 0.012 or two.min() - one.max() >= 0.012)
        ):
            return True
    return rgb is not None and _contrasting_seam(z, rgb[y:v, x:u], left, right)


def _separated(view, cloud, *, min_side=1, reference=None, rgb=None):
    # A single stray foreground ray can dominate a span. Apply the same
    # physical and image-scale gap as room_relocation.separate, without
    # requiring enough points on both sides to split a track.
    if len(cloud) < 2 * min_side:
        return False
    xy = np.sort(cloud[:, :2].T, axis=1)[:, min_side - 1 : len(cloud) - min_side + 1]
    gaps = xy[:, 1:] - xy[:, :-1]
    gap = np.max(gaps)
    if (gap < 0.010 and len(cloud) < _POINTS) or (gap < 0.012 and reference is None):
        return False
    depth = (cloud - view.origin) @ view.rotation[:, 2]
    pitch = depth.max() / min(view.k[0, 0], view.k[1, 1])
    if gap < 0.012:
        # Enrollment only. Use room_relocation.separate's four-pixel
        # split bound on the sampled cloud only with an independent check
        # for a physical depth step in the full-resolution foreground.
        if gap >= max(0.010, 4 * pitch) and _depth_bridge(view, reference):
            return True
        if len(cloud) < _POINTS or gap < 2 * pitch:
            return False
        axis, offset = np.unravel_index(gaps.argmax(), gaps.shape)
        cut = (xy[axis, offset] + xy[axis, offset + 1]) / 2
        return _competing_lobe(view, reference, axis, cut, pitch, rgb)
    return gap >= 2 * pitch


def _reference_gap(capture, index):
    """A metric gap with substantial foreground on either side disputes the ID."""
    cloud = capture.cloud(index)
    return _separated(
        capture.view,
        cloud,
        min_side=max(32, len(cloud) // 5),
        reference=capture.rows[index],
        rgb=capture.rgb if capture.check_contrast else None,
    )


def _anchor_jump(a, b, first, second, start, end):
    delta = np.subtract(start, end)
    if np.linalg.norm(delta) > 0.025:
        return True
    # A merged mask can straddle two nearby surfaces. Require a resolved
    # gap across the anchor midpoint in BOTH views, with substantial
    # foreground on either side. A hole elsewhere cannot veto the link.
    for axis in (0, 1):
        if abs(delta[axis]) < 0.012:
            continue
        middle = (start[axis] + end[axis]) / 2
        for view, cloud in ((a, first), (b, second)):
            samples = np.sort(cloud[:, axis])
            cut = np.searchsorted(samples, middle)
            if min(cut, len(samples) - cut) < max(12, len(samples) // 5):
                break
            gap = samples[cut] - samples[cut - 1]
            depth = (cloud - view.origin) @ view.rotation[:, 2]
            if gap < max(0.012, 2 * depth.max() / min(view.k[0, 0], view.k[1, 1])):
                break
        else:
            return True
    return False


def _support_ring(capture, index, level):
    """Check local depth against the detected plane, including depth holes."""
    view = capture.view
    x, y, u, v = capture.rows[index]["box"]
    h, w = view.depth.shape
    if min(x, y, w - u, h - v) < 3:
        return False
    z = view.depth[y - 3 : v + 3, x - 3 : u + 3]
    a, b, c = view.rays[2]
    rays = a * np.arange(x - 3, u + 3) + b * np.arange(y - 3, v + 3)[:, None] + c
    plane = (z > 0) & (np.abs(rays * z + view.origin[2] - level) < 0.0025)
    plane[3:-3, 3:-3] = False
    # A competing shelf, missing border or neighbouring foreground makes
    # the plane ambiguous even if the detector retained the object.
    return np.count_nonzero(plane) >= 0.8 * (z.size - (v - y) * (u - x))


def _supported_height(a, b, first, second, indices):
    j, i = indices
    levels = a.rows[j]["support_z"], b.rows[i]["support_z"]
    if any(z is None or not np.isfinite(z) for z in levels):
        return None
    if abs(levels[0] - levels[1]) > 0.0015:
        return None
    # Segmentation omits the first 3 mm above the plane. Require multiple
    # near-plane samples and a resolved upper surface in each oblique view.
    tops = []
    for cloud, level in zip((first, second), levels, strict=True):
        z = cloud[:, 2] - level
        if z.min() <= 0 or np.count_nonzero(z <= 0.009) < 2:
            return None
        top = z.max()
        if (
            not _MIN_SUPPORTED_HEIGHT <= top <= 0.28
            or np.count_nonzero(z >= top - 0.003) < 2
        ):
            return None
        tops.append(top)
    if abs(tops[0] - tops[1]) > 0.004:
        return None
    if not _support_ring(a, j, levels[0]) or not _support_ring(b, i, levels[1]):
        return None
    return float(min(tops))


def _measure(a, b, first, second, *, indices=None):
    points = np.vstack((first, second))
    centre = np.median(points, axis=0)
    left, right = centre - a.view.origin, centre - b.view.origin
    distance = np.linalg.norm(left) * np.linalg.norm(right)
    if distance < 0.01:
        return None
    angle = np.degrees(np.arccos(np.clip(left @ right / distance, -1, 1)))
    if angle < 15:
        return None
    # One view can hide a gap visible in the other. Withhold the size
    # estimate alone. This check supplies no identity or motion evidence.
    if _separated(a.view, first) or _separated(b.view, second):
        return None
    # Both projected boxes already bound this cloud. Quantile trimming
    # removed thin handles and the lower rims that the new pose exposed.
    result = {
        "span_m": np.ptp(points, axis=0).tolist(),
        "separation_deg": float(angle),
        "samples": len(points),
    }
    if indices is not None:
        height = _supported_height(a, b, first, second, indices)
        if height is not None:
            result["height_above_support_m"] = height
    return result


def _opposing_texture(base, current, keys, rows):
    """Reject reversed gradients and strong disagreement on stationary surfaces.

    Use every depth-consistent ray, including those that lost the colour
    vote. Looking only at inliers can hide a reversal behind a matching
    stripe. Subtracting each channel mean makes a constant exposure shift
    immaterial. A featureless region provides no evidence either way.
    """
    if not keys:
        return set()
    reverse = {value: i for i, value in keys.items()}
    n = len(base.rows)
    active = np.zeros(n, bool)
    target = np.zeros((n, 4), int)
    shift = np.zeros((n, 3))
    for row in rows:
        i = reverse.get(row["id"])
        if i is not None:
            active[i] = True
            target[i] = row["box"]
            shift[i] = row.get("translation_m", 0)
    samples = np.flatnonzero((base.source >= 0) & active[base.source])
    if not len(samples):
        return set()
    ids = base.source[samples]
    view = current.view
    q = base.world.take(samples, axis=0) + shift.take(ids, axis=0) - view.origin
    q = q @ view.rotation @ view.k.T
    stats = None
    if (
        n >= 96
        and getattr(base, "geometry_only", False)
        and getattr(current, "geometry_only", False)
    ):
        from .survey_votes import moments

        stats = moments(base, current, q, ids, samples, target)
    if stats is None:
        stats = _numpy_moments(base, current, q, ids, samples, target)
        if stats is None:
            return set()
    counts, matching, contrary = stats[:, :3].T
    support = counts >= np.maximum(32, np.bincount(ids, minlength=n) * 0.35)
    conflict = np.zeros(n, bool)

    for channel in range(3):
        u, v, uu, vv, uv = stats[:, 3 + 5 * channel : 8 + 5 * channel].T
        var_a = uu * counts - u * u
        var_b = vv * counts - v * v
        cov = uv * counts - u * v
        # At least eight levels of standard deviation in each channel,
        # and a strong negative correlation on the projected surface.
        conflict |= (np.minimum(var_a, var_b) >= (8 * counts) ** 2) & (
            cov < -0.65 * np.sqrt(np.maximum(0, var_a * var_b))
        )
    # A small matching stripe can win the initial geometric vote even if
    # most registered rays disagree with a replacement's colour. Require
    # strong contradictory evidence, not just a weak match. A translated
    # crop has extra alignment uncertainty and uses its own motion checks.
    conflict |= (
        np.all(shift == 0, axis=1) & (3 * matching < counts) & (3 * contrary > counts)
    )
    return {keys[i] for i in np.flatnonzero(conflict & support)}


def _numpy_moments(base, current, q, ids, samples, target):
    n = len(base.rows)
    view = current.view
    z = q[:, 2]
    scale = np.maximum(0.01, z)
    x = np.rint(q[:, 0] / scale).astype(int)
    y = np.rint(q[:, 1] / scale).astype(int)
    left, top, right, bottom = target.take(ids, axis=0).T
    inside = np.flatnonzero(
        (z > 0.01) & (x >= left) & (x < right) & (y >= top) & (y < bottom)
    )
    address = y[inside] * current.labels.shape[1] + x[inside]
    visible = np.flatnonzero(
        (current.labels.ravel()[address] >= 0)
        & (np.abs(view.depth.ravel()[address] - z[inside]) < 0.003)
    )
    if not len(visible):
        return None
    selected = inside[visible]
    a = base.colors.take(samples[selected], axis=0).astype(float)
    b = current.rgb.reshape(-1, 3).take(address[visible], axis=0).astype(float)
    owner = ids[selected]
    counts = np.bincount(owner, minlength=n)
    # Rays are grouped by source. Reduce short runs before accumulating
    # their integer RGB moments (exact in float64) into the owner bins.
    starts = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1]
    groups = owner[starts]

    def total(values):
        sums = np.add.reduceat(values, starts, dtype=np.float64)
        return np.bincount(groups, weights=sums, minlength=n)

    diff = cv2.absdiff(a.reshape(-1, 1, 3), b.reshape(-1, 1, 3))
    agree = cv2.inRange(diff, (0, 0, 0), (18, 18, 18)).ravel()
    moderate = cv2.inRange(diff, (0, 0, 0), (64, 64, 64)).ravel()
    return np.column_stack(
        [
            counts,
            total(agree != 0),
            total(moderate == 0),
            *[
                total(x)
                for first, second in zip(a.T, b.T, strict=True)
                for x in (first, second, first * first, second * second, first * second)
            ],
        ]
    )


def _clipped_span(surface, reference, current):
    # The intersection used for triangulation can exclude an end that is
    # already visible in either input. Allow the same 3 mm depth tolerance
    # at each end, then abstain from measuring without dropping the ID.
    return any(
        extent > estimate + 0.006
        for row in (reference, current)
        if (span := row.get("visible_span")) is not None
        for extent, estimate in zip(span, surface["span_m"], strict=True)
    )


def _unresolved_extent(capture, index, cloud):
    # The support mask discards the bottom 3 mm. For thin objects this can
    # truncate the same end in both views. Apply the existing height floor
    # before a preview can remember any of the three extents.
    level = capture.rows[index].get("support_z")
    if level is not None and cloud[:, 2].max() - level < _MIN_SUPPORTED_HEIGHT:
        return True
    return _unassigned_border(capture, index)


def _unassigned_border(capture, index):
    """A support-plane fragment too small for a proposal can still hide a rim."""
    row = capture.rows[index]
    level = row.get("support_z")
    if level is None:
        return False
    x, y, u, v = row["box"]
    view = capture.view
    h, w = view.depth.shape
    left, top = max(0, x - 4), max(0, y - 4)
    right, bottom = min(w, u + 4), min(h, v + 4)
    region = np.s_[top:bottom, left:right]
    z = view.depth[region]
    a, b, c = view.rays[2]
    rays = a * np.arange(left, right) + b * np.arange(top, bottom)[:, None] + c
    above = z * rays + view.origin[2] - level
    free = (capture.labels[region] == -1) & (z > 0) & (above > 0.003) & (above < 0.28)
    free[y - top : v - top, x - left : u - left] = False
    if np.count_nonzero(free) < 12:
        return False
    # Match the minimum independent support for a projection vote. Scattered
    # depth noise and points already owned by a neighbour cannot veto a span.
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    return bool(np.any(np.bincount(labels.ravel())[1:] >= 12))


class AngleSurvey:
    """Link each requested view directly to the initial snapshot without ID chaining."""

    def __init__(
        self,
        report,
        frame,
        *,
        follow_moves=False,
        use_footprints=True,
        recall=False,
        _patches=None,
        _capture=None,
        _guard_spans=False,
    ):
        self._guard_spans = _guard_spans
        self.stamp = frame["stamp"]
        if not np.isfinite(self.stamp) or self.stamp != report["stamp"]:
            raise ValueError("Expected a matching reference stamp")
        self.base = (
            _capture
            if _capture is not None
            else _Capture(frame, patches=_patches, check_contrast=recall)
        )
        self.known = {
            r["id"]: r["name"] for r in report.get("objects", ()) if r["name"]
        }
        rows = [
            d
            for d in report["detections"]
            if d["id"] is not None
            and not d["partial"]
            and (d.get("depth_proposal") or "support_box" in d)
            and not d.get("identity_disputed")
        ]
        by_box = {tuple(d.get("support_box", d["box"])): d for d in rows}
        counts = Counter(tuple(d.get("support_box", d["box"])) for d in rows)
        detected = Counter(r["box"] for r in self.base.rows)
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate survey ID")
        self.keys = {}
        self._aim = []
        for i, r in enumerate(self.base.rows):
            if counts[r["box"]] != 1 or detected[r["box"]] != 1:
                continue
            old = by_box[r["box"]]
            if (
                old["position"] is not None
                and r["position"] is not None
                and (
                    "support_box" in old
                    or np.allclose(old["position"], r["position"], rtol=0, atol=1e-6)
                )
            ):
                # A fused mask can keep a stable anchor while covering two
                # items. Keep aiming at unexplained foreground, but do not
                # let it supply a stationary, translated or partial ID.
                if old["id"] not in self.known:
                    self._aim.append(i)
                # GeometryPreview supplies a capture with this check already
                # reflected in identity_disputed. Raw snapshots need it here.
                if _capture is None and _reference_gap(self.base, i):
                    continue
                self.keys[i] = old["id"]
        self.translation = None
        if follow_moves:
            from .survey_translation import TranslationSearch

            trusted = {
                r["id"]
                for r in report.get("objects", ())
                if r.get("name") or r.get("dimensions") is not None
            }
            self.translation = TranslationSearch(
                self.base,
                {i for i, k in self.keys.items() if k not in trusted},
                use_footprints=use_footprints,
                recall=recall,
            )

    def poses(self, *, azimuth=0, tilt=40):
        """A three-pose virtual arc aimed at the measured foreground centroid."""
        if not np.isfinite(azimuth) or not 15 <= tilt <= 60:
            raise ValueError("Expected a finite azimuth and 15 to 60 degree tilt")
        if not self.keys:
            return []
        # Tiny detections come and go at the edge of the sensor. Keep the
        # survey centred on larger anchors so they cannot steer the next
        # pose away from a previously occupied surface. In an all-small
        # scene, use the available observations.
        unknown = self._aim
        if not unknown:
            return []
        anchors = [i for i in unknown if i not in self.base.small] or unknown
        centre = np.mean([self.base.rows[i]["position"] for i in anchors], axis=0)
        distance = np.linalg.norm(self.base.view.origin - centre)
        if distance < 0.1:
            return []
        out = []
        for yaw in (-2, 0, 2):
            a, b = np.deg2rad([azimuth % 360 + yaw, tilt])
            right = np.array([np.cos(a), np.sin(a), 0])
            forward = np.array(
                [-np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), -np.cos(b)]
            )
            pose = np.eye(4)
            pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
            pose[:3, 3] = centre - distance * forward
            out.append(pose)
        return out

    def interrupt(self):
        """A missed exposure cannot confirm a proposed move."""
        if self.translation is not None:
            self.translation.interrupt()

    def observe(self, frame, *, _patches=None):
        try:
            return self._observe(frame, _patches)
        except Exception:
            # Never bridge a corrupt or out-of-order exposure when confirming
            # a translation. The previous vacancy was measured independently.
            self.interrupt()
            raise

    def _observe(self, frame, patches, *, captured=None):
        stamp = frame["stamp"]
        if not np.isfinite(stamp) or stamp <= self.stamp:
            raise ValueError("Expected increasing survey timestamps")
        current = (
            captured
            if captured is not None
            else _Capture(
                frame,
                patches=patches,
                geometry_only=getattr(self.base, "geometry_only", False),
            )
        )
        cleared = set()
        left_clouds, right_clouds = {}, {}
        forward = self.base.matches(
            current, cleared=cleared if self.translation else None, overlaps=left_clouds
        )
        reverse = current.matches(self.base, overlaps=right_clouds)
        rows = []
        objects = []
        stationary = {}
        crowded = max(len(self.base.rows), len(current.rows)) >= 96
        # _measure requires distance product >= 0.01 and angle >= 15°.
        # By the cosine law a 25 mm baseline cannot satisfy both:
        # cos(angle) >= 1 - 0.025**2 / (2 * 0.01) > cos(15°).
        measure = np.linalg.norm(self.base.view.origin - current.view.origin) > 0.025
        for i, r in enumerate(current.rows):
            j = reverse.get(i)
            key = self.keys.get(j) if forward.get(j) == i else None
            row = {k: r[k] for k in ("box", "position", "visible_span", "partial")}
            if key is not None:
                left = left_clouds.get(j)
                right = right_clouds.get(i)
                if left is None or right is None:
                    key = None
                elif crowded and _anchor_jump(
                    self.base.view,
                    current.view,
                    left,
                    right,
                    self.base.rows[j]["position"],
                    r["position"],
                ):
                    # A merged silhouette may still project perfectly even
                    # when its anchor jumps to a neighbour. Quarantine both
                    # regions so translation cannot relink the same pair.
                    stationary[j] = i
                    key = None
                else:
                    stationary[j] = i
                    row["observed_surface"] = (
                        _measure(self.base, current, left, right, indices=(j, i))
                        if measure
                        else None
                    )
                    if (
                        self._guard_spans
                        and row["observed_surface"] is not None
                        and (
                            _clipped_span(row["observed_surface"], self.base.rows[j], r)
                            or _unresolved_extent(current, i, right)
                            or _unresolved_extent(self.base, j, left)
                        )
                    ):
                        row["observed_surface"] = None
            rows.append({**row, "depth_proposal": True, "id": key})
            if key is not None:
                objects.append(
                    {"id": key, "status": "visible", "name": self.known.get(key)}
                )
        if self.translation:
            prior_vacancies = self.translation.cleared.copy()
            for j, (i, shift, score) in self.translation.recover(
                current, stationary, cleared
            ).items():
                key = self.keys[j]
                rows[i].update(
                    id=key, translation_m=shift.tolist(), alignment_score=score
                )
                if j in self.translation.rechecked:
                    rows[i]["rechecked_translation"] = True
                objects.append({"id": key, "status": "visible", "name": None})
            from .survey_overlap import separate_overlaps

            parts = separate_overlaps(self.base, current, forward, self.keys, rows)
            if parts:
                rows = [r for i, row in enumerate(rows) for r in parts.get(i, [row])]
                objects.extend(
                    {"id": r["id"], "status": "visible", "name": None, "partial": True}
                    for group in parts.values()
                    for r in group
                )
        disputed = _opposing_texture(self.base, current, self.keys, rows)
        if self.translation:
            disputed.update(
                self.keys[i]
                for i in self.translation.stationary_conflicts
                if i in self.keys
            )
        if self.translation and prior_vacancies:
            conflicts = self.translation.contested_returns(
                prior_vacancies, self.keys, rows
            )
            disputed.update(self.keys[i] for i in conflicts)
            # Stationary proposals provisionally consume the vacancy in
            # recover(). A veto must not authorize the same link next frame.
            self.translation.cleared.update(
                i
                for i in prior_vacancies
                if i in self.keys and self.keys[i] in disputed
            )
        if (
            self.translation
            and self.translation.use_footprints
            and min(len(self.base.rows), len(current.rows)) >= 96
            and not any(
                "observed_surface" in row
                and row["id"] is not None
                and row["id"] not in disputed
                for row in rows
            )
        ):
            # With no surviving stationary correspondence, even two local
            # fits may be a replacement. Quarantined anchors, split fragments
            # and disputed IDs cannot establish continuity across a room.
            disputed.update(
                row["id"]
                for row in rows
                if "translation_m" in row
                and np.linalg.norm(row["translation_m"][:2]) >= 0.03
            )
        if (
            self.translation
            and self.translation.use_footprints
            and min(len(self.keys), len(current.rows)) >= 96
        ):
            # If a busy scene loses every other match, one local fit cannot
            # distinguish a lookalike from continuity. Leave it anonymous
            # until another independent identity also survives verification.
            surviving = {r["id"] for r in rows if r["id"] is not None} - disputed
            # Count only sites contradicted by depth in *this* view. Hidden
            # and off-camera items do not vote against scene continuity.
            # Require one surviving owner per ten contradicted locations.
            if surviving and (
                len(surviving) == 1
                or 10 * len(surviving) < len(cleared.intersection(self.keys))
            ):
                disputed.update(surviving)
                self.translation.cleared.update(
                    i for i in prior_vacancies if self.keys.get(i) in surviving
                )
        if disputed:
            for row in rows:
                if row["id"] in disputed:
                    row["id"] = None
                    for field in (
                        "observed_surface",
                        "translation_m",
                        "alignment_score",
                        "rechecked_translation",
                    ):
                        row.pop(field, None)
            objects = [o for o in objects if o["id"] not in disputed]
            if self.translation:
                for i, key in self.keys.items():
                    if key in disputed:
                        self.translation.pending.pop(i, None)
                        self.translation.confirming.pop(i, None)
                        self.translation.verified.pop(i, None)
                        self.translation.rechecked.discard(i)
                        self.translation.corroborated.pop(i, None)
        self.stamp = stamp
        return {"stamp": stamp, "detections": rows, "objects": objects}


def _fragmented_sizes(rows):
    """An adjacent anonymous component might be a detached part of the surface.

    Withhold new spans, never the identity. Use a fraction of the silhouette
    so the exclusion radius scales with the view. Only compare against rows
    without a track, since two known neighbours already have separate support.
    """
    loose = [row["box"] for row in rows if row["id"] is None and "box" in row]
    measured = [
        i
        for i, row in enumerate(rows)
        if row.get("observed_surface") is not None and "box" in row
    ]
    if not loose or not measured:
        return
    boxes = np.asarray([rows[i]["box"] for i in measured], dtype=float)
    others = np.asarray(loose, dtype=float)
    reach = (boxes[:, 2:] - boxes[:, :2]).max(axis=1) / 3
    gap = np.maximum(
        boxes[:, None, :2] - others[:, 2:], others[:, :2] - boxes[:, None, 2:]
    )
    for i in np.flatnonzero((gap.max(axis=2) <= reach[:, None]).any(axis=1)):
        rows[measured[i]]["observed_surface"] = None


class GeometryPreview:
    """Provisional surface tracks for a registered stream, independent of SQLite."""

    def __init__(self, *, geometry_only=False, recall=False, check_contrast=False):
        self._geometry_only = geometry_only
        self._recall = recall
        # A stored reference can require the stricter enrollment veto even
        # when the caller has disabled moved-object recovery for this run.
        self._check_contrast = recall or check_contrast
        self._survey = None
        self._reference = None
        self._last = None
        self._measurements = {}

    def cleared_ids(self):
        """Reference IDs with observed vacancy and no later stationary match."""
        if self._survey is None or self._survey.translation is None:
            return frozenset()
        keys = self._survey.keys
        return frozenset(keys[i] for i in self._survey.translation.cleared if i in keys)

    def _remember(self, rows, stamp):
        """Return prior geometry only for a current, stationary reference match.

        Each ID owns at most one two-view measurement. The original stamp
        remains attached across gaps. No prior estimate votes for identity.
        """
        from copy import deepcopy

        for row in rows:
            key = row["id"]
            if key is None:
                continue
            if "translation_m" in row:
                self._measurements.pop(key, None)
                continue
            if row.get("partial") or "observed_surface" not in row:
                continue
            surface = row["observed_surface"]
            if surface is not None:
                self._measurements[key] = dict(deepcopy(surface), stamp=stamp)
                continue
            previous = self._measurements.get(key)
            if previous is None:
                continue
            # A newly visible extent can exceed a previous incomplete span.
            # In that case withhold the older record, even if the ID agrees.
            visible = row.get("visible_span")
            if visible is not None and all(
                0 <= value <= limit + 0.008
                for value, limit in zip(visible, previous["span_m"], strict=True)
            ):
                row["remembered_surface"] = deepcopy(previous)

    def __call__(self, sequence, frame):
        from copy import deepcopy

        stamp = frame["stamp"]
        if self._survey is None:
            capture = _Capture(
                frame,
                geometry_only=self._geometry_only,
                check_contrast=self._check_contrast,
            )
            rows = [
                dict(
                    id=i + 1,
                    depth_proposal=True,
                    **{k: r[k] for k in ("box", "position", "visible_span", "partial")},
                )
                for i, r in enumerate(capture.rows)
            ]
            # A box spanning two substantial groups of rays cannot define
            # one physical identity. Keep the detection for inspection but
            # exclude it from both stationary and translated reference IDs.
            for i, row in enumerate(rows):
                if _reference_gap(capture, i):
                    row["identity_disputed"] = True
            survey = AngleSurvey(
                {"stamp": stamp, "detections": rows},
                frame,
                follow_moves=True,
                recall=self._recall,
                _capture=capture,
                _guard_spans=True,
            )
            if survey.keys:
                self._survey = survey
                self._reference = stamp
            # A repeated box or missing anchor cannot start a track.
            rows = deepcopy(rows)
            for i, row in enumerate(rows):
                row["id"] = survey.keys.get(i)
        else:
            if sequence != self._last + 1:
                self._survey.interrupt()
            rows = self._survey.observe(frame)["detections"]
            _fragmented_sizes(rows)
            self._remember(rows, stamp)
        self._last = sequence
        # This namespace never shares IDs with the persistent map. Do not
        # expose a name, trusted dimensions or planner-ready object records.
        for row in rows:
            row["preview_id"] = row.pop("id")
        return {"reference_stamp": self._reference, "stamp": stamp, "regions": rows}


class AngleInspection:
    """Two independent triplets. A name needs support from both viewing directions."""

    def __init__(self, reference, frame, *, limit=64, follow_moves=False):
        from .room_inspection import RoomInspection

        self.survey = AngleSurvey(reference, frame, follow_moves=follow_moves)
        self.windows = [RoomInspection(limit=limit) for _ in range(2)]
        self.count = 0
        self.failed = False

    def requests(self):
        return [
            pose.tolist()
            for az in (0, 180)
            for pose in self.survey.poses(azimuth=az, tilt=42)
        ]

    def observe(self, frame, *, detail=None):
        if self.failed or self.count >= 6:
            raise ValueError("Expected exactly six new exposures")
        self.failed = True
        report = self.survey.observe(frame)
        self.windows[self.count // 3].observe(report, frame, detail=detail)
        self.count += 1
        self.failed = False
        return report

    def review(self, bank, captioner):
        if self.count != 6 or self.failed:
            raise ValueError("An intact six-frame sequence is required")
        self.failed = True
        labels = bank.labels
        left, right = (w.history for w in self.windows)
        results = [w.review(bank, captioner) for w in self.windows]
        complete = all(r["complete"] for r in results) and bank.labels is labels
        candidates = {r["id"]: r for r in results[0]["suggestions"]}
        suggestions = []
        if complete:
            for item in results[1]["suggestions"]:
                key = item["id"]
                first = candidates.get(key)
                if first is None or first["suggested_name"] != item["suggested_name"]:
                    continue
                a, b = left[key], right[key]
                point = (a[1].xyz + b[1].xyz) / 2
                rays = np.array([v.pose[:3, 3] - point for v in (*a, *b)])
                lengths = np.linalg.norm(rays, axis=1)
                if lengths.min() < 0.10:
                    continue
                rays /= lengths[:, None]
                # Confirm actual parallax even if the caller ignored the plan.
                if (rays[:3] @ rays[3:].T).max() > np.cos(np.deg2rad(25)):
                    continue
                suggestions.append(
                    {
                        "id": key,
                        "suggested_name": item["suggested_name"],
                        "stamps": first["stamps"] + item["stamps"],
                        "detail_views": first["detail_views"] + item["detail_views"],
                    }
                )
        return {
            "complete": complete,
            "suggestions": suggestions,
            "stats": [r["stats"] for r in results],
            "elapsed_ms": sum(r["elapsed_ms"] for r in results),
        }
