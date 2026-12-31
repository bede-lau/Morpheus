"""Read-only recovery of displaced surfaces in calibrated RGB-D surveys.

Only translations on measured horizontal supports are modelled. A candidate
needs both geometric and appearance evidence from both directions. Never mix
pre-move and post-move samples into a stationary surface estimate.
"""

import numpy as np

_DENSE_STEP = 0.018
_GRID = np.indices((5, 5)).reshape(2, 25).T - 2
_NEIGHBORS = _GRID[(np.abs(_GRID).max(axis=1) == 1)]
_REFINEMENTS = 12
_RECALL = 96


def _profiles(frame):
    n = len(frame.rows)
    if not n:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0), np.empty((0, 3))
    levels = np.full(n, np.nan)
    # Batch the same linear 1st/99th percentile interpolation across patches.
    # Only four order statistics per axis survive the sample selection.
    edges = np.full((n, 2, 2, 3), np.nan)
    fractions = np.zeros((n, 2, 1))
    for i, row in enumerate(frame.rows):
        cloud = frame.cloud(i)
        level = row["support_z"]
        if len(cloud) < 48 or level is None or not np.isfinite(cloud).all():
            continue
        a, b = 0.01 * (len(cloud) - 1), 0.99 * (len(cloud) - 1)
        lo, hi = int(a), int(b)
        cloud.partition((lo, lo + 1, hi, hi + 1), axis=0)
        edges[i, 0] = cloud[lo : lo + 2]
        edges[i, 1] = cloud[hi : hi + 2]
        fractions[i, :, 0] = a - lo, b - hi
        levels[i] = level
    start, end = edges[:, :, 0], edges[:, :, 1]
    delta = end - start
    limits = np.where(
        fractions < 0.5, start + fractions * delta, end - (1 - fractions) * delta
    )
    low, high = limits[:, 0], limits[:, 1]
    centers = (low + high) * 0.5
    centers[:, 2] = high[:, 2] - levels
    sums = np.add.reduceat(frame.colors, frame.offsets[:-1], axis=0)
    return centers, high - low, levels, sums / np.diff(frame.offsets)[:, None]


def _already_present(reference, current, j):
    """A destination may already contain this patch even without a proposal.

    Project unshifted samples into the original camera. Never turn a lack
    of coverage in the old view into a positive vote for motion.
    """
    part = slice(current.offsets[j], current.offsets[j + 1])
    owned = current.source[part] == j
    count = int(owned.sum())
    if count < 12:
        return False
    view = reference.view
    q = (current.world[part][owned] - view.origin) @ view.rotation @ view.k.T
    z = q[:, 2]
    x, y = np.rint(q[:, :2] / np.maximum(z[:, None], 0.01)).astype(int).T
    h, w = view.depth.shape
    valid = (z > 0.01) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x[valid], y[valid]
    aligned = np.abs(view.depth[y, x] - z[valid]) < 0.003
    diff = np.abs(reference.rgb[y, x] - current.colors[part][owned][valid])
    return bool((aligned & (diff.max(1) <= 18)).sum() >= max(12, 0.60 * count))


def _isolated(frame, margin):
    """Keep close, aligned fragments out of whole-object relocation."""
    boxes = np.array([r["box"] for r in frame.rows])

    def axis(start, end):
        length = end - start
        smaller = np.minimum(length[:, None], length)
        common = np.minimum(end[:, None], end) - np.maximum(start[:, None], start)
        return common >= -margin * smaller, common >= 0.7 * smaller

    near_x, aligned_x = axis(boxes[:, 0], boxes[:, 2])
    near_y, aligned_y = axis(boxes[:, 1], boxes[:, 3])
    adjacent = near_x & near_y & (aligned_x | aligned_y)
    np.fill_diagonal(adjacent, False)
    return ~adjacent.any(1)


def _inconsistent_stationary(reference, current, stationary, footprints):
    """A returned patch can occupy an old box without being its owner.

    Withhold the ID only when both measured top and vertical span contradict
    the stationary hypothesis and agree instead with a visually similar
    nonstationary copy on another support. Never assign the rival.
    """
    if not stationary or footprints is None:
        return set()
    old, spans, levels, _ = reference
    now, sizes, _, _ = current
    ids, targets = np.asarray(list(stationary.items()), dtype=int).T
    top = now[targets, 2] - old[ids, 2]
    height = sizes[targets, 2] - spans[ids, 2]
    shifted = (np.abs(top) > 0.0025) & (np.abs(height) > 0.0025) & (top * height > 0)
    if not shifted.any():
        return set()
    ids, targets = ids[shifted], targets[shifted]
    possible = (
        (np.abs(now[targets, None, 2] - old[None, :, 2]) <= 0.001)
        & (np.abs(sizes[targets, None, 2] - spans[None, :, 2]) <= 0.001)
        & (np.abs(levels[ids, None] - levels[None, :]) > 0.004)
    )
    possible[:, list(stationary)] = False
    bad = set()
    for k, j in zip(*np.nonzero(possible), strict=True):
        i, t = ids[k], targets[k]
        if (
            np.max(np.abs(spans[i, :2] - spans[j, :2])) <= 0.008
            and np.max(np.abs(sizes[t, :2] - spans[j, :2])) <= 0.008
            and footprints[i] @ footprints[j] >= 0.94
        ):
            bad.add(int(i))
    return bad


def _shelf_rivals(profiles, ids, stationary=(), *, vacancies=None):
    """Locate potential copies off their original anchors on another shelf."""
    centers, spans, levels, colors = profiles
    # Use the tight depth vote for height. A different viewing angle can
    # hide a side on each object, so allow two silhouette errors in XY.
    rivals = (np.abs(centers[ids, None, 2] - centers[None, :, 2]) <= 0.001) & (
        np.abs(levels[ids, None] - levels[None, :]) > 0.004
    )
    if vacancies is not None:
        active = np.zeros(len(levels), dtype=bool)
        active[list(vacancies)] = True
        rivals &= active
    rivals[:, list(stationary)] = False
    i, j = np.nonzero(rivals)
    result = np.zeros(len(ids), dtype=bool)
    if len(i):
        k = ids[i]
        # A uniform brightness offset belongs to the shelf, not necessarily
        # the object. Compare channel spread within the RGB vote tolerance.
        delta = colors[k] - colors[j]
        error = np.abs(delta).max(1)
        similar = (error < 12) | ((error < 25) & (np.ptp(delta, axis=1) < 12))
        spread = np.abs(spans[k, :2] - spans[j, :2])
        alike = (spread.max(1) <= 0.008) & similar
        if vacancies is None:
            # Only for the two-ended dense veto. A grazing angle can hide
            # the side of an upright item. Require tight agreement on both
            # top and vertical extent, not just the visible silhouette.
            height = np.minimum(spans[k, 2], spans[j, 2])
            upright = np.maximum(spans[k, :2], spans[j, :2]).max(1) <= height
            alike |= (
                upright
                & similar
                & (np.abs(spans[k, 2] - spans[j, 2]) <= 0.001)
                & (spread.min(1) <= 0.008)
                & (spread.max(1) <= height * 0.32)
            )
        result[i[alike]] = True
    return result


def _possible_fragment(frame, ids):
    """A small patch next to a much larger component can be a detached part."""
    boxes = np.asarray([r["box"] for r in frame.rows], dtype=float)
    sizes = boxes[:, 2:] - boxes[:, :2]
    areas = sizes.prod(axis=1)
    gap = np.maximum(
        boxes[ids, None, :2] - boxes[:, 2:], boxes[:, :2] - boxes[ids, None, 2:]
    )
    near = gap.max(axis=2) <= sizes[ids].max(axis=1)[:, None] / 3
    return (near & (areas >= 2 * areas[ids, None])).any(axis=1)


def _light(frame, i):
    """Local illumination cue from measured support pixels only."""
    row = frame.rows[i]
    x, y, u, v = row["box"]
    pad = max(3, min(12, min(v - y, u - x) // 5))
    h, w = frame.labels.shape
    py, px = np.mgrid[
        max(0, y - pad) : min(h, v + pad), max(0, x - pad) : min(w, u + pad)
    ]
    depth = frame.view.depth[py, px]
    a, b, c = frame.view.rays[2]
    z = (px * a + py * b + c) * depth + frame.view.origin[2]
    valid = (
        (depth > 0)
        & (np.abs(z - row["support_z"]) < 0.003)
        & (frame.labels[py, px] == -1)
    )
    if valid.sum() < 32:
        return None
    return np.median(frame.rgb[py[valid], px[valid]], axis=0)


def _gain(a, i, b, j):
    source, target = _light(a, i), _light(b, j)
    if source is None or target is None or min(source.min(), target.min()) < 18:
        return 1.0
    ratio = target / source
    gain = float(np.median(ratio))
    # A tint change can mean a different supporting material. Only use a
    # corroborated brightness change, never adjust channels independently.
    if np.max(np.abs(ratio / gain - 1)) > 0.08 or not 0.33 <= gain <= 3:
        return 1.0
    return gain


def _votes(a, i, b, j, offsets, step, gain=1.0):
    sample = slice(a.offsets[i], a.offsets[i + 1], step)
    project = b.view.rotation @ b.view.k.T
    q = (a.world[sample] - b.view.origin) @ project
    deltas = offsets @ project
    if (
        gain == 1
        and b.view.depth.dtype == np.float32
        and getattr(b, "vote_kernel", None) is not None
    ):
        from .survey_votes import reduce_votes

        return reduce_votes(
            b.vote_kernel, q, deltas, a.source[sample], i, a.colors[sample], b, j
        )
    coords = q[None] + deltas[:, None]
    z = coords[:, :, 2]
    uv = np.rint(coords[:, :, :2] / np.maximum(z[:, :, None], 0.01)).astype(int)
    h, w = b.labels.shape
    x, y = uv[:, :, 0].clip(0, w - 1), uv[:, :, 1].clip(0, h - 1)
    visible = (z > 0.01) & (uv[:, :, 0] == x) & (uv[:, :, 1] == y)
    inside = (b.labels[y, x] == j) & (a.source[sample] == i) & visible
    error = np.abs(b.view.depth[y, x] - z)
    clear = visible & (b.near[y, x] > z + 0.004)
    rgb = np.abs(b.rgb[y, x] - a.colors[sample][None]).max(2)
    if gain != 1:
        corrected = np.abs(b.rgb[y, x] - gain * a.colors[sample][None]).max(2)
        rgb = np.minimum(rgb, corrected)
    return np.column_stack(
        [((error < eps) & inside).mean(1) for eps in (0.001, 0.002, 0.004)]
        + [
            clear.mean(1),
            (inside & (error < 0.003) & (rgb < 25)).mean(1),
            inside.mean(1),
        ]
    )


def _score(a, i, b, j, shifts, step):
    f = _votes(a, i, b, j, shifts, step)
    r = _votes(b, j, a, i, -shifts, step)
    # Reward precise fits. Visible free space through a predicted surface
    # challenges the hypothesis even when part of a silhouette aligns.
    values = (f + r) @ np.array([0.32, 0.25, 0.20, -0.30, 0.12, 0.11]) * 0.5
    return values, np.minimum(f, r), np.maximum(f, r)


def _align(a, i, b, j, shift, scale, steps, *, prefer_center=False):
    for fraction in steps:
        variants = np.repeat(shift[None], 25, axis=0)
        variants[:, :2] += _GRID * scale * fraction
        scores, _, _ = _score(a, i, b, j, variants, 5)
        winner = scores.argmax()
        # On a flat surface several shifts can round to identical pixels.
        # Preserve the measured centre instead of adding a grid offset.
        middle = len(variants) // 2
        if prefer_center and scores[middle] == scores[winner]:
            winner = middle
        shift = variants[winner]
    scores, low, high = _score(a, i, b, j, shift[None], 1)
    if scores[0] >= 0.49 and low[0, 4] < 0.1:
        gain = _gain(a, i, b, j)
        if gain != 1:
            left = _votes(a, i, b, j, shift[None], 1, gain)
            right = _votes(b, j, a, i, -shift[None], 1, 1 / gain)
            if min(left[0, 4], right[0, 4]) >= 0.2:
                low[0, 4] = min(left[0, 4], right[0, 4])
    return shift, float(scores[0]), low[0], high[0]


def _contested(best, rival, dense):
    # Different copies of a product can outscore the original after a view
    # change. In clutter, even the weaker fit can explain the observation.
    return rival >= best - 0.10 or (dense and rival >= 0.49)


def _surface_fit(fit):
    _, score, low, high = fit
    return score >= 0.60 and high[3] <= 0.01 and low[4] >= 0.40 and low[5] >= 0.85


def _align_surface(a, i, b, j, shift, scale, *, fit=None):
    """Retry only a failed, unique footprint pair at camera sampling scale."""
    step = _DENSE_STEP
    if fit is None:
        fit = _align(a, i, b, j, shift, scale, (step,), prefer_center=True)
    if _surface_fit(fit):
        return fit
    # The grid spans two steps on each side. For a tiny object the normal
    # metric search can cover less than one pixel. Look up to one pixel
    # away (at most 8 mm) without refining the previous fit or changing the
    # copy, vacancy, pixel-consistency or second-pose checks.
    anchor = b.rows[j]["position"]
    if anchor is None:
        return fit
    view = b.view
    depth = (np.asarray(anchor) - view.origin) @ view.rotation[:, 2]
    spacing = min(0.004, 0.5 * depth / min(view.k[0, 0], view.k[1, 1]))
    if spacing <= scale * step:
        return fit
    retry = _align(a, i, b, j, shift, scale, (spacing / scale,), prefer_center=True)
    return retry if retry[1] > fit[1] else fit


def _refine_motion(a, i, b, j, scale, fit):
    """Refine an isolated footprint in XY, holding its support height fixed."""
    anchor = b.rows[j]["position"]
    if anchor is None:
        return fit
    view = b.view
    depth = (np.asarray(anchor) - view.origin) @ view.rotation[:, 2]
    if not np.isfinite(depth) or depth <= 0:
        return fit
    # Scale the coarse correction to one pixel, then a third of a pixel.
    # Two steps in either direction stay within 9.34 mm of the original
    # estimate, below the 12 mm independent-patch separation.
    pitch = np.clip(depth / min(view.k[0, 0], view.k[1, 1]), 0.0006, 0.0035)
    step = pitch / scale
    retry = _align(a, i, b, j, fit[0], scale, (step, step / 3), prefer_center=True)
    if _surface_fit(retry):
        return retry
    # Strided votes can miss a thin surface. For a near miss sample the
    # immediate half-step neighbours of the original fit with every ray.
    if fit[1] < 0.45 or fit[2][4] < 0.20 or fit[2][5] < 0.70:
        return fit
    shifts = np.repeat(fit[0][None], len(_NEIGHBORS), axis=0)
    shifts[:, :2] += _NEIGHBORS * min(scale * _DENSE_STEP / 2, 0.0035)
    scores, low, high = _score(a, i, b, j, shifts, 1)
    for k in np.argsort(-scores, kind="stable"):
        candidate = (shifts[k], float(scores[k]), low[k], high[k])
        if _surface_fit(candidate):
            return candidate
    return fit


def _upper_fit(a, i, b, j, scale, fit, prior):
    """Retry a prior displacement using the common upper surface as an XY anchor."""
    left, right = a.cloud(i), b.cloud(j)
    source, target = a.rows[i]["support_z"], b.rows[j]["support_z"]
    if source is None or target is None or min(len(left), len(right)) < 24:
        return fit
    az, bz = left[:, 2] - source, right[:, 2] - target
    # A grazing view may expose more of the lower sides. Measure both
    # envelopes above the same height relative to their own supports.
    top = min(np.quantile(az, 0.99), np.quantile(bz, 0.99))
    if not np.isfinite(top) or top <= 0:
        return fit
    x, y = left[az >= top / 2, :2], right[bz >= top / 2, :2]
    if min(len(x), len(y)) < 24:
        return fit

    def center(points):
        return (points.min(0) + points.max(0)) * 0.5

    # Keep the measured support shift in Z. Neither the previous pose nor
    # the new center may pull a match away from the current alignment.
    shifts = np.repeat(fit[0][None], 1 + len(_NEIGHBORS), axis=0)
    shifts[:, :2] = center(y) - center(x)
    shifts[1:, :2] += _NEIGHBORS * min(scale * _DENSE_STEP / 2, 0.0035)
    shifts = shifts[
        (np.linalg.norm(shifts[:, :2] - fit[0][:2], axis=1) < 0.008)
        & (np.linalg.norm(shifts[:, :2], axis=1) >= 0.03)
        & (np.linalg.norm(shifts - prior[0], axis=1) < 0.008)
    ]
    if not len(shifts):
        return fit
    scores, low, high = _score(a, i, b, j, shifts, 1)
    for k in np.argsort(-scores, kind="stable"):
        candidate = (shifts[k], float(scores[k]), low[k], high[k])
        if _surface_fit(candidate):
            return candidate
    return fit


class TranslationSearch:
    """Bound fine alignment cost and let ambiguous alternatives block a link."""

    def __init__(self, reference, allowed, *, use_footprints=True, recall=False):
        self.base = reference
        self.use_footprints = use_footprints
        self.recall = recall
        self.allowed = set(allowed)
        self.cleared = set()
        self.pending = {}
        self._strong_pending = {}
        self._nominations = {}
        self._shape_rivals = None
        self.profiles = _profiles(reference)
        self.isolation = {}
        self.vote_kernel = None
        if len(reference.rows) >= 96:
            from .survey_votes import kernel

            self.vote_kernel = kernel()
            reference.vote_kernel = self.vote_kernel
        self.footprints = None
        self.confirming = {}
        self.corroborated = {}
        self.verified = {}
        self.rechecked = set()
        self.stationary_conflicts = set()

    def interrupt(self):
        self.pending.clear()
        self._strong_pending.clear()
        self._nominations.clear()
        self._shape_rivals = None
        self.confirming.clear()
        self.corroborated.clear()
        self.verified.clear()
        self.rechecked.clear()
        self.stationary_conflicts.clear()

    def _recheck(self, current, profiles, stationary, result):
        """One extra exposure can verify the original at a frozen displacement.

        Never estimate the shift anew from a weak observation. Only a fresh
        two-view confirmation can grant another check.
        """
        previous = self.verified
        self.verified = {
            i: shift.copy()
            for i, (_, shift, _) in result.items()
            if i in self.cleared and np.linalg.norm(shift[:2]) >= 0.03
        }
        missing = previous.keys() - stationary.keys() - result.keys()
        if not missing:
            return
        from .survey_overlap import _independent

        centers, _, levels, _ = self.profiles
        new, _, supports, _ = profiles
        occupied = set(stationary.values()) | {v[0] for v in result.values()}
        candidates = {}
        for i in missing:
            if i not in self.cleared or i not in self.allowed:
                continue
            shift = previous[i]
            expected = centers[i, :2] + shift[:2]
            near = np.flatnonzero(
                (np.linalg.norm(new[:, :2] - expected, axis=1) <= 0.008)
                & (np.abs(supports - levels[i] - shift[2]) <= 0.002)
            )
            if len(near) == 1 and near[0] not in occupied:
                candidates.setdefault(int(near[0]), []).append(i)
        for j, refs in candidates.items():
            if len(refs) != 1 or not _independent(current)[j]:
                continue
            i = refs[0]
            if not _independent(self.base)[i]:
                continue
            shift = previous[i]
            scores, low, high = _score(self.base, i, current, j, shift[None], 1)
            if (
                scores[0] >= 0.72
                and low[0, 4] >= 0.55
                and low[0, 5] >= 0.90
                and high[0, 3] <= 0.005
            ):
                result[i] = (j, shift, float(scores[0]))
                self.rechecked.add(i)

    def _discard(self, i, result=None):
        if result is not None:
            result.pop(i, None)
        self.verified.pop(i, None)
        self.rechecked.discard(i)
        self.corroborated.pop(i, None)
        self.pending.pop(i, None)
        self._strong_pending.pop(i, None)
        self.confirming.pop(i, None)

    def _dense(self, current, profiles, stationary, result, fits, prior_shapes):
        from .surface_footprints import footprints, split_rivals, unambiguous

        if not self.cleared and not self.verified:
            self.confirming.clear()
            return
        if self.footprints is None:
            self.footprints = footprints(self.base, self.profiles)
        vectors = footprints(current, profiles)
        self._additional(
            current, profiles, stationary, result, vectors, fits, prior_shapes
        )
        self._recheck(current, profiles, stationary, result)
        # A target nominated for two references cannot corroborate either
        # one, including on the next exposure. Count pending votes too.
        for owners in self._nominations.values():
            if len(owners) > 1:
                for i in owners:
                    self._discard(i, result)
        # Mixed evidence can fill a missed link, but cannot prevent
        # collection of a fresh footprint or renew a one-frame recheck.
        # Retain any conflict for the next observation instead of assigning
        # its destination to two references.
        occupied = {j for j, _, _ in result.values()}
        for i, (j, shift, score) in self.corroborated.items():
            # Either path may provide the second observation, but never
            # override a conflicting nomination from the other path.
            if i in self.pending and i in self.confirming:
                continue
            if i not in result and j not in occupied:
                result[i] = (j, shift, score)
                occupied.add(j)
        # The earlier search also uses visible vertical span. A pair of
        # identical containers can exchange apparent side coverage across
        # views. Check every displaced assignment before exposing it.
        displaced = {
            i: j
            for i, (j, shift, _) in result.items()
            if np.linalg.norm(shift[:2]) >= 0.03
        }
        # The first shape observation may never have been published. Apply
        # all dense vetoes to that evidence too, without consuming a target
        # or modifying ordinary shape search when only the extra path fails.
        for i, j in tuple(self._strong_pending.items()):
            if (
                i in self.confirming
                or i in self.rechecked
                or ((i in result or j in occupied) and displaced.get(i) != j)
            ):
                del self._strong_pending[i]
            else:
                displaced[i] = j
        if displaced:
            ids = np.array(list(displaced))
            targets = np.array(list(displaced.values()))
            safe = unambiguous(self.footprints, self.profiles, ids)
            safe &= unambiguous(vectors, profiles, targets)
            # Two displaced copies can each resemble the previous occupant
            # of their new shelf. Require a loose rival in both captures
            # before overriding the footprint test. Never promote a runner-up.
            safe &= ~(
                _shelf_rivals(self.profiles, ids, stationary)
                & _shelf_rivals(profiles, targets, stationary.values())
            )
            # Both ends can be minor parts of different copies. A stable
            # displacement over several frames cannot disambiguate them.
            # Only veto after competition, never promote the runner-up.
            safe &= ~(
                _possible_fragment(self.base, ids)
                & _possible_fragment(current, targets)
            )
            # A copy can occupy two adjacent regions when the viewpoint
            # or support height changes. Fragments may only veto a match.
            remaining = np.flatnonzero(safe)
            if len(remaining):
                safe[remaining] &= ~split_rivals(
                    self.base, self.profiles, ids[remaining], self.footprints
                )
                safe[remaining] &= ~split_rivals(
                    current, profiles, targets[remaining], vectors
                )
            for k in np.flatnonzero(safe):
                if _already_present(self.base, current, targets[k]):
                    safe[k] = False
            for i in ids[~safe]:
                if i in result:
                    self._discard(i, result)
                else:
                    self._strong_pending.pop(i, None)

    def _recall(self, current, profiles, refs, used, vectors, fits, *, retries=None):
        """Nominate missed pairs from measured size, then let every rival compete.

        The full fit decides, never how a pair was found. A reference or
        destination is skipped if its whole rival set exceeds the budget.
        """
        from .surface_footprints import unambiguous
        from .survey_overlap import _independent

        if not refs:
            return
        centers, spans, levels, _ = self.profiles
        new, sizes, supports, _ = profiles
        heights = np.abs(centers[:, None, 2] - new[None, :, 2])
        widths = np.maximum(
            np.abs(spans[:, None, 0] - sizes[None, :, 0]),
            np.abs(spans[:, None, 1] - sizes[None, :, 1]),
        )
        eligible = (heights <= 0.0025) & (widths <= 0.008)
        eligible &= _independent(current)[None, :]
        eligible[:, list(used)] = False
        rivals = (heights <= 0.004) & (widths <= 0.012)
        refs = np.asarray(refs)
        refs = refs[_independent(self.base)[refs] & eligible[refs].any(axis=1)]
        refs = refs[unambiguous(self.footprints, self.profiles, refs)]
        # Charge the same complete rows and columns, even if a cheap veto
        # saves work. This keeps the shortlist independent of early exits.
        reserved, aligned = set(), {}

        def reserve(pairs):
            if len(reserved.union(pairs)) > _RECALL:
                return False
            reserved.update(pairs)
            return True

        def alignment(u, v):
            if (u, v) not in aligned:
                shift = new[v] - centers[u]
                shift[2] = supports[v] - levels[u]
                scale = max(spans[u].max(), sizes[v].max())
                aligned[u, v] = _align_surface(
                    self.base, u, current, v, shift, scale, fit=fits.get((u, v))
                )
            return aligned[u, v]

        def retry_rival(i, j):
            # A full surface fit can veto another nomination even when
            # its own competition is incomplete or its target is occupied.
            return retries and any(
                (u == i or v == j) and (u, v) != (i, j) for u, v in retries
            )

        for i in map(int, refs):
            row = [(i, int(v)) for v in np.flatnonzero(rivals[i])]
            if not reserve(row):
                continue
            passing = [
                v
                for _, v in row
                if eligible[i, v]
                and max(spans[i].max(), sizes[v].max()) >= 0.018
                and np.linalg.norm(new[v, :2] - centers[i, :2])
                >= max(spans[i].max() * 0.5, sizes[v].max() * 0.5, 0.03)
                and _surface_fit(alignment(i, v))
            ]
            if len(passing) != 1:
                continue
            j = passing[0]
            column = [(int(u), j) for u in np.flatnonzero(rivals[:, j])]
            if not reserve(column) or retry_rival(i, j):
                continue
            # An ambiguous target cannot win. Keep its full reservation, but
            # skip the rival rays unless an upper-surface retry depends on
            # exactly which alignments the ordinary pass has already used.
            distinct = unambiguous(vectors, profiles, np.array([j]))[0]
            if not distinct and not retries:
                continue
            score = aligned[i, j][1]
            if any(
                _contested(score, alignment(*pair)[1], True)
                for pair in {*row, *column} - {(i, j)}
            ):
                continue
            if not distinct:
                continue
            # A cropped detection can put a strong shape rival outside the
            # size gate. Keep the nomination as a veto against other owners,
            # but never let a frozen recheck resurrect this disputed match.
            if any(
                (u == i or v == j)
                and (u, v) != (i, j)
                and _contested(score, fit[1], True)
                for (u, v), fit in fits.items()
            ):
                self._nominations.setdefault(j, set()).add(i)
                self._discard(i)
                continue
            yield i, j, aligned[i, j]

        # An upper-surface retry may fill a miss only after the normal
        # nominations have competed. Include both geometric shortlists and
        # any cached fit, even for unavailable or otherwise ineligible rivals.
        if not retries:
            return
        if self._shape_rivals is not None:
            rivals |= self._shape_rivals
        for (i, j), fit in retries.items():
            if (
                i not in refs
                or not eligible[i, j]
                or i in self.pending
                or i in self.confirming
                or self._nominations.get(j, set()) - {i}
                or retry_rival(i, j)
                or not unambiguous(vectors, profiles, np.array([j]))[0]
            ):
                continue
            others = {(i, int(v)) for v in np.flatnonzero(rivals[i])}
            others.update((int(u), j) for u in np.flatnonzero(rivals[:, j]))
            others.update((u, v) for u, v in fits if u == i or v == j)
            others.discard((i, j))
            # Only use unspent ray checks. A partial row or column is never
            # enough to promote a candidate, even after two agreeing views.
            if len(others | aligned.keys()) > _RECALL:
                continue
            if any(
                (pair in fits and _contested(fit[1], fits[pair][1], True))
                or _contested(fit[1], alignment(*pair)[1], True)
                for pair in others
            ):
                continue
            yield i, j, fit

    def _additional(
        self, current, profiles, stationary, result, vectors, fits, prior_shapes=None
    ):
        previous, self.confirming = self.confirming, {}
        free = (
            self.cleared.intersection(self.allowed) - stationary.keys() - result.keys()
        )
        if not free:
            return
        from .surface_footprints import distinctive_pairs

        pairs = distinctive_pairs(self.footprints, vectors, self.profiles, profiles)
        occupied = set(stationary.values()) | {v[0] for v in result.values()}
        options = [(i, j) for i, j in pairs if i in free and j not in occupied]
        if not options and not self.recall:
            return
        from .survey_overlap import _independent

        isolated = _independent(self.base)
        separate = _independent(current)
        centers, spans, levels, _ = self.profiles
        new, sizes, supports, _ = profiles
        pose = np.r_[current.view.origin, current.view.rotation.ravel()]
        retries = {}
        remaining = _REFINEMENTS
        for i, j in sorted(options, key=lambda pair: pair[0] not in previous)[:48]:
            if not isolated[i] or not separate[j]:
                continue
            scale = max(spans[i].max(), sizes[j].max())
            shift = new[j] - centers[i]
            if scale < 0.018 or np.linalg.norm(shift[:2]) < max(scale * 0.5, 0.03):
                continue
            shift[2] = supports[j] - levels[i]
            fit = _align_surface(
                self.base, i, current, j, shift, scale, fit=fits.get((i, j))
            )
            if not _surface_fit(fit):
                # Only refine existing, reciprocal nominations. Never
                # spend the retry budget on an unrelated surface.
                if not remaining or fit[1] < 0.36 or fit[3][3] > 0.12:
                    continue
                remaining -= 1
                fit = _refine_motion(self.base, i, current, j, scale, fit)
                if not _surface_fit(fit):
                    prior = previous.get(i) or (prior_shapes or {}).get(i)
                    if (
                        self.recall
                        and prior is not None
                        and np.linalg.norm(prior[1] - pose) > 1e-5
                    ):
                        retry = _upper_fit(self.base, i, current, j, scale, fit, prior)
                        if _surface_fit(retry):
                            # A rival's pending shape must not carry a disputed
                            # destination into the next view, even if neither wins.
                            self._nominations.setdefault(j, set()).add(i)
                            retries[i, j] = retry
                    continue
            if self.recall:
                # A refined footprint competes even before it can publish.
                # Reserve its destination and preserve its strongest evidence
                # for every recall row and column in this exposure.
                occupied.add(j)
                fits[i, j] = fit
            self._propose(i, j, fit, pose, previous, result, prior_shapes)
        if not self.recall:
            return
        # Second exposures go first so a new candidate cannot starve them.
        missed = sorted(
            free - self.confirming.keys() - result.keys(),
            key=lambda i: (i not in previous, i),
        )
        used = occupied | {v[0] for v in result.values()}
        for i, j, fit in self._recall(
            current, profiles, missed, used, vectors, fits, retries=retries
        ):
            self._propose(i, j, fit, pose, previous, result, prior_shapes)

    def _propose(self, i, j, fit, pose, previous, result, prior_shapes):
        """Publish a surface fit only when a second pose repeats its displacement."""
        shift, score, _, _ = fit
        self.confirming[i] = (shift, pose)
        if self.recall:
            self._nominations.setdefault(j, set()).add(i)
        # A strict shape match can also come first. Keep mixed evidence
        # out of the frozen recheck path and never replace a footprint.
        if i in previous:
            evidence, target = previous[i], result
        elif (
            prior_shapes
            and i in prior_shapes
            and i not in self.pending
            and np.linalg.norm(shift[:2]) >= 0.03
        ):
            evidence, target = prior_shapes[i], self.corroborated
        else:
            return
        last_shift, last_pose = evidence
        if (
            np.linalg.norm(last_shift - shift) < 0.008
            and np.linalg.norm(last_pose - pose) > 1e-5
        ):
            target[i] = (j, shift, score)

    def contested_returns(self, prior, keys, rows):
        """A cleared slot does not identify which visual twin returned.

        Small shifts, stationary matches and fragments can bypass the
        ordinary long-displacement copy check. Compare their references
        to the entire original gallery before publishing any of them.
        """
        if not prior or not self.use_footprints:
            return set()
        visible = {r["id"] for r in rows if r["id"] is not None}
        ids = np.array(
            [i for i in prior if i in keys and keys[i] in visible], dtype=int
        )
        if not len(ids):
            return set()
        from .surface_footprints import footprints, unambiguous

        # An object can leave its shelf just as a different slot refills.
        # Include newly cleared rivals as well as pre-match vacancies from
        # the checkpoint. This ambiguity exists even in a sparse room.
        disputed = _shelf_rivals(self.profiles, ids, vacancies=prior | self.cleared)
        if len(self.base.rows) >= 96:
            if self.footprints is None:
                self.footprints = footprints(self.base, self.profiles)
            disputed |= ~unambiguous(self.footprints, self.profiles, ids)
        return set(map(int, ids[disputed]))

    def recover(self, current, stationary, cleared):
        self.rechecked.clear()
        self.stationary_conflicts.clear()
        self.corroborated.clear()
        prior, self.pending = self.pending, {}
        # Intersect with surviving proposals. Later vetoes can revoke a
        # pending move after recover() has returned.
        prior_shapes = {i: prior[i] for i in self._strong_pending if i in prior}
        self._strong_pending.clear()
        self._nominations.clear()
        self._shape_rivals = None
        self.cleared.update(cleared)
        self.cleared.difference_update(stationary)
        if not self.allowed or not current.rows:
            self.interrupt()
            return {}
        current.vote_kernel = self.vote_kernel
        profiles = _profiles(current)
        # In dense footprint mode both passes align the same patch pair
        # at one 0.018 step, preferring the centre on ties. Reuse only the
        # fit, never an acceptance, and only inside this single exposure.
        fits = {}
        result = self._search(current, stationary, prior, profiles, fits)
        if self.use_footprints and min(len(self.base.rows), len(current.rows)) >= 96:
            self._dense(current, profiles, stationary, result, fits, prior_shapes)
            self.stationary_conflicts = _inconsistent_stationary(
                self.profiles, profiles, stationary, self.footprints
            )
        else:
            self.confirming.clear()
            self.verified.clear()
        return result

    def _search(self, current, stationary, prior, profiles, scores):
        centers, spans, levels, colors = self.profiles
        new, sizes, supports, other = profiles
        length = spans.max(1)
        width = sizes.max(1)
        larger = np.maximum(length[:, None], width[None, :])
        delta = np.abs(centers[:, None, 2] - new[None, :, 2])
        plausible = (
            (delta <= np.maximum(0.004, centers[:, None, 2] * 0.06))
            & (np.abs(length[:, None] - width[None, :]) <= larger * 0.32)
            & (larger >= 0.018)
        )
        # Many objects can have the same height. For crowded comparisons
        # require further evidence from all three spans and observed colour.
        crowded = (plausible.sum(1)[:, None] > 4) | (plausible.sum(0)[None, :] > 4)
        if crowded.any():
            # Reject by height first. Avoid allocating two full NxMx3
            # appearance and size tensors when few pairs can compete.
            x, y = np.nonzero(plausible & crowded)
            plausible[x, y] = (
                (delta[x, y] <= np.maximum(0.0025, centers[x, 2] * 0.05))
                & (np.max(np.abs(spans[x] - sizes[y]), axis=1) <= larger[x, y] * 0.15)
                & (np.max(np.abs(colors[x] - other[y]), axis=1) < 30)
            )
        # Compare all plausible competitors, including a copy still at home.
        # Ambiguous dense sets must abstain instead of truncating their rivals.
        if self.recall:
            self._shape_rivals = plausible
        choices = plausible.copy()
        choices[list(stationary), :] = False
        choices[:, list(stationary.values())] = False
        available = np.zeros(len(centers), bool)
        available[list(self.allowed)] = True
        moved = np.zeros(len(centers), bool)
        moved[list(self.cleared)] = True
        # Only surviving choices consult distance. Preserve full rival
        # counts above and the exact norm and cutoff even at the boundary.
        a, b = np.nonzero(choices & available[:, None])
        close = np.zeros_like(choices)
        displacement = np.linalg.norm(centers[a, :2] - new[b, :2], axis=1)
        close[a, b] = displacement <= np.minimum(0.03, larger[a, b] * 0.36)
        choices &= available[:, None] & (close | moved[:, None])
        if not choices.any():
            return {}
        # In a crowded survey, distinct objects can be separated by just
        # a few pixels. Spend the search budget on more rivals with a
        # narrower translation range. Leave the sparse fragment veto intact.
        dense = min(len(centers), len(new)) >= 96
        margin = 0.05 if dense else 0.25
        steps = (_DENSE_STEP,) if dense else (0.04, 0.012, 0.004)
        limit = 96 if dense else 24
        if margin not in self.isolation:
            self.isolation[margin] = _isolated(self.base, margin)
        choices &= self.isolation[margin][:, None] & _isolated(current, margin)[None, :]
        candidates = np.argwhere(
            choices
            & (plausible.sum(1)[:, None] <= 4)
            & (plausible.sum(0)[None, :] <= 4)
        )
        if not len(candidates):
            return {}
        # Preserve the existing priority of larger surfaces under the
        # fixed alignment budget. A small patch still competes against
        # every larger patch in its row or column, even if it cannot
        # receive an alignment of its own this frame.
        result = {}
        order = sorted(
            candidates,
            key=lambda pair: (
                pair[0] in self.base.small or pair[1] in current.small,
                int(pair[0]) not in prior,
                np.linalg.norm(spans[pair[0]] - sizes[pair[1]]) / larger[tuple(pair)],
            ),
        )
        for a, b in order:
            i, j = int(a), int(b)
            rivals = {(i, int(k)) for k in np.flatnonzero(plausible[i])}
            rivals.update((int(k), j) for k in np.flatnonzero(plausible[:, j]))
            if len(scores.keys() | rivals) > limit:
                continue
            for u, v in rivals - scores.keys():
                shift = new[v] - centers[u]
                shift[2] = supports[v] - levels[u]
                scores[u, v] = _align(
                    self.base,
                    u,
                    current,
                    v,
                    shift,
                    larger[u, v],
                    steps,
                    prefer_center=dense and self.use_footprints,
                )
            shift, score, low, high = scores[i, j]
            if score < 0.49 or low[1] < 0.22 or high[3] > 0.045 or low[5] < 0.68:
                continue
            if crowded[i, j] and (score < 0.72 or low[4] < 0.48 or high[3] > 0.015):
                continue
            if any(_contested(score, scores[k][1], dense) for k in rivals - {(i, j)}):
                continue
            if low[4] < 0.10:
                # Strong lighting changes are possible, but geometry alone
                # cannot distinguish a differently coloured replacement.
                continue
            if not close[i, j]:
                pose = np.r_[current.view.origin, current.view.rotation.ravel()]
                self.pending[i] = (shift, pose)
                if self.recall:
                    self._nominations.setdefault(j, set()).add(i)
                if (
                    self.recall
                    and dense
                    and self.use_footprints
                    and i in self.cleared
                    and np.linalg.norm(shift[:2]) >= 0.03
                    and _surface_fit(scores[i, j])
                ):
                    from .survey_overlap import _independent

                    if _independent(self.base)[i] and _independent(current)[j]:
                        self._strong_pending[i] = j
                if i in prior:
                    if (
                        np.linalg.norm(prior[i][0] - shift) > 0.025
                        or np.linalg.norm(prior[i][1] - pose) < 1e-5
                    ):
                        continue
                else:
                    if (
                        dense
                        and self.use_footprints
                        and i in self.confirming
                        and self._confirms_surface(current, i, j, pose, scores[i, j])
                    ):
                        self.corroborated[i] = (j, shift, score)
                    continue
            result[i] = (j, shift, score)
        return result

    def _confirms_surface(self, current, i, j, pose, fit):
        """A prior footprint check can corroborate a new independent shape fit."""
        from .survey_overlap import _independent

        previous, origin = self.confirming[i]
        shift = fit[0]
        # Both views aligned directly to the same immutable reference.
        # Require the stricter footprint tolerances on this second path
        # too. The dense copy veto still runs before returning any link.
        return (
            i in self.cleared
            and _surface_fit(fit)
            and np.linalg.norm(shift - previous) < 0.008
            and np.linalg.norm(pose - origin) > 1e-5
            and _independent(self.base)[i]
            and _independent(current)[j]
        )
