"""Stable identities for objects across the life of a local tracker.

A tracker numbers the objects it follows, but its numbers last only while it follows them: an
object hidden for a moment comes back under a new one. An `InstanceMemory` sits behind the
tracker and gives each real object one identity that lasts. It does that from appearance
alone: several views of each object are remembered, and a new track is attached to a remembered
object only when it looks like it, clearly and unambiguously. An object has to be seen more
than once before it is reported, close ties are withheld, and
nothing is reported for an object that is not in front of the camera now.

No labels, learned model or state outside the frames is used.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

ENROL_AFTER = 3  # observations before an object is reported
VIEWS = 8  # appearances remembered per object
GRID = 3  # cells per side of the colour summary
TEXTURE = 12  # pixels per side of the grey texture summary
TRIM = 0.1  # of each box edge left out
MATCH_COST = 0.2  # for an object seen in the previous update
REID_COST = 0.16  # for textured objects seen from a new perspective
AMBIGUITY_MARGIN = 0.05  # a track this close to fitting two objects fits neither
DUPLICATE_COST = 0.04  # two tracks this alike in one frame are one object seen twice
ASPECT_RANGE, SIZE_RANGE = 4.0, 2.0  # proportions further apart than this are different
LINK_BONUS = 0.1  # allowance for a tracker that still holds the object
SCALAR_PAIRS = (
    8  # view comparisons per update below which one `distance` each is cheaper
)
LOCAL_WINDOW = 1.0  # seconds, limited to the short tracker's own lifetime
RECOVERY_COST = 0.32  # a recovered crop can include different margins


def _box(value, height, width):
    """The box as floats inside the frame, or None."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        return None
    x1, y1, x2, y2 = (float(v) for v in value)
    if not all(map(math.isfinite, (x1, y1, x2, y2))) or not (
        0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
    ):
        return None
    return [x1, y1, x2, y2]


LUMA = np.array([0.299, 0.587, 0.114])
ANGLE_EDGES = np.linspace(-np.pi, np.pi, 9)  # the histogram's bins: eight directions


def _gradient(grey):
    """`np.gradient` of a small image, done with its own arithmetic and less overhead.

    Both axes are at least three wide here, so each row is central differences
    inside and one-sided differences at the two ends, divided by the spacing 1.
    """
    vertical = np.empty_like(grey)
    vertical[1:-1] = (grey[2:] - grey[:-2]) / 2.0
    vertical[0] = (grey[1] - grey[0]) / 1.0
    vertical[-1] = (grey[-1] - grey[-2]) / 1.0
    horizontal = np.empty_like(grey)
    horizontal[:, 1:-1] = (grey[:, 2:] - grey[:, :-2]) / 2.0
    horizontal[:, 0] = (grey[:, 1] - grey[:, 0]) / 1.0
    horizontal[:, -1] = (grey[:, -1] - grey[:, -2]) / 1.0
    return vertical, horizontal


def _direction_weights(angle, weight):
    """Accumulate the eight uniform bins used by the original descriptor.

    Match NumPy's bins=8, range=(-pi, pi) path for atan2 values. Correct
    rounding at bin boundaries before summing in pixel order. Passing an
    explicit array of edges to NumPy would change the summation order.
    """
    bins = len(ANGLE_EDGES) - 1
    first, last = ANGLE_EDGES[0], ANGLE_EDGES[-1]
    angle, weight = angle.ravel(), weight.ravel()
    if not ((angle >= first) & (angle <= last)).all():
        return np.histogram(angle, bins=ANGLE_EDGES, weights=weight)[0]
    scaled = ((angle - first) / (last - first)) * bins
    index = scaled.astype(np.intp)
    index[index == bins] -= 1  # the last bin includes the right edge
    index[angle < ANGLE_EDGES[index]] -= 1  # within an ulp of an edge
    index[(angle >= ANGLE_EDGES[index + 1]) & (index != bins - 1)] += 1
    return np.bincount(index, weights=weight, minlength=bins).astype(np.float64)


def appearance(rgb, box):
    """Colour over a coarse grid, a fine grey pattern and its edge directions: an object's look."""
    import cv2

    x1, y1, x2, y2 = box
    dx, dy = max(0, int((x2 - x1) * TRIM)), max(0, int((y2 - y1) * TRIM))
    left, top, right, bottom = (
        math.ceil(x1) + dx,
        math.ceil(y1) + dy,
        int(x2) - dx,
        int(y2) - dy,
    )
    if right - left < GRID or bottom - top < GRID:
        return None
    crop = rgb[top:bottom, left:right]
    if max(crop.shape[:2]) > 96:
        crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    crop = crop.astype(np.float32)
    colour = cv2.resize(crop, (GRID, GRID), interpolation=cv2.INTER_AREA).reshape(-1, 3)
    grey = crop @ LUMA
    fine = cv2.resize(grey, (TEXTURE, TEXTURE), interpolation=cv2.INTER_AREA)
    # `fine.std()` and `fine.mean()` as numpy computes them, each found once.
    mean = fine.sum() / fine.size
    deviation = fine - mean
    contrast = math.sqrt((deviation * deviation).sum() / fine.size)
    vertical, horizontal = _gradient(grey)
    edges = _direction_weights(
        np.arctan2(vertical, horizontal), np.hypot(vertical, horizontal)
    ).astype(np.float64)
    return {
        "colour": colour,
        "pattern": deviation.ravel() / (contrast or 1.0),
        "contrast": contrast,
        "edges": edges / (edges.sum() or 1.0),
        "aspect": math.log((x2 - x1) / (y2 - y1)),
        "size": math.log((x2 - x1) * (y2 - y1)),
    }


def _overlap(a, b):
    """Shared fraction of the smaller of two boxes."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return (
        width
        * height
        / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    )


def distance(remembered, seen):
    """How different two appearances are: 0 for the same and towards 1 for unlike."""
    colour = float(
        np.linalg.norm(remembered["colour"] - seen["colour"], axis=1).mean()
        / (255.0 * math.sqrt(3))
    )
    flat_remembered, flat_seen = remembered["contrast"] < 4.0, seen["contrast"] < 4.0
    if flat_remembered or flat_seen:
        # A flat surface has no pattern: it is like another flat one, and unlike a textured one.
        texture = 0.0 if flat_remembered and flat_seen else 1.0
    else:
        texture = 0.5 * (
            1.0 - float(np.dot(remembered["pattern"], seen["pattern"]) / TEXTURE**2)
        )
    edges = 0.5 * float(np.abs(remembered["edges"] - seen["edges"]).sum())
    shape = min(
        1.0, abs(remembered["aspect"] - seen["aspect"]) / math.log(ASPECT_RANGE)
    )
    size = min(1.0, abs(remembered["size"] - seen["size"]) / math.log(SIZE_RANGE))
    return 0.45 * colour + 0.25 * texture + 0.15 * edges + 0.075 * shape + 0.075 * size


def _cost_table(incoming, instances):
    """Distance from each incoming look to the closest view of each instance.

    The same numbers as `instance.cost(look)` for every pair, from one vectorised pass over
    every remembered view instead of a `distance` call per view. Rows follow `incoming`,
    columns follow `instances`. Colour, edge and shape terms are exact; the pattern
    dot product is summed in a different order and can differ by about 1e-16. Returns
    None when there is nothing to compare or too little of it to be worth batching, and
    the caller then uses `instance.cost` for every pair.
    """
    if not incoming or not instances:
        return None
    if (
        len(incoming) * sum(len(instance.views) for instance in instances)
        <= SCALAR_PAIRS
    ):
        return None
    starts = np.cumsum([0, *(len(instance.views) for instance in instances)])[:-1]
    galleries = [instance.stack() for instance in instances]
    looks = [track["look"] for track in incoming]

    def gallery(name):
        return (
            galleries[0][name]
            if len(galleries) == 1
            else np.concatenate([g[name] for g in galleries])
        )

    def seen(name):
        return np.stack([look[name] for look in looks])

    # As `distance` does: the colour difference is a float32 mean, then a Python float.
    colour = (
        np.linalg.norm(gallery("colour")[None] - seen("colour")[:, None], axis=3).mean(
            axis=2
        )
        / (255.0 * math.sqrt(3))
    ).astype(np.float64)
    view_flat = gallery("contrast") < 4.0
    look_flat = seen("contrast") < 4.0
    either = view_flat[None] | look_flat[:, None]
    both = view_flat[None] & look_flat[:, None]
    correlated = gallery("pattern") @ seen("pattern").T
    texture = np.where(
        either, np.where(both, 0.0, 1.0), 0.5 * (1.0 - correlated.T / TEXTURE**2)
    )
    edges = 0.5 * np.abs(gallery("edges")[None] - seen("edges")[:, None]).sum(axis=2)
    shape = np.minimum(
        1.0,
        np.abs(gallery("aspect")[None] - seen("aspect")[:, None])
        / math.log(ASPECT_RANGE),
    )
    size = np.minimum(
        1.0,
        np.abs(gallery("size")[None] - seen("size")[:, None]) / math.log(SIZE_RANGE),
    )
    distances = (
        0.45 * colour + 0.25 * texture + 0.15 * edges + 0.075 * shape + 0.075 * size
    )
    return [np.minimum.reduceat(row, starts) for row in distances]


def _features(gray, box):
    """Scale-normalized local descriptors for a briefly missing track."""
    import cv2

    x, y, u, v = map(int, box)
    crop = gray[y:v, x:u]
    size = max(crop.shape)
    scaled = cv2.resize(
        crop, (max(1, 160 * (u - x) // size), max(1, 160 * (v - y) // size))
    )
    points, descriptors = cv2.SIFT_create(
        nfeatures=128, contrastThreshold=0.02
    ).detectAndCompute(scaled, None)
    if descriptors is None:
        return None
    return cv2.KeyPoint_convert(points).reshape(-1, 2), descriptors


def _corroborated(a, b):
    """Require distinctive patch matches in both directions, not just one shared edge."""
    import cv2

    if a is None or b is None or min(len(a[1]), len(b[1])) < 4:
        return False
    matcher = cv2.BFMatcher()
    return all(
        sum(
            first.distance < 0.8 * second.distance
            for first, second in matcher.knnMatch(src, dst, k=2)
        )
        >= 4
        for src, dst in ((a[1], b[1]), (b[1], a[1]))
    )


def _witnessed_return(gray, timestamp, owner, track, pending, incoming, instances):
    """Confirm only a reserved, independently verified, unambiguous return.

    The local tracker may allocate a new number after a gap. Require the
    original descriptor evidence plus two consistent pre-gap observations.
    Check every rival before normal matching, including blocked candidates.
    """
    if (
        pending is None
        or pending[0] != timestamp
        or not pending[3]
        or pending[1] != track["box"]
        or not 0 < timestamp - owner.seen <= LOCAL_WINDOW
        or owner.features is None
        or len(owner.views) < 2
        or track["look"]["contrast"] < 6
    ):
        return False
    previous = (owner.views[-1], owner.views[-2])
    if any(look["contrast"] < 6 for look in previous):
        return False
    worst = max(distance(look, track["look"]) for look in previous)
    if worst > RECOVERY_COST:
        return False
    for other in instances:
        if other is not owner and other.cost(track["look"]) <= worst + AMBIGUITY_MARGIN:
            return False
    for rival in incoming:
        if rival is not track and owner.cost(rival["look"]) <= worst + AMBIGUITY_MARGIN:
            return False
    if "features" not in track:
        track["features"] = _features(gray, track["box"])
    return _corroborated(owner.features, track["features"])


class _Instance:
    __slots__ = (
        "_stack",
        "box",
        "features",
        "identity",
        "local",
        "observations",
        "seen",
        "views",
    )

    def __init__(self, identity, look, timestamp, local, box):
        self.identity = identity
        self._stack = None
        self.features = None
        self.views = deque([look], maxlen=VIEWS)
        self.observations, self.seen, self.local, self.box = 1, timestamp, local, box

    def cost(self, look):
        """Distance to the closest of the remembered views."""
        return min(distance(view, look) for view in self.views)

    def stack(self):
        """The remembered views as arrays, rebuilt only when a view was added.

        Keyed on the first and last view objects, so a view appended by anyone
        invalidates it.
        """
        views = self.views
        key = (len(views), id(views[0]), id(views[-1]))
        if self._stack is None or self._stack[0] != key:
            self._stack = (
                key,
                {
                    name: np.stack([view[name] for view in views])
                    for name in (
                        "colour",
                        "pattern",
                        "edges",
                        "contrast",
                        "aspect",
                        "size",
                    )
                },
            )
        return self._stack[1]


class InstanceMemory:
    """Stable identities for the tracks of one camera stream."""

    def __init__(self, ttl=60.0, capacity=64):
        if not (
            isinstance(ttl, (int, float))
            and not isinstance(ttl, bool)
            and math.isfinite(ttl)
            and 0 < ttl <= 3600
        ):
            raise ValueError("Expected a positive ttl of up to an hour")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected a whole-number capacity of at least one")
        self.ttl, self.capacity = float(ttl), capacity
        self.previous_gray = None
        self.instances, self.last, self.shape = [], None, None
        self.next_identity = 1  # never reset: an identity is given to one object only

    def reset(self):
        """Forget every object. Identity numbers go on, so none is ever reused."""
        self.previous_gray = None
        self.instances, self.last, self.shape = [], None, None

    def _evict(self, kept):
        """Forget the least certain object that is out of view, if there is one."""
        away = [instance for instance in self.instances if instance not in kept]
        if not away:
            return False
        self.instances.remove(min(away, key=lambda i: (i.observations, i.seen)))
        return True

    def update(
        self,
        rgb,
        timestamp,
        tracks,
        *,
        verified_local=False,
        fast_confirmation=False,
        unclaimed=(),
        accepts=None,
        returns=None,
    ):
        """`{"id", "box"}` for each track that is a known, enrolled object; others are left out.

        `tracks` are the local tracker's `{"id", "box"}` for this frame. A track is given a
        stable identity after ENROL_AFTER sightings. Fast confirmation can report
        a new stable local track after two consistent, recent frames. An invalid or stale
        frame clears the memory and reports nothing. Set verified_local only for
        IDs that the short-term bank verified against both motion and appearance
        or its stricter appearance check after a longer gap. Optional accepts
        checks an established ID against its last clear view before learning.
        Unclaimed boxes can recover a missing ID for this frame only.
        """
        tracks = list(tracks or [])
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.size == 0
            or isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp)
            or timestamp < 0
            or (self.last is not None and timestamp <= self.last)
            or (self.shape is not None and rgb.shape != self.shape)
        ):
            self.reset()
            return []
        height, width = rgb.shape[:2]
        incoming = []
        for index, track in enumerate(tracks):
            if not isinstance(track, dict) and not (
                isinstance(track, (list, tuple)) and len(track) == 2
            ):
                continue
            local, raw = (
                (track.get("id"), track.get("box"))
                if isinstance(track, dict)
                else track
            )
            box = _box(raw, height, width) if type(local) in (str, int) else None
            look = appearance(rgb, box) if box else None
            if box and look is not None:
                incoming.append(
                    {"index": index, "local": local, "box": box, "look": look}
                )
        # An object not seen for longer than the ttl is forgotten.
        self.instances = [
            i
            for i in self.instances
            if timestamp - i.seen <= self.ttl
            and (
                i.observations >= ENROL_AFTER
                or i.seen == self.last
                or (i.observations >= 2 and timestamp - i.seen <= LOCAL_WINDOW)
            )
        ]
        pairs = []
        rivals = []
        faded = set()
        gray = None
        if verified_local:
            import cv2

            from .patch_geometry import correspondences

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        chosen, blocked, used = {}, set(), set()
        held = {}
        earlier = None
        if returns is not None and verified_local:
            reservation, matches, rejected = returns
            chosen, blocked, used = reservation.plan(
                rgb, timestamp, matches, rejected, self.instances, incoming
            )
            held = reservation.held
            earlier = getattr(reservation, "earlier", None)
            # A reservation is never permission to bypass a live visibility veto.
            for track in incoming:
                index = track["index"]
                owner = chosen.get(index)
                if (
                    owner is not None
                    and accepts
                    and not accepts(owner.identity, track["box"])
                ):
                    del chosen[index]
                    blocked.add(index)
                elif owner is not None and index not in reservation.verified:
                    # Two views after an interruption establish stability only.
                    # An unverified claim still has to win ordinary matching.
                    held[index] = chosen.pop(index)
                    blocked.add(index)
        table = _cost_table(incoming, self.instances)
        for row, track in enumerate(incoming):
            if track["index"] in chosen:
                continue
            for column, instance in enumerate(self.instances):
                # Reserved instances still compete in the ordinary matching
                # test. The hold prevents a new identity, not a normal match.
                # None only when there is nothing to compare; the per-view way is the reference.
                cost = (
                    float(table[row][column])
                    if table is not None
                    else instance.cost(track["look"])
                )
                if earlier is not None and earlier.costs:
                    cost = min(
                        cost,
                        earlier.costs.get(
                            (instance.identity, tuple(track["box"])), cost
                        ),
                    )
                # A short-term tracker can confidently relink after a dropped
                # frame. Do not throw that information away on a brief gap.
                linked = (
                    instance.local == track["local"]
                    and timestamp - instance.seen <= LOCAL_WINDOW
                )
                # An interrupted confirmation needs the very same local track.
                # Never promote unrelated flashes or use them as gallery rivals.
                if (
                    instance.observations < ENROL_AFTER
                    and instance.seen != self.last
                    and not linked
                ):
                    continue
                limit = MATCH_COST if linked else REID_COST
                # Normalized correlation can follow a shadow even after its
                # caster disappears. Avoid learning that crop as a new view.
                if (
                    linked
                    and cost > 0.12
                    and track["look"]["contrast"]
                    < min(12, 0.55 * instance.views[-1]["contrast"])
                ):
                    faded.add(track["index"])
                    continue
                if (
                    verified_local
                    and linked
                    and instance.seen != self.last
                    and instance.observations >= ENROL_AFTER
                ):
                    # A recycled local ID alone cannot distinguish a new
                    # object in the same place. Only widen the threshold if
                    # distinctive details survived the change of crop.
                    limit = REID_COST
                    if (
                        REID_COST < cost <= RECOVERY_COST
                        and instance.features is not None
                    ):
                        if "features" not in track:
                            track["features"] = _features(gray, track["box"])
                        # A tracker can recycle a lost local ID across the
                        # image. Distant returns need geometric agreement
                        # before descriptor matches can relax the cost limit.
                        if (
                            _overlap(instance.box, track["box"]) > 0
                            and _corroborated(instance.features, track["features"])
                        ) or correspondences(
                            instance.features, track["features"]
                        ) >= 12:
                            limit = RECOVERY_COST
                if (
                    limit < cost <= RECOVERY_COST
                    and held.get(track["index"]) is instance
                    and _witnessed_return(
                        gray,
                        timestamp,
                        instance,
                        track,
                        reservation.pending.get(instance.identity),
                        incoming,
                        self.instances,
                    )
                ):
                    limit = RECOVERY_COST
                if track["look"]["contrast"] < 4 and instance.seen != self.last:
                    limit = min(limit, 0.08)
                if (
                    cost <= limit
                    and accepts
                    and not accepts(instance.identity, track["box"])
                ):
                    # A partial-view veto can hide an otherwise near-exact
                    # continuation. Do not enrol its duplicate as a fresh
                    # identity while the original is still in the same box.
                    # A valid independent match can still win below.
                    if (
                        verified_local
                        and linked
                        and instance.observations >= ENROL_AFTER
                        and cost <= DUPLICATE_COST
                        and _overlap(instance.box, track["box"]) >= 0.5
                    ):
                        faded.add(track["index"])
                    continue
                # A runner-up just outside the acceptance threshold can still
                # make a proposed ID unsafe. Count it as a rival, never a match.
                pair = (
                    cost - (LINK_BONUS if linked else 0.0),
                    track["index"],
                    instance,
                )
                if cost <= limit + AMBIGUITY_MARGIN:
                    rivals.append(pair)
                if cost <= limit:
                    pairs.append(pair)
        # Closest pairs first; ties break on identity number, so the result is deterministic.
        for cost, index, instance in sorted(pairs, key=lambda p: (p[0], p[2].identity)):
            contested = any(
                (
                    p[1] == index
                    and p[2] is not instance
                    or p[2] is instance
                    and p[1] != index
                )
                and p[0] <= cost + AMBIGUITY_MARGIN
                for p in rivals
            )
            if index in blocked:
                if held.get(index) is instance and not contested:
                    chosen[index] = instance
                    blocked.remove(index)
                    reservation.pending.pop(instance.identity, None)
                continue
            if index not in chosen and instance not in used and not contested:
                chosen[index] = instance
                used.add(instance)
        result, reported = [], []
        for track in incoming:
            index, look = track["index"], track["look"]
            if index in blocked:
                continue
            early = False
            if index in chosen:
                instance = chosen[index]
                # Only a brand-new ID can appear one frame sooner. Never
                # relax enrolment for re-identification or a broken track.
                early = (
                    fast_confirmation
                    and verified_local
                    and instance.observations == 1
                    and instance.seen == self.last
                    and timestamp - instance.seen <= 0.05
                    and instance.local == track["local"]
                    and _overlap(instance.box, track["box"]) >= 0.55
                    and distance(instance.views[0], look) <= 0.12
                    and min(look["contrast"], instance.views[0]["contrast"]) >= 6
                )
                instance.views.append(look)
                instance.observations += 1
                instance.seen, instance.local, instance.box = (
                    timestamp,
                    track["local"],
                    track["box"],
                )
            elif index in faded:
                continue
            elif any(
                distance(other["look"], look) <= DUPLICATE_COST
                and _overlap(other["box"], track["box"]) >= 0.5
                for other in reported
            ):
                continue  # an object already reported from this frame, seen twice over
            elif any(p[1] == index and p[2] not in used for p in pairs):
                continue  # one of two known objects it could be: neither is claimed
            elif len(self.instances) < self.capacity or self._evict(used):
                instance = _Instance(
                    self.next_identity, look, timestamp, track["local"], track["box"]
                )
                self.next_identity += 1
                self.instances.append(instance)
                used.add(instance)
            else:
                continue  # full, with every remembered object in view: this one is not recorded
            reported.append(track)
            # Only an object seen enough times is reported, and only while it is in view.
            if early or instance.observations >= ENROL_AFTER:
                result.append(
                    {"id": instance.identity, "box": [float(v) for v in track["box"]]}
                )
        # A returned crop may be ambiguous for the local colour matcher.
        # Require a unique geometric link in both directions. These rescue
        # observations never train the gallery or extend the timeout.
        if verified_local and unclaimed:
            absent = [
                i
                for i in self.instances
                if i not in used
                and i.features is not None
                and timestamp - i.seen <= LOCAL_WINDOW
            ]
            links = []
            for raw in unclaimed:
                if not absent:
                    break
                box = _box(raw, height, width)
                if not box or min(box[2] - box[0], box[3] - box[1]) < 4:
                    continue
                feature = _features(gray, box)
                for i in absent:
                    n = correspondences(i.features, feature)
                    if n >= 8:
                        links.append((n, i, box))
            for index, (n, i, box) in enumerate(links):
                if n >= 12 and not any(
                    j != index and (other is i or b == box) and count >= n * 0.65
                    for j, (count, other, b) in enumerate(links)
                ):
                    result.append({"id": i.identity, "box": box})
        # Extract descriptors once on disappearance. Retain only the last
        # frame outside the gallery and discard short-term evidence on expiry.
        for instance in self.instances:
            if instance in used or timestamp - instance.seen > LOCAL_WINDOW:
                instance.features = None
            elif (
                instance.seen == self.last
                and self.previous_gray is not None
                and instance.observations >= ENROL_AFTER
            ):
                instance.features = _features(self.previous_gray, instance.box)
        self.previous_gray = gray
        self.last, self.shape = timestamp, rgb.shape
        return result
