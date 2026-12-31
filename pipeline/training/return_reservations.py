"""Short-lived reservations between RGB recovery and camera instance memory."""

from collections import Counter

from .instance_memory import ENROL_AFTER, _box, appearance, distance
from .temporal_rgb import _iou


class VerifiedReturns(list):
    """Bind a verified camera match to its exact returned region."""

    def __init__(self, matches):
        super().__init__(matches)
        self.links = frozenset((key, tuple(box)) for key, box in self)


class ReturnReservations:
    """No ID creation. A second local sighting must agree with the frozen return."""

    def __init__(self, *, earlier=None):
        self.earlier = earlier
        self.pending = {}
        self.held = {}
        self.verified = set()

    def plan(self, rgb, stamp, matches, rejected, instances, incoming):
        self.held.clear()
        self.verified.clear()
        confirmed, blocked, protected = {}, set(), set()
        if not self.pending and not matches:
            return confirmed, blocked, protected
        live = {m.identity: m for m in instances}
        prior, self.pending = self.pending, {}
        claims = Counter(key for key, _ in matches)
        active = {
            k: v
            for k, v in prior.items()
            if k not in claims and 0 < stamp - v[0] <= 0.15
        }
        for key, rect in matches:
            box = _box(rect, *rgb.shape[:2])
            if box is None or claims[key] != 1:
                continue
            look = appearance(rgb, box)
            if look is not None and look["contrast"] >= 6:
                verified = (
                    isinstance(matches, VerifiedReturns)
                    and (key, tuple(rect)) in matches.links
                )
                active[key] = (stamp, box, look, verified)
        for key, (first, box, look, verified) in active.items():
            owner = live.get(key)
            if (
                owner is None
                or owner.observations < ENROL_AFTER
                or key in rejected
                or first - owner.seen < 0.06
                or any(_iou(box, x[1]) > 0.15 for k, x in active.items() if k != key)
            ):
                continue
            nearby = [r for r in incoming if _iou(box, r["box"]) > 0.15]
            if len(nearby) > 1:
                continue
            if any(
                r["local"] == owner.local and _iou(box, r["box"]) <= 0.15
                for r in incoming
            ) and not any(
                z is not owner and z.local == owner.local and 0 <= stamp - z.seen < 0.15
                for z in instances
            ):
                continue
            if nearby:
                item = nearby[0]
                if (
                    _iou(box, item["box"]) < 0.5
                    or any(
                        k != key and _iou(other[1], item["box"]) > 0.15
                        for k, other in active.items()
                    )
                    or any(
                        z is not owner
                        and z.local == item["local"]
                        and stamp - z.seen < 0.15
                        for z in instances
                    )
                    or any(
                        r is not item and r["local"] == item["local"] for r in incoming
                    )
                ):
                    continue
                if first < stamp:
                    if (
                        item["look"]["contrast"] < 6
                        or distance(look, item["look"]) > 0.105
                    ):
                        continue
                    # Reject a crop with a comparably close live alternative.
                    if any(
                        distance(look, r["look"]) <= distance(look, item["look"]) + 0.04
                        for r in incoming
                        if r is not item
                    ):
                        continue
                    confirmed[item["index"]] = owner
                    if verified:
                        self.verified.add(item["index"])
                    protected.add(owner)
                    continue
                blocked.add(item["index"])
                self.held[item["index"]] = owner
            protected.add(owner)
            self.pending[key] = (first, box, look, verified)
        return confirmed, blocked, protected
