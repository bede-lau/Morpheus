"""Keep two pre-gap descriptors when a verified return changes the usual view."""

from dataclasses import dataclass

from .instance_memory import (
    AMBIGUITY_MARGIN,
    ENROL_AFTER,
    REID_COST,
    appearance,
    distance,
)
from .return_reservations import VerifiedReturns
from .temporal_rgb import _iou


@dataclass
class _Earlier:
    stamp: float
    views: tuple
    returned: tuple
    witnesses: set
    observations: int
    confirmed: bool = False


@dataclass
class _Unresolved:
    """An unanswered association. Never learn the crop that was rejected."""

    stamp: float
    refusal: float
    seen: float
    partner: int
    witnesses: set
    pair: frozenset = frozenset()
    together: int = 0
    absent: int = 0

    def observe(self, clear, visible):
        self.witnesses.intersection_update(clear)
        present = clear - self.witnesses
        if self.together < 3:
            if self.partner not in present or len(present) != 2:
                self.together = 0
                return
            self.together = self.together + 1 if present == self.pair else 1
            self.pair = frozenset(present)
        elif self.pair.isdisjoint(visible):
            self.absent += 1
        else:
            self.absent = 0


class EarlierViews:
    """One short-lived reference per enrolled ID. Never create or display IDs."""

    def __init__(self):
        self.saved = {}
        self.unresolved = {}
        self.costs = {}

    def finish(self, stamp, instances, displayed, partial):
        if not self.saved and not self.unresolved:
            return
        boxes = {t["id"]: t["box"] for t in displayed if t["id"] not in partial}
        live = {i.identity: i for i in instances}
        clear = {
            k
            for k, i in live.items()
            if i.seen == stamp and k in boxes and _iou(i.box, boxes[k]) >= 0.5
        }
        if self.unresolved:
            visible = {i.identity for i in instances if i.seen == stamp} | {
                t["id"] for t in displayed
            }
            for key, state in list(self.unresolved.items()):
                state.observe(clear, visible)
                if (
                    key not in live
                    or key in visible
                    or live[key].seen != state.seen
                    or stamp - state.stamp > 3
                    or not state.witnesses
                ):
                    del self.unresolved[key]
        for key, ref in list(self.saved.items()):
            ref.witnesses.intersection_update(clear)
            if key not in live or not ref.witnesses or stamp - ref.stamp > 3:
                del self.saved[key]
            elif not ref.confirmed:
                if stamp - ref.stamp > 0.15:
                    del self.saved[key]
                elif key in clear and _iou(live[key].box, ref.returned) >= 0.5:
                    ref.confirmed = True

    def prepare(
        self,
        rgb,
        stamp,
        instances,
        tracks,
        arrived,
        matches,
        rejected,
        earlier_veto,
        partial,
        accepts,
        *,
        group=frozenset(),
    ):
        self.costs.clear()
        if not 2 <= len(arrived) <= 6:
            return {}
        live = {i.identity: i for i in instances}
        fresh = {tuple(b) for b in arrived}
        if len(fresh) != len(arrived):
            return {}
        # A continuing local track must support the context at this exposure.
        witnesses = {
            k
            for k, i in live.items()
            if k not in partial
            and k not in rejected
            and 0 < stamp - i.seen <= 0.06
            and i.observations >= ENROL_AFTER
            and any(
                t["id"] == i.local
                and tuple(t["box"]) not in fresh
                and _iou(i.box, t["box"]) >= 0.5
                for t in tracks
            )
        }
        if not witnesses:
            return {}
        linked = dict(matches)
        if isinstance(matches, VerifiedReturns):
            for key, box in matches:
                i = live.get(key)
                if (
                    i is not None
                    and key not in self.saved
                    and key not in partial
                    and key not in earlier_veto
                    and key not in rejected
                    and (key, tuple(box)) in matches.links
                    and tuple(box) in fresh
                    and 0.06 <= stamp - i.seen <= 0.6
                    and i.observations >= ENROL_AFTER
                    and len(i.views) >= 2
                    and min(i.views[-1]["contrast"], i.views[-2]["contrast"]) >= 6
                ):
                    self.saved[key] = _Earlier(
                        stamp,
                        (i.views[-1], i.views[-2]),
                        tuple(box),
                        witnesses - {key},
                        i.observations,
                    )
        # Preserve an unassigned member only when a witnessed pair had
        # exactly one verified match. The original rejection remains active
        # unless a later, separate disappearance supplies independent evidence.
        if (
            len(group) == 2
            and len(matches) == 1
            and isinstance(matches, VerifiedReturns)
            and set(linked) < group
            and not group & earlier_veto
        ):
            partner, box = matches[0]
            key = next(iter(group - {partner}))
            owner = live.get(key)
            if (
                partner in self.saved
                and self.saved[partner].stamp == stamp
                and owner is not None
                and owner.observations >= ENROL_AFTER
                and 0.06 <= stamp - owner.seen <= 0.6
                and key not in partial
                and rejected.get(key) == stamp + 1.0
                and len(owner.views) >= 2
                and min(v["contrast"] for v in list(owner.views)[-2:]) >= 6
            ):
                self.unresolved[key] = _Unresolved(
                    stamp, rejected[key], owner.seen, partner, witnesses - group
                )
        eligible = {
            k: ref
            for k, ref in self.saved.items()
            if k in live
            and k not in earlier_veto
            and k not in partial
            and ref.confirmed
            and ref.witnesses & witnesses
            and 0 < stamp - ref.stamp <= 3
            and 0.06 <= stamp - live[k].seen <= 0.6
            and live[k].observations >= ref.observations + 3
        }
        unanswered = set()
        for k, state in list(self.unresolved.items()):
            if state.absent < 2:
                continue
            # Consume this gap even if the second pair could not be verified.
            # An empty group can mean that the tracker lost its witness.
            del self.unresolved[k]
            owner = live.get(k)
            if (
                group != state.pair
                or state.partner not in self.saved
                or not self.saved[state.partner].confirmed
                or self.saved[state.partner].stamp != state.stamp
                or owner is None
                or state.seen != owner.seen
                or k in partial
                or k in linked
                or not state.witnesses & witnesses
                or not 0 < stamp - state.stamp <= 3
            ):
                continue
            if (k in rejected and rejected[k] != state.refusal) or (
                k in earlier_veto and rejected.get(k) != state.refusal
            ):
                continue
            unanswered.add(k)
            eligible[k] = _Earlier(
                state.stamp,
                (owner.views[-1], owner.views[-2]),
                (),
                set(),
                owner.observations,
            )
        if not eligible:
            return {}
        views = {b: appearance(rgb, b) for b in fresh}
        if any(v is None for v in views.values()):
            return {}
        result = {}
        for k, ref in eligible.items():
            scores = {b: distance(ref.views[0], v) for b, v in views.items()}
            b = min(scores, key=scores.get)
            cost = scores[b]
            if (
                cost > (0.08 if k in unanswered else 0.11)
                or (k in linked and tuple(linked[k]) != b)
                or views[b]["contrast"] < 6
                or distance(ref.views[1], views[b])
                > (0.11 if k in unanswered else REID_COST)
                or any(
                    c <= cost + AMBIGUITY_MARGIN
                    for other, c in scores.items()
                    if other != b
                )
                or any(
                    other != k and _iou(b, box) > 0.15 for other, box in linked.items()
                )
                or sum(tuple(t["box"]) == b for t in tracks) != 1
                or any(
                    tuple(t["box"]) != b and _iou(t["box"], b) > 0.15 for t in tracks
                )
            ):
                continue
            # An old view cannot steal another object's current or earlier appearance.
            if any(
                i.cost(views[b]) <= cost + AMBIGUITY_MARGIN
                for key, i in live.items()
                if key != k
            ) or any(
                distance(old.views[0], views[b]) <= cost + AMBIGUITY_MARGIN
                for key, old in self.saved.items()
                if key != k
            ):
                continue
            if accepts(k, b):
                result[k] = list(b)
                self.costs[k, b] = cost
                rejected.pop(k, None)
        return result
