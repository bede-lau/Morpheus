"""Short-lived RGB evidence for a partly visible track. No predictions through blindness."""

from dataclasses import dataclass

import cv2
import numpy as np

from .partial_match import locate_partial
from .patch_geometry import geometric_match


@dataclass
class View:
    identity: int
    box: list
    patch: np.ndarray
    seen: float
    partial: bool = False
    recovered: bool = False


def _crop(gray, box):
    x, y, u, v = box
    return gray[y:v, x:u]


def _score(a, b):
    if min(b.shape) < 4 or min(a.shape) < 4 or a.std() < 4 or b.std() < 4:
        return 0.0
    b = cv2.resize(b, a.shape[::-1])
    return float(cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0])


def _inside(box, shape):
    x, y, u, v = box
    return 0 <= x < u <= shape[1] and 0 <= y < v <= shape[0]


def _edge_covered(reference, current):
    """One edge changed substantially while its opposite stayed aligned."""
    if reference.shape != current.shape or min(reference.shape) < 24:
        return False
    delta = cv2.absdiff(reference, current)
    for strip in (delta, delta.T):
        quarter = len(strip) // 4
        a, b = strip[:quarter].mean(), strip[-quarter:].mean()
        if min(a, b) <= 2 and max(a, b) >= 24:
            return True
    return False


class PartialViews:
    """Maintain clean crops briefly. A covered patch must never refresh its own lifetime."""

    def __init__(self):
        self.views = {}
        self.last = None
        self.discontinuity = False

    def recover(self, gray, stamp, locate, make_patch, overlap):
        self.views = {i: v for i, v in self.views.items() if stamp - v.seen <= 1.0}
        hits = []
        recently_seen = [v for v in self.views.values() if v.seen == self.last]
        steady = set()
        for view in self.views.values():
            current = locate(gray, make_patch(view.box, view.patch, view.seen))
            if (
                current
                and current[1] >= 0.8
                and not (
                    current[1] < 0.95
                    and _edge_covered(view.patch, _crop(gray, current[0]))
                )
            ):
                box = current[0]
                if view.seen == self.last:
                    steady.add(view.identity)
                # A geometrically recovered region can take several frames to
                # get a local ID. Require fresh visual support on every frame.
                if not (view.partial or view.recovered) and (
                    view.seen == self.last or current[1] < 0.88
                ):
                    continue
            else:
                if (
                    not view.partial and view.seen != self.last
                ) or stamp - view.seen > 0.65:
                    continue
                candidate = locate_partial(gray, view.patch, view.box)
                if not candidate or not _inside(candidate[0], gray.shape):
                    continue
                box, confidence = candidate
                if confidence < 0.24:
                    continue
                view.partial = True
            view.box = box
            hits.append(view)
        # If all current visual references break at once, do not trust a
        # previously hidden identity on the strength of a local number.
        self.discontinuity = len(recently_seen) >= 2 and not steady
        if self.discontinuity:
            for view in self.views.values():
                if view.seen != self.last:
                    view.partial = True
        self.last = stamp
        # A patch belonging to two tracks cannot anchor either one.
        return [
            v
            for v in hits
            if not any(other is not v and overlap(other.box, v.box) for other in hits)
        ]

    def accepts(self, identity, gray, box):
        """Do not let an unverified return overwrite a previously clear view."""
        view = self.views.get(identity)
        if not view:
            return True
        patch = _crop(gray, box)
        if not view.partial and not self.discontinuity:
            return True
        if view.partial and _edge_covered(view.patch, patch):
            return False
        accepted = _score(view.patch, patch) >= 0.8 or geometric_match(
            view.patch, patch
        )
        if not accepted and self.discontinuity:
            view.partial = True
        return accepted

    def finish(
        self,
        gray,
        stamp,
        scale,
        shape,
        tracks,
        hits,
        pixels,
        overlap,
        limit,
        before,
        unclaimed,
    ):
        result = []
        for t in tracks:
            box = pixels(t["box"], scale, gray.shape[::-1])
            identity = t["id"]
            if any(v.identity == identity or overlap(v.box, box) for v in hits):
                continue
            patch = _crop(gray, box)
            view = self.views.get(identity)
            # A much larger background region can share a few details with
            # a lost crop. Withhold the report until the surface is verified.
            if (
                view
                and before is not None
                and stamp - view.seen > 0.15
                and patch.size > 2 * view.patch.size
                and cv2.absdiff(patch, _crop(before, box)).mean() < 4
                and not geometric_match(view.patch, patch)
            ):
                continue
            if view and (
                _edge_covered(view.patch, patch)
                or (view.partial and not self.accepts(identity, gray, box))
            ):
                view.partial = True
                result.append({**t, "partial": True})
                continue
            result.append(t)
            if len(self.views) < limit or view is not None:
                self.views[identity] = View(
                    identity, box, patch.copy(), stamp, recovered=t["box"] in unclaimed
                )
        for v in hits:
            if len(result) >= limit:
                break
            observed = _crop(gray, v.box)
            if _edge_covered(v.patch, observed):
                v.partial = True
            elif _score(v.patch, observed) >= 0.8:
                v.partial = False
                v.seen = stamp
            track = {"id": v.identity, "box": pixels(v.box, 1 / scale, shape)}
            if v.partial:
                track["partial"] = True
            result.append(track)
        return result
