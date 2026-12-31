"""Bounded, post-survey naming of unfamiliar objects from registered keyframes.

One caller owns the window for one room. No camera process, live ID, trusted
metadata or vocabulary is updated here. Only a completed window can be read.
"""

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations
from time import perf_counter

import cv2
import numpy as np

from .active_view import compare_zoom, reconstruct
from .async_naming import thumbnail
from .room_inventory import _View
from .vocabulary_learning import _noun


@dataclass(frozen=True)
class _Read:
    stamp: float
    pose: np.ndarray
    xyz: np.ndarray
    image: np.ndarray
    detail: bool
    context: np.ndarray | None
    ambiguous: bool
    box: tuple


def _overlaps_depth_region(row, detections):
    """A depth component touching a sibling can be a piece of one object."""
    if not row.get("depth_proposal"):
        return False
    x, y, u, v = row["box"]
    for other in detections:
        if other is row or not other.get("depth_proposal"):
            continue
        a, b, c, d = other["box"]
        if max(x, a) <= min(u, c) and max(y, b) <= min(v, d):
            return True
    return False


def _crop(rgb, box):
    x, y, u, v = box
    patch = rgb[y:v, x:u]
    if max(patch.shape[:2]) > 256:
        ratio = 256 / max(patch.shape[:2])
        return cv2.resize(
            patch,
            (max(1, round((u - x) * ratio)), max(1, round((v - y) * ratio))),
            interpolation=cv2.INTER_AREA,
        )
    return patch.copy()


def _supports(vectors, text, index):
    """Use three unblended observations and leave the other nouns in competition."""
    if vectors.shape[0] != 3 or not np.isfinite(vectors).all():
        return None
    scores = vectors @ text.T
    if not np.isfinite(scores).all():
        return None
    votes = scores[:, index]
    margins = votes - np.delete(scores, index, axis=1).max(axis=1)
    # Agreement from the captioner is insufficient. Require two independent
    # strong matches and a consistent third reading without a rival winner.
    if (
        votes.min() < 0.14
        or margins.min() < 0.015
        or (votes >= 0.15).sum() < 2
        or np.median(margins) < 0.02
        or margins.max() < 0.03
        or (vectors @ vectors.T).min() < 0.80
    ):
        return None
    return {"similarity": float(np.median(votes)), "margin": float(np.median(margins))}


def _stable(reads):
    return len(reads) == 3 and all(
        not np.array_equal(a.image, b.image)
        and np.linalg.norm(a.pose - b.pose) >= 0.001
        for a, b in combinations(reads, 2)
    )


class RoomInspection:
    """A short-lived crop window, consumed once on explicit idle review."""

    def __init__(self, *, limit=64):
        if type(limit) is not int or not 1 <= limit <= 512:
            raise ValueError("Expected a review budget of 1 to 512 objects")
        self.limit = limit
        self.history = {}
        self.last = None
        self.stats = Counter()

    def observe(self, report, frame, *, detail=None):
        """Provide fresh camera data and the matching report in timestamp order.

        A detail provider receives requests for unresolved boxes. It returns
        a same-pose registered RGB-D exposure with its own intrinsics.
        """
        previous, self.history = self.history, {}
        stamp = report["stamp"]
        if (
            not np.isfinite(stamp)
            or stamp != frame["stamp"]
            or (self.last is not None and stamp <= self.last)
        ):
            raise ValueError("Expected matching, increasing inspection timestamps")
        self.last = stamp
        view = _View(frame["depth"], frame["intrinsics"], frame["world_from_camera"])
        rgb = frame["rgb"]
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or rgb.shape[:2] != view.depth.shape
        ):
            raise ValueError("Expected an aligned RGB-D exposure")
        visible = {
            r["id"]
            for r in report["objects"]
            if r["status"] == "visible" and not r["name"]
        }
        candidates = []
        keys = set()
        for row in report["detections"]:
            key = row["id"]
            if (
                key is None
                or key not in visible
                or row["partial"]
                or row.get("suggested_name")
                or row.get("surface_reused")
                or row.get("translation_m") is not None
                or row.get("repeated")
                or row["position"] is None
            ):
                continue
            if key in keys:
                raise ValueError("Duplicate inspection identity")
            keys.add(key)
            x, y, u, v = row["box"]
            if (
                0 < x < u < rgb.shape[1]
                and 0 < y < v < rgb.shape[0]
                and min(u - x, v - y) >= 12
            ):
                candidates.append(row)
        # Prioritize continuing observations and bound copied pixel storage.
        candidates.sort(key=lambda r: (r["id"] not in previous, r["id"]))
        candidates = candidates[:512]
        closer = None
        if detail is not None and candidates:
            asks = [{"id": r["id"], "box": tuple(r["box"])} for r in candidates]
            closer = detail(asks)
            if closer is not None:
                high = _View(
                    closer["depth"], closer["intrinsics"], closer["world_from_camera"]
                )
                if (
                    closer["stamp"] != stamp
                    or not np.allclose(
                        frame["world_from_camera"],
                        closer["world_from_camera"],
                        atol=1e-7,
                        rtol=0,
                    )
                    or closer["rgb"].shape != (*high.depth.shape, 3)
                    or closer["rgb"].dtype != np.uint8
                    or not (high.k[0, 0] > view.k[0, 0] and high.k[1, 1] > view.k[1, 1])
                ):
                    raise ValueError(
                        "Expected a higher-resolution exposure of the same pose"
                    )
        fresh = {}
        for row in candidates:
            key = row["id"]
            box = row["box"]
            x, y, u, v = box
            depth = view.depth[y:v, x:u]
            if (np.isfinite(depth) & (depth > 0)).mean() < 0.7:
                self.stats["missing_depth"] += 1
                continue
            source = rgb
            if closer is not None:
                check = compare_zoom(
                    rgb, view.depth, closer["rgb"], high.depth, view.k, high.k, row
                )
                if not check["consistent_region"]:
                    self.stats["rejected_detail"] += 1
                    continue
                source = closer["rgb"]
                box = check["box"]
                self.stats["detail_reads"] += 1
            xyz = np.asarray(row["position"], dtype=float)
            if xyz.shape != (3,) or not np.isfinite(xyz).all():
                continue
            prior = previous.get(key, ())
            if any(np.linalg.norm(r.xyz - xyz) > 0.06 for r in prior):
                prior = ()
            context = None
            if len(prior) >= 2:
                x, y, u, v = box
                dx, dy = max(1, (u - x) // 4), max(1, (v - y) // 4)
                context = _crop(
                    source,
                    (
                        max(0, x - dx),
                        max(0, y - dy),
                        min(source.shape[1], u + dx),
                        min(source.shape[0], v + dy),
                    ),
                )
            item = _Read(
                stamp,
                np.array(frame["world_from_camera"], copy=True),
                xyz.copy(),
                _crop(source, box),
                closer is not None,
                context,
                _overlaps_depth_region(row, report["detections"]),
                tuple(row["box"]),
            )
            fresh[key] = (*prior[-2:], item)
        self.history = fresh

    def review(self, bank, captioner):
        """Consume a snapshot after tracking. Captions cannot feed back into IDs."""
        windows, self.history = self.history, {}
        labels = bank.labels
        start = perf_counter()
        stats, self.stats = self.stats, Counter()
        stable = [(key, reads) for key, reads in windows.items() if _stable(reads)]
        stats["eligible"] = len(stable)
        # All first-pass nouns compete, including guesses later rejected.
        # Only ask for two more captions if independent raw views support one.
        stable.sort(key=lambda p: -min(min(r.image.shape[:2]) for r in p[1]))

        def caption(crop):
            if stats["errors"]:
                return None
            stats["calls"] += 1
            try:
                return _noun(captioner(thumbnail(crop)))
            except Exception:  # noqa: BLE001 - isolate arbitrary local caption providers
                stats["errors"] += 1
                return None

        proposals = []
        for key, reads in stable[: self.limit]:
            first = caption(reads[0].image)
            if first and first not in labels:
                proposals.append((key, first, reads))
        stats["novel_candidates"] = len(proposals)
        suggestions = []
        if proposals:
            terms = list(dict.fromkeys([*labels, *(word for _, word, _ in proposals)]))
            novel = terms[len(labels) :]
            if len(labels) < 2:
                raise ValueError("Inspection requires competing labels")
            text = (
                bank.text
                if bank._camera_prompts(len(labels))
                else bank._embed(labels, camera=True)
            )
            if novel:
                text = np.concatenate((text, bank._embed(novel, camera=True)))
            for j in range(0, len(proposals), 8):
                group = proposals[j : j + 8]
                features = np.asarray(
                    bank.encoder([r.image for _, _, reads in group for r in reads])
                )
                for i, (key, word, reads) in enumerate(group):
                    support = _supports(
                        features[3 * i : 3 * i + 3], text, terms.index(word)
                    )
                    if support:
                        stats["supported"] += 1
                        # Keep its noun as a competitor, but never suggest a
                        # whole-object name on a possible foreground fragment.
                        if any(read.ambiguous for read in reads):
                            stats["ambiguous_region"] += 1
                            continue
                        if caption(reconstruct([r.image for r in reads])) != word:
                            continue
                        stats["agreements"] += 1
                        if caption(reads[-1].context) != word:
                            stats["context_disagreed"] += 1
                            continue
                        suggestions.append(
                            {
                                "id": key,
                                "suggested_name": word,
                                "new_term": word in novel,
                                "stamps": [r.stamp for r in reads],
                                "detail_views": sum(r.detail for r in reads),
                                **support,
                            }
                        )
        # A dropped answer may have removed the strongest competing noun.
        # Suppress the entire batch, including earlier successful proposals.
        if stats["errors"]:
            suggestions = []
        if bank.labels is not labels:
            suggestions = []
            stats["changed_vocabulary"] += 1
        return {
            "stamp": self.last,
            "complete": not (stats["errors"] or stats["changed_vocabulary"]),
            "suggestions": suggestions,
            "stats": dict(stats),
            "elapsed_ms": round(1000 * (perf_counter() - start), 2),
        }


def _separate(a, b):
    """Simultaneous disjoint regions cannot simply be one track before and after a gap."""
    for left, right in zip(a, b, strict=True):
        x, y, u, v = left.box
        p, q, r, s = right.box
        if (
            left.stamp != right.stamp
            or not (u < p or r < x or v < q or s < y)
            or np.linalg.norm(left.xyz - right.xyz) <= 0.06
        ):
            return False
    return True


class SurveyInspection:
    """Retain bounded, contiguous evidence without transferring names across gaps."""

    def __init__(self, *, limit=64):
        self.window = RoomInspection(limit=limit)
        self.best = {}

    @staticmethod
    def _quality(reads):
        # Prefer the largest weakest view. At equal resolution, prefer recency.
        return (
            not any(r.ambiguous for r in reads),
            min(min(r.image.shape[:2]) for r in reads),
            reads[-1].stamp,
        )

    def observe(self, report, frame, *, detail=None):
        retained, self.best = self.best, {}
        self.window.observe(report, frame, detail=detail)
        for key, reads in self.window.history.items():
            if not _stable(reads):
                continue
            if key in retained and self._quality(retained[key]) >= self._quality(reads):
                continue
            # Only the last exposure supplies context to the verifier.
            retained[key] = (
                replace(reads[0], context=None),
                replace(reads[1], context=None),
                reads[2],
            )
        ranked = sorted(
            retained, key=lambda k: self._quality(retained[k]), reverse=True
        )
        self.best = {k: retained[k] for k in ranked[: self.window.limit]}

    def review(self, bank, captioner):
        windows, self.best = self.best, {}
        self.window.history = windows
        result = self.window.review(bank, captioner)
        result["evidence"] = [
            {
                "id": key,
                "stamps": [r.stamp for r in reads],
                "historical": reads[-1].stamp != result["stamp"],
                "position_at_observation": reads[-1].xyz.tolist(),
                "detail_views": sum(r.detail for r in reads),
                "ambiguous": any(r.ambiguous for r in reads),
            }
            for key, reads in windows.items()
        ]
        # An older match describes an observation, never the current occupant.
        historical = []
        current = []
        for item in result["suggestions"]:
            last = windows[item["id"]][-1]
            if last.stamp == result["stamp"]:
                current.append(item)
            else:
                # Isolated historical guesses are unsafe after a change of scene.
                # Each peer must already have passed the entire visual test.
                peer = next(
                    (
                        other["id"]
                        for other in result["suggestions"]
                        if other["id"] != item["id"]
                        and other["suggested_name"] == item["suggested_name"]
                        and _separate(windows[item["id"]], windows[other["id"]])
                    ),
                    None,
                )
                if peer is None:
                    stats = result["stats"]
                    stats["uncorroborated"] = stats.get("uncorroborated", 0) + 1
                    continue
                historical.append(
                    {
                        **item,
                        "position_at_observation": last.xyz.tolist(),
                        "corroborating_id": peer,
                    }
                )
        return {**result, "suggestions": current, "historical_suggestions": historical}
