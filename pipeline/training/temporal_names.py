"""Cross-session names from explicitly confirmed examples. No identity votes."""

from dataclasses import dataclass

import numpy as np

from .instance_memory import distance
from .open_vocabulary import OpenVocabulary
from .semantic_model import REVISION
from .siglip_memory import SiglipMemory
from .track_views import unique_tracks, weak_evidence

CAMERA_REVISION = REVISION + "/live-rgb-v1"


def _confirmed_label(label):
    label = OpenVocabulary.normalise(label)
    if label == "unknown":
        raise ValueError("Cannot confirm an abstention")
    return label


class VisualMemory:
    """Open once per camera. A source identifies an independent recording or rig.

    Only explicit confirmations write to SQLite. Reopen for a fresh snapshot.
    The source being observed cannot supply evidence for its own guesses.
    """

    def __init__(self, path, *, source):
        self.store = SiglipMemory(path, CAMERA_REVISION, 768, max_per_label=64)
        self.source = source
        rows = self.store.snapshot(exclude_source=source)
        self.labels = tuple(row[0] for row in rows)
        self.codes = np.unique(self.labels, return_inverse=True)[1]
        self.sources = np.unique([row[1] for row in rows], return_inverse=True)[1]
        self.matrix = np.empty((0, 768), dtype=np.float32)
        if rows:
            self.matrix = np.stack([row[2] for row in rows])
        self.matrix.setflags(write=False)

    def confirm(self, label, vector):
        """Explicit, offline enrolment. The caller must have verified the example."""
        label = _confirmed_label(label)
        vector = np.asarray(vector)
        if (
            vector.shape != (768,)
            or vector.dtype.kind != "f"
            or not np.isfinite(vector).all()
            or np.linalg.norm(vector.astype(np.float64)) < 1e-6
        ):
            raise ValueError("Expected a finite non-negligible visual vector")
        return self.store.add(
            label,
            vector,
            self.source,
            self.store.digest(vector),
            confirmed=True,
        )

    def match(self, vector):
        """Require two independent sources ahead of the strongest other label."""
        if len(self.labels) < 3:
            return None
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if query.shape != (768,) or not np.isfinite(norm) or norm < 1e-6:
            return None
        scores = self.matrix @ (query / norm)
        best = int(scores.argmax())
        if scores[best] < 0.93:
            return None
        same = self.codes == self.codes[best]
        corroborating = same & (self.sources != self.sources[best])
        second = float(scores[corroborating].max(initial=-1))
        # Keep out-of-vocabulary rivals. Removing a query must never make the
        # next closest name acceptable by erasing a stronger competitor.
        if second < 0.90 or same.all():
            return None
        gap = second - float(scores[~same].max())
        # Agreement with the text winner is checked by the stream. Without
        # it, the independent sources must clear a larger margin.
        if gap < 0.05:
            return None
        return self.labels[best], second, gap


@dataclass
class _Evidence:
    feature: np.ndarray
    anchor: dict
    match: tuple | None
    recorded: bool = False
    captured_area: int = 0


class TemporalNames:
    """Corroborate an abstention only while the same appearance stays visible."""

    def __init__(self, memory, discovery=None):
        self.memory = memory
        self.discovery = discovery
        self.clear()

    def clear(self):
        self.previous = {}
        self.pending = {}
        self.confirmable = {}
        self.stamp = None

    def confirm(self, identity, stamp, label):
        if self.memory is None:
            raise RuntimeError("User confirmations require a separate verified library")
        if stamp != self.stamp or identity not in self.confirmable:
            raise ValueError("Confirm a stable track from the current frame")
        label = _confirmed_label(label)
        state, previous, current = self.confirmable[identity]
        if not self._stable(state, previous, current):
            raise ValueError("Appearance changed during confirmation")
        return self.memory.confirm(label, state.feature)

    @staticmethod
    def _stable(state, previous, current):
        return (
            min(previous["contrast"], current["contrast"], state.anchor["contrast"])
            >= 6
            and distance(previous, current) <= 0.12
            and (state.anchor is previous or distance(state.anchor, current) <= 0.12)
        )

    def update(self, ranking, instances, tracks, stamp, rgb=None):
        visible = unique_tracks(tracks)
        eligible = {key for key, track in visible.items() if not weak_evidence(track)}
        looks = {
            item.identity: item.views[-1]
            for item in instances
            if item.identity in eligible and item.seen == stamp and item.views
        }
        prior = self.previous
        pending = self.pending
        if self.stamp is None or not 0 < stamp - self.stamp <= 0.15:
            prior = {}
            pending = {}
        self.stamp = stamp
        self.previous = looks
        self.pending = {}
        self.confirmable.clear()
        for key, track in visible.items():
            feature = ranking.visible.get(key)
            if key not in looks or feature is None:
                continue
            look = looks[key]
            state = pending.get(key)
            if state is None or state.feature is not feature:
                # A cached miss is final too. Foreground lookup is only needed
                # for synchronous crops, including a recovered group.
                if self.memory is None:
                    match = None
                elif key in ranking.memory_matches:
                    match = ranking.memory_matches[key]
                else:
                    match = self.memory.match(feature)
                state = _Evidence(feature, prior.get(key, look), match)
            self.pending[key] = state
            if key not in prior:
                continue
            self.confirmable[key] = state, prior[key], look
            batch = getattr(self.discovery, "batch", None)
            area = 0
            if batch is not None and rgb is not None:
                x, y, u, v = track["box"]
                area = (u - x) * (v - y)
            # Evaluate appearance once, only for new evidence or a larger view.
            if (
                self.discovery is not None
                and (not state.recorded or area > state.captured_area)
                and self._stable(state, prior[key], look)
            ):
                if not state.recorded:
                    self.discovery.observe(feature)
                    state.recorded = True
                if area > state.captured_area:
                    batch.capture(self.discovery.source, feature, rgb, track["box"])
                    state.captured_area = area
            if track.get("recognition") != "unknown" or state.match is None:
                continue
            label, score, margin = state.match
            if margin < 0.07 and track["candidates"][:1] != [label]:
                continue
            if label in ranking.vocabulary.labels and self._stable(
                state, prior[key], look
            ):
                track.update(
                    name=label,
                    recognition="named",
                    label_status="validated_instance",
                    provisional=False,
                    validated=True,
                    memory_evidence={"second_source": score, "margin": margin},
                )
