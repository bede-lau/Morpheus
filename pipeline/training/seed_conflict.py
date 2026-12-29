"""Abstain on a seed prediction contradicted by independent camera evidence."""

from collections import defaultdict
from math import isfinite
from numbers import Real

import numpy as np

from .siglip_memory import MAX_SOURCE, _name
from .vocabulary_learning import _noun


def _unit_row(vector, width):
    row = np.asarray(vector)
    if (
        row.shape != (width,)
        or row.dtype.kind != "f"
        or not np.isfinite(row).all()
        or abs(float(np.linalg.norm(row)) - 1) > 0.001
    ):
        raise ValueError("Expected a finite unit camera vector")
    return row.copy()


class SeedConflict:
    """Freeze a source-excluded gallery. No live captions or label writes."""

    def __init__(self, bank, nominations):
        self._bank = bank
        self._labels = bank.labels
        self._width = bank.text.shape[1]
        groups = defaultdict(lambda: defaultdict(list))
        for source, noun, vector in nominations:
            source = _name(source, MAX_SOURCE, "source")
            row = _unit_row(vector, self._width)
            if noun is not None and _noun(noun) == noun:
                groups[noun][source].append(row)

        # One dense image projection per accepted seed. First reduce repeated
        # exposures to a single vote per (noun, source), then compare sources.
        rows, texts, starts = [], [], []
        self._seeds = {}
        self._rivals = []
        for noun, examples in groups.items():
            if noun in self._labels or len(examples) < 2:
                continue
            texts.append(_unit_row(bank.camera_phrase(noun), self._width))
            start = len(starts)
            for views in examples.values():
                starts.append(len(rows))
                rows.extend(views)
            self._rivals.append(slice(start, len(starts)))
        self._end = len(rows)
        for noun in self._labels:
            if noun in groups:
                start = len(rows)
                for views in groups[noun].values():
                    rows.extend(views)
                self._seeds[noun] = slice(start, len(rows))
        self._starts = np.asarray(starts, dtype=np.intp)
        self._images = np.asarray(rows)
        self._text = np.asarray(texts)
        if bank.labels is not self._labels:
            raise ValueError("Vocabulary changed while preparing seed conflicts")

    def blocks(self, feature, track):
        name = track.get("name")
        if not name or track.get("vocabulary_evidence"):
            return False
        if self._bank.labels is not self._labels:
            return name in self._labels or name in self._bank.labels
        if name not in self._labels:
            return False
        score = track.get("similarity")
        vector = np.asarray(feature)
        if (
            not isinstance(score, Real)
            or isinstance(score, bool)
            or not isfinite(score)
            or vector.shape != (self._width,)
            or vector.dtype.kind != "f"
            or not np.isfinite(vector).all()
        ):
            return True
        norm = np.linalg.norm(vector)
        if not isfinite(norm) or norm < 1e-6:
            return True
        if not self._rivals:
            return False
        unit = vector / norm
        visual = self._images @ unit
        own = self._seeds.get(name)
        support = float(visual[own].max()) if own is not None else 0.0
        votes = np.maximum.reduceat(visual[: self._end], self._starts)
        for i, rival in enumerate(self._rivals):
            evidence = votes[rival]
            best = float(evidence.max())
            if best < 0.85 or best <= support or np.count_nonzero(evidence >= 0.80) < 2:
                continue
            # The seed's reported similarity is a raw dot product. A fused
            # feature may have norm below one, so use the same scale here.
            similarity = float(self._text[i] @ vector)
            if similarity >= 0.125 and float(score) - similarity <= 0.020:
                return True
        return False
