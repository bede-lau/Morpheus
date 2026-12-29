"""Learn from unlabelled camera crops without writing predictions as truth."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np

from .siglip_memory import MAX_SOURCE, MemoryUnavailable, _blob, _name
from .temporal_names import CAMERA_REVISION

LIMIT = 2048
REVISION = CAMERA_REVISION + "/observations-v1"


class DiscoveryMemory:
    """One recording's bounded write buffer and frozen, other-source snapshot.

    Store normalized descriptors only. Even the vocabulary can be different on
    the next run. Flush after streaming, never on the camera's critical path.
    """

    def __init__(self, path, *, source):
        self.source = _name(source, MAX_SOURCE, "source")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pending = []
        self._cached = None
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS observations ("
                "ordinal INTEGER PRIMARY KEY, revision TEXT NOT NULL,"
                "source TEXT NOT NULL, vector BLOB NOT NULL, digest BLOB NOT NULL,"
                "UNIQUE(revision,digest))"
            )
            rows = db.execute(
                "SELECT source,vector,digest FROM observations WHERE revision=? "
                "AND source<>? ORDER BY ordinal DESC LIMIT ?",
                (REVISION, self.source, LIMIT),
            ).fetchall()
        self.observations = []
        for origin, data, digest in rows:
            if (
                not isinstance(data, bytes)
                or len(data) != 768 * 4
                or sha256(data).digest() != digest
            ):
                raise MemoryUnavailable("Corrupt camera observation")
            x = np.frombuffer(data, dtype="<f4")
            if not np.isfinite(x).all() or abs(float(np.linalg.norm(x)) - 1) > 0.001:
                raise MemoryUnavailable("Invalid camera observation")
            self.observations.append((_name(origin, MAX_SOURCE, "source"), x))

    def observe(self, feature):
        if len(self.pending) < LIMIT:
            self.pending.append(feature.copy())

    def flush(self):
        if not self.pending:
            return
        blobs = [_blob(v, 768) for v in self.pending]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT INTO observations(revision,source,vector,digest) "
                "VALUES (?,?,?,?) ON CONFLICT(revision,digest) DO NOTHING",
                ((REVISION, self.source, x, sha256(x).digest()) for x in blobs),
            )
            db.execute(
                "DELETE FROM observations WHERE revision=? AND ordinal NOT IN "
                "(SELECT ordinal FROM observations WHERE revision=? "
                "ORDER BY ordinal DESC LIMIT ?)",
                (REVISION, REVISION, LIMIT),
            )
        self.pending.clear()

    def scorer(self, vocabulary):
        if (
            self._cached is None
            or self._cached.bank is not vocabulary
            or self._cached.labels is not vocabulary.labels
        ):
            self._cached = FirstSight(vocabulary, self.observations)
        return self._cached


def _distinct(scores, best, factor):
    """Check separation from the whole bank without dividing by a tiny spread."""
    delta = float(best - scores.mean())
    return delta > 0 and delta >= factor * float(scores.std())


class FirstSight:
    """A single vocabulary snapshot. Reinterpret prior views independently."""

    def __init__(self, bank, observations):
        self.bank = bank
        self.state = bank._state
        self.labels, self.text, _, bias = self.state
        self.offset = None
        self.examples = {}
        self.indices = {name: i for i, name in enumerate(self.labels)}
        # Respect legacy and user-specified decision rules.
        if bias is None or (
            bank.min_score,
            bank.neutral_floor,
            bank.neutral_gap,
            bank.raw_lead,
        ) != (0.115, 0.125, 0.02, 0.02):
            return
        neutral = self.text @ np.asarray(
            bank.encoder.vocabulary_reference(), dtype=float
        )
        self.offset = neutral - neutral.mean()
        by_label = {}
        for source, vector in observations:
            # Never use a memory-assisted decision to build the index.
            result, supports = self._direct(vector)
            if supports and result["name"] is not None:
                by_label.setdefault(result["name"], []).append(
                    (source, vector, min(result["raw_lead"], result["margin"]) >= 0.03)
                )
        for name, items in by_label.items():
            sources, vectors, decisive = zip(*items, strict=True)
            if len(set(sources)) >= 2 and any(decisive):
                self.examples[name] = (
                    np.stack(vectors),
                    np.array(sources),
                    np.array(decisive),
                )

    def _related_pair(self, result, relative, peak, gap):
        # A second description of the same kind of object can divide the
        # margin. Require both views of the text scores to separate the
        # winning pair from all other classes. Do not boost the runner-up.
        if gap > result["raw_lead"] or peak < 0.135 or not _distinct(relative, peak, 5):
            return False
        a, b, c = (self.indices[label] for label in result["candidates"])
        if self.text[a] @ self.text[b] < 0.94:
            return False
        corrected = relative + self.offset - self.state[3]
        if corrected[b] < 0.135 or corrected[a] - corrected[c] < 0.02:
            return False
        relative = relative.copy()
        relative[[a, b]] = -np.inf
        return peak - relative.max() >= 0.015 and corrected[b] > corrected[c]

    def _direct(self, feature):
        scores = self.text @ feature if self.labels else np.empty(0)
        result = self.bank._decision(self.state, scores)
        if (
            self.offset is None
            or result["confidence"] < 0.125
            or result["raw_lead"] < 0.003
        ):
            return result, False
        # The raw and bias-corrected winners already agree (positive raw lead).
        winner = scores.argmax()
        relative = scores - self.offset
        peak = relative[winner]
        relative[winner] = -np.inf
        gap = peak - relative.max()
        relative[winner] = peak
        agrees = gap > 0 and peak >= 0.125
        strong = agrees and gap >= 0.01 and _distinct(relative, peak, 4.25)
        if result["name"] is not None:
            if not agrees and not _distinct(
                scores - self.state[3], result["confidence"], 4.2
            ):
                result.update(name=None, recognition="unknown")
        elif (
            strong
            and peak >= 0.135
            and result["raw_lead"] >= 0.018
            and (gap >= 0.03 or gap <= result["raw_lead"])
        ):
            result.update(
                name=self.labels[winner], recognition="named", first_sight=True
            )
        elif agrees and self._related_pair(result, relative, peak, gap):
            result.update(
                name=self.labels[winner],
                recognition="named",
                first_sight=True,
                related_pair=True,
            )
        return result, strong

    def assess(self, feature):
        result, strong = self._direct(feature)
        if strong and result["name"] is None:
            label = result["candidates"][0]
            group = self.examples.get(label)
            if group is not None:
                matrix, origins, decisive = group
                similarity = matrix @ (feature / np.linalg.norm(feature))
                best = int(similarity.argmax())
                # Two borderline guesses can share the same systematic error.
                # At least one of the actual supporting views must be decisive.
                eligible = (origins != origins[best]) & (decisive | decisive[best])
                other = similarity[eligible].max(initial=-1)
                if similarity[best] >= 0.93 and other >= 0.90:
                    result.update(
                        name=label,
                        recognition="named",
                        learned_evidence={"second_source": float(other)},
                    )
        return result
