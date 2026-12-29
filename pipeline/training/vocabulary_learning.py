"""Optional, local vocabulary learning between RGB sessions.

Keep captions separate from verified memory. The captioner sees only randomly
located temporary crops. No stored image, task text, track ID or simulator label
is available to the name verifier.
"""

import json
import re
import sqlite3
import subprocess
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .first_sight import LIMIT, DiscoveryMemory, FirstSight
from .open_vocabulary import CALIBRATED_FROM, MAX_LABELS, OpenVocabulary
from .siglip_memory import MAX_SOURCE, MemoryUnavailable, _blob, _name
from .temporal_names import CAMERA_REVISION

REVISION = CAMERA_REVISION + "/caption-v1"
SPECIFIC_REVISION = CAMERA_REVISION + "/specific-pair-v1"
SCRIPT = Path(__file__).resolve().parents[2] / "scripts/name-camera-crops.py"


def _table(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS nominations ("
        "ordinal INTEGER PRIMARY KEY, revision TEXT NOT NULL, source TEXT NOT NULL,"
        "noun TEXT NOT NULL, vector BLOB NOT NULL, digest BLOB NOT NULL,"
        "UNIQUE(revision,digest))"
    )


def nomination_revision(db, *, default=REVISION):
    """Keep stronger two-source requirements when reopening a frozen gallery."""
    revisions = {
        r[0]
        for r in db.execute(
            "SELECT DISTINCT revision FROM nominations WHERE revision IN (?,?)",
            (REVISION, SPECIFIC_REVISION),
        )
    }
    if len(revisions) > 1:
        raise MemoryUnavailable("Mixed nomination policies")
    return next(iter(revisions), default)


def _noun(value):
    if not isinstance(value, str) or len(value) > 48:
        return None
    value = (
        OpenVocabulary.normalise(value)
        if re.fullmatch(r"[a-z]+(?:[ '-][a-z]+){0,3}", value)
        else None
    )
    if not value or set(value.split()) & {"unknown", "object", "thing", "something"}:
        return None
    return value


class CaptionBatch:
    """One bounded local VLM pass on normal context exit, outside frame timing."""

    def __init__(
        self,
        path,
        *,
        python,
        model,
        paired=False,
        independent_views=False,
        specific_type=False,
    ):
        if specific_type and (not paired or independent_views):
            raise ValueError("Specific type needs a joint pair of views")
        self.specific_type = specific_type
        if independent_views and not paired:
            raise ValueError("Independent captioning needs two views")
        self.independent_views = independent_views
        self.path = Path(path)
        self.python = python
        self.model = model
        self.paired = paired
        self.views = {}
        self.saved = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None and self.views:
                self._save()
        finally:
            self.views.clear()

    def capture(self, source, feature, rgb, box, *, companion=None):
        if self.paired != (companion is not None):
            raise ValueError("Paired captioning requires exactly two views")
        if self.paired and not companion.size:
            return
        key = source, id(feature)
        if key not in self.views and len(self.views) >= 512:
            return
        x, y, u, v = map(int, box)
        w, h = u - x, v - y
        if min(w, h) < 8 or w * h <= self.views.get(key, (0,))[0]:
            return
        pad = max(2, int(0.08 * max(w, h)))
        patch = rgb[max(0, y - pad) : v + pad, max(0, x - pad) : u + pad]
        if not patch.size:
            return
        if self.paired:
            # Keep a full caption resolution per exposure. Never average
            # the views or encode the panel as an observation in memory.
            panel = np.full((224, 456, 3), 127, dtype=np.uint8)
            for left, image in ((0, patch), (232, companion)):
                scale = 224 / max(image.shape[:2])
                thumb = cv2.resize(
                    image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
                )
                rows, cols = thumb.shape[:2]
                x0, y0 = left + (224 - cols) // 2, (224 - rows) // 2
                panel[y0 : y0 + rows, x0 : x0 + cols] = thumb
            if (self.independent_views or self.specific_type) and (
                np.array_equal(panel[:, :224], panel[:, 232:])
                or np.all(panel[:, :224] == 127)
                or np.all(panel[:, 232:] == 127)
            ):
                return
            patch = panel
        elif max(patch.shape) > 224:
            ratio = 224 / max(patch.shape)
            patch = cv2.resize(
                patch, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA
            )
        # Keep the feature alive so its id cannot be recycled between clips.
        self.views[key] = w * h, feature, patch.copy()

    def _save(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            index = {}
            for (source, _), (_, feature, rgb) in self.views.items():
                blob = _blob(feature, 768)
                name = sha256(blob).hexdigest() + ".png"
                if name in index:
                    continue
                index[name] = source, blob
                size = tuple(
                    max(32, int(224 * n / max(rgb.shape))) for n in rgb.shape[1::-1]
                )
                thumb = (
                    rgb
                    if self.paired
                    else cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
                )
                if not cv2.imwrite(
                    str(root / name), cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
                ):
                    raise OSError("Could not stage camera crop")
            report = root / "report.json"
            subprocess.run(
                [
                    self.python,
                    SCRIPT,
                    "--model",
                    self.model,
                    "--images",
                    root,
                    "--json",
                    report,
                    *(["--paired"] if self.paired else []),
                    *(["--specific-type"] if self.specific_type else []),
                    *(["--independent-views"] if self.independent_views else []),
                ],
                check=True,
                timeout=900,
            )
            result = json.loads(report.read_text())
            if result["errors"] or len(result["results"]) != len(index):
                raise ValueError("Incomplete caption batch")
            rows = []
            for item in result["results"]:
                source, blob = index.pop(item["path"])
                noun = _noun(item["name"])
                if noun:
                    rows.append((REVISION, source, noun, blob, sha256(blob).digest()))
        self._store(rows)

    def _store(self, rows):
        with closing(sqlite3.connect(self.path)) as db, db:
            _table(db)
            revision = SPECIFIC_REVISION if self.specific_type else REVISION
            if nomination_revision(db, default=revision) != revision:
                raise ValueError("Use a separate gallery for each nomination policy")
            cursor = db.executemany(
                "INSERT INTO nominations(revision,source,noun,vector,digest) "
                "VALUES (?,?,?,?,?) ON CONFLICT(revision,digest) DO NOTHING",
                ((revision, *row[1:]) for row in rows),
            )
            db.execute(
                "DELETE FROM nominations WHERE revision=? AND ordinal NOT IN "
                "(SELECT ordinal FROM nominations WHERE revision=? "
                "ORDER BY ordinal DESC LIMIT ?)",
                (revision, revision, LIMIT),
            )
            self.saved = cursor.rowcount


class VocabularyDiscovery(DiscoveryMemory):
    """Record stable RGB evidence with a batch. Read prior sessions without one."""

    def __init__(
        self, path, *, source, batch=None, evaluate_specific=False, seed_conflict=False
    ):
        super().__init__(path, source=source)
        if batch is not None and batch.path != self.path:
            raise ValueError("Use the same database for capture and learning")
        self.batch = batch
        self.seed_conflict = seed_conflict

        with closing(sqlite3.connect(self.path)) as db:
            _table(db)
            revision = nomination_revision(db)
            self.require_consensus = revision == SPECIFIC_REVISION
            # Two cameras can repeat the same false description. Keep the
            # experimental gallery out of live ranking and AsyncNamer.
            if self.require_consensus and not evaluate_specific:
                raise MemoryUnavailable(
                    "Specific-type galleries are for offline evaluation only"
                )
            rows = db.execute(
                "SELECT source,noun,vector,digest FROM nominations WHERE revision=? "
                "AND source<>? ORDER BY ordinal DESC LIMIT ?",
                (revision, self.source, LIMIT),
            ).fetchall()
        self.nominations = []
        for origin, noun, blob, digest in rows:
            if (
                not isinstance(blob, bytes)
                or len(blob) != 3072
                or sha256(blob).digest() != digest
                or not noun
                or _noun(noun) != noun
            ):
                raise MemoryUnavailable("Corrupt camera nomination")
            vector = np.frombuffer(blob, dtype="<f4")
            if (
                not np.isfinite(vector).all()
                or abs(float(np.linalg.norm(vector)) - 1) > 0.001
            ):
                raise MemoryUnavailable("Invalid camera nomination")
            self.nominations.append((_name(origin, MAX_SOURCE, "source"), noun, vector))

    def scorer(self, vocabulary):
        if (
            self._cached is None
            or self._cached.bank is not vocabulary
            or self._cached.labels is not vocabulary.labels
        ):
            self._cached = ExpandedSight(
                vocabulary,
                self.observations,
                self.nominations,
                require_consensus=self.require_consensus,
                seed_conflict=self.seed_conflict,
            )
        return self._cached

    @property
    def added(self):
        return (
            tuple(k for k, v in self._cached.support.items() if len(v) > 1)
            if self._cached
            else ()
        )

    @property
    def provisional(self):
        return (
            tuple(k for k, v in self._cached.support.items() if len(v) == 1)
            if self._cached
            else ()
        )


class ExpandedSight(FirstSight):
    """Fill abstentions or veto a conflict. Never relabel an accepted prediction."""

    def __init__(
        self,
        bank,
        observations,
        nominations,
        *,
        require_consensus=False,
        seed_conflict=False,
    ):
        super().__init__(bank, observations)
        self.support = {}
        self.conflict = None
        self.gallery = None
        if len({origin for origin, _ in observations}) >= 2:
            origins, vectors = zip(*observations, strict=True)
            self.origins = np.unique(origins, return_inverse=True)[1]
            self.gallery = np.stack(vectors)
            self.digests = [sha256(x.tobytes()).hexdigest() for x in vectors]
        # Use camera prompts even for short seed lists. Respect custom rules.
        if (
            not nominations
            or not bank._camera_prompts(CALIBRATED_FROM)
            or (
                bank.min_score,
                bank.min_margin,
                bank.neutral_floor,
                bank.neutral_gap,
                bank.raw_lead,
            )
            != (0.115, 0.02, 0.125, 0.02, 0.02)
        ):
            return
        if seed_conflict:
            from .seed_conflict import SeedConflict

            self.conflict = SeedConflict(bank, nominations)
        groups = defaultdict(dict)
        for source, word, vector in nominations:
            if word not in self.indices:
                groups[word].setdefault(source, vector)
        # One vote per source. Keep rejected candidates as competitors.
        self.words = sorted(groups, key=lambda q: (-len(groups[q]), q))[
            : min(128, MAX_LABELS - len(self.labels))
        ]
        if not self.words:
            return
        self.extra = bank._embed(self.words, camera=True)
        self.seed = (
            self.text
            if bank._camera_prompts(len(self.labels))
            else bank._embed(self.labels, camera=True)
        )
        for i, word in enumerate(self.words):
            examples = np.stack(list(groups[word].values()))
            scores = examples @ self.extra.T
            best = scores[:, i].copy()
            scores[:, i] = -np.inf
            competitor = scores.max(1)
            if self.labels:
                competitor = np.maximum(competitor, (examples @ self.seed.T).max(1))
            verified = examples[(best >= 0.145) & (best - competitor >= 0.008)]
            # A single stored caption can only nominate a word. Require
            # independent strong evidence from the live source below.
            decisive = examples[(best >= 0.15) & (best - competitor >= 0.025)]
            if len(decisive) and not require_consensus:
                self.support[word] = decisive[:1]
            if len(verified) < 2:
                continue
            agreement = verified @ verified.T
            np.fill_diagonal(agreement, -1)
            paired = verified[agreement.max(1) >= 0.90]
            if len(paired):
                self.support[word] = paired

    def assess(self, feature):
        result = self._name_view(feature)
        if self.conflict is not None and self.conflict.blocks(feature, result):
            # Do not promote the rival or retain a provenance claim for the vetoed name.
            result.pop("learned_evidence", None)
            result.update(name=None, recognition="unknown", vocabulary_conflict=True)
        # A visual reference is neither a class nor a persistent identity.
        # Require the query and both independent examples to agree pairwise.
        if self.gallery is not None and result["name"] is None:
            size = np.linalg.norm(feature)
            if size < 1e-6:
                return result
            similarities = self.gallery @ (feature / size)
            first = int(similarities.argmax())
            if similarities[first] >= 0.95:
                similarities[self.origins == self.origins[first]] = -1
                second = int(similarities.argmax())
                if (
                    similarities[second] >= 0.94
                    and self.gallery[first] @ self.gallery[second] >= 0.94
                ):
                    result["similar_views"] = [
                        self.digests[first],
                        self.digests[second],
                    ]
        return result

    def _name_view(self, feature):
        result = super().assess(feature)
        if not self.support:
            return result
        scores = self.extra @ feature
        index = int(scores.argmax())
        noun = self.words[index]
        if noun not in self.support:
            return result
        peak = float(scores[index])
        scores[index] = -np.inf
        rival = float(scores.max(initial=-1))
        if self.labels:
            if self.seed is self.text:
                # Reconstruct the best uncorrected seed score with no second scan.
                rival = max(rival, result["similarity"] - min(0, result["raw_lead"]))
            else:
                rival = max(rival, float((self.seed @ feature).max()))
        if peak < 0.145:
            return result
        if result["name"] is not None:
            # A seed term can look decisive simply because its strongest
            # competitor was absent. A provisional word cannot veto anything.
            if len(self.support[noun]) >= 2 and peak >= rival - 0.01:
                near = self.support[noun] @ (feature / np.linalg.norm(feature))
                if near.max() >= 0.92 and np.count_nonzero(near >= 0.89) >= 2:
                    result.update(
                        name=None, recognition="unknown", vocabulary_conflict=noun
                    )
                    for key in ("first_sight", "related_pair", "learned_evidence"):
                        result.pop(key, None)
            return result
        if peak - rival < 0.005:
            return result
        evidence = self.support[noun] @ (feature / np.linalg.norm(feature))
        if len(evidence) == 1:
            if peak < 0.15 or peak - rival < 0.025 or evidence[0] < 0.90:
                return result
            proof = {"prior_source": float(evidence[0])}
        else:
            second = float(np.partition(evidence, -2)[-2])
            if second < 0.89 or evidence.max() < 0.92:
                return result
            if peak - rival < 0.015 and second < 0.93:
                return result
            proof = {"second_source": second}
        result.update(
            name=noun,
            recognition="named",
            candidates=(noun, *result["candidates"][:2]),
            confidence=peak,
            similarity=peak,
            margin=peak - rival,
            raw_lead=peak - rival,
            calibrated=False,
            floor=0.15 if len(evidence) == 1 else 0.145,
            vocabulary_evidence=proof,
        )
        return result
