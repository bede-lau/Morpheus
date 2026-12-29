"""Naming against a vocabulary of arbitrary free-text phrases that can grow at run time.

`OpenVocabulary(encoder, labels)` embeds each phrase with the loaded SigLIP 2 text
tower, the same way `fast_embedding.CropRanking` does: every phrase is expanded
into the wrapper's prompt templates, encoded in bounded chunks and averaged into
one unit vector. Nothing here knows any object class. `rank(scores)` turns one row
of raw dot scores (cosines for a unit image vector) into at most three phrase
tuples, or an empty tuple when the best phrase is too weak or runs another one
too close.

Banks of CALIBRATED_FROM phrases or more are corrected for neutral images. If the
encoder supplies `vocabulary_reference()`, a feature vector of what an empty or
generic view looks like, penalize only phrases whose similarity to that reference
exceeds the bank mean by more than 1.25 standard deviations. Corrected scores (raw minus
the bias) rank the phrases, and a phrase is named only when its raw score reaches
`min_score`, its corrected score reaches NEUTRAL_FLOOR, it leads the runner-up by
NEUTRAL_GAP corrected and every other phrase by NEUTRAL_RAW_LEAD raw. The reference
is read when the vocabulary is built or extended, never per frame. Without the
reference, for smaller banks or with calibrate=False, the raw rule applies unchanged.
"""

import re
import threading
from functools import cached_property, lru_cache

import numpy as np

CHUNK = 32  # phrases per text-encoder call, each expanded into the prompt templates
MAX_LABELS = 4096
MAX_CHARS = 160
# Calibrated on the original 24-object RGB replays with extra distractors.
# These are SigLIP 2 similarity cutoffs, not probabilities or action decisions.
MIN_SCORE = 0.115
MIN_MARGIN = 0.02
TOP = 3
CALIBRATED_FROM = 64  # phrases from which the neutral correction applies
# Scale the allowance to the spread of neutral scores in this vocabulary.
NEUTRAL_SIGMAS = 1.25
NEUTRAL_FLOOR = 0.125
NEUTRAL_GAP = MIN_MARGIN
NEUTRAL_RAW_LEAD = MIN_MARGIN


class OpenVocabulary:
    def __init__(
        self,
        encoder,
        labels,
        *,
        calibrate=True,
        min_score=MIN_SCORE,
        min_margin=None,
        neutral_floor=NEUTRAL_FLOOR,
        neutral_gap=None,
        raw_lead=NEUTRAL_RAW_LEAD,
    ):
        self.encoder = encoder
        self._calibrate = calibrate
        self.min_score = float(min_score)
        self.min_margin = MIN_MARGIN if min_margin is None else float(min_margin)
        self.neutral_floor = float(neutral_floor)
        if neutral_gap is None:
            neutral_gap = NEUTRAL_GAP if min_margin is None else self.min_margin
        self.neutral_gap = float(neutral_gap)
        self.raw_lead = float(raw_lead)
        for name, value, limit in (
            ("min_score", self.min_score, 1),
            ("min_margin", self.min_margin, 2),
            ("neutral_floor", self.neutral_floor, 1),
            ("neutral_gap", self.neutral_gap, 2),
            ("raw_lead", self.raw_lead, 2),
        ):
            if not 0 <= value <= limit:
                raise ValueError(f"Expected 0 <= {name} <= {limit}.")
        self._lock = threading.Lock()
        # (labels, text, alphabetical rank of each label, bias per label or None); swapped
        # whole, so rank() always sees one consistent snapshot.
        self._state = ((), np.zeros((0, 0), np.float32), np.zeros(0, int), None)
        self.extend(labels)

    @property
    def labels(self):
        """The normalised phrases, in insertion order."""
        return self._state[0]

    @property
    def text(self):
        """Read-only float32 matrix, one unit vector per label."""
        return self._state[1]

    @property
    def calibration(self):
        """Acceptance settings for a replay, including the effective thresholds."""
        if self._state[3] is None:
            return None
        return {
            "neutral_sigmas": NEUTRAL_SIGMAS,
            "camera_prompts": self._camera_prompts(len(self.labels)),
            "floor": self.neutral_floor,
            "gap": self.neutral_gap,
            "raw_lead": self.raw_lead,
        }

    def _bias(self, labels, text):
        """Each phrase's similarity to the encoder's neutral reference, or None.

        None when the bank is small or the encoder has no reference. The reference
        is asked for here, at build time, and nowhere else.
        """
        if not self._calibrate or len(labels) < CALIBRATED_FROM:
            return None
        reference = getattr(self.encoder, "vocabulary_reference", None)
        if reference is None:
            return None
        vector = np.asarray(reference(), dtype=np.float64)
        if (
            vector.shape != (text.shape[1],)
            or not np.isfinite(vector).all()
            or np.linalg.norm(vector) > 1.0 + 1e-6
        ):
            raise ValueError("Expected a finite reference vector with norm at most one")
        similarity = text @ vector
        # A weak match to generic shapes is not positive evidence for a label.
        cutoff = similarity.mean() + NEUTRAL_SIGMAS * similarity.std()
        bias = np.maximum(similarity - cutoff, 0.0)
        bias.setflags(write=False)
        return bias

    @staticmethod
    def normalise(phrase):
        if not isinstance(phrase, str):
            raise TypeError("Expected text phrases")
        phrase = re.sub(r"\s+", " ", phrase.replace("-", " ")).strip().casefold()
        if (
            not phrase
            or len(phrase) > MAX_CHARS
            or any(ord(c) < 32 or ord(c) == 127 for c in phrase)
            or "{" in phrase
            or "}" in phrase  # the prompt templates are filled with str.format
        ):
            raise ValueError(
                f"Expected 1 to {MAX_CHARS} printable characters: {phrase!r}"
            )
        return phrase

    def _camera_prompts(self, count):
        return (
            self._calibrate
            and count >= CALIBRATED_FROM
            and callable(getattr(self.encoder, "vocabulary_reference", None))
            and callable(getattr(self.encoder.source, "camera_text", None))
        )

    @cached_property
    def camera_phrase(self):
        """Cache only singleton text vectors for this encoder, never camera votes."""

        @lru_cache(maxsize=512)
        def encode(word):
            row = self._embed([word], camera=True)[0].copy()
            row.setflags(write=False)
            return row

        return encode

    def _embed(self, phrases, *, camera=False):
        """Average the prompt templates of each new phrase, one chunk per call."""
        source = self.encoder.source
        encode = source.camera_text if camera else source.text
        fits = None if camera else getattr(source, "fits_phrase", None)
        if fits is not None and any(not fits(phrase) for phrase in phrases):
            raise ValueError("Phrase exceeds the text encoder's token budget")
        rows = []
        for i in range(0, len(phrases), CHUNK):
            vectors = encode(phrases[i : i + CHUNK])
            if not isinstance(vectors, np.ndarray):
                vectors = vectors.detach().float().cpu().numpy()
            vectors = np.asarray(vectors, dtype=np.float64)
            templates = len(vectors) // len(phrases[i : i + CHUNK])
            if (
                not templates
                or vectors.ndim != 2
                or len(vectors) != templates * len(phrases[i : i + CHUNK])
            ):
                raise RuntimeError("The text encoder returned an unexpected shape")
            rows.append(vectors.reshape(-1, templates, vectors.shape[1]).mean(axis=1))
        text = np.concatenate(rows) if rows else np.zeros((0, 0))
        norm = np.linalg.norm(text, axis=1, keepdims=True)
        if not np.isfinite(text).all() or (norm < 1e-6).any():
            raise RuntimeError("SigLIP 2 returned unusable text vectors")
        text = (text / norm).astype(np.float32)
        text.setflags(write=False)
        return text

    def extend(self, phrases):
        """Add phrases not present yet. All of them are added or none; errors propagate."""
        if isinstance(phrases, (str, bytes)):
            raise TypeError("Expected a sequence of text phrases")
        names, seen = [], set(self.labels)
        for phrase in phrases:
            name = self.normalise(phrase)
            if name not in seen:
                seen.add(name)
                names.append(name)
                if len(seen) > MAX_LABELS:
                    raise ValueError(
                        f"At most {MAX_LABELS} phrases fit in a vocabulary"
                    )
        with self._lock:
            names = [n for n in names if n not in self.labels]
            if len(self.labels) + len(names) > MAX_LABELS:
                raise ValueError(f"At most {MAX_LABELS} phrases fit in a vocabulary")
            if names:
                labels = self.labels + tuple(names)
                camera = self._camera_prompts(len(labels))
                # Rebuild once when crossing the prompt boundary. Never compare
                # embeddings from two prompt sets in a single snapshot.
                if camera and len(self.labels) < CALIBRATED_FROM:
                    text = self._embed(labels, camera=True)
                else:
                    fresh = (
                        self._embed(names, camera=True)
                        if camera
                        else self._embed(names)
                    )
                    text = (
                        fresh
                        if not len(self.text)
                        else np.concatenate((self.text, fresh))
                    )
                text.setflags(write=False)
                codes = np.argsort(np.argsort(labels, kind="stable"))
                # Everything is built before the one assignment: a failed extend,
                # reference included, leaves the previous vocabulary in place.
                self._state = (labels, text, codes, self._bias(labels, text))

    def _decision(self, state, scores):
        labels, _, codes, bias = state
        scores = np.asarray(scores, dtype=np.float64)
        if (
            scores.ndim != 1
            or len(scores) != len(labels)
            or not np.isfinite(scores).all()
        ):
            raise ValueError(f"Expected one finite score per phrase ({len(labels)})")
        # The neutral correction is a lookup, never an extra pass over the image.
        calibrated = bias is not None
        corrected = scores - bias if calibrated else scores
        if len(labels) > TOP:
            # Three linear scans for distinct scores. Resolve ties including the
            # fourth candidate with the same alphabetical rule as a complete sort.
            work = corrected.copy()
            a = work.argmax()
            work[a] = -np.inf
            b = work.argmax()
            work[b] = -np.inf
            c = work.argmax()
            work[c] = -np.inf
            if corrected[a] > corrected[b] > corrected[c] > work.max():
                order = (a, b, c)
            else:
                order = np.lexsort((codes, -corrected))[:TOP]
        else:
            order = np.lexsort((codes, -corrected))[:TOP]
        candidates = tuple(labels[i] for i in order)
        best = float(corrected[order[0]]) if len(order) else None
        gap = best - float(corrected[order[1]]) if len(order) > 1 else None
        floor = self.neutral_floor if calibrated else self.min_score
        raw = float(scores[order[0]]) if len(order) else None
        lead = None
        if calibrated:
            # The strongest raw rival can be outside the corrected top three.
            rivals = scores.copy()
            rivals[order[0]] = -np.inf
            lead = raw - float(rivals.max())
            accepted = (
                raw >= self.min_score
                and best >= floor
                and gap >= self.neutral_gap
                and lead >= self.raw_lead
            )
        else:
            accepted = (
                best is not None
                and best >= floor
                and (gap is None or gap >= self.min_margin)
            )
        return {
            "candidates": candidates,
            "name": candidates[0] if accepted else None,
            "recognition": "named" if accepted else "unknown",
            "similarity": raw,
            "margin": gap,
            "confidence": best,
            "floor": floor,
            "calibrated": calibrated,
            "raw_lead": lead,
        }

    def rank(self, scores):
        """Rank one dot-product row, returning an empty tuple on abstention."""
        result = self._decision(self._state, scores)
        return result["candidates"] if result["name"] is not None else ()

    def assess(self, feature):
        """Score a live RGB feature against a single immutable vocabulary snapshot.

        Candidates are diagnostics. Only name is an accepted prediction.
        `similarity` is the leading candidate's raw score, `confidence` its corrected one.
        """
        state = self._state
        if not state[0]:
            return self._decision(state, [])
        vector = np.asarray(feature, dtype=np.float32)
        if vector.shape != (state[1].shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Expected a finite image embedding")
        return self._decision(state, state[1] @ vector)
