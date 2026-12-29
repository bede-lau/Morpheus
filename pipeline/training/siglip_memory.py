"""Confirmed SigLIP2 embeddings per label, stored as normalised float32 blobs in SQLite.

Only vectors that the caller explicitly confirms are ever written. A lookup scores
the best cosine of each distinct label and abstains whenever the leader is weak or
not clearly ahead, so it can narrow a choice but never manufacture one. Rows carry
their model revision and source; lookups see one revision only and may ignore one
source, so evidence from the encoder that produced the query never vouches for it.
"""

import math
import os
import re
import sqlite3
from hashlib import sha256
from numbers import Real
from pathlib import Path

import numpy as np

SCHEMA = 1
MAX_LABEL, MAX_SOURCE = 64, 128
NAME = re.compile(r"[^\x00-\x1f\x7f]+")


class MemoryUnavailable(RuntimeError):
    """The store cannot be opened or its contents fail their integrity checks."""


def _create(connection):
    connection.executescript(
        "CREATE TABLE IF NOT EXISTS memory ("
        "  revision TEXT NOT NULL, label TEXT NOT NULL, digest BLOB NOT NULL,"
        "  source TEXT NOT NULL, vector BLOB NOT NULL, ordinal INTEGER PRIMARY KEY)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS memory_revision_digest"
        " ON memory(revision, digest)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS memory_schema (singleton INTEGER PRIMARY KEY"
        " CHECK(singleton=1), schema INTEGER NOT NULL)"
    )


def _name(value, limit, what):
    if (
        not isinstance(value, str)
        or not NAME.fullmatch(value)
        or value.strip() != value
        or len(value) > limit
    ):
        raise ValueError(
            f"{what} must be {limit} characters or fewer of printable text without margins."
        )
    return value


def _blob(vector, dimension):
    """Unit normalised little-endian float32 bytes; nothing that is not a numeric vector passes."""
    array = np.asarray(vector)
    if array.dtype.kind != "f" or array.ndim != 1 or array.shape[0] != dimension:
        raise ValueError(f"vector must be a float array of length {dimension}.")
    values = np.asarray(array, dtype=np.float64)
    scale = float(np.max(np.abs(values)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("vector must be finite and non-zero.")
    scaled = values / scale
    return np.ascontiguousarray(scaled / np.linalg.norm(scaled), dtype="<f4").tobytes()


def _digest(text):
    if not isinstance(text, str) or re.fullmatch(r"[0-9a-f]{64}", text) is None:
        raise ValueError("digest must be 64 lowercase hex characters.")
    return text


class SiglipMemory:
    def __init__(self, path, revision, dimension, max_per_label=8):
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 1
        ):
            raise ValueError("dimension must be a positive integer.")
        if (
            isinstance(max_per_label, bool)
            or not isinstance(max_per_label, int)
            or max_per_label < 1
        ):
            raise ValueError("max_per_label must be a positive integer.")
        self.path = Path(os.fspath(path))
        self.revision = _name(revision, 128, "revision")
        self.dimension, self.max_per_label = dimension, int(max_per_label)
        self._open()

    def _open(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, isolation_level=None, timeout=5.0)
            try:
                connection.execute("PRAGMA busy_timeout=5000")
                _create(connection)
                connection.execute(
                    "INSERT OR IGNORE INTO memory_schema VALUES (1,?)", (SCHEMA,)
                )
                self._check(connection)
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise MemoryUnavailable(
                f"Could not open the embedding memory at {self.path}."
            ) from exc

    def _connect(self):
        connection = sqlite3.connect(self.path, isolation_level=None, timeout=5.0)
        connection.execute("PRAGMA busy_timeout=5000")
        return connection

    def _check(self, connection):
        """The schema and every stored blob must be intact, on each use and not only at open."""
        if connection.execute(
            "SELECT schema FROM memory_schema WHERE singleton=1"
        ).fetchone() != (SCHEMA,):
            raise MemoryUnavailable(
                "The memory file was written by another schema version."
            )
        for (revision,) in connection.execute("SELECT DISTINCT revision FROM memory"):
            if (
                not isinstance(revision, str)
                or not NAME.fullmatch(revision)
                or len(revision) > 128
                or revision.strip() != revision
            ):
                raise MemoryUnavailable("Invalid embedding revision.")
        rows = connection.execute(
            "SELECT source, label, digest, vector FROM memory WHERE revision=?",
            (self.revision,),
        )
        for source, label, digest, blob in rows:
            if any(
                not isinstance(text, str)
                or not NAME.fullmatch(text)
                or len(text) > limit
                for text, limit in ((source, MAX_SOURCE), (label, MAX_LABEL))
            ):
                raise MemoryUnavailable(
                    "Corrupt label or source stored in the embedding memory."
                )
            if (
                not isinstance(blob, bytes)
                or len(blob) != 4 * self.dimension
                or sha256(blob).hexdigest() != digest
            ):
                raise MemoryUnavailable(
                    f"Corrupt embedding stored for label {label!r}."
                )
            values = np.frombuffer(blob, dtype="<f4")
            if (
                not np.isfinite(values).all()
                or abs(float(np.linalg.norm(values.astype(np.float64))) - 1.0) > 1e-3
            ):
                raise MemoryUnavailable(
                    f"Corrupt embedding stored for label {label!r}."
                )

    def digest(self, vector):
        """SHA256 of the normalised little-endian float32 bytes that would be stored."""
        return sha256(_blob(vector, self.dimension)).hexdigest()

    def add(self, label, vector, source, digest, *, confirmed=False):
        """Store one confirmed vector. Returns True only when a new row was written."""
        if confirmed is not True:
            return False
        label = _name(label, MAX_LABEL, "label")
        source = _name(source, MAX_SOURCE, "source")
        blob = _blob(vector, self.dimension)
        expected = sha256(blob).hexdigest()
        if _digest(digest) != expected:
            raise ValueError("digest does not match the normalised vector.")
        try:
            connection = self._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                self._check(connection)
                existing = connection.execute(
                    "SELECT label FROM memory WHERE revision=? AND digest=?",
                    (self.revision, expected),
                ).fetchone()
                if existing is not None:
                    connection.execute("ROLLBACK")
                    if existing[0] != label:
                        raise ValueError(
                            "This vector is already stored under another label."
                        )
                    return False
                connection.execute(
                    "INSERT INTO memory (revision, label, digest, source, vector) VALUES (?,?,?,?,?)",
                    (self.revision, label, expected, source, blob),
                )
                connection.execute(
                    "DELETE FROM memory WHERE revision=? AND label=? AND ordinal NOT IN"
                    " (SELECT ordinal FROM memory WHERE revision=? AND label=?"
                    "  ORDER BY ordinal DESC LIMIT ?)",
                    (self.revision, label, self.revision, label, self.max_per_label),
                )
                connection.execute("COMMIT")
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise MemoryUnavailable(
                f"Could not write to the embedding memory at {self.path}."
            ) from exc
        return True

    def snapshot(self, *, exclude_source):
        """Validate once, then serve the stream without per-frame database I/O."""
        _name(exclude_source, MAX_SOURCE, "exclude_source")
        try:
            connection = self._connect()
            try:
                connection.execute("BEGIN")
                self._check(connection)
                return tuple(
                    (label, source, np.frombuffer(blob, dtype="<f4"))
                    for label, source, blob in connection.execute(
                        "SELECT label, source, vector FROM memory "
                        "WHERE revision=? AND source<>? ORDER BY ordinal",
                        (self.revision, exclude_source),
                    )
                )
            finally:
                connection.close()
        except sqlite3.Error as exc:
            raise MemoryUnavailable("Could not load visual memory.") from exc

    def _rows(self, connection, exclude_source):
        try:
            rows = connection.execute(
                "SELECT label, source, vector FROM memory WHERE revision=?",
                (self.revision,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise MemoryUnavailable(
                f"Could not read the embedding memory at {self.path}."
            ) from exc
        found = []
        for label, source, blob in rows:
            if exclude_source is not None and source == exclude_source:
                continue
            found.append((label, np.frombuffer(blob, dtype="<f4")))
        return found

    def lookup(self, vector, *, exclude_source=None, min_score=0.75, margin=0.04):
        """Best cosine per distinct label; abstains when the leader is weak or tied."""

        def report(label, score, runner_up, reason):
            return {
                "label": label,
                "score": _finite(score),
                "runner_up": _finite(runner_up),
                "reason": reason,
            }

        try:
            blob = _blob(vector, self.dimension)
            if exclude_source is not None:
                exclude_source = _name(exclude_source, MAX_SOURCE, "exclude_source")
            if any(
                isinstance(bound, bool)
                or not isinstance(bound, Real)
                or not 0.0 <= float(bound) <= 1.0
                for bound in (min_score, margin)
            ):
                raise ValueError("min_score and margin must be numbers in [0, 1].")
            min_score, margin = float(min_score), float(margin)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from exc
        try:
            connection = self._connect()
            try:
                connection.execute("BEGIN")
                self._check(connection)
                rows = self._rows(connection, exclude_source)
            finally:
                connection.close()
        except (MemoryUnavailable, sqlite3.Error):
            return report(None, 0.0, 0.0, "corrupt")
        if not rows:
            return report(
                None, 0.0, 0.0, "empty" if exclude_source is None else "excluded"
            )
        query = np.frombuffer(blob, dtype="<f4").astype(np.float64)
        best = {}
        for label, values in rows:
            best[label] = max(
                best.get(label, -1.0), float(query @ values.astype(np.float64))
            )
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))
        (label, score), runner_up = (
            ranked[0],
            (ranked[1][1] if len(ranked) > 1 else 0.0),
        )
        if score < min_score:
            return report(None, score, runner_up, "weak")
        if (len(ranked) > 1 and score == runner_up) or score - runner_up < margin:
            return report(None, score, runner_up, "tie")
        return report(label, score, runner_up, "selected")


def _finite(value):
    return float(value) if math.isfinite(value) else None
