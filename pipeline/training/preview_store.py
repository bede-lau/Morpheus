"""Opt-in persistence of a room's geometry reference and latest preview state."""

import json
import math
import sqlite3
from collections.abc import Mapping
from contextlib import closing, suppress
from hashlib import sha256
from pathlib import Path

import numpy as np

from .room_inventory import _View
from .room_memory import _text

_FIELDS = ("rgb", "depth", "intrinsics", "world_from_camera")
_MAX_PIXELS = 12_000_000
_FLOATS = ("<f4", ">f4", "<f8", ">f8")


def _stamp(value):
    if type(value) not in (float, int) or (
        type(value) is float and not math.isfinite(value)
    ):
        raise ValueError("Expected a finite numeric stamp")
    return value


def _state_json(state):
    if not isinstance(state, dict) or "stamp" not in state:
        raise ValueError("Expected preview state dictionary with stamp")
    _stamp(state.get("stamp"))
    if type(state.get("waiting", False)) is not bool:
        raise ValueError("Expected boolean waiting flag")
    try:
        data = json.dumps(state, allow_nan=False, separators=(",", ":"))
        if json.loads(data) != state:
            raise ValueError("Expected JSON primitives and string keys")
    except (TypeError, RecursionError) as exc:
        raise ValueError("Expected JSON preview state") from exc
    return data


def _digest(*parts):
    digest = sha256()
    for part in parts:
        data = part.encode() if isinstance(part, str) else part
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.digest()


def _shapes(height, width):
    if (
        type(height) is not int
        or type(width) is not int
        or min(height, width) <= 0
        or height * width > _MAX_PIXELS
    ):
        raise ValueError("Expected a registered reference up to 12 MP")
    return (height, width, 3), (height, width), (3, 3), (4, 4)


def _pack(reference):
    if not isinstance(reference, Mapping) or not all(k in reference for k in _FIELDS):
        raise ValueError("Expected a complete preview reference")
    stamp = reference.get("stamp")
    if isinstance(stamp, np.generic):
        stamp = stamp.item()
    _stamp(stamp)
    arrays = [np.asarray(reference[k]) for k in _FIELDS]
    rgb, depth, k, pose = arrays
    if (
        depth.ndim != 2
        or tuple(a.shape for a in arrays) != _shapes(*depth.shape)
        or rgb.dtype != np.uint8
        or any(a.dtype.str not in _FLOATS for a in arrays[1:])
    ):
        raise ValueError(
            "Expected registered uint8 RGB and floating depth and calibration"
        )
    _View(depth, k, pose)
    header = json.dumps([stamp, *depth.shape, [a.dtype.str for a in arrays[1:]]])
    return stamp, (header, *(a.tobytes() for a in arrays))


def _unpack(header, *buffers):
    stamp, h, w, floats = json.loads(header)
    if len(floats) != 3 or any(t not in _FLOATS for t in floats):
        raise ValueError("Invalid preview array dtype")
    frame = {"stamp": _stamp(stamp)}
    for field, dtype, shape, data in zip(
        _FIELDS, ("|u1", *floats), _shapes(h, w), buffers, strict=True
    ):
        frame[field] = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    _View(frame["depth"], frame["intrinsics"], frame["world_from_camera"])
    return frame


class PreviewStore:
    """One optimistic writer. Load before saving, including on a fresh database."""

    def __init__(self, path, room_id):
        if (
            not str(path).strip()
            or str(path) == ":memory:"
            or str(path).startswith("file:")
        ):
            raise ValueError("Provide a local preview database path")
        self.path = Path(path).expanduser().absolute()
        self.room_id = _text(room_id)
        self._revision = None

    def _connect(self):
        db = sqlite3.connect(self.path)
        # Bound SQLite's allocation before fetching a potentially corrupt row.
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_PIXELS * 11 + 65536)
        return db

    def load(self):
        """Return None or (reference, state). Waiting sessions have no reference."""
        self._revision = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # New checkpoints can contain room imagery. Do not change the mode
        # of an existing database or the process-wide umask.
        with suppress(FileExistsError):
            self.path.touch(mode=0o600, exist_ok=False)
        with closing(self._connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS preview_reference_v1("
                "room TEXT PRIMARY KEY,header TEXT NOT NULL,rgb BLOB NOT NULL,"
                "depth BLOB NOT NULL,k BLOB NOT NULL,pose BLOB NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS preview_state_v1("
                "room TEXT PRIMARY KEY,revision INTEGER NOT NULL,"
                "state TEXT NOT NULL,digest BLOB NOT NULL)"
            )
            db.execute("BEGIN")
            ref = db.execute(
                "SELECT header,rgb,depth,k,pose FROM preview_reference_v1 WHERE room=?",
                (self.room_id,),
            ).fetchone()
            row = db.execute(
                "SELECT revision,state,digest FROM preview_state_v1 WHERE room=?",
                (self.room_id,),
            ).fetchone()
        if ref is None and row is None:
            self._revision = 0
            self._anchor = None
            return None
        if row is None:
            raise ValueError("Incomplete preview snapshot")
        revision, data, digest = row
        try:
            anchor = _digest(self.room_id, *ref) if ref is not None else None
            if (
                type(revision) is not int
                or revision < 1
                or digest
                != _digest(anchor or _digest(self.room_id), str(revision), data)
            ):
                raise ValueError("Invalid checkpoint checksum")
            reference = _unpack(*ref) if ref is not None else None
            state = json.loads(data)
            if (
                _state_json(state) != data
                or state.get("waiting", False) != (reference is None)
                or (reference is not None and state["stamp"] < reference["stamp"])
            ):
                raise ValueError("Invalid checkpoint state")
        except (ValueError, TypeError, OverflowError, RecursionError) as exc:
            raise ValueError("Corrupt preview snapshot") from exc
        self._revision, self._stamp = revision, state["stamp"]
        self._anchor, self._digest, self._data = anchor, digest, data
        return reference, state

    def check_writer(self):
        """Check the loaded token without refreshing it or locking a future save."""
        if self._revision is None:
            raise RuntimeError("Load preview store before checking its writer")
        # Read both tables in one snapshot. No state row is valid only for a
        # new writer. A waiting writer already has state, but no reference.
        with closing(self._connect()) as db:
            current = db.execute(
                "SELECT revision,digest,state,"
                "EXISTS(SELECT 1 FROM preview_reference_v1 WHERE room=?) "
                "FROM (SELECT ? AS room) LEFT JOIN preview_state_v1 USING(room)",
                (self.room_id, self.room_id),
            ).fetchone()
        expected = (
            (self._revision, self._digest, self._data, self._anchor is not None)
            if self._revision
            else (None, None, None, False)
        )
        if current != expected:
            raise RuntimeError("Stale preview writer")

    def save(self, state, *, reference=None):
        """Atomically publish a new revision, writing reference bytes only once."""
        revision = self._revision
        if revision is None:
            raise RuntimeError("Load preview store before saving")
        data = _state_json(state)
        if revision and state["stamp"] <= self._stamp:
            raise ValueError("Expected increasing preview stamp")
        anchor = self._anchor
        packed = None
        if state.get("waiting"):
            if reference is not None or anchor is not None:
                raise ValueError("Cannot wait after a preview reference")
        elif anchor is None:
            stamp, packed = _pack(reference)
            if state["stamp"] < stamp or (revision and stamp <= self._stamp):
                raise ValueError(
                    "Reference must follow waiting and precede or match state"
                )
            anchor = _digest(self.room_id, *packed)
        elif reference is not None:
            raise ValueError("Preview reference is immutable")
        digest = _digest(anchor or _digest(self.room_id), str(revision + 1), data)
        with closing(self._connect()) as db, db:
            if revision == 0:
                inserted = db.execute(
                    "INSERT INTO preview_state_v1 VALUES(?,?,?,?) "
                    "ON CONFLICT(room) DO NOTHING",
                    (self.room_id, 1, data, digest),
                )
                if not inserted.rowcount:
                    raise RuntimeError("Stale preview writer")
            else:
                # Also fence a damaged state or a missing reference between
                # loads. Check presence via the room index, never fetch image
                # bytes on an update. A full checksum is verified at load.
                updated = db.execute(
                    "UPDATE preview_state_v1 SET revision=?,state=?,digest=? "
                    "WHERE room=? AND revision=? AND digest=? AND state=? "
                    "AND EXISTS(SELECT 1 FROM preview_reference_v1 WHERE room=?)=?",
                    (
                        revision + 1,
                        data,
                        digest,
                        self.room_id,
                        revision,
                        self._digest,
                        self._data,
                        self.room_id,
                        self._anchor is not None,
                    ),
                )
                if not updated.rowcount:
                    raise RuntimeError("Stale preview writer")
            if packed is not None:
                db.execute(
                    "INSERT INTO preview_reference_v1 VALUES(?,?,?,?,?,?)",
                    (self.room_id, *packed),
                )
        self._revision, self._stamp = revision + 1, state["stamp"]
        self._anchor, self._digest, self._data = anchor, digest, data
