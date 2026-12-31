"""Room-local visual identity for independent camera observations.

The caller supplies detections and visibility evidence in a registered metric
frame. IDs are scoped to one room and feature space. A similarity match never
authorizes motion. Names must be trusted inputs, never live caption guesses.
"""

import math
import sqlite3
from numbers import Integral, Real
from pathlib import Path

import numpy as np


def _text(value):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("Expected nonempty printable text")
    return value.strip()


def _xyz(value, *, size=False):
    if value is None:
        return None
    a = np.asarray(value)
    if a.shape != (3,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected three finite room coordinates")
    if size and (a <= 0).any():
        raise ValueError("Object dimensions must be positive")
    return tuple(map(float, a))


def _observation(item):
    x = np.asarray(item["feature"])
    if x.ndim != 1 or x.dtype.kind != "f" or not x.size:
        raise ValueError("Expected a nonempty floating point feature vector")
    x = x.astype("<f4", copy=True)
    if not abs(float(x @ x) - 1) <= 0.002:
        raise ValueError("Expected a finite unit feature vector")
    partial = item.get("partial", False)
    if not isinstance(partial, (bool, np.bool_)):
        raise TypeError("Expected a boolean partial flag")
    return {
        "feature": x,
        "partial": partial,
        "position": _xyz(item.get("position")),
        "dimensions": _xyz(item.get("dimensions"), size=True),
        "name": _text(item["name"]) if item.get("name") is not None else None,
    }


def _leaders(scores):
    """Require a unique best choice along each row, including near-ties."""
    indices = scores.argmax(axis=1)
    best = scores[np.arange(len(scores)), indices]
    if scores.shape[1] == 1:
        return indices, best, np.ones(len(scores), dtype=bool)
    runner_up = np.partition(scores, -2, axis=1)[:, -2]
    return indices, best, best - runner_up >= 0.005 + 0.20 * (1 - best)


def _compatible(current, prior, cosine):
    # Location is only a veto. It cannot rescue an uncertain identity or bias
    # a swap towards the object that happened to occupy this slot last time.
    if current["name"] and prior["name"] and current["name"] != prior["name"]:
        return False
    a, b = current["position"], prior["position"]
    if current["partial"]:
        # Allow the same 12 cm surface shift as fragment comparison. Even
        # exact texture on a distant fragment cannot prove object movement.
        return cosine >= 0.95 and (a is None or b is None or math.dist(a, b) <= 0.12)
    sizes = current["dimensions"], prior["dimensions"]
    if all(sizes) and any(
        max(x, y) > 1.6 * min(x, y) for x, y in zip(*sizes, strict=True)
    ):
        return False
    # An unregistered view cannot establish that a target stayed in place.
    if prior["misses"] == 2 or a is None or b is None or math.dist(a, b) > 0.10:
        return cosine >= 0.95
    return cosine >= 0.90


def _associate(items, records, compare_partial=None):
    """Return one-to-one matches, novel candidates, and disputed memories."""
    matched = {}
    disputed = set()
    novel = list(range(len(items)))
    if items and records:
        features = np.stack([r["feature"] for r in items])
        anchors = np.stack([r["feature"] for r in records])
        if features.shape[1] != anchors.shape[1]:
            raise ValueError("Feature dimension changed for this room")
        scores = features @ anchors.T
        if compare_partial is not None:
            compare_partial(records, scores)
        columns, best, clear = _leaders(scores)
        rows, _, exclusive = _leaders(scores.T)
        # Reserve a gray zone. A difficult view should neither create a second
        # permanent object nor overwrite an existing one.
        novel = np.flatnonzero(best < 0.80).tolist()
        for i in np.flatnonzero(best >= 0.80):
            j = columns[i]
            if (
                clear[i]
                and exclusive[j]
                and rows[j] == i
                and _compatible(items[i], records[j], best[i])
            ):
                matched[i] = records[j]["id"]
            else:
                disputed.update(
                    records[k]["id"] for k in np.flatnonzero(scores[i] >= 0.80)
                )
    novel = [i for i in novel if not items[i]["partial"]]
    # Suppress duplicate proposals. Geometrically separated twins can both
    # be enrolled, but future indistinguishable sightings still abstain.
    if len(novel) > 1:
        fresh = np.stack([items[i]["feature"] for i in novel])
        a, b = np.nonzero(np.triu(fresh @ fresh.T >= 0.9999, k=1))
        duplicates = set()
        for j, k in zip(a, b, strict=True):
            x, y = items[novel[j]]["position"], items[novel[k]]["position"]
            if (
                not (x and y)
                or sum((u - v) * (u - v) for u, v in zip(x, y, strict=True)) < 0.01**2
            ):
                duplicates.update((novel[j], novel[k]))
        novel = [i for i in novel if i not in duplicates]
    return matched, novel, disputed


def _motion_veto(previous, boxes, matched, disputed):
    """Reject jumps in an otherwise coherently translating RGB keyframe.

    Motion can only remove an appearance match. A wide pan, non-rigid
    motion, sparse detections or insufficient consensus disable this test.
    """
    pairs = [(i, key) for i, key in matched.items() if key in previous]
    if len(pairs) < 12:
        return
    indices, keys = zip(*pairs, strict=True)
    before = np.array([previous[key] for key in keys])
    after = boxes[list(indices)]
    shifts = (after[:, :2] + after[:, 2:] - before[:, :2] - before[:, 2:]) * 0.5
    residual = np.abs(shifts - np.median(shifts, axis=0))
    size = np.maximum(8, before[:, 2:] - before[:, :2])
    relative = (residual / size).max(axis=1)
    if np.mean(relative <= 0.15) < 0.75:
        return
    for i, key, error in zip(indices, keys, relative, strict=True):
        if error > 0.45:
            del matched[i]
            disputed.add(key)
    return np.median(shifts, axis=0)


class RoomMemory:
    """A persistent room and descriptor revision, with one stream per handle.

    Stream stamps must increase within an open handle. Open before capturing
    frames. A fresh session may reset its clock. If another writer commits
    after open or the last local update, conflicting frames must be newer.
    The room_id must change when the metric frame or descriptor model changes.
    """

    def __init__(self, path, room_id):
        self.room_id = _text(room_id)
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._stamp = None
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS room_instances_v1("
            "room TEXT NOT NULL,id INTEGER NOT NULL,feature BLOB NOT NULL,"
            "x REAL,y REAL,z REAL,dx REAL,dy REAL,dz REAL,name TEXT,"
            "status TEXT NOT NULL,last_seen REAL NOT NULL,misses INTEGER NOT NULL,"
            "PRIMARY KEY(room,id))"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS room_last_rgb_v1("
            "room TEXT NOT NULL,id INTEGER NOT NULL,l INTEGER,t INTEGER,r INTEGER,b INTEGER,"
            "PRIMARY KEY(room,id))"
        )
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS room_frame_v1("
            "room TEXT PRIMARY KEY,revision INTEGER NOT NULL,stamp REAL NOT NULL)"
        )
        self._revision, _ = self._frame()

    def _frame(self):
        return self._db.execute(
            "SELECT revision,stamp FROM room_frame_v1 WHERE room=?", (self.room_id,)
        ).fetchone() or (0, None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._db.close()

    def snapshot(self, *, measure=False):
        """Return independent records ordered by room-local ID."""
        rows = self._db.execute(
            "SELECT id,feature,x,y,z,dx,dy,dz,name,status,last_seen,misses "
            "FROM room_instances_v1 WHERE room=? ORDER BY id",
            (self.room_id,),
        )
        result = []
        for key, buf, x, y, z, dx, dy, dz, name, status, last, misses in rows:
            feature = np.frombuffer(buf, dtype="<f4")
            if not feature.size or not abs(float(feature @ feature) - 1) <= 0.002:
                raise ValueError("Corrupt room descriptor")
            result.append(
                {
                    "id": key,
                    "feature": feature,
                    "position": None if x is None else (x, y, z),
                    "dimensions": None if dx is None else (dx, dy, dz),
                    "name": name,
                    "status": status,
                    "last_seen": last,
                    "misses": misses,
                }
            )
        if measure:
            from .room_surfaces import attach

            attach(self._db, self.room_id, result)
        return result

    def edit(self, object_id, *, name=None, dimensions=None):
        """Apply a trusted name or measured XYZ dimensions in metres."""
        if not isinstance(object_id, Integral) or isinstance(object_id, bool):
            raise TypeError("Expected a room-local object ID")
        if name is None and dimensions is None:
            raise ValueError("Supply a name or dimensions")
        size = _xyz(dimensions, size=True) or (None,) * 3
        label = None if name is None else _text(name)
        with self._db as db:
            result = db.execute(
                "UPDATE room_instances_v1 SET name=COALESCE(?,name),"
                "dx=COALESCE(?,dx),dy=COALESCE(?,dy),dz=COALESCE(?,dz) "
                "WHERE room=? AND id=?",
                (label, *size, self.room_id, int(object_id)),
            )
            if not result.rowcount:
                raise KeyError(object_id)

    def update(
        self,
        observations,
        *,
        stamp,
        visible_ids=(),
        occluded_ids=(),
        visibility=None,
        compare_partial=None,
        rgb_boxes=None,
        reobserve=None,
        reprojection=None,
        view_history=None,
        measure=False,
        reused=None,
        conflict=None,
        supports=None,
    ):
        """Return an ID or None for each observation. None means abstention.

        Supply visible_ids only where depth and field of view confirm clear
        sight to the old location. A blocked ray takes precedence. A missing
        detector box alone provides no negative evidence. Flag clipped or
        occluded proposals as partial to suppress enrollment and metadata
        changes. A strong partial match can still refresh last_seen.

        A visibility callback receives the current snapshot in the same
        transaction, returning clear, occluded and inconclusive ID sets.
        A stale concurrent update raises ValueError. A purely novel batch
        may append IDs without advancing visibility, RGB history or time.
        """
        if (
            not isinstance(stamp, Real)
            or isinstance(stamp, bool)
            or not np.isfinite(stamp)
            or self._stamp is not None
            and stamp <= self._stamp
        ):
            raise ValueError("Expected a finite increasing stream stamp")
        items = [_observation(o) for o in observations]
        if rgb_boxes is not None:
            rgb_boxes = np.asarray(rgb_boxes, dtype=np.int64).reshape(len(items), 4)
        if len({x["feature"].size for x in items}) > 1:
            raise ValueError("Mixed feature dimensions")
        visible, occluded = set(visible_ids), set(occluded_ids)
        with self._db as db:
            db.execute("BEGIN IMMEDIATE")
            revision, latest = self._frame()
            stale = (
                revision != self._revision and latest is not None and stamp <= latest
            )
            # A reopened stream may restart its clock even without a camera.
            # Never let an earlier session's cell samples vote on recycled
            # stamps. Invalidate before comparison, in this write transaction.
            if (
                not stale
                and latest is not None
                and stamp <= latest
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_landmark_cells_v1'"
                ).fetchone()
            ):
                db.execute(
                    "DELETE FROM room_landmark_cells_v1 WHERE room=?", (self.room_id,)
                )
            sparse_enabled = getattr(reprojection, "stationary_revisit", False)
            if sparse_enabled:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS room_stationary_v1("
                    "room TEXT NOT NULL,id INTEGER NOT NULL,stamp REAL NOT NULL,"
                    "samples BLOB NOT NULL,PRIMARY KEY(room,id))"
                )
            if (
                not stale
                and latest is not None
                and stamp <= latest
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_stationary_v1'"
                ).fetchone()
            ):
                db.execute(
                    "DELETE FROM room_stationary_v1 WHERE room=?", (self.room_id,)
                )
            records = self.snapshot()
            uncertain = set()
            if visibility is not None:
                clear, blocked, uncertain = visibility(records)
                visible.update(clear)
                occluded.update(blocked)
            by_id = {r["id"]: r for r in records}
            if any(
                not isinstance(i, Integral) or isinstance(i, bool) or i not in by_id
                for i in visible | occluded | uncertain
            ):
                raise ValueError("Invalid room visibility evidence")
            if view_history is not None:
                view_history.load(db, self.room_id, records)
            if supports is not None:
                supports.load(db, self.room_id)

            returns = None
            if reprojection is not None:
                from .return_views import ReturnViews

                returns = ReturnViews(db, self.room_id, reprojection)

            def compare(prior, scores):
                if compare_partial is not None:
                    compare_partial(prior, scores)
                if view_history is not None:
                    view_history.compare(prior, scores)
                if supports is not None:
                    supports.compare(prior, scores)
                    evidence = getattr(supports, "registered_return", None)
                    if (
                        evidence is not None
                        and reprojection is not None
                        and not stale
                        and revision == self._revision
                        and evidence.room == self.room_id
                        and evidence.previous == latest
                        and evidence.stamp == stamp
                    ):
                        # Only a one-shot registered return may use supplemental
                        # samples. They must come from the exact reference exposure.
                        reference = patches
                        if (
                            getattr(reprojection, "cell_landmarks", False)
                            and evidence.pairs
                        ):
                            cells = dict(
                                db.execute(
                                    "SELECT id,patch FROM room_landmark_cells_v1 WHERE room=? AND stamp=?",
                                    (self.room_id, evidence.reference),
                                )
                            )
                            reference = cells | patches
                        evidence.vote(supports, prior, reference, scores)
                if returns is not None:
                    returns.compare(
                        supports,
                        prior,
                        scores,
                        not stale and revision == self._revision,
                    )
                if reprojection is not None:
                    reprojection.compare(prior, scores, patches)
                    if (
                        getattr(reprojection, "confirm_stationary", False)
                        and supports is not None
                        and supports.relocation is not None
                        and not stale
                        and revision == self._revision
                    ):
                        from .stationary_evidence import vote

                        # Never treat a previously registered move, a confirmed vacancy
                        # or an overwritten reference as a stationary correspondence.
                        valid = {
                            r["id"]: r["last_seen"] for r in prior if r["misses"] == 0
                        }
                        sparse = {
                            key: blob
                            for key, seen, blob in db.execute(
                                "SELECT id,stamp,samples FROM room_stationary_v1 WHERE room=?",
                                (self.room_id,),
                            )
                            if valid.get(key) == seen
                        }
                        cells = {
                            key: blob
                            for key, seen, blob in db.execute(
                                "SELECT id,stamp,patch FROM room_landmark_cells_v1 WHERE room=?",
                                (self.room_id,),
                            )
                            if valid.get(key) == seen
                        }
                        vote(
                            reprojection,
                            supports,
                            prior,
                            cells | patches,
                            scores,
                            excluded=returns.cleared | returns.saved.keys(),
                            sparse=sparse,
                        )
                if supports is not None:
                    supports.veto_aliases(prior, scores)

            if reprojection is not None:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS room_landmarks_v1(room TEXT NOT NULL,id INTEGER NOT NULL,patch BLOB NOT NULL,PRIMARY KEY(room,id))"
                )

                if getattr(reprojection, "cell_landmarks", False):
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS room_landmark_cells_v1("
                        "room TEXT NOT NULL,id INTEGER NOT NULL,stamp REAL NOT NULL,"
                        "patch BLOB NOT NULL,PRIMARY KEY(room,id))"
                    )
                patches = dict(
                    db.execute(
                        "SELECT id,patch FROM room_landmarks_v1 WHERE room=?",
                        (self.room_id,),
                    )
                )

            matched, novel, disputed = _associate(items, records, compare)
            if conflict is not None:
                for i, key in list(matched.items()):
                    if conflict(items[i], by_id[key], records) and not (
                        supports is not None and supports.corroborated(i, key)
                    ):
                        disputed.add(matched.pop(i))
            if reused:
                # A stale vector cannot create a record or transfer ownership.
                # Require the ordinary winner and the previous owner to agree.
                novel = [i for i in novel if i not in reused]
                for i, old_id in reused.items():
                    if (
                        revision != self._revision
                        or matched.get(i) != old_id
                        or by_id[old_id]["status"] != "visible"
                    ):
                        disputed.add(old_id)
                        if i in matched:
                            disputed.add(matched.pop(i))
            if stale and (not items or len(novel) != len(items) or visible or occluded):
                raise ValueError("Rejected stale frame from an overlapping room writer")
            if rgb_boxes is not None and len(matched) >= 12:
                previous = {
                    key: box
                    for key, *box in db.execute(
                        "SELECT id,l,t,r,b FROM room_last_rgb_v1 WHERE room=?",
                        (self.room_id,),
                    )
                }
                shift = _motion_veto(previous, rgb_boxes, matched, disputed)
                if shift is not None and reobserve is not None:
                    extra = reobserve(records, previous, shift, matched)
                    matched.update(extra)
                    novel = [i for i in novel if i not in extra]
            if supports is not None:
                # Resolve competition before withholding the disputed row.
                # Reprojection or a later rescue must not assign its runner-up,
                # and an absent result must not mint a second permanent ID.
                # A saved visible status describes the previous session. On the
                # first registered revisit, appearance alone cannot justify a
                # distant jump to an identical copy in a crowded room.
                conflicts = supports.disputed_assignments(
                    matched, by_id, resumed=sparse_enabled and self._stamp is None
                )
                novel = [i for i in novel if i not in conflicts]
                for i, key in conflicts.items():
                    disputed.add(key)
                    if i in matched:
                        disputed.add(matched.pop(i))
            if returns is not None:
                returns.veto(matched, disputed, supports)
                if not stale:
                    returns.store(db, supports, matched)
            elif (
                matched
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_return_views_v1'"
                ).fetchone()
            ):
                # A reader without calibrated rays cannot verify a registered
                # surface or override its vacancy. Veto after competition.
                guarded = {
                    key
                    for (key,) in db.execute(
                        "SELECT id FROM room_return_views_v1 WHERE room=?",
                        (self.room_id,),
                    )
                }
                for i, key in list(matched.items()):
                    if key in guarded:
                        disputed.add(matched.pop(i))
            if getattr(reprojection, "measurement_only", False):
                # A new side angle can fragment an existing track. Let normal
                # matching resolve all rivals, but defer enrollment until a
                # primary frame independently presents the new observation.
                novel = []
            answer = [None] * len(items)
            if view_history is not None:
                view_history.store(db, self.room_id, revision + 1, by_id, matched)
            changed = []
            for i, key in matched.items():
                old = by_id[key]
                item = old if items[i]["partial"] else items[i]
                changed.append(
                    (
                        *(item["position"] or old["position"] or (None,) * 3),
                        *(old["dimensions"] or item["dimensions"] or (None,) * 3),
                        old["name"] or item["name"],
                        float(stamp),
                        self.room_id,
                        key,
                    )
                )
                answer[i] = key
            db.executemany(
                "UPDATE room_instances_v1 SET x=?,y=?,z=?,dx=?,dy=?,dz=?,name=?,"
                "status='visible',last_seen=?,misses=0 WHERE room=? AND id=?",
                changed,
            )
            unseen = []
            unseen_ids = set() if stale else by_id.keys() - set(matched.values())
            for key in unseen_ids:
                old = by_id[key]
                # Once disappearance was confirmed, only a strong match can
                # clear it. Repeating a weak observation cannot lower the bar.
                misses = 2 if old["misses"] == 2 else 0
                if key in occluded:
                    status = "occluded"
                elif key in disputed or key in uncertain:
                    status = "unconfirmed"
                elif key in visible:
                    misses = min(2, old["misses"] + 1)
                    status = "missing" if misses == 2 else "unconfirmed"
                else:
                    status = "offscreen"
                if (status, misses) != (old["status"], old["misses"]):
                    unseen.append((status, misses, self.room_id, key))
            db.executemany(
                "UPDATE room_instances_v1 SET status=?,misses=? WHERE room=? AND id=?",
                unseen,
            )
            additions = []
            for key, i in enumerate(novel, start=max(by_id, default=0) + 1):
                item = items[i]
                additions.append(
                    (
                        self.room_id,
                        key,
                        item["feature"].tobytes(),
                        *(item["position"] or (None,) * 3),
                        *(item["dimensions"] or (None,) * 3),
                        item["name"],
                        "visible",
                        float(stamp),
                        0,
                    )
                )
                answer[i] = key
            db.executemany(
                "INSERT INTO room_instances_v1 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                additions,
            )
            if supports is not None:
                supports.store(db, self.room_id, answer, novel)
            if measure:
                from .room_surfaces import store

                store(db, self.room_id, revision + 1, reprojection, answer)
            elif (
                matched
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_surfaces_v1'"
                ).fetchone()
            ):
                # Never attach an old measurement after observation resumed
                # in a session that could not verify the surface.
                db.executemany(
                    "DELETE FROM room_surfaces_v1 WHERE room=? AND id=?",
                    ((self.room_id, key) for key in matched.values()),
                )
            if reprojection is not None:
                refresh = [
                    i
                    for i, key in matched.items()
                    if reprojection.needs_refresh(i, key)
                ]
                # A reopened stream may reuse a timestamp. Retire old samples
                # even if the new writer has disabled supplementary capture.
                if (
                    refresh
                    and db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='room_landmark_cells_v1'"
                    ).fetchone()
                ):
                    db.executemany(
                        "DELETE FROM room_landmark_cells_v1 WHERE room=? AND id=?",
                        ((self.room_id, answer[i]) for i in refresh),
                    )
                for i in refresh:
                    db.execute(
                        "DELETE FROM room_landmarks_v1 WHERE room=? AND id=?",
                        (self.room_id, answer[i]),
                    )
                for i in [*novel, *refresh]:
                    patch = reprojection.capture(i)
                    if patch is not None:
                        db.execute(
                            "INSERT INTO room_landmarks_v1 VALUES(?,?,?)",
                            (self.room_id, answer[i], patch),
                        )
                    elif getattr(reprojection, "cell_landmarks", False) and not stale:
                        cell = reprojection.capture_cells_after_miss(i)
                        if cell is not None:
                            db.execute(
                                "INSERT OR REPLACE INTO room_landmark_cells_v1 VALUES(?,?,?,?)",
                                (self.room_id, answer[i], float(stamp), cell),
                            )
            if sparse_enabled and not stale and not reprojection.measurement_only:
                from .return_views import _sample

                observations = []
                for i, key in enumerate(answer):
                    if key is None:
                        continue
                    row = reprojection.detections[i]
                    if row.get("identity_disputed") or "support_signature" not in row:
                        continue
                    samples = _sample(reprojection, row)
                    if samples is not None:
                        observations.append(
                            (self.room_id, key, float(stamp), samples.tobytes())
                        )
                db.executemany(
                    "INSERT OR REPLACE INTO room_stationary_v1 VALUES(?,?,?,?)",
                    observations,
                )
            if not stale:
                db.execute("DELETE FROM room_last_rgb_v1 WHERE room=?", (self.room_id,))
                db.execute(
                    "INSERT OR REPLACE INTO room_frame_v1 VALUES(?,?,?)",
                    (self.room_id, revision + 1, float(stamp)),
                )
            if not stale and rgb_boxes is not None:
                db.executemany(
                    "INSERT INTO room_last_rgb_v1 VALUES(?,?,?,?,?,?)",
                    (
                        (self.room_id, key, *map(int, box))
                        for key, box in zip(answer, rgb_boxes, strict=True)
                        if key is not None
                    ),
                )
        if not stale:
            self._revision = revision + 1
        self._stamp = float(stamp)
        return answer
