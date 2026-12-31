"""Opt-in recovery of a geometric survey across local mapper restarts.

One reference exposure anchors this room and coordinate revision. Rebuild
correspondences from measured pixels instead of deserializing executable
state. Never restore tentative motion, live labels or planner records.
"""

from contextlib import closing
from copy import deepcopy
from numbers import Real
from threading import Lock

import numpy as np

from .angle_survey import GeometryPreview
from .preview_store import PreviewStore


def _number(value):
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and np.isfinite(value)
    )


def _stamp(value):
    if not _number(value):
        raise ValueError("Expected a finite survey timestamp")
    return value.item() if isinstance(value, np.generic) else value


def _anchors(preview):
    # Refuse to reuse an ID when a new segmentation revision or another
    # platform produces different registration windows on the same pixels.
    survey = preview._survey
    return [
        [key, *map(int, survey.base.rows[i]["box"])]
        for i, key in sorted(survey.keys.items())
    ]


def _restore_preview(reference, anchors, recall):
    """Reproduce the entire enrollment before restoring any historical ID."""
    # v1 stores the resulting anchors, not the flag used for enrollment.
    # Only replay the other policy if the requested one cannot reproduce them.
    for contrast in (recall, not recall):
        preview = GeometryPreview(
            geometry_only=True, recall=recall and contrast, check_contrast=contrast
        )
        report = preview(0, reference)
        if report["reference_stamp"] is None or _anchors(preview) != anchors:
            continue
        if recall and not contrast:
            # The looser policy reproduced the saved IDs. Never enable
            # recovery on an anchor the stricter policy would quarantine.
            raise ValueError(
                "Could not reproduce preview reference with recall=True. "
                "Reopen with recall=False to keep this history, or use a new "
                "room_id to enroll a separate reference with recall=True."
            )
        return preview
    raise ValueError("Could not reproduce preview reference")


def _valid(surface, start, end):
    fields = {"span_m", "separation_deg", "samples", "stamp"}
    if not isinstance(surface, dict) or set(surface) not in (
        fields,
        fields | {"height_above_support_m"},
    ):
        return False
    extent = surface["span_m"]
    height = surface.get("height_above_support_m", 1)
    angle = surface["separation_deg"]
    return (
        isinstance(extent, list)
        and len(extent) == 3
        and all(_number(x) and x >= 0 for x in extent)
        and _number(height)
        and height > 0
        and _number(angle)
        and 15 <= angle <= 180
        and type(surface["samples"]) is int
        and 0 < surface["samples"] <= 1024
        and start < _stamp(surface["stamp"]) <= end
    )


def _check_history(records, ids, surfaces, start, end):
    """Validate references to the already checked, separately stamped surfaces."""
    if not isinstance(records, dict) or not records.keys() <= ids.keys():
        raise ValueError("Invalid preview history IDs")
    for key, record in records.items():
        if not isinstance(record, dict) or set(record) - {"measurement_stamp"} != {
            "last_seen",
            "position",
        }:
            raise ValueError("Invalid preview history fields")
        seen, xyz = record["last_seen"], record["position"]
        if not (
            _number(seen)
            and start <= seen <= end
            and isinstance(xyz, list)
            and len(xyz) == 3
            and all(_number(x) for x in xyz)
        ):
            raise ValueError("Invalid preview history observation")
        if "measurement_stamp" in record:
            measured = record["measurement_stamp"]
            if not (
                _number(measured)
                and start < measured <= seen
                and key in surfaces
                and surfaces[key]["stamp"] == measured
            ):
                raise ValueError("Invalid preview history measurement")


def _sightings(previous, rows, stamp, surfaces):
    """Only final, unsplit ID matches can replace a last-seen surface anchor."""
    records = previous.copy()
    seen = set()
    for row in rows:
        key = row["preview_id"]
        if key is None:
            continue
        if type(key) is not int or key in seen:
            raise ValueError("Invalid or duplicate preview history identity")
        seen.add(key)
        key = str(key)
        # GeometryPreview discards a prior surface on translation, even
        # when a clipped new view cannot refresh the last clean anchor.
        if "translation_m" in row and key in records:
            records[key] = records[key].copy()
            records[key].pop("measurement_stamp", None)
        if row.get("partial") or row.get("identity_disputed"):
            continue
        xyz = row["position"]
        if xyz is None:
            continue
        if len(xyz) != 3 or not all(_number(x) for x in xyz):
            raise ValueError("Invalid preview history position")
        record = {"last_seen": stamp, "position": [float(x) for x in xyz]}
        # Link only measurements actually published for this match. A
        # conflicting visible extent suppresses recall even if still cached.
        if "translation_m" not in row and (
            row.get("observed_surface") is not None
            or row.get("remembered_surface") is not None
        ):
            record["measurement_stamp"] = surfaces[key]["stamp"]
        records[key] = record
    return records


def _targets(motion):
    """Proposed locations steer simulated views only. Never use them as votes."""
    candidates = (
        motion.pending.keys() | motion.confirming.keys()
    ) - motion.verified.keys()
    positions = {}
    for i in candidates:
        shift, _ = motion.pending.get(i) or motion.confirming[i]
        positions[i] = np.asarray(motion.base.rows[i]["position"]) + shift
    return positions


def _offset(pose, k, positions, axis, sign=1):
    if not positions:
        return None
    pose = np.array(pose, dtype=float, copy=True)
    xyz = (np.array(list(positions)) - pose[:3, 3]) @ pose[:3, :3]
    xyz = xyz[xyz[:, 2] > 0.01]
    if not len(xyz):
        return None
    metres = np.clip(3 * np.median(xyz[:, 2]) / k[axis, axis], 0.005, 0.025)
    toward = 1 if np.median(xyz[:, axis]) >= 0 else -1
    pose[:3, 3] += pose[:3, axis] * (metres * toward * sign)
    return pose.tolist()


def _inspection_pose(motion, frame):
    """Shift the camera about three pixels horizontally at median target depth."""
    return _offset(
        frame["world_from_camera"],
        np.asarray(frame["intrinsics"]),
        _targets(motion).values(),
        0,
    )


class _Revisit:
    """Bounded simulation-only follow-up after a local checkpoint has reopened."""

    def __init__(self, survey, frame, previous, sequence, requested):
        self.expected = np.array(requested, dtype=float, copy=True)
        self.sequence = sequence
        self.origin = np.array(frame["world_from_camera"], dtype=float, copy=True)
        self.k = np.array(frame["intrinsics"], dtype=float, copy=True)
        self.targets = {
            survey.keys[i]: xyz
            for i, xyz in _targets(survey.translation).items()
            if i in survey.keys
        }
        self.previous = previous
        self.remaining = 2

    def advance(self, sequence, frame, regions):
        # A dropped/misdirected capture ends the short plan. Never keep
        # issuing requests when a client ignores the requested pose.
        if (
            not self.remaining
            or not regions
            or sequence != self.sequence + 1
            or not np.allclose(
                frame["world_from_camera"], self.expected, rtol=0, atol=1e-6
            )
            or not np.allclose(frame["intrinsics"], self.k, rtol=0, atol=1e-5)
        ):
            return None
        for row in regions:
            self.targets.pop(row["preview_id"], None)
        if not self.targets:
            return None
        self.sequence = sequence
        self.remaining -= 1
        # Prefer a real pose from just before the restart. Keep both legs
        # local, ignore near-duplicates, large rotations and distant rooms.
        prior = self.previous
        if (
            self.remaining
            and prior is not None
            and all(
                0.005 <= np.linalg.norm(prior[:3, 3] - pose[:3, 3]) <= 0.2
                and np.linalg.norm(prior[:3, :3] - pose[:3, :3]) <= 0.35
                for pose in (self.origin, self.expected)
            )
        ):
            request = prior.tolist()
        else:
            # If no previous pose was usable, try opposite vertical offsets.
            sign = -1 if not self.remaining and self.previous is None else 1
            self.previous = None
            request = _offset(self.origin, self.k, self.targets.values(), 1, sign)
        if (
            request is None
            or np.linalg.norm(np.asarray(request)[:3, 3] - self.expected[:3, 3]) < 0.001
        ):
            return None
        self.expected = np.array(request, dtype=float, copy=True)
        return request


class PersistentPreview:
    """Single producer, concurrent readers. Publish durable observations only."""

    def __init__(self, path, room_id, *, revisit=False, history=False, recall=False):
        if type(history) is not bool:
            raise ValueError("Expected boolean preview history flag")
        if type(recall) is not bool:
            raise ValueError("Expected boolean preview recall flag")
        self._keep_history = history
        self._history = ({}, {})
        self._publication = Lock()
        self._published = False
        self._cleared = frozenset()
        self._revisit = revisit
        self._last_pose = None
        self._plan = None
        self._store = PreviewStore(path, room_id)
        self._preview = GeometryPreview(geometry_only=True, recall=recall)
        self._stamp = None
        self._failed = False
        self._resuming = False
        stored = self._store.load()
        self._anchor = getattr(self._store, "_anchor", None)
        if stored is None:
            return
        reference, state = stored
        if state.get("schema") != "room-preview-v1":
            raise ValueError("Unsupported preview revision")
        stamp = _stamp(state.get("stamp"))
        if reference is None:
            if state.get("waiting") is not True or set(state) != {
                "schema",
                "stamp",
                "waiting",
            }:
                raise ValueError("Invalid pending preview")
            self._stamp = stamp
            return
        if "last_pose" in state:
            from .room_inventory import _View

            _View(None, reference["intrinsics"], state["last_pose"])
            self._last_pose = np.array(state["last_pose"], dtype=float, copy=True)
        if set(state) - {"cleared", "last_pose", "history"} != {
            "schema",
            "stamp",
            "anchors",
            "surfaces",
        }:
            raise ValueError("Invalid preview state")
        start = _stamp(reference["stamp"])
        if stamp < start:
            raise ValueError("Could not reproduce preview reference")
        self._preview = _restore_preview(reference, state["anchors"], recall)
        saved = state.get("surfaces")
        if not isinstance(saved, dict) or len(saved) > len(self._preview._survey.keys):
            raise ValueError("Invalid saved surface records")
        ids = {str(k): k for k in self._preview._survey.keys.values()}
        for key, value in saved.items():
            if key not in ids or not _valid(value, start, stamp):
                raise ValueError("Invalid saved surface measurement")
            self._preview._measurements[ids[key]] = value
        if "history" in state:
            _check_history(state["history"], ids, saved, start, stamp)
            if self._keep_history:
                self._history = state["history"], saved
        # A measured vacancy is evidence that the reference location was
        # clear. It cannot establish where an object moved. Always require
        # new, independent observations at the proposed destination.
        survey = self._preview._survey
        cleared = state.get("cleared", [])
        if (
            not isinstance(cleared, list)
            or any(type(i) is not int or i not in survey.keys for i in cleared)
            or len(cleared) != len(set(cleared))
        ):
            raise ValueError("Invalid cleared reference set")
        survey.translation.cleared.update(cleared)
        self._cleared = self._preview.cleared_ids()
        self._resuming = True
        # Replaying just the reference restores no pending confirmations.
        # Use the last committed stamp to reject time travel after a reboot.
        self._preview._survey.stamp = self._stamp = stamp

    def history(self):
        """Return detached historical sightings scoped to this room reference.

        Position is a measured surface anchor in metres, not an object centre.
        No record establishes present visibility, a room ID or trusted dimensions.
        """
        with self._publication:
            snapshot = self._history
        return self._detach(snapshot)

    @staticmethod
    def _detach(snapshot):
        records, surfaces = snapshot
        result = []
        for key in sorted(records, key=int):
            row = deepcopy(records[key])
            if "measurement_stamp" in row:
                del row["measurement_stamp"]
                row["measurement"] = deepcopy(surfaces[key])
            result.append({"preview_id": int(key), **row})
        return result

    def check_writer(self):
        """Fail before dispatch if this producer already needs to reopen."""
        if self._failed:
            raise RuntimeError("Reopen preview after a failed checkpoint")
        self._store.check_writer()

    def inventory(self):
        """Detached preview observations scoped by room, reference and preview_id.

        Only a fresh, locally committed exposure can be live. Last-seen surface
        positions are in metres. A cleared reference spot says nothing about
        visibility at another location, and measurements retain their own time.
        """
        if not self._keep_history:
            raise RuntimeError("Preview inventory requires history=True")
        store = self._store
        # The producer replaces the tuple on commit, never mutating a prior
        # observation. Neither SQLite reads nor deep copies hold this lock.
        with self._publication:
            anchor, stamp = self._anchor, self._stamp
            snapshot, cleared = self._history, self._cleared
            live = self._published
            if live:
                token = (store.room_id, store._revision, store._digest, store._data)
        records = self._detach(snapshot)
        if live:
            # Fence another writer without reloading the image or advancing
            # our optimistic writer token. Match the same fields as save().
            with closing(store._connect()) as db:
                live = (
                    db.execute(
                        "SELECT 1 FROM preview_state_v1 JOIN preview_reference_v1 "
                        "USING(room) WHERE room=? AND revision=? AND digest=? AND state=?",
                        token,
                    ).fetchone()
                    is not None
                )
            with self._publication:
                live = live and self._published and snapshot is self._history
        for row in records:
            row["current"] = live and row["last_seen"] == stamp
            row["reference_cleared"] = row["preview_id"] in cleared
        return {
            "room_id": store.room_id,
            "reference_digest": anchor.hex() if anchor else None,
            "stamp": stamp,
            "live": live,
            "records": records,
        }

    def __call__(self, sequence, frame):
        with self._publication:
            self._published = False
        if self._failed:
            raise RuntimeError("Reopen preview after a failed checkpoint")
        stamp = _stamp(frame["stamp"])
        if self._stamp is not None and stamp <= self._stamp:
            raise ValueError("Expected increasing survey timestamps across restarts")
        needs_reference = self._preview._survey is None
        result = self._preview(sequence, frame)
        # No task prompts, evaluator metadata or other camera fields are
        # passed to the persistence layer. Only the initial frame is retained.
        try:
            state = {"schema": "room-preview-v1", "stamp": stamp}
            reference = None
            if result["reference_stamp"] is None:
                state["waiting"] = True
            else:
                survey = self._preview._survey
                state["cleared"] = sorted(
                    survey.translation.cleared.intersection(survey.keys)
                )
                # Sensor startup can yield blank or fully occluded frames.
                # Save the one inspection request for the first usable view.
                if self._resuming and result["regions"]:
                    request = _inspection_pose(survey.translation, frame)
                    if request is not None:
                        result["inspection_pose"] = request
                        if self._revisit:
                            self._plan = _Revisit(
                                survey, frame, self._last_pose, sequence, request
                            )
                    self._resuming = False
                elif self._plan is not None:
                    request = self._plan.advance(sequence, frame, result["regions"])
                    if request is None:
                        self._plan = None
                    else:
                        result["inspection_pose"] = request
                if self._revisit:
                    if result["regions"]:
                        self._last_pose = np.array(
                            frame["world_from_camera"], dtype=float, copy=True
                        )
                    if self._last_pose is not None:
                        state["last_pose"] = self._last_pose.tolist()
                state["anchors"] = _anchors(self._preview)
                state["surfaces"] = {
                    str(k): {**v, "stamp": _stamp(v["stamp"])}
                    for k, v in self._preview._measurements.items()
                }
                if self._keep_history:
                    state["history"] = _sightings(
                        self._history[0], result["regions"], stamp, state["surfaces"]
                    )
            if needs_reference and result["reference_stamp"] is not None:
                reference = {
                    k: frame[k]
                    for k in (
                        "stamp",
                        "depth",
                        "rgb",
                        "intrinsics",
                        "world_from_camera",
                    )
                }
            self._store.save(state, reference=reference)
            if self._keep_history:
                cleared = self._preview.cleared_ids()
            with self._publication:
                self._stamp = stamp
                self._anchor = self._store._anchor
                if "history" in state:
                    self._history = state["history"], state["surfaces"]
                    self._cleared = cleared
                    self._published = True
        except BaseException:
            # Do not continue a stream whose memory advanced beyond disk.
            self._failed = True
            raise
        return result
