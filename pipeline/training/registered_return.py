"""Tie translated preview surfaces to existing, independently observed room IDs.

Only the last primary view of an explicit registered sweep may supply evidence.
There is no permanent association between the two ID namespaces.
"""

from collections import Counter

import numpy as np

from .angle_survey import _Capture
from .preview_memory import PersistentPreview
from .relocated_surfaces import _complete, _shift
from .revisit_geometry import _same
from .room_reprojection import N


def _project(view, xyz):
    q = (xyz - view.origin) @ view.rotation @ view.k.T
    z = q[:, 2]
    x, y = np.rint(q[:, :2] / np.maximum(z[:, None], 0.01)).astype(int).T
    h, w = view.depth.shape
    valid = (z > 0.01) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    return x, y, valid & (np.abs(view.depth[y, x] - z) < 0.003)


def _candidate_indices(base, records, patches, wanted):
    """Cull unrelated reference regions without resolving competing IDs."""
    if wanted is None or len(wanted) >= len(records):
        # A full inventory request has nothing useful to prune.
        return range(len(records))
    if not wanted:
        return ()
    indices = [
        j
        for j, old in enumerate(records)
        if old["position"] is not None and old["id"] in patches
    ]
    if not indices:
        return ()
    positions = np.asarray([records[j]["position"] for j in indices], dtype=float)
    x, y, _ = _project(base.view, positions)
    h, w = base.labels.shape
    # The final check projects each individual anchor as before. Include
    # neighbours so rounding at half a pixel cannot drop a competing owner.
    offsets = np.array([-1, 0, 1])
    xs = (x[:, None, None] + offsets).clip(0, w - 1)
    ys = (y[:, None, None] + offsets[:, None]).clip(0, h - 1)
    labels = base.labels[ys, xs]
    nearby = (
        labels == next(iter(wanted))
        if len(wanted) == 1
        else np.isin(labels, list(wanted))
    )
    return (indices[i] for i in np.flatnonzero(nearby.any(axis=(1, 2))))


def _originals(base, records, patches, *, wanted=None):
    """Project the native database's stored RGB-D landmarks to the reference."""
    result = {}
    for j in _candidate_indices(base, records, patches, wanted):
        old = records[j]
        blob = patches.get(old["id"])
        if blob is None or old["position"] is None:
            continue
        data = np.frombuffer(blob, dtype="<f4").reshape(N, 6)
        data = data[data[:, 3] >= 0]
        if len(data) < 0.6 * N or not np.isfinite(data).all():
            continue
        x, y, ok = _project(base.view, np.asarray([old["position"]]))
        ref = int(base.labels[y[0], x[0]])
        if ref < 0 or not ok[0] or (wanted is not None and ref not in wanted):
            continue
        x, y, ok = _project(base.view, data[:, :3])
        labels = base.labels[y, x]
        match = (
            ok & (labels == ref) & (np.abs(base.rgb[y, x] - data[:, 3:]).max(1) <= 18)
        )
        if match.sum() >= 0.60 * len(data) and not np.any(
            ok & (labels >= 0) & (labels != ref)
        ):
            result[j] = ref
    count = Counter(result.values())
    return {v: j for j, v in result.items() if count[v] == 1}


def _translated(before, current, old, now):
    """Only real camera pairs, never inferred names or cached sizes."""
    if (
        old["stamp"] >= now["stamp"]
        or old["reference_stamp"] != now["reference_stamp"]
        or np.linalg.norm(before.view.origin - current.view.origin) < 0.001
    ):
        return {}
    previous = {
        r["preview_id"]: r
        for r in _complete(old["regions"])
        if r["preview_id"] is not None
    }
    forward = before.matches(current)
    back = current.matches(before)
    by_box = {tuple(r["box"]): r for r in _complete(now["regions"])}
    result = {}
    for j, i in back.items():
        row = by_box.get(tuple(current.rows[j]["box"]))
        if row is None or forward.get(i) != j or not _same(row, current.rows[j]):
            continue
        key = row["preview_id"]
        earlier = previous.get(key)
        if earlier is None or not _same(earlier, before.rows[i]):
            continue
        a, b = _shift(earlier), _shift(row)
        if (
            a is None
            or b is None
            or np.linalg.norm(a - b) > 0.01
            or np.linalg.norm(b[:2]) < 0.03
        ):
            continue
        if earlier.get("rechecked_translation") and row.get("rechecked_translation"):
            continue
        result[j] = (key, b)
    return result


def _native(native, detail, moves):
    left, right = {}, {}
    forward = native.matches(detail, overlaps=left)
    back = detail.matches(native, overlaps=right)
    pairs = {}
    counts = Counter(tuple(row["box"]) for row in native.rows)
    for i, j in forward.items():
        if j not in moves or back.get(j) != i or i not in left or j not in right:
            continue
        row = native.rows[i]
        if counts[tuple(row["box"])] != 1:
            continue
        x, y, valid = _project(detail.view, np.asarray([row["position"]]))
        if not valid[0] or detail.labels[y[0], x[0]] != j:
            continue
        x, y, valid = _project(native.view, np.asarray([detail.rows[j]["position"]]))
        if valid[0] and native.labels[y[0], x[0]] == i:
            pairs[tuple(row["box"])] = moves[j]
    return pairs


class RegisteredReturn:
    """One-shot evidence for a single room transaction after two translated reads."""

    def __init__(self, checkpoint, room, first_stamp):
        stored = PersistentPreview(checkpoint, room)
        self.room = room
        self.base = None
        self.surfaces = {}
        self.cleared = {}
        self.pairs = {}
        survey = stored._preview._survey
        if survey is None or stored._stamp >= first_stamp:
            return
        self.base = survey.base
        self.reference = stored._preview._reference
        self.cleared = {
            survey.keys[i]: i for i in survey.translation.cleared if i in survey.keys
        }

    def observe(self, pairs, prior, report):
        self.pairs = {}
        self.surfaces = {}
        native, detail = pairs[-1]
        earlier = pairs[-2][1]
        self.stamp = detail["stamp"]
        self.previous = earlier["stamp"]
        if (
            self.base is None
            or not self.cleared
            or any(
                r["stamp"] != f["stamp"] or r["reference_stamp"] != self.reference
                for r, f in ((prior, earlier), (report, detail))
            )
        ):
            return
        before, current = _Capture(earlier), _Capture(detail)
        moves = _translated(before, current, prior, report)
        if moves:
            camera = _Capture(native)
            self.pairs = _native(camera, current, moves)
            self.surfaces = {
                tuple(row["box"]): row
                for row in camera.rows
                if tuple(row["box"]) in self.pairs
            }

    def vote(self, supports, records, patches, scores):
        if (
            not self.pairs
            or supports._similarities is None
            or supports.relocation is None
        ):
            return
        wanted = {self.cleared[k] for k, _ in self.pairs.values() if k in self.cleared}
        originals = _originals(self.base, records, patches, wanted=wanted)
        boxes = Counter(tuple(r["box"]) for r in supports.detections)
        for i, row in enumerate(supports.detections):
            box = tuple(row["box"])
            if (
                box not in self.pairs
                or boxes[box] != 1
                or row.get("partial")
                or row.get("surface_reused")
                or row.get("position") is None
                or row.get("mask") is None
                or "support_signature" not in row
            ):
                continue
            patch = self.surfaces.get(box)
            if (
                patch is None
                or not np.array_equal(patch["mask"], row["mask"])
                or not np.allclose(
                    patch["position"], row["position"], atol=1e-6, rtol=0
                )
            ):
                continue
            key, shift = self.pairs[box]
            j = originals.get(self.cleared.get(key))
            if j is None:
                continue
            old = records[j]
            if (
                old["last_seen"] != self.reference
                or old["status"] == "visible"
                or old["name"]
                or old["dimensions"]
                or np.linalg.norm(np.subtract(row["position"], old["position"]) - shift)
                > 0.025
                or supports._similarities[i, j] < 0.84
                or scores[i, j] == np.float32(0.80)
                or (i, old["id"]) in supports.relocation.blocked
                or i in supports.conflicts
            ):
                continue
            if np.count_nonzero(scores[i] >= 0.95) > int(
                scores[i, j] >= 0.95
            ) or np.count_nonzero(scores[:, j] >= 0.95) > int(scores[i, j] >= 0.95):
                continue
            scores[i, j] = max(scores[i, j], 0.97)
            supports.registered.add((i, old["id"]))
