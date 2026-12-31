"""Simulated RGB(D) room inventory. No class labels or simulator IDs required.

Use registered optical-axis depth in metres. K maps x-right, y-down, z-forward
camera points to pixel centres indexed from (0, 0). A rigid world_from_camera
maps each camera into the same room. A visible surface is not a solid model.
"""

import math
from functools import partial
from hashlib import blake2b

import cv2
import numpy as np

from .dense_rgb import _check_rgb, _describe_many, describe, detect_dense
from .room_memory import RoomMemory, _leaders


def _matrix(value, n):
    a = np.asarray(value)
    if a.shape != (n, n) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"Expected a finite {n} x {n} matrix")
    return a.astype(float, copy=False)


class _View:
    def __init__(self, depth, intrinsics, world_from_camera):
        self.depth = depth
        self.k = k = _matrix(intrinsics, 3)
        pose = _matrix(world_from_camera, 4)
        self.rotation = r = pose[:3, :3]
        self.origin = pose[:3, 3]
        if (
            k[0, 0] <= 0
            or k[1, 1] <= 0
            or k[1, 0] != 0
            or not np.allclose(k[2], (0, 0, 1))
        ):
            raise ValueError("Expected upper triangular camera intrinsics")
        if (
            not np.allclose(pose[3], (0, 0, 0, 1))
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("Expected a rigid world_from_camera transform")
        self.rays = r @ np.linalg.inv(k)

    def surface(self, box, mask):
        """Sample the observed patch, retaining an anchor on an actual ray."""
        left, top, right, bottom = box
        depth = self.depth[top:bottom, left:right]
        valid = np.isfinite(depth) & (depth > 0)
        if mask is not None:
            valid &= mask
        y, x = np.nonzero(valid)
        if len(x) < 5:
            return None, None
        # Cap the projection cost per large region. Even a hollow object
        # needs an anchor on the object, rather than its empty centre.
        stride = (len(x) + 1023) // 1024
        x, y = x[::stride], y[::stride]
        z = depth[y, x]
        pixels = np.stack((x + left, y + top, np.ones_like(x)))
        points = self.rays @ pixels * z + self.origin[:, None]
        delta = points - points.mean(1, keepdims=True)
        anchor = np.argmin(np.einsum("ij,ij->j", delta, delta))
        return tuple(points[:, anchor]), tuple(np.ptp(points, axis=1))

    def visibility(self, records, *, clearance_m=None):
        """Only free space beyond the old surface is evidence of removal."""
        known = [r for r in records if r["position"] is not None]
        uncertain = {r["id"] for r in records if r["position"] is None}
        if not known:
            return set(), set(), uncertain
        ids = np.array([r["id"] for r in known])
        xyz = np.array([r["position"] for r in known])
        camera = (xyz - self.origin) @ self.rotation
        uvz = camera @ self.k.T
        z = uvz[:, 2]
        uv = uvz[:, :2] / np.where(z > 0, z, 1)[:, None]
        h, w = self.depth.shape
        inside = (z > 0) & (uv >= 0).all(1) & (uv <= [w - 1, h - 1]).all(1)
        ids, z = ids[inside], z[inside]
        x, y = np.rint(uv[inside]).astype(int).T
        # Treat border views, holes, and an object still at the old depth
        # as inconclusive. A lone bad depth pixel cannot confirm an absence.
        valid = (x >= 2) & (x < w - 2) & (y >= 2) & (y < h - 2)
        uncertain.update(ids[~valid])
        x, y, z, ids = x[valid], y[valid], z[valid], ids[valid]
        offsets = np.arange(-2, 3)
        samples = self.depth[
            y[:, None, None] + offsets[:, None], x[:, None, None] + offsets
        ]
        usable = np.isfinite(samples) & (samples > 0)
        tolerance = np.maximum(0.025, z * 0.02)
        near = usable & (samples < (z - tolerance)[:, None, None])
        # A registered simulator can supply a tighter bound on the combined
        # depth and pose error. Leave the near-surface occlusion rule intact.
        clearance = tolerance if clearance_m is None else clearance_m
        far = usable & (samples > (z + clearance)[:, None, None])
        blocked = near.sum((1, 2)) >= 3
        clear = far.all((1, 2))
        uncertain.update(ids[~(clear | blocked)])
        return set(ids[clear]), set(ids[blocked]), uncertain


def _uncalibrated(records):
    return set(), set(), {r["id"] for r in records}


def _detection(rgb, proposal, view):
    box = np.asarray(proposal["box"])
    if box.shape != (4,) or box.dtype.kind not in "iu":
        raise ValueError("Expected integer pixel box")
    left, top, right, bottom = box = tuple(map(int, box))
    h, w = rgb.shape[:2]
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("Box lies outside the image or is empty")
    mask = proposal.get("mask")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != (bottom - top, right - left) or mask.dtype.kind not in "biu":
            raise ValueError("Expected a box-local binary mask")
        mask = mask.astype(bool, copy=False)
        if not mask.any():
            raise ValueError("Empty mask")
    feature = proposal.get("feature")
    if feature is None:
        feature = describe(rgb[top:bottom, left:right])
    clipped = left == 0 or top == 0 or right == w or bottom == h
    position, span = (None, None) if view is None else view.surface(box, mask)
    return {
        "box": box,
        "mask": mask,
        "feature": feature,
        "partial": clipped or proposal.get("partial", False),
        "position": position,
        "visible_span": span,
    }


def _uncovered(box, seeds):
    """Skip duplicate or contained proposals, allowing small edge overlaps."""
    x, y, u, v = box
    for a, b, c, d in seeds:
        overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
        if 10 * overlap >= min((u - x) * (v - y), (c - a) * (d - b)):
            return False
    return True


def _overlap_score(fragment, reference):
    """Match a textured fragment to a larger crop. Never infer hidden pixels."""
    h, w = fragment.shape[:2]
    rh, rw = reference.shape[:2]
    if (
        min(h, w) < 6
        or h * w < rh * rw * 0.18
        or h > rh + 2
        or w > rw + 2
        or np.std(fragment, axis=(0, 1)).mean() < 16
    ):
        return 0.0
    padded = cv2.copyMakeBorder(reference, 2, 2, 2, 2, cv2.BORDER_REPLICATE)
    result = cv2.matchTemplate(padded, fragment, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(result)
    if peak < 0.95:
        return 0.0
    difference = cv2.absdiff(fragment, padded[y : y + h, x : x + w])
    return peak if difference.mean() < 12 else 0.0


class _PartialViews:
    """A bounded in-session cache. Only complete views can become references."""

    def __init__(self):
        self.crops = {}

    def remember(self, rgb, detections):
        for d in detections:
            key = d["id"]
            if key is None or d["partial"]:
                continue
            self.crops.pop(key, None)
            x, y, u, v = d["box"]
            if d["position"] is None or max(u - x, v - y) > 128:
                continue
            if len(self.crops) >= 512:
                self.crops.pop(next(iter(self.crops)))
            self.crops[key] = rgb[y:v, x:u].copy()

    def compare(self, rgb, detections, records, scores):
        # Geometry limits the search. It is never enough on its own to assign an ID.
        if not self.crops:
            return
        for i, d in enumerate(detections):
            if not d["partial"] or d["position"] is None:
                continue
            x, y, u, v = d["box"]
            if max(u - x, v - y) > 130:
                continue
            for j, r in enumerate(records):
                prior = self.crops.get(r["id"])
                if prior is None or r["position"] is None or r["misses"]:
                    continue
                if math.dist(d["position"], r["position"]) > 0.12:
                    continue
                score = _overlap_score(rgb[y:v, x:u], prior)
                scores[i, j] = max(scores[i, j], score)


def _aligned_observations(rgb, detections, records, previous, shift, matched):
    """Re-read current pixels at the old scale after consensus camera translation.

    Detector boxes jitter on repeated views. The projected box must uniquely
    overlap a fresh detection, and its current appearance must independently
    win against the entire room. No pixels from old frames are copied.
    """
    used = set(matched.values())
    keys = [k for k in previous if k not in used]
    if not keys or len(keys) * len(detections) > 1_000_000:
        return {}
    projected = np.array([previous[k] for k in keys]) + np.tile(
        np.rint(shift).astype(int), 2
    )
    boxes = np.array([d["box"] for d in detections])
    hi = np.minimum(projected[:, None, 2:], boxes[None, :, 2:])
    lo = np.maximum(projected[:, None, :2], boxes[None, :, :2])
    inter = np.maximum(hi - lo, 0).prod(axis=2)
    area = (projected[:, 2:] - projected[:, :2]).prod(axis=1)
    other = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    iou = inter / (area[:, None] + other[None, :] - inter)
    h, w = rgb.shape[:2]
    pairs = []
    crops = []
    for j, i in zip(*np.nonzero(iou >= 0.65), strict=True):
        if i in matched or detections[i]["partial"]:
            continue
        if (iou[j] > 0.45).sum() != 1 or (iou[:, i] > 0.45).sum() != 1:
            continue
        x, y, u, v = projected[j]
        if x < 0 or y < 0 or u > w or v > h:
            continue
        pairs.append((i, keys[j], iou[j, i]))
        crops.append(rgb[y:v, x:u])
    if not pairs:
        return {}
    features = _describe_many(crops)
    anchors = np.stack([r["feature"] for r in records])
    if features.shape[1] != anchors.shape[1]:
        return {}
    scores = features @ anchors.T
    order, best, clear = _leaders(scores)
    recovered = {}
    for j, (i, key, overlap) in enumerate(pairs):
        if best[j] < 0.97 or not clear[j] or records[order[j]]["id"] != key:
            continue
        # Even one or two pixels of box jitter can decorrelate fine texture.
        # Only relax the second crop check for an effectively exact reread.
        if float(detections[i]["feature"] @ features[j]) >= 0.75 or (
            best[j] >= 0.9999 and overlap >= 0.85
        ):
            recovered[i] = key
    return recovered


def _encode_views(rgb, detections, encoder, previous):
    """Store two unit vectors in one normalised SQLite feature blob."""
    # Reuse image features only. IDs still compete against the full gallery.
    pending = []
    for d in detections:
        if d.get("surface_reused"):
            continue
        x, y, u, v = d["box"]
        crop = rgb[y:v, x:u]
        key = (crop.shape, blake2b(crop.tobytes(), digest_size=16).digest())
        d["fingerprint"] = key
        if key in previous:
            d["embedding"] = previous[key]
        else:
            pending.append(d)
    for start in range(0, len(pending), 24):
        group = pending[start : start + 24]
        crops = [rgb[y:v, x:u] for x, y, u, v in (d["box"] for d in group)]
        for d, vector in zip(group, encoder(crops), strict=True):
            vector = np.asarray(vector, dtype=np.float32)
            if vector.shape != (768,) or not abs(float(vector @ vector) - 1) < 0.002:
                raise ValueError("Expected a unit SigLIP 2 B/16 crop vector")
            d["embedding"] = vector.copy()
            d["embedding"].flags.writeable = False
    for d in detections:
        d["feature"] = np.concatenate([d["feature"], d["embedding"]]) * np.float32(
            2**-0.5
        )
    return {d["fingerprint"]: d["embedding"] for d in detections[:512]}


def _visual_scores(detections, records, scores):
    """Keep texture as the primary cue. Rescue isolated reciprocal visual matches.

    Full-crop similarity may cover a modest viewpoint change. It cannot on
    its own distinguish two products of the same class, a partial view,
    a trusted record, or a competing strong match in either direction.
    """
    now = np.stack([d["feature"] for d in detections])
    past = np.stack([r["feature"] for r in records])
    scores[:] = 2 * (now[:, :256] @ past[:, :256].T)
    visual = 2 * (now[:, 256:] @ past[:, 256:].T)
    columns, best, clear = _leaders(visual)
    rows, _, exclusive = _leaders(visual.T)
    # After a gap, visually indistinguishable packages may have traded
    # places. Weak texture in the same slot cannot settle that ambiguity.
    ambiguous = (visual > best[:, None] - 0.035).sum(1) > 1
    for i in np.flatnonzero((best >= 0.95) & ambiguous):
        for j in np.flatnonzero((scores[i] >= 0.90) & (scores[i] < 0.95)):
            if records[j].get("status", "visible") != "visible":
                scores[i, j] = 0.80
    for i in np.flatnonzero(clear & (best >= 0.95)):
        j = columns[i]
        # A similar texture in the old location can belong to a replacement.
        # A strong opposing visual link can veto that match, never award
        # the competing ID by itself. Leave the item in the disputed band.
        if rows[j] == i and exclusive[j] and not detections[i]["partial"]:
            conflict = (scores[i] >= 0.90) & (visual[i] < best[i] - 0.035)
            scores[i, conflict] = 0.80
        if (
            rows[j] != i
            or not exclusive[j]
            or detections[i]["partial"]
            or records[j]["name"]
            or records[j]["dimensions"]
            or scores[i, j] < 0.55
            or scores[i, j] >= 0.95
        ):
            continue
        # Both texture and visual comparisons must exclude competitors.
        if (np.delete(scores[i], j) >= 0.80).any() or (
            np.delete(scores[:, j], i) >= 0.80
        ).any():
            continue
        if (np.delete(visual[i], j) > best[i] - 0.035).any() or (
            np.delete(visual[:, j], i) > best[i] - 0.035
        ).any():
            continue
        scores[i, j] = best[i]


class RoomInventory:
    """One camera stream sharing a persistent room/descriptor revision.

    Position is a sampled visible point near the surface centroid in room
    coordinates. visible_span is the observed XYZ point spread in metres,
    never substituted for trusted physical dimensions. Without calibration
    and valid depth, recognition runs without inferring metric geometry.
    """

    def __init__(
        self,
        path,
        room_id,
        *,
        visual_encoder=None,
        reproject=False,
        multiview=False,
        measure=False,
        steady=False,
        clearance_m=None,
        check_height=False,
        match_height=False,
    ):
        self._check_height = check_height or match_height
        self._match_height = match_height
        if clearance_m is not None and (
            isinstance(clearance_m, bool)
            or not isinstance(clearance_m, (int, float))
            or not math.isfinite(clearance_m)
            or clearance_m <= 0
        ):
            raise ValueError("Clearance must be a finite positive distance in metres")
        self._clearance_m = clearance_m
        self._stable = None
        if steady:
            if visual_encoder is None:
                raise ValueError("Stable surfaces require a visual encoder")
            from .stable_surfaces import StableSurfaces

            self._stable = StableSurfaces()
        if measure and not reproject:
            raise ValueError("Surface measurement requires registered reprojection")
        self._measure = measure
        if multiview and visual_encoder is None:
            raise ValueError("Multi-view history requires a visual encoder")
        self._multiview = multiview
        self._reproject = reproject
        self._encoder = visual_encoder
        self._previous = {}
        self._memory = RoomMemory(path, room_id)
        self._partial = _PartialViews()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._memory.close()
        self._partial.crops.clear()
        self._previous.clear()
        if self._stable is not None:
            self._stable.entries.clear()

    def snapshot(self):
        return self._memory.snapshot(measure=self._measure)

    def edit(self, object_id, *, name=None, dimensions=None):
        """Attach trusted metadata to a room-local ID, independently of detections."""
        self._memory.edit(object_id, name=name, dimensions=dimensions)

    def ingest(
        self,
        rgb,
        *,
        stamp,
        depth=None,
        intrinsics=None,
        world_from_camera=None,
        proposals=None,
        recheck=(),
        expand_depth=False,
        support_levels=False,
        relocate=False,
        _survey_patches=None,
        _inspection_detail=None,
        _registered_return=None,
        _cell_landmarks=False,
        _stationary_revisit=False,
        _measurement_only=False,
    ):
        """Return detections in input order, with id=None for abstentions.

        Optional proposals need a half-open xyxy box. They may supply a
        descriptor in this room's feature space, a local mask and a partial
        flag. Only measured metadata passed through edit() is trusted.
        """
        _check_rgb(rgb)
        if depth is not None:
            depth = np.asarray(depth)
            if depth.shape != rgb.shape[:2] or depth.dtype.kind not in "iuf":
                raise ValueError("Expected a registered depth image")
        view = None
        if intrinsics is not None or world_from_camera is not None:
            view = _View(depth, intrinsics, world_from_camera)
            if depth is None:
                view = None
        if self._clearance_m is not None and view is None:
            raise ValueError(
                "Custom clearance requires registered depth and camera pose"
            )
        if proposals is None:
            if expand_depth:
                raise ValueError(
                    "Supply live boxes or an empty list for depth expansion"
                )
            custom_features = False
            proposals = detect_dense(rgb, depth=depth)
        else:
            proposals = list(proposals)
            custom_features = any("feature" in p for p in proposals)
        detections = [_detection(rgb, p, view) for p in proposals]
        supports = None
        patches = None
        if self._match_height and not relocate:
            raise ValueError("Height matching requires relocation")
        if relocate and not support_levels:
            raise ValueError("Relocation requires support levels")
        if support_levels:
            if not expand_depth or self._encoder is None or not self._reproject:
                raise ValueError(
                    "Support levels require depth expansion, visual memory and reprojection"
                )
            from . import room_supports

        if expand_depth:
            if view is None or custom_features:
                raise ValueError(
                    "Depth expansion requires registered RGB-D and raw boxes"
                )
            seeds = [d["box"] for d in detections]
            if support_levels:
                patches = room_supports.regions(rgb, view, separate_surfaces=relocate)
                if _survey_patches is not None:
                    # Same registered exposure only. Never cache masks on
                    # the inventory or pass labels into geometry tracking.
                    _survey_patches.extend(patches or ())
            extra = (
                patches
                if patches
                else detect_dense(rgb, depth=depth, require_plane=True)
            )
            if _inspection_detail is not None and patches:
                from .preview_detail import unsplit_patches

                extra = unsplit_patches(patches, depth.shape, _inspection_detail)
            # The multi-level detector checks measured area and support
            # around each patch. Thin objects still require a fresh read.
            detections.extend(
                _detection(rgb, p, view)
                for p in extra
                if not p["partial"]
                and (bool(patches) or min(p["mask"].shape) >= 12)
                and _uncovered(p["box"], seeds)
            )
            if patches:
                room_supports.attach(
                    rgb,
                    view,
                    detections,
                    patches,
                    relocate=relocate,
                    check_height=self._check_height,
                )
            # Without a measured patch a distant return still needs a veto.
            if patches or relocate:
                supports = room_supports.SupportMemory(
                    detections,
                    relocate=relocate,
                    check_height=self._check_height,
                    match_height=self._match_height,
                )
        if supports is not None:
            supports.registered_return = _registered_return
        reuse = (
            self._stable.prepare(rgb, view, detections, recheck)
            if self._stable is not None
            else {}
        )
        if self._encoder is not None:
            if custom_features:
                raise ValueError("Visual memory requires raw RGB proposals")
            updated = _encode_views(rgb, detections, self._encoder, self._previous)

        def compare(prior, scores):
            if self._encoder is not None:
                _visual_scores(detections, prior, scores)
            self._partial.compare(rgb, detections, prior, scores)

        reprojection = None
        if self._reproject:
            from .room_reprojection import Reprojection

            if view is None or custom_features:
                raise ValueError(
                    "Reprojection requires registered RGB-D and image-derived features"
                )
            reprojection = Reprojection(rgb, view, detections)
            reprojection.cell_landmarks = _cell_landmarks
            reprojection.stationary_revisit = _stationary_revisit
            reprojection.measurement_only = _measurement_only
            reprojection.confirm_stationary = (
                _stationary_revisit
                and _inspection_detail is not None
                and not _measurement_only
            )
        history = None
        if self._multiview:
            from .room_views import RoomViews

            history = RoomViews(detections)
        ids = self._memory.update(
            detections,
            view_history=history,
            supports=supports,
            reused=reuse,
            conflict=partial(self._stable.conflict, current=detections)
            if self._stable is not None
            else None,
            measure=self._measure,
            reprojection=reprojection,
            stamp=stamp,
            visibility=partial(view.visibility, clearance_m=self._clearance_m)
            if view is not None
            else _uncalibrated,
            compare_partial=compare,
            rgb_boxes=[d["box"] for d in detections] if view is None else None,
            reobserve=lambda *args: (
                _aligned_observations(rgb, detections, *args)
                if not custom_features and self._encoder is None
                else {}
            ),
        )
        for item, key in zip(detections, ids, strict=True):
            item["id"] = key
        if supports is not None and supports.registered:
            for i, key in supports.registered:
                if ids[i] == key:
                    detections[i]["registered_return"] = True
        self._partial.remember(rgb, detections)
        if self._stable is not None:
            self._stable.remember(rgb, view, detections)
        if self._encoder is not None:
            self._previous = updated
        return detections
