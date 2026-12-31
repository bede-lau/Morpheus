"""Independent, read-only checks on fixed objects in registered RGB-D views.

Use image proposals when there is no horizontal support to segment. Each match
must explain measured colour and depth across both views. A detector window can
contain the wall behind an object. A link may supply a measured surface point,
never a physical size, a verified name or evidence of a translated object.
"""

import numpy as np

from .room_inventory import _View
from .room_reprojection import SIDE, N, Reprojection

_LIMIT = 512


class _Regions:
    def __init__(self, frame, rows):
        self.rgb = frame["rgb"]
        self.view = _View(
            frame["depth"], frame["intrinsics"], frame["world_from_camera"]
        )
        h, w = self.view.depth.shape
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise ValueError("Expected registered RGB-D")
        self.source = []
        self.boxes = []
        clouds = []
        # Reuse the same sampling grid as the persistent visual memory.
        proposals = []
        for row in rows[:_LIMIT]:
            box = np.asarray(row["box"])
            if (
                box.shape != (4,)
                or box.dtype.kind not in "iu"
                or not 0 <= box[0] < box[2] <= w
                or not 0 <= box[1] < box[3] <= h
            ):
                raise ValueError("Invalid detector box")
            proposals.append(dict(row, mask=row.get("mask")))
        sampler = Reprojection(self.rgb, self.view, proposals)
        for i, row in enumerate(proposals):
            if row["mask"] is not None or row.get("identity_disputed"):
                continue
            data = sampler.capture(i)
            if data is None:
                continue
            cloud = np.frombuffer(data, dtype="<f4").reshape(N, 6)
            # Blank regions give no independent appearance evidence.
            if cloud[cloud[:, 3] >= 0, 3:].std(axis=0).mean() < 5:
                continue
            self.source.append(i)
            self.boxes.append(row["box"])
            clouds.append(cloud)
        self.boxes = np.asarray(self.boxes, dtype=np.int64)
        self.cloud = np.asarray(clouds)

    def project(self, other):
        view = other.view
        q = (self.cloud[:, :, :3] - view.origin) @ view.rotation @ view.k.T
        z = q[:, :, 2]
        xy = q[:, :, :2] / np.maximum(z[:, :, None], 0.01)
        h, w = view.depth.shape
        valid = (
            (self.cloud[:, :, 3] >= 0)
            & (z > 0.01)
            & (xy >= 0).all(2)
            & (xy <= [w - 1, h - 1]).all(2)
        )
        x, y = (
            np.rint(np.where(valid[:, :, None], xy, 0)).astype(int).transpose(2, 0, 1)
        )
        measured = view.depth[y, x]
        residual = measured - z
        colour_error = np.abs(self.cloud[:, :, 3:] - other.rgb[y, x]).mean(2)
        surface = valid & (measured > 0) & (np.abs(residual) < 0.012 + 0.012 * z)
        agree = surface & (colour_error < 24)
        # Reject an unchanged border around a replaced centre and rays through
        # the earlier object that now expose distant background.
        middle = agree.reshape(-1, SIDE, SIDE)[:, 3:9, 3:9].sum((1, 2))
        cleared = (valid & np.isfinite(residual) & (residual > 0.05)).sum(1)
        # A matching background must not outvote a new foreground. Count
        # missing or occluded rays against the full grid in both directions.
        ok = (middle > 18) & (agree.sum(1) >= 2 * N // 3) & (cleared <= N * 0.20)

        lo = np.where(valid[:, :, None], xy, np.inf).min(1)
        hi = np.where(valid[:, :, None], xy, -np.inf).max(1)
        half_step = (hi - lo) / (2 * (SIDE - 1))
        lo -= half_step
        hi += half_step
        boxes = other.boxes
        overlap = np.maximum(
            0,
            np.minimum(hi[:, None], boxes[None, :, 2:])
            - np.maximum(lo[:, None], boxes[None, :, :2]),
        ).prod(2)
        area = np.maximum(0, hi - lo).prod(1)
        target = (boxes[:, 2:] - boxes[:, :2]).prod(1)
        iou = overlap / np.maximum(1, area[:, None] + target - overlap)
        return iou, ok, agree, xy


class RegionSurvey:
    """Compare against a frozen reference, independent of the current IDs."""

    def __init__(self, report, frame):
        self.stamp = frame["stamp"]
        if not np.isfinite(self.stamp) or self.stamp != report["stamp"]:
            raise ValueError("Expected matching reference timestamp")
        rows = report["detections"]
        if len(rows) > _LIMIT:
            raise ValueError("Too many regions for unambiguous matching")
        self.base = _Regions(
            {
                k: v.copy()
                for k, v in frame.items()
                if k in ("rgb", "depth", "world_from_camera", "intrinsics")
            },
            rows,
        )
        self.keys = {
            i: rows[j]["id"]
            for i, j in enumerate(self.base.source)
            if rows[j]["id"] is not None
        }
        if len(set(self.keys.values())) != len(self.keys):
            raise ValueError("Duplicate reference identity")

    def observe(self, report, frame):
        stamp = frame["stamp"]
        if not np.isfinite(stamp) or stamp <= self.stamp or stamp != report["stamp"]:
            raise ValueError("Expected increasing matching timestamps")
        rows = report["detections"]
        if len(rows) > _LIMIT:
            raise ValueError("Too many regions for unambiguous matching")
        current = _Regions(frame, rows)
        out = [
            {
                "id": None,
                "box": list(map(int, row["box"])),
                "partial": True,
                "position": None,
                "visible_span": None,
            }
            for row in rows
        ]
        if self.keys and current.source:
            self._match(current, out)
        self.stamp = stamp
        return {
            "stamp": stamp,
            "mode": "registered_boxes",
            "detections": out,
            "objects": [
                {"id": r["id"], "name": None, "status": "visible", "partial": True}
                for r in out
                if r["id"] is not None
            ],
        }

    def _match(self, current, out):
        forward, eligible, base_agree, forward_xy = self.base.project(current)
        reverse, valid, agree, xy = current.project(self.base)
        scores = np.sqrt(forward * reverse.T)
        best = scores.argmax(1)
        back = scores.argmax(0)
        for i, key in self.keys.items():
            j = best[i]
            score = scores[i, j]
            if (
                not eligible[i]
                or not valid[j]
                or back[j] != i
                or score < 0.52
                or (scores[i] >= score - 0.12).sum() != 1
                or (scores[:, j] >= score - 0.12).sum() != 1
            ):
                continue
            target = current.boxes[j]
            back_inside = (
                base_agree[i]
                & (forward_xy[i] >= target[:2]).all(1)
                & (forward_xy[i] < target[2:]).all(1)
            )
            if back_inside.sum() < N * 0.30:
                continue
            box = self.base.boxes[i]
            supported = agree[j] & (xy[j] >= box[:2]).all(1) & (xy[j] < box[2:]).all(1)
            points = current.cloud[j, supported, :3]
            if len(points) < N * 0.30:
                continue
            median = np.median(points, axis=0)
            anchor = points[np.argmin(np.linalg.norm(points - median, axis=1))]
            out[current.source[j]].update(
                id=key,
                position=anchor.tolist(),
                shared_samples=len(points),
                projection_iou=float(score),
            )
