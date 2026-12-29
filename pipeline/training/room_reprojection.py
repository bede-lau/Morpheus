"""Sparse registered RGB-D evidence for revisiting a room from new angles.

A landmark is a small array of observed world points and RGB samples from
one complete detection. We do not infer hidden surfaces. The fixed grid
allows vectorised projection across a whole room on the CPU.
"""

from functools import lru_cache

import cv2
import numpy as np

from .swap_match import contrast_conflict

SIDE = 12
N = SIDE * SIDE
X, Y = np.meshgrid(np.arange(SIDE) + 0.5, np.arange(SIDE) + 0.5)


def _axis_cells(pixels, length):
    # Scale distances by 2*SIDE so ties are exact at fractional cell widths.
    scaled = (2 * pixels + 1) * SIDE
    index = scaled // (2 * length)
    return index, (scaled - (2 * index + 1) * length) ** 2


@lru_cache(maxsize=128)
def _grid_axis(length):
    return _axis_cells(np.arange(length), length)


def _pixel_cells(pixels, length):
    # Cache only small tables of grid coordinates, never observed pixels.
    if length > 1024:
        return _axis_cells(pixels, length)
    index, error = _grid_axis(length)
    return index[pixels], error[pixels]


class Reprojection:
    def __init__(self, rgb, view, detections):
        self.rgb = rgb
        self.view = view
        self.detections = detections
        self._bounds = {}

    def needs_refresh(self, i, key):
        """Retire a patch if the accepted match left its measured footprint."""
        d = self.detections[i]
        if d["position"] is None or d["partial"]:
            return False
        if key not in self._bounds:
            return True
        lo, hi = self._bounds[key]
        return bool((d["position"] < lo).any() or (d["position"] > hi).any())

    def capture(self, i):
        d = self.detections[i]
        if d["partial"] or d["position"] is None:
            return None
        x, y, u, v = d["box"]
        if min(u - x, v - y) < 10:
            return None
        px = x + (X.ravel() * (u - x) / SIDE).astype(int)
        py = y + (Y.ravel() * (v - y) / SIDE).astype(int)
        z = self.view.depth[py, px]
        valid = np.isfinite(z) & (z > 0)
        if d["mask"] is not None:
            valid &= d["mask"][py - y, px - x]
        if valid.sum() < N * 0.6:
            return None
        rays = np.column_stack((px, py, np.ones(N))) @ self.view.rays.T
        data = np.zeros((N, 6), dtype="<f4")
        data[valid, :3] = self.view.origin + rays[valid] * z[valid, None]
        data[valid, 3:] = self.rgb[py[valid], px[valid]]
        data[~valid, 3] = -1
        if not np.isfinite(data).all():
            raise ValueError("Landmark coordinates exceed storage range")
        return data.tobytes()

    def capture_cells(self, i):
        """Supplement a missing regular landmark for registered returns only."""
        if self.capture(i) is not None:
            return None
        return self.capture_cells_after_miss(i)

    def capture_cells_after_miss(self, i):
        """Use only after capture(i) returned None for this same exposure.

        A curved silhouette can cover most cells but miss their exact centres.
        Keep one measured foreground pixel per occupied cell. Never borrow
        from adjacent cells or substitute these samples for ordinary tracking.
        """
        d = self.detections[i]
        if d["partial"] or d["position"] is None or d["mask"] is None:
            return None
        x, y, u, v = d["box"]
        w, h = u - x, v - y
        if min(w, h) < SIDE:
            return None
        depth = self.view.depth[y:v, x:u]
        dy, dx = np.nonzero(d["mask"] & np.isfinite(depth) & (depth > 0))
        if len(dx) < N * 0.6:
            return None
        col, ex = _pixel_cells(dx, w)
        row, ey = _pixel_cells(dy, h)
        group = row * SIDE + col
        error = ex + ey
        # Minimise distance, then row-major pixel index, without sorting.
        best = np.full(N, np.iinfo(error.dtype).max, dtype=error.dtype)
        np.minimum.at(best, group, error)
        nearest = np.flatnonzero(error == best[group])
        first = np.full(N, len(dx))
        np.minimum.at(first, group[nearest], nearest)
        cells = np.flatnonzero(first < len(dx))
        if len(cells) < N * 0.6:
            return None
        selected = first[cells]
        px, py = dx[selected] + x, dy[selected] + y
        rays = np.column_stack((px, py, np.ones(len(cells)))) @ self.view.rays.T
        data = np.zeros((N, 6), dtype="<f4")
        data[:, 3] = -1
        data[cells, :3] = self.view.origin + rays * self.view.depth[py, px, None]
        data[cells, 3:] = self.rgb[py, px]
        if not np.isfinite(data).all():
            raise ValueError("Landmark coordinates exceed storage range")
        return data.tobytes()

    def compare(self, records, scores, patches):
        ids = [
            j
            for j, r in enumerate(records)
            if r["id"] in patches and r["position"] is not None
        ]
        if not ids:
            return
        clouds = np.stack(
            [
                np.frombuffer(patches[records[j]["id"]], dtype="<f4").reshape(N, 6)
                for j in ids
            ]
        )
        if not np.isfinite(clouds).all():
            raise ValueError("Nonfinite landmark")
        sampled = clouds[:, :, 3] >= 0
        if (sampled.sum(1) < N * 0.6).any():
            raise ValueError("Invalid landmark sampling mask")
        low = np.where(sampled[:, :, None], clouds[:, :, :3], np.inf).min(1) - 0.02
        high = np.where(sampled[:, :, None], clouds[:, :, :3], -np.inf).max(1) + 0.02
        self._bounds = {records[j]["id"]: (low[t], high[t]) for t, j in enumerate(ids)}
        # A prior match can move while the projection option is disabled.
        # In that case even a perfect reading of the old spot is stale.
        positions = np.array([records[j]["position"] for j in ids])
        attached = ((positions >= low) & (positions <= high)).all(1)
        sampled &= attached[:, None]
        # Preserve exact appearance ties even when the old positions differ.
        # Two indistinguishable instances may have traded places.
        tied = scores >= 0.995
        ambiguous = (tied.sum(1) > 1)[:, None] | (tied.sum(0) > 1)[None, :]
        before = scores[ambiguous].copy()
        self._adjust(records, scores, ids, clouds, sampled)
        scores[ambiguous] = before
        # Test the final proposal after every possible visual rescue. Avoid
        # treating a partial sample or an ongoing track as a replacement.
        if "embedding" in self.detections[0]:
            for slot in np.flatnonzero(sampled.all(1)):
                j = ids[slot]
                if records[j]["status"] == "visible":
                    continue
                for i in np.flatnonzero(scores[:, j] >= 0.90):
                    d = self.detections[i]
                    if d["partial"] or d["mask"] is not None:
                        continue
                    x, y, u, v = d["box"]
                    if contrast_conflict(clouds[slot, :, 3:], self.rgb[y:v, x:u]):
                        scores[i, j] = 0.80

    def _adjust(self, records, scores, ids, clouds, sampled):
        view = self.view
        xyz = (clouds[:, :, :3] - view.origin) @ view.rotation
        proj = xyz @ view.k.T
        z = proj[:, :, 2]
        xy = proj[:, :, :2] / np.where(z > 0.01, z, 1)[:, :, None]
        h, w = self.rgb.shape[:2]
        valid = sampled & (z > 0.01) & (xy >= 0).all(2) & (xy <= [w - 1, h - 1]).all(2)
        near = np.where(valid[:, :, None], xy, 0).astype(np.float32)
        pixels = np.concatenate(
            [
                cv2.remap(self.rgb, near[start : start + 1024], None, cv2.INTER_LINEAR)
                for start in range(0, len(near), 1024)
            ]
        )
        xx, yy = np.rint(near).astype(int).transpose(2, 0, 1)
        measured = view.depth[yy, xx]
        visible = valid & (np.abs(measured - z) < np.maximum(0.025, 0.025 * z))
        diff = np.abs(clouds[:, :, 3:] - pixels).mean(2)
        support = visible & (diff < 22)
        count = visible.sum(1)
        # Require agreement over most of a textured object, including
        # the centre. A small visible edge or unchanged background is weak.
        central = support.reshape(-1, SIDE, SIDE)[:, 3:9, 3:9].sum((1, 2))
        # If the previous surface remains visible in this same exposure,
        # a similar product in a disjoint box cannot claim its identity.
        # A changed or occluded surface leaves the movement test untouched.
        boxes = np.array([d["box"] for d in self.detections])
        # On a return, a strong appearance vote can still describe a
        # different package. Check the old footprint in the current camera.
        # Never use the aspect of a clipped or partially measured patch.
        for slot in np.flatnonzero(valid.all(1)):
            j = ids[slot]
            if records[j]["status"] == "visible":
                continue
            width, height = np.ptp(xy[slot], axis=0)
            if min(width, height) < 8:
                continue
            for i in np.flatnonzero(scores[:, j] >= 0.90):
                if self.detections[i]["partial"]:
                    continue
                w_box, h_box = boxes[i, 2:] - boxes[i, :2]
                ratio = (width * h_box) / (height * w_box)
                if ratio > 1.6 or ratio < 1 / 1.6:
                    scores[i, j] = 0.80
        stable = np.flatnonzero((support.sum(1) >= 0.55 * N) & (central >= 17))
        if len(stable):
            keys = np.array(ids)[stable]
            centres = (xy[stable] * support[stable, :, None]).sum(1) / support[
                stable
            ].sum(1)[:, None]
            lo = boxes[:, :2]
            hi = boxes[:, 2:]
            pad = (hi - lo) * 0.08
            outside = (
                (centres[None, :, :] < (lo - pad)[:, None])
                | (centres[None, :, :] > (hi + pad)[:, None])
            ).any(2)
            near_rows, slots = np.nonzero(outside & (scores[:, keys] >= 0.8))
            # The ambiguous band keeps this from enrolling a duplicate.
            scores[near_rows, keys[slots]] = 0.8
        # Real sensors have holes, noise and view-dependent highlights.
        # Allow sparser support only with an independent, distinctive
        # full-crop embedding and measured agreement in the central patch.
        if "embedding" in self.detections[0]:
            now = np.stack([d["embedding"] for d in self.detections])
            first = np.stack([records[j]["feature"][256:] for j in ids])
            similarity = (now @ first.T) * np.float32(2**0.5)
            for slot in np.flatnonzero(
                (count >= N * 0.30) & (support.sum(1) >= 0.58 * count) & (central >= 12)
            ):
                j = ids[slot]
                r = records[j]
                if r["misses"] or r["name"] or r["dimensions"]:
                    continue
                i = int(similarity[:, slot].argmax())
                d = self.detections[i]
                best = similarity[i, slot]
                if (
                    d["partial"]
                    or best < 0.88
                    or scores[i, j] < 0.25
                    or np.count_nonzero(similarity[i] >= best - 0.025) > 1
                    or np.count_nonzero(similarity[:, slot] >= best - 0.025) > 1
                    or np.count_nonzero(scores[i] >= 0.92) > int(scores[i, j] >= 0.92)
                    or np.count_nonzero(scores[:, j] >= 0.92)
                    > int(scores[i, j] >= 0.92)
                ):
                    continue
                pts = xy[slot, support[slot]]
                if np.mean(((pts >= boxes[i, :2]) & (pts < boxes[i, 2:])).all(1)) < 0.8:
                    continue
                # An unchanged strip across a replacement can agree on
                # area and colour while missing most of one dimension.
                extent = boxes[i, 2:] - boxes[i, :2]
                if (np.ptp(pts, axis=0) < extent * 0.60).any():
                    continue
                if clouds[slot, support[slot], 3:].std(0).mean() < 9:
                    continue
                scores[i, j] = max(scores[i, j], 0.965)
        ok = (count >= N * 0.65) & (support.sum(1) >= 0.83 * count) & (central >= 24)
        if not ok.any():
            return
        slots = np.flatnonzero(ok)
        lo = np.where(valid[slots, :, None], xy[slots], np.inf).min(1)
        hi = np.where(valid[slots, :, None], xy[slots], -np.inf).max(1)
        pad = (hi - lo) / (2 * (SIDE - 1))
        lo -= pad
        hi += pad
        overlap = np.maximum(
            0,
            np.minimum(hi[:, None], boxes[None, :, 2:])
            - np.maximum(lo[:, None], boxes[None, :, :2]),
        ).prod(2)
        area = (hi - lo).prod(1)[:, None]
        other = (boxes[:, 2:] - boxes[:, :2]).prod(1)
        iou = overlap / np.maximum(1, area + other - overlap)
        for a, slot in enumerate(slots):
            j = ids[slot]
            ref = clouds[slot, visible[slot], 3:]
            if ref.std(axis=0).mean() < 13:
                continue
            i = int(iou[a].argmax())
            if (
                iou[a, i] < 0.60
                or (iou[a] > 0.47).sum() != 1
                or (iou[:, i] > 0.47).sum() != 1
            ):
                continue
            # A repeated texture or a close second candidate in the same
            # view must still abstain. Never transfer trusted measurements.
            r = records[j]
            if (
                self.detections[i]["partial"]
                or r["misses"]
                or r["name"]
                or r["dimensions"]
            ):
                continue
            if scores[i, j] < 0.43 or np.count_nonzero(scores[i] >= 0.96) > int(
                scores[i, j] >= 0.96
            ):
                continue
            if np.count_nonzero(scores[:, j] >= 0.96) > int(scores[i, j] >= 0.96):
                continue
            old = ref - ref.mean(0)
            new = pixels[slot, visible[slot]].astype(np.float32)
            new -= new.mean(0)
            corr = float(
                (old * new).sum() / max(1, np.linalg.norm(old) * np.linalg.norm(new))
            )
            if corr < 0.90:
                continue
            scores[i, j] = max(scores[i, j], min(0.995, 0.92 + 0.075 * corr))
