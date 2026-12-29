"""Bounded visual feature reuse for noisy, stationary RGB-D surveys."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class _Surface:
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray | None
    fingerprint: tuple
    embedding: np.ndarray
    identity: int
    ready: bool


def _region(rgb, view, row):
    x, y, u, v = row["box"]
    if row["partial"] or min(u - x, v - y) < 12 or max(u - x, v - y) > 96:
        return None
    z = view.depth[y:v, x:u]
    if (
        z.dtype not in (np.float32, np.float64)
        or not np.isfinite(z).all()
        or z.min() <= 0
    ):
        return None
    return rgb[y:v, x:u], z


def _same(old, crop, z, mask):
    if (mask is None) != (old.mask is None):
        return False
    if mask is not None and not np.array_equal(mask, old.mask):
        return False
    return (
        old.depth.dtype == z.dtype
        and cv2.norm(old.rgb, crop, cv2.NORM_INF) <= 6
        and cv2.norm(old.depth, z, cv2.NORM_INF) <= 0.003
    )


class StableSurfaces:
    """Use only a recent full read, never a chain of approximate matches.

    Wait for two observations so a stationary scan still gets two independent
    votes. Check every RGB channel and every depth sample. The cached identity
    can only veto a link. Current texture must win the normal association.
    """

    def __init__(self):
        self.entries = {}
        self.camera = None
        self.round = 0

    def prepare(self, rgb, view, rows, recheck):
        if view is None:
            raise ValueError("Stable surfaces require registered RGB-D")
        camera = (
            rgb.shape,
            view.k.tobytes(),
            view.rotation.tobytes(),
            view.origin.tobytes(),
        )
        if self.camera != camera:
            self.entries.clear()
            self.camera = camera
        # Reject competing proposals, even with a perfect pixel match.
        if not self.entries or not rows:
            return {}
        features = np.stack([r["feature"] for r in rows])
        candidates = [
            i
            for i, row in enumerate(rows)
            if row["box"] in self.entries and self.entries[row["box"]].ready
        ]
        if not candidates:
            return {}
        similar = features[candidates] @ features.T >= 0.985
        reuse = {}
        for offset in np.flatnonzero(similar.sum(1) == 1):
            i = candidates[offset]
            row = rows[i]
            old = self.entries[row["box"]]
            # Spread periodic full reads across the inventory. Expiring
            # every region together stalls an otherwise quiet camera.
            if old.identity in recheck or self.round % 32 == old.identity % 32:
                continue
            region = _region(rgb, view, row)
            if region is None or not _same(old, *region, row["mask"]):
                continue
            row["embedding"] = old.embedding
            row["fingerprint"] = old.fingerprint
            row["surface_reused"] = True
            reuse[i] = old.identity
        return reuse

    @staticmethod
    def conflict(row, old, records, *, current=()):
        # Another item has already occupied the old footprint. A distant
        # same-category proposal needs independent texture evidence too.
        a, b = row["position"], old["position"]
        if a is None or b is None or math.dist(a, b) <= 0.10:
            return False
        if 2 * (row["feature"][:256] @ old["feature"][:256]) >= 0.80:
            return False
        # Simultaneous replacements leave no intervening missing frame.
        # Test the incoming observations before committing any assignments.
        # After a gap, simultaneous movement is plausible and a newly
        # occupied old slot alone cannot disprove an earlier identity.
        if old["status"] == "visible":
            return any(
                r["position"] is not None and math.dist(r["position"], b) <= 0.025
                for r in current
            )
        return any(
            r["status"] == "visible"
            and r["position"] is not None
            and math.dist(r["position"], b) <= 0.025
            for r in records
        )

    def remember(self, rgb, view, rows):
        self.round += 1
        entries = {}
        for row in rows:
            key = row["id"]
            box = row["box"]
            if key is None or len(entries) >= 512:
                continue
            old = self.entries.get(box)
            if row.get("surface_reused"):
                if old is not None and old.identity == key:
                    entries[box] = old
                continue
            region = _region(rgb, view, row)
            if region is None:
                continue
            crop, z = region
            if cv2.meanStdDev(crop)[1].mean() < 12:
                continue
            mask = row["mask"]
            ready = (
                old is not None and old.identity == key and _same(old, crop, z, mask)
            )
            entries[box] = _Surface(
                crop.copy(),
                z.copy(),
                None if mask is None else mask.copy(),
                row["fingerprint"],
                row["embedding"],
                key,
                ready,
            )
        self.entries = entries
