"""Test route verification under bounded translation and incomplete depth."""
import json
import numpy as np

from .partial_scan import scenarios
from .rescan import RegistrationConflict, integrate, request_patch


def neighborhood(mask, radius, *, require_all):
    """Outside the image is unobserved. Never wrap at room boundaries."""
    if mask.ndim != 2 or mask.dtype != bool or not mask.size:
        raise ValueError("Expected a nonempty boolean observation grid.")
    if type(radius) is not int or not 0 <= radius < min(mask.shape):
        raise ValueError("Registration radius must be a nonnegative cell count smaller than the grid.")
    if radius == 0:
        return mask.copy()
    size = 2 * radius + 1
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(mask, radius), (size, size))
    return (windows.all if require_all else windows.any)(axis=(-2, -1))


def add_view(free, blocked, route, seen_free, seen_blocked, radius):
    """Only fuse labels supported by every admissible registration of this view."""
    if any(m.shape != free.shape or m.dtype != bool for m in
           (free, blocked, route, seen_free, seen_blocked)):
        raise ValueError("Incompatible route or measurement grids.")
    if np.any(seen_free & seen_blocked):
        raise ValueError("Contradictory depth labels.")
    # Check existing evidence too. A contradictory later view requires review.
    return integrate(free, blocked, route,
                     neighborhood(seen_free, radius, require_all=True),
                     neighborhood(seen_blocked, radius, require_all=True))


def shift(mask, dy, dx):
    """Synthetic sensor offset in cells. Zeros are missing returns."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    if abs(dy) < h and abs(dx) < w:
        out[max(dy, 0):min(h, h+dy), max(dx, 0):min(w, w+dx)] = (
            mask[max(-dy, 0):min(h, h-dy), max(-dx, 0):min(w, w-dx)])
    return out


def experiment(seed=42):
    rows = []
    for xs, ys, truth, hidden, blocked, free, paths, obstruction, floor in scenarios(include_reference_floor=True):
        # Identical offsets and dropout for each pair of hidden rooms.
        rng = np.random.default_rng(seed)
        views = []
        for i in range(12):
            dy, dx = (int(v) for v in rng.integers(-1, 2, size=2))
            returns = rng.random(truth.shape) >= .05
            views.append((dy, dx, returns))
        for mode in ("one_view", "repeated", "persistent_gap", "ignore_drift"):
            accepted = collisions = conflicts = 0
            counts = []
            for route, hit in paths:
                clear, walls = free, blocked
                count = 0
                original = request_patch(route, free, blocked)
                if original.any():
                    columns = np.flatnonzero(original.any(axis=0))
                    gap = columns[len(columns)//2]
                for dy, dx, returns in views[:1 if mode == "one_view" else 12]:
                    patch = request_patch(route, clear, walls)
                    if not patch.any():
                        break
                    count += 1
                    # Request a margin for both the possible shift and the
                    # neighboring evidence needed to certify a boundary cell.
                    visible = neighborhood(patch, 2, require_all=False) & returns
                    if mode == "persistent_gap":
                        visible[:, gap] = False
                    measured_free = shift(visible & floor & ~truth, dy, dx)
                    measured_blocked = shift(visible & truth, dy, dx)
                    try:
                        clear, walls = add_view(clear, walls, route, measured_free,
                                                measured_blocked, 0 if mode == "ignore_drift" else 1)
                    except RegistrationConflict:
                        conflicts += 1
                        break
                if count:
                    counts.append(count)
                if clear[route].all() and not (route & walls).any():
                    accepted += 1
                    collisions += int(hit)
            rows.append(dict(missingPercent=round(float(hidden.mean())*100),
                             addedObstacle=obstruction, mode=mode, tested=len(paths),
                             accepted=accepted, collisions=collisions, conflicts=conflicts,
                             requested=len(counts), medianViews=float(np.median(counts)),
                             clearRejected=sum(not hit for _,hit in paths)-(accepted-collisions)))
    return rows


if __name__ == "__main__":
    print(json.dumps([dict(row, seed=seed) for seed in range(42, 47)
                      for row in experiment(seed)], indent=2))
