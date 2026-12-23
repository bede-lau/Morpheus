"""The two-dimensional morphology and distances used by the room planner."""
from collections import deque

import numpy as np


def close_floor(mask):
    """Close one-cell gaps with a 3×3 footprint and a zero-valued border."""
    expanded = np.lib.stride_tricks.sliding_window_view(np.pad(mask, 1), (3, 3)).any(axis=(-2, -1))
    return np.lib.stride_tricks.sliding_window_view(np.pad(expanded, 1), (3, 3)).all(axis=(-2, -1))


def label(mask, *, diagonal=False):
    """Label connected components in row-major order."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    height, width = mask.shape
    neighbours = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diagonal:
        neighbours.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)])
    count = 0
    for row, col in zip(*np.nonzero(mask)):
        if labels[row, col]:
            continue
        count += 1
        labels[row, col] = count
        remaining = deque([(row, col)])
        while remaining:
            y, x = remaining.popleft()
            for dy, dx in neighbours:
                i, j = y + dy, x + dx
                if 0 <= i < height and 0 <= j < width and mask[i, j] and not labels[i, j]:
                    labels[i, j] = count
                    remaining.append((i, j))
    return labels, count


def largest_label(labels, count):
    return int(np.argmax(np.bincount(labels.ravel())[1:])) + 1 if count else 0


def distance_transform_edt(mask, *, return_indices=False):
    """Exact Euclidean distance to a false cell, with nearest-cell indices on request."""
    height, width = mask.shape
    rows, cols = np.arange(height), np.arange(width)
    if mask.all():
        y, x = np.indices(mask.shape)
        distance = np.hypot(y + 1, x)
        return (distance, (np.full(mask.shape, -1), np.zeros(mask.shape, dtype=int))) if return_indices else distance
    # First find the closest background row within each column, then the
    # closest column. Equal distances prefer the first column, then first row.
    vertical = (rows[:, None, None] - rows[None, :, None]) ** 2 + np.where(mask, np.inf, 0)
    nearest_row = vertical.argmin(axis=1)
    vertical_cost = np.take_along_axis(vertical, nearest_row[:, None, :], axis=1)[:, 0, :]
    horizontal = (cols[:, None] - cols[None, :]) ** 2 + vertical_cost[:, None, :]
    nearest_col = horizontal.argmin(axis=2)
    distance = np.sqrt(np.take_along_axis(horizontal, nearest_col[:, :, None], axis=2)[:, :, 0])
    if return_indices:
        return distance, (nearest_row[rows[:, None], nearest_col], nearest_col)
    return distance
