"""Offline crop proposals from contiguous display tracks, before naming or grading."""

from math import inf, isfinite

from .temporal_rgb import _iou


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _detection(track):
    if (
        not isinstance(track, dict)
        or type(track.get("id")) is not int
        or track["id"] < 0
    ):
        raise ValueError("Expected a nonnegative integer display ID")
    box = track.get("box")
    if not (
        isinstance(box, (tuple, list))
        and len(box) == 4
        and all(type(v) in (int, float) and 0 <= v < inf for v in box)
        and box[0] < box[2]
        and box[1] < box[3]
    ):
        raise ValueError("Expected a finite positive-area pixel box in xyxy order")
    pixels = list(map(float, box))
    area = _area(pixels)
    if not isfinite(area) or area <= 0:
        raise ValueError("Invalid pixel area")
    return track["id"], pixels


def _select(candidates, limit, min_gap, max_iou):
    selected = []
    while candidates and len(selected) < limit:
        # Pixel area estimates detail. Discount geometry already covered by any pick.
        winner = max(candidates, key=lambda c: _area(c[1]) * (1 - c[2]))
        frame, box, _ = winner
        selected.append({"frame": frame, "box": box})
        remaining = []
        for t, other, overlap in candidates:
            if abs(t - frame) < min_gap:
                continue
            overlap = max(overlap, _iou(box, other))
            if overlap <= max_iou:
                remaining.append((t, other, overlap))
        candidates = remaining
    return selected


def select_views(rows, *, limit=2, min_gap=4, max_iou=0.90):
    """Return at most `limit` views per uninterrupted ID, best detail first.

    Pass one ordered clip, including empty frames. Only tracks[].id and box
    are read. Frame indices are zero-based, stop exclusive. A missing ID
    ends its run even when the same number returns later. Output is stable
    under track reordering and ties favor earlier frames.

    This uses the entire run. Never backdate a decision to the selected frame.
    Box movement is a proxy for visual diversity, not proof of a pose change,
    sharp pixels or stable physical identity. Check image bounds when cropping.
    """
    if any(type(n) is not int or n < 1 for n in (limit, min_gap)):
        raise ValueError("limit and min_gap must be positive integers")
    if type(max_iou) not in (int, float) or not 0 <= max_iou < 1:
        raise ValueError("max_iou must be in [0, 1)")
    runs = []
    previous = {}
    for frame, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(
            row.get("tracks"), (list, tuple)
        ):
            raise TypeError("Each frame requires a tracks list")
        current = {}
        for track in row["tracks"]:
            ident, box = _detection(track)
            if ident in current:
                raise ValueError("Duplicate display ID in frame")
            if ident not in previous:
                current[ident] = []
                runs.append((frame, ident, current[ident]))
            else:
                current[ident] = previous[ident]
            current[ident].append((frame, box, 0.0))
        previous = current
    return [
        {
            "id": ident,
            "start": start,
            "stop": start + len(run),
            "views": _select(run, limit, min_gap, max_iou),
        }
        for start, ident, run in sorted(runs)
    ]
