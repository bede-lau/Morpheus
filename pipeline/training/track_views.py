"""Offline crop proposals from contiguous display tracks, before naming or grading."""

from math import ceil, floor, inf, isfinite

import cv2
from PIL import Image, ImageOps

from .temporal_rgb import _iou

WEAK_EVIDENCE = ("partial", "identity_disputed", "vocabulary_conflict")


def weak_evidence(track):
    return any(track.get(flag) for flag in WEAK_EVIDENCE)


def unique_tracks(tracks):
    """Withhold every occurrence of a repeated display ID, even a weak rival."""
    visible = {}
    duplicates = set()
    for track in tracks:
        key = track["id"]
        if key in visible:
            duplicates.add(key)
        else:
            visible[key] = track
    for key in duplicates:
        del visible[key]
    return visible


def provisional_category():
    return {
        "label_status": "provisional_category",
        "provisional": True,
        "validated": False,
    }


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _detection(track, *, allow_clipped=False):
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
        and all(
            type(v) in (int, float)
            and (-inf < v < inf if allow_clipped else 0 <= v < inf)
            for v in box
        )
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
        winner = max(candidates, key=lambda c: c[3] * (1 - c[2]))
        frame, box, _, _ = winner
        selected.append({"frame": frame, "box": box})
        remaining = []
        for t, other, overlap, detail in candidates:
            if abs(t - frame) < min_gap:
                continue
            overlap = max(overlap, _iou(box, other))
            if overlap <= max_iou:
                remaining.append((t, other, overlap, detail))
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
    return _select_runs(rows, limit, min_gap, max_iou)


def score_crop_quality(rgb, box):
    """Score native object pixels, not the padded context or resized pixels."""
    h, w = rgb.shape[:2]
    x, y, u, v = box
    area = _area(box)
    if not all(isfinite(b) for b in box) or not (u > x and v > y and isfinite(area)):
        raise ValueError("Expected a finite positive-area box")
    intersection = max(0, min(w, u) - max(0, x)) * max(0, min(h, v) - max(0, y))
    clip = 1 - intersection / area
    aspect = (u - x) / (v - y)
    sharpness = contrast = 0.0
    if intersection > 0:
        patch = rgb[
            max(0, floor(y)) : min(h, ceil(v)), max(0, floor(x)) : min(w, ceil(u))
        ]
        if min(patch.shape[:2]) >= 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            contrast = float(gray.std())
    return {
        "sharpness": sharpness,
        "contrast": contrast,
        "border_clip_ratio": clip,
        "aspect_ratio": aspect,
        "quality": (1 - clip) * min(1.0, sharpness / 500) * min(1.0, contrast / 48),
    }


def is_occluded_or_low_quality(
    quality, *, min_sharpness=12.0, min_contrast=6.0, max_border_clip=0.5
):
    """Reject weak pixel evidence; texture by itself cannot establish visibility."""
    return (
        quality["sharpness"] < min_sharpness
        or quality["contrast"] < min_contrast
        or quality["border_clip_ratio"] > max_border_clip
    )


def extract_context_crop(rgb, box, *, pad_ratio=0.35, min_pad=8, size=224):
    """Return a square RGB image, with aspect-preserving resize and neutral padding."""
    if (
        not isfinite(pad_ratio)
        or pad_ratio < 0
        or type(min_pad) is not int
        or min_pad < 0
        or type(size) is not int
        or size < 1
    ):
        raise ValueError("Invalid crop padding or size")
    _, (x, y, u, v) = _detection({"id": 0, "box": list(box)}, allow_clipped=True)
    h, w = rgb.shape[:2]
    if min(w, u) <= max(0, x) or min(h, v) <= max(0, y):
        raise ValueError("Track outside RGB frame")
    pad = max(min_pad, round(pad_ratio * max(u - x, v - y)))
    crop = rgb[
        max(0, floor(y) - pad) : min(h, ceil(v) + pad),
        max(0, floor(x) - pad) : min(w, ceil(u) + pad),
    ]
    return ImageOps.pad(
        Image.fromarray(crop),
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=(127, 127, 127),
    )


def select_quality_views(
    rows,
    frames,
    *,
    limit=2,
    min_gap=4,
    max_iou=0.90,
    min_sharpness=12.0,
    min_contrast=6.0,
    max_border_clip=0.5,
):
    """Return the same contiguous runs as select_views, with gated views.

    Frames must be aligned RGB uint8 arrays from one camera, including empty
    track frames. Weak observations do not end an ID run, but cannot vote.
    """
    if (
        not all(isfinite(n) and n > 0 for n in (min_sharpness, min_contrast))
        or not 0 <= max_border_clip < 1
    ):
        raise ValueError("Expected positive quality floors and a clip limit in [0, 1)")

    def score(rgb, track, box):
        if weak_evidence(track):
            return None
        quality = score_crop_quality(rgb, box)
        if not is_occluded_or_low_quality(
            quality,
            min_sharpness=min_sharpness,
            min_contrast=min_contrast,
            max_border_clip=max_border_clip,
        ):
            return quality["quality"]
        return None

    return _select_runs(rows, limit, min_gap, max_iou, frames=frames, score=score)


def _select_runs(rows, limit, min_gap, max_iou, *, frames=None, score=None):
    if any(type(n) is not int or n < 1 for n in (limit, min_gap)):
        raise ValueError("limit and min_gap must be positive integers")
    if type(max_iou) not in (int, float) or not 0 <= max_iou < 1:
        raise ValueError("max_iou must be in [0, 1)")
    runs = []
    previous = {}
    exposures = (
        ((row, None) for row in rows)
        if score is None
        else zip(rows, frames, strict=True)
    )
    for frame, (row, rgb) in enumerate(exposures):
        if not isinstance(row, dict) or not isinstance(
            row.get("tracks"), (list, tuple)
        ):
            raise TypeError("Each frame requires a tracks list")
        current = {}
        for track in row["tracks"]:
            ident, box = _detection(track, allow_clipped=score is not None)
            if ident in current:
                raise ValueError("Duplicate display ID in frame")
            if ident not in previous:
                current[ident] = []
                runs.append((frame, ident, current[ident]))
            else:
                current[ident] = previous[ident]
            detail = _area(box) if score is None else score(rgb, track, box)
            current[ident].append((frame, box, 0.0, detail))
        previous = current
    return [
        {
            "id": ident,
            "start": start,
            "stop": start + len(run),
            "views": _select(
                [c for c in run if c[3] is not None], limit, min_gap, max_iou
            ),
        }
        for start, ident, run in sorted(runs)
    ]
