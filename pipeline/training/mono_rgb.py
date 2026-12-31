"""Single-frame RGB object location with the cached local OWLv2 detector and SigLIP2.

`locate(rgb, query)` sees one fixed uint8 frame and a plain object phrase. It uses
no depth, identifiers, colour rules, simulator state or actions. OWLv2 scores every
patch of the frame for the phrase, overlapping
detections are suppressed, and the surviving crop must be corroborated by SigLIP2.
"""

import json
import math
import os
import re
from argparse import ArgumentParser
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from . import semantic_model, semantic_owl

QUERY = re.compile(r"[a-z]+(?:[-'][a-z]+)*(?: [a-z]+(?:[-'][a-z]+)*){0,3}")
NMS_IOU = 0.5
MAX_DETECTIONS = 64
MIN_SIDE = 32
MAX_SIDE = 8192
MIN_CROP = 8
CONTEXT_SCALE = 1.6
BLANK_RANGE = 2
SIGLIP_MIN_SCORE = 0.01
STATUSES = ("selected", "absent", "ambiguous", "invalid")
_FRAME_CACHE_SIZE = 2
MAX_PIXELS = 4096 * 2160
RIVAL_RATIO = 0.7
MAX_RIVALS = 3


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu()
    return np.asarray(value, dtype=float)


def _inference(model):
    torch = getattr(model, "torch", None)
    return torch.inference_mode() if torch is not None else nullcontext()


def _encode(owl, rgb):
    # OWLv2 pads on the right and bottom. The existing crop scorer instead
    # stretches a crop and removes border detections, unsuitable for full frames.
    pixels = owl.processor(images=rgb, return_tensors="pt").pixel_values.to(owl.device)
    if getattr(owl, "compact_frame", False):
        pixels = pixels.to(dtype=owl.model.dtype)
        feature_map, _ = owl.model.image_embedder(pixels, interpolate_pos_encoding=True)
        patches = feature_map.flatten(1, 2)
        return patches, _numpy(
            owl.model.box_predictor(patches, feature_map, interpolate_pos_encoding=True)
        )
    feature_map, _ = owl.model.image_embedder(pixels)
    patches = feature_map.flatten(1, 2)
    return patches, _numpy(owl.model.box_predictor(patches, feature_map))


@lru_cache(maxsize=_FRAME_CACHE_SIZE)
def _frame_features(owl, shape, data):
    rgb = np.frombuffer(data, dtype=np.uint8).reshape(shape)
    with _inference(owl):
        patches, boxes = _encode(owl, rgb)
    if boxes.shape != (1, patches.shape[1], 4) or not np.isfinite(boxes).all():
        raise ValueError("Invalid OWLv2 frame boxes.")
    return patches, _to_pixels(boxes[0], shape[:2])


def _frame_scores(owl, patches, query):
    with _inference(owl):
        vectors = owl.text((query, f"a photo of the {query}"))
        logits, _ = owl.model.class_predictor(patches, vectors)
    logits = _numpy(logits)
    if logits.shape != (1, patches.shape[1], 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid OWLv2 phrase scores.")
    return np.exp(-np.logaddexp(0.0, -logits[0].mean(axis=-1)))


def _iou(a, b):
    area = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union > 0.0 else 0.0


def nms(boxes, scores, threshold=NMS_IOU, limit=MAX_DETECTIONS):
    """Greedy class-agnostic suppression; highest score first, ties by index."""
    candidates = [
        int(i)
        for i in np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:limit]
        if scores[i] >= semantic_owl.MIN_SCORE
    ]
    keep = []
    for i in candidates:
        if all(_iou(boxes[i], boxes[j]) < threshold for j in keep):
            keep.append(i)
    return keep


def _to_pixels(boxes, shape):
    """Map normalised centre boxes on the resized square input onto frame pixels."""
    height, width = shape
    centres = boxes * max(width, height)
    out = np.stack(
        (
            centres[..., 0] - centres[..., 2] / 2,
            centres[..., 1] - centres[..., 3] / 2,
            centres[..., 0] + centres[..., 2] / 2,
            centres[..., 1] + centres[..., 3] / 2,
        ),
        axis=-1,
    )
    return np.clip(np.rint(out), 0, [width, height, width, height])


def _blank(region):
    if not region.size:
        return True
    return all(
        int(channel.max()) - int(channel.min()) <= BLANK_RANGE
        for channel in np.moveaxis(region, -1, 0)
    )


def _normalise(query):
    return " ".join(query.casefold().split())


def _valid_frame(rgb):
    return (
        isinstance(rgb, np.ndarray)
        and rgb.dtype == np.uint8
        and rgb.ndim == 3
        and rgb.shape[2] == 3
        and rgb.shape[0] * rgb.shape[1] <= MAX_PIXELS
        and MIN_SIDE <= rgb.shape[0] <= MAX_SIDE
        and MIN_SIDE <= rgb.shape[1] <= MAX_SIDE
    )


def _models():
    return SimpleNamespace(owl=semantic_owl.load(), siglip=semantic_model.load())


def _corroborate(siglip, rgb, box, query):
    x1, y1, x2, y2 = box
    height, width = rgb.shape[:2]
    pad = max(x2 - x1, y2 - y1) * (CONTEXT_SCALE - 1) / 2
    wide = (
        math.floor(x1 - pad),
        math.floor(y1 - pad),
        math.ceil(x2 + pad),
        math.ceil(y2 + pad),
    )
    wide = (max(0, wide[0]), max(0, wide[1]), min(width, wide[2]), min(height, wide[3]))
    crop = np.ascontiguousarray(rgb[y1:y2, x1:x2])
    context = np.ascontiguousarray(rgb[wide[1] : wide[3], wide[0] : wide[2]])
    with _inference(siglip):
        scores = _numpy(siglip.score((crop, context), query))
    if (
        scores.shape != (2,)
        or not np.isfinite(scores).all()
        or np.any((scores < 0.0) | (scores > 1.0))
    ):
        raise ValueError("SigLIP2 returned invalid crop scores.")
    return crop, float(scores[0]), float(scores[1])


def locate(rgb, query, *, models=None):
    """Locate one plain object phrase in one RGB frame.

    Returns a JSON-safe dict: `status` in selected/absent/ambiguous/invalid, `box`
    as [x1,y1,x2,y2] frame pixels when selected else None, `score` for the selected
    detection else None, and the detector, suppression and corroboration diagnostics.
    """

    def report(status, reason, **details):
        box = details.pop("box", None)
        score = details.pop("score", None)
        return dict(
            status=status,
            reason=reason,
            query=details.pop("query", None),
            box=box,
            score=score,
            frame_sha256=details.pop("frame_sha256", None),
            size=details.pop("size", None),
            **details,
        )

    phrase = _normalise(query) if isinstance(query, str) else ""
    if len(phrase) > 64 or not QUERY.fullmatch(phrase):
        return report(
            "invalid",
            "invalid_query",
            query=query if isinstance(query, str) and len(query) <= 64 else None,
        )
    if not _valid_frame(rgb):
        return report("invalid", "invalid_frame", query=phrase)
    if _blank(rgb):
        return report("invalid", "blank_frame", query=phrase)
    data = rgb.tobytes()
    common = {
        "query": phrase,
        "frame_sha256": sha256(data).hexdigest(),
        "size": [rgb.shape[1], rgb.shape[0]],
    }
    try:
        models = models if models is not None else _models()
        owl, siglip = models.owl, models.siglip
        if not owl.fits_phrase(phrase) or not siglip.fits_phrase(phrase):
            return report("invalid", "invalid_query", **common)
        patches, pixels = _frame_features(owl, rgb.shape, data)
        scores = _frame_scores(owl, patches, phrase)
        too_small = ((pixels[:, 2:] - pixels[:, :2]) < MIN_CROP).any(axis=1)
        scores[too_small] = 0.0
        ranked = nms(pixels, scores)
        top = float(scores[ranked[0]]) if ranked else 0.0
        strong = [
            i
            for i in ranked
            if scores[i] >= max(semantic_owl.STRONG_SCORE, RIVAL_RATIO * top)
        ]
        diagnostics = {
            "model": semantic_owl.MODEL,
            "revision": semantic_owl.REVISION,
            "score": _finite(top),
            "runner_up": _finite(scores[strong[1]]) if len(strong) > 1 else None,
            "detections": len(strong),
            "suppressed": int((scores >= semantic_owl.MIN_SCORE).sum()) - len(ranked),
            "patches": int(scores.size),
            "too_small": int(too_small.sum()),
            "boxes": [
                [[int(v) for v in pixels[i]], _finite(scores[i])] for i in strong[:8]
            ],
        }
        if not strong:
            return dict(
                report("absent", "weak_detection", **common),
                owl=diagnostics,
                siglip=None,
            )
        if len(strong) > MAX_RIVALS + 1 or (
            len(strong) > 1 and scores[strong[1]] >= 0.95 * top
        ):
            return dict(
                report("ambiguous", "duplicate_targets", **common),
                owl=diagnostics,
                siglip=None,
            )
        box = [int(v) for v in pixels[strong[0]]]
        crop, crop_score, context_score = _corroborate(siglip, rgb, box, phrase)
        corroboration = {
            "model": semantic_model.MODEL,
            "revision": semantic_model.REVISION,
            "crop_score": crop_score,
            "context_score": context_score,
            "box": box,
            "blank": bool(_blank(crop)),
        }
        if corroboration["blank"]:
            return dict(
                report("absent", "blank_crop", **common),
                owl=diagnostics,
                siglip=corroboration,
            )
        # Both regions must contribute. Context alone can name a neighbouring object.
        confidence = math.sqrt(crop_score * context_score)
        corroboration["joint_score"] = confidence
        if confidence < SIGLIP_MIN_SCORE:
            return dict(
                report("absent", "crop_not_corroborated", **common),
                owl=diagnostics,
                siglip=corroboration,
            )
        # For competing boxes require stronger, clearly separated crop evidence.
        # A near tie can be two instances of the same requested object.
        if len(strong) > 1:
            rival_scores = []
            for rival in strong[1:]:
                rival_box = [int(v) for v in pixels[rival]]
                _, tight, wide = _corroborate(siglip, rgb, rival_box, phrase)
                rival_scores.append(math.sqrt(tight * wide))
            corroboration["rival_scores"] = rival_scores
            if confidence < max(0.1, 3 * max(rival_scores)):
                return dict(
                    report("ambiguous", "duplicate_targets", **common),
                    owl=diagnostics,
                    siglip=corroboration,
                )
    except semantic_model.ModelUnavailable:
        return dict(
            report("invalid", "model_unavailable", **common), owl=None, siglip=None
        )
    except (
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        IndexError,
        AttributeError,
    ) as exc:
        return dict(
            report("invalid", "inference_failed", error=type(exc).__name__, **common),
            owl=None,
            siglip=None,
        )
    return dict(
        report("selected", "corroborated", box=box, score=_finite(top), **common),
        owl=diagnostics,
        siglip=corroboration,
    )


def _finite(value):
    return float(value) if value is not None and np.isfinite(value) else None


def main(argv=None):
    parser = ArgumentParser(description="Locate one object phrase in one RGB image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument(
        "--json", help="Write the report here instead of standard output."
    )
    args = parser.parse_args(argv)
    try:
        from PIL import Image

        with Image.open(args.image) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except (ImportError, OSError, TypeError, ValueError):
        result = {
            "status": "invalid",
            "reason": "unreadable_image",
            "query": args.query,
            "box": None,
            "score": None,
        }
    else:
        result = locate(rgb, args.query)
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")
    else:
        os.write(1, (text + "\n").encode("utf-8"))
    return 0 if result["status"] != "invalid" else 1


if __name__ == "__main__":
    raise SystemExit(main())
