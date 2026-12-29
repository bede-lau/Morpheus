"""Class-agnostic proposals for unfamiliar objects from one RGB frame.

`propose(rgb)` scores every OWLv2 patch of the frame against the shared generic
object prompts only, suppresses overlapping boxes and returns the best few. It
knows no class list, ground truth, camera, depth or position: a proposal is just
a box and a generic-object score, to be named or rejected elsewhere.
"""

from functools import lru_cache

import numpy as np

from . import mono_rgb, semantic_model, semantic_owl

DEFAULT_LIMIT = 8
# Recall threshold for a patch to be eligible: the detector's minimum usable score.
PROPOSAL_MIN_SCORE = semantic_owl.MIN_SCORE
# (phrase, "a photo of the phrase") for every shared generic prompt; no object classes.
GENERIC_PROMPTS = tuple(
    prompt
    for phrase in semantic_model.GENERIC
    for prompt in (phrase, f"a photo of the {phrase}")
)
FEATURE_CACHE_SIZE = 4


@lru_cache(maxsize=FEATURE_CACHE_SIZE)
def _generic_scores(owl, shape, data):
    """Per-patch generic-object score of one frame, shared by every caller of that frame."""
    patches, boxes = mono_rgb._frame_features(owl, shape, data)
    with mono_rgb._inference(owl):
        logits, _ = owl.model.class_predictor(patches, owl.text(GENERIC_PROMPTS))
    logits = mono_rgb._numpy(logits)
    if (
        logits.shape != (1, patches.shape[1], len(GENERIC_PROMPTS))
        or not np.isfinite(logits).all()
        or not np.isfinite(boxes).all()
    ):
        raise ValueError("Invalid OWLv2 generic-object scores.")
    # Average the two prompts of each generic phrase, then take the best-matching phrase.
    pairs = (
        logits[0]
        .reshape(patches.shape[1], len(semantic_model.GENERIC), 2)
        .mean(axis=-1)
    )
    scores = np.exp(-np.logaddexp(0.0, -pairs.max(axis=-1)))
    return boxes, scores


def _eligible(boxes, scores, shape):
    height, width = shape
    return (
        (scores >= PROPOSAL_MIN_SCORE)
        & (boxes[:, 0] >= 0)
        & (boxes[:, 1] >= 0)
        & (boxes[:, 2] <= width)
        & (boxes[:, 3] <= height)
        & (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
    )


def propose(rgb, limit=DEFAULT_LIMIT, *, owl=None):
    """Best class-agnostic object boxes in one RGB frame, highest score first.

    Returns up to `limit` dicts of {"box": [x1, y1, x2, y2] frame pixels, "score": float}.
    An invalid or blank frame yields []. Model and inference errors propagate.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")
    if not mono_rgb._valid_frame(rgb) or mono_rgb._blank(rgb):
        return []
    if owl is None:
        owl = semantic_owl.load()
    boxes, scores = _generic_scores(owl, rgb.shape, rgb.tobytes())
    eligible = np.flatnonzero(_eligible(boxes, scores, rgb.shape[:2]))
    if not eligible.size:
        return []
    keep = mono_rgb.nms(
        boxes[eligible], scores[eligible], limit=mono_rgb.MAX_DETECTIONS
    )
    kept = sorted((eligible[i] for i in keep), key=lambda i: (-scores[i], i))[:limit]
    return [
        {"box": [int(v) for v in boxes[i]], "score": float(scores[i])} for i in kept
    ]


def compact_detector():
    """Private, warmed OWLv2 for the live RGB stream. Leave phrase recognition unchanged."""
    owl = semantic_owl.Owlv2()
    owl.compact_frame = True
    owl.processor.size = {"height": 384, "width": 384}
    if owl.device == "mps":
        owl.model.half()

    def independent(rgb):
        # Resampling inflates weak background scores. Motion-confirmed arrivals
        # do not need this gate, but a detector-only proposal does.
        return [r for r in propose(rgb, owl=owl) if r["score"] >= 0.10]

    def detect(rgb):
        if not mono_rgb._valid_frame(rgb):
            return []
        h, w = rgb.shape[:2]
        if max(h, w) <= 768:
            return independent(rgb)
        # Avoid float preprocessing at native scan resolution. Apply the
        # original coordinate transform before handing proposals to the tracker.
        import cv2

        scale = 768 / max(h, w)
        reduced = cv2.resize(
            rgb,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        sy, sx = reduced.shape[:2]
        factors = np.array([w / sx, h / sy, w / sx, h / sy])
        return [
            dict(r, box=np.rint(r["box"] * factors).astype(int).tolist())
            for r in independent(reduced)
        ]

    # Compile MPS kernels before opening a stream, with no evaluation frames.
    for i in range(2):
        image = np.full((480, 640, 3), i, np.uint8)
        image[100:300, 120:310] = 212
        detect(image)
    return detect
