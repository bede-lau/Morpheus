"""One OWLv2 image encoding per view, with generic and optional open text queries."""

import cv2
import numpy as np

from . import mono_rgb, semantic_model, semantic_owl


def _select(boxes, scores, labels):
    # Generic regions stay eligible when no phrase describes the object.
    # Calibrate the two sources separately before suppressing duplicates.
    n = len(semantic_model.GENERIC)
    if scores.shape != (len(boxes), n + len(labels)) or not np.isfinite(scores).all():
        raise ValueError("Invalid region scores")
    named = scores[:, n:]
    index = named.argmax(axis=1)
    best = named[np.arange(len(index)), index]
    generic = scores[:, :n].max(axis=1)
    eligible = (best >= 0.30) | (generic >= 0.15)
    size = boxes[:, 2:] - boxes[:, :2]
    ids = np.flatnonzero(eligible & (size.min(axis=1) >= 6))
    if not len(ids):
        return []
    confidence = np.where(best >= 0.30, best, generic)
    rects = np.column_stack((boxes[ids, :2], size[ids])).tolist()
    keep = cv2.dnn.NMSBoxes(rects, confidence[ids].tolist(), 0.0, 0.4)
    proposals = []
    for i in keep:
        j = ids[i]
        row = {"box": tuple(map(int, boxes[j])), "score": float(confidence[j])}
        if best[j] >= 0.30:
            row["query"] = labels[index[j]]
        proposals.append(row)
    return proposals


class RoomQueries:
    """Return image-derived proposals. A query is not a verified object name."""

    def __init__(self, bank, *, model=None, half=False):
        self.bank = bank
        if half:
            if model is not None:
                raise ValueError("Use a private detector for half precision")
            model = semantic_owl.Owlv2()
            if model.device != "mps":
                raise ValueError("Half precision room queries require MPS")
            # Keep full spatial resolution. Never change shared detector weights.
            model.compact_frame = True
            model.model.half()
        self.model = model or semantic_owl.load()
        self._checked = None

    def __call__(self, rgb):
        if not mono_rgb._valid_frame(rgb):
            raise ValueError("Expected a valid OWLv2 RGB frame")
        if mono_rgb._blank(rgb):
            return []
        labels = self.bank.labels
        if not labels:
            raise ValueError("Supply at least one room query")
        model = self.model
        if self._checked is not labels:
            if any(not model.fits_phrase(w) for w in labels):
                raise ValueError("Room query exceeds OWLv2 text capacity")
            self._checked = labels
        terms = (*semantic_model.GENERIC, *labels)
        patches, boxes = mono_rgb._frame_features(model, rgb.shape, rgb.tobytes())
        scores = []
        # Bound text and temporary logits independently of vocabulary size.
        with mono_rgb._inference(model):
            for start in range(0, len(terms), 128):
                words = terms[start : start + 128]
                prompts = tuple(p for w in words for p in (w, f"a photo of the {w}"))
                logits, _ = model.model.class_predictor(patches, model.text(prompts))
                pair = logits.reshape(1, patches.shape[1], len(words), 2).mean(-1)
                scores.append(pair.sigmoid()[0].float().cpu().numpy())
        if self.bank.labels is not labels:
            raise RuntimeError("Vocabulary changed during room detection")
        return _select(boxes, np.concatenate(scores, axis=1), labels)
