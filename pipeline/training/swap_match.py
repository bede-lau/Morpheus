"""One-to-one links between remembered items and current crops, from embedding vectors only.

Each crop is turned into a vector by `encode`, and two crops are alike when their unit vectors
have a high cosine. A remembered item is linked to the current crop it is closest to only when
that closeness is high in absolute terms and clearly ahead of the next choice, where the next
choice is the best other crop for that item or the best other item for that crop. So two
near-identical crops, or two near-identical items, link nothing, and no crop is linked twice.
"""

from itertools import permutations

import cv2
import numpy as np


def contrast_conflict(previous, current):
    """Veto a large change of RGB contrast under similar mean illumination.

    Small, similarly shaped packages can produce near-identical embeddings.
    A change in lighting alone or a tiny sample is inconclusive. Neither a
    similar contrast nor a similar average colour is a positive identity vote.
    """
    if min(previous.size, current.size) < 3 * 64:
        return False
    old, a = cv2.meanStdDev(previous.reshape(-1, 1, 3))
    new, b = cv2.meanStdDev(current.reshape(-1, 1, 3))
    if abs(old.mean() - new.mean()) > 20:
        return False
    lo, hi = sorted((a.mean(), b.mean()))
    return bool(hi - lo > 20 and hi > 1.4 * lo)


def _complete_assignment(scores):
    """Resolve mutually preferred pairs only when the entire permutation is clear."""
    n, m = scores.shape
    if n != m or not 3 <= n <= 5:
        return None
    rows = np.arange(n)
    cols = scores.argmax(axis=1)
    if not np.array_equal(scores.argmax(axis=0)[cols], rows):
        return None
    selected = scores[rows, cols]
    if np.min(selected) < 0.88:
        return None
    # Exact ties are always ambiguous even if a global permutation can
    # force a choice. Compare only the pairs that change in each rival.
    if np.any((scores == selected[:, None]).sum(axis=1) != 1) or np.any(
        (scores[:, cols] == selected).sum(axis=0) != 1
    ):
        return None
    for alt in permutations(range(n)):
        changed = cols != alt
        if changed.any() and (selected - scores[rows, alt])[changed].mean() < 0.02:
            return None
    return cols.tolist()


def mutual_links(references, candidates, encode, *, complete=False):
    """Reject look-alikes in both directions, even when one side has fewer items.

    Returns the links, from each reference key to its candidate index, and whether the whole
    scene has changed: no pair of crops is even moderately alike. Fewer than two items on
    either side, or vectors that are missing, non-finite, empty or zero, link nothing.
    """
    keys = list(references)
    images = list(references.values()) + list(candidates)
    if min(len(keys), len(candidates)) < 2:
        return {}, False
    raw = encode(images)
    try:
        vectors = np.asarray(raw, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        return {}, False
    if (
        vectors.ndim != 2
        or vectors.shape[0] != len(images)
        or not np.isfinite(vectors).all()
    ):
        return {}, False
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-6):
        return {}, False
    vectors = vectors / norms
    scores = vectors[: len(keys)] @ vectors[len(keys) :].T
    if complete:
        assignment = _complete_assignment(scores)
        if assignment is not None:
            return dict(zip(keys, assignment, strict=True)), False
    result = {}
    anchored = False
    for i, key in enumerate(keys):
        j = int(scores[i].argmax())
        runner = max(np.delete(scores[i], j).max(), np.delete(scores[:, j], i).max())
        # Require a relative lead in cosine distance as well as an absolute
        # margin so two near-identical copies never win by rounding.
        if (
            scores[i, j] >= 0.88
            and scores[i, j] - runner >= 0.025
            and 1 - scores[i, j] <= 0.8 * (1 - runner)
        ):
            result[key] = j
            anchored |= scores[i, j] >= 0.93
    # Reject a failed permutation supported only by weak pairs. At least
    # one reciprocal link must meet the stricter visual-memory threshold.
    # Other links must still pass both margins independently.
    if complete and 3 <= len(keys) == len(candidates) <= 5 and not anchored:
        result.clear()
    return result, bool(scores.max() < 0.84)


__all__ = ["mutual_links"]
