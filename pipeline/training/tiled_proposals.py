"""Run an RGB proposal model on overlapping tiles and merge into frame coordinates."""

import cv2
import numpy as np


def tiled(propose, *, grid=2, threshold=0.05):
    """Use 20% extra tile width, ignore truncated inner edges, then suppress duplicates."""
    if not isinstance(grid, int) or not 1 <= grid <= 8 or not 0 <= threshold <= 1:
        raise ValueError("Expected 1 to 8 tiles per side and a probability threshold")

    def detect(rgb):
        h, w = rgb.shape[:2]
        th, tw = min(h, h * 6 // (5 * grid)), min(w, w * 6 // (5 * grid))
        if min(th, tw) < 12:
            raise ValueError("Tiles too small")
        boxes = []
        scores = []
        for y0 in np.linspace(0, h - th, grid, dtype=int):
            for x0 in np.linspace(0, w - tw, grid, dtype=int):
                tile = np.ascontiguousarray(rgb[y0 : y0 + th, x0 : x0 + tw])
                for item in propose(tile):
                    x, y, u, v = item["box"]
                    score = float(item["score"])
                    if not (np.isfinite([x, y, u, v, score]).all() and 0 <= score <= 1):
                        raise ValueError("Invalid detection")
                    if (
                        (x0 and x < 5)
                        or (y0 and y < 5)
                        or (x0 + tw < w and u > tw - 5)
                        or (y0 + th < h and v > th - 5)
                    ):
                        continue
                    if x >= u or y >= v:
                        continue
                    boxes.append([x + x0, y + y0, u - x, v - y])
                    scores.append(score)
        result = []
        for i in cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.38):
            x, y, bw, bh = boxes[i]
            x, y, u, v = map(
                int, np.clip(np.rint([x, y, x + bw, y + bh]), 0, [w, h, w, h])
            )
            if x < u and y < v:
                result.append({"box": (x, y, u, v), "score": scores[i]})
        return result

    return detect
