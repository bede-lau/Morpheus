"""Grade the local room detector on held-out RGB returns and replacement clips.

Inputs are render-continuous directories returnclips/{view}-{0,1} and
dwell/{view}-0. Each clip has numbered PNGs and an evaluator-only truth.json.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.fast_embedding import FastEmbedding
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.room_mapper import RoomMapper
from pipeline.training.room_queries import RoomQueries


def pairs(gt, ds):
    def dense_pairs():
        if not isinstance(gt, (list, tuple)) or not isinstance(ds, (list, tuple)):
            return None
        if len(gt) * len(ds) < 256:
            return None
        visible = [i for i, box in enumerate(gt) if box]
        if not visible:
            return ()
        boxes = [gt[i] for i in visible] + [d["box"] for d in ds]
        # Keep the original scalar arithmetic for degenerate boxes, narrow
        # NumPy types and coordinates outside the exact integer area range.
        if any(
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or any(type(v) not in (int, np.int64, float, np.float64) for v in box)
            for box in boxes
        ):
            return None
        try:
            xy = np.asarray(boxes, dtype=np.float64)
        except OverflowError:
            return None
        if not (np.abs(xy) <= 2**24).all():
            return None
        size = xy[:, 2:] - xy[:, :2]
        if (size < 1e-40).any():
            return None
        area = size[:, 0] * size[:, 1]
        n = len(visible)
        left, right = xy[:n], xy[n:]
        i, j = np.nonzero(
            (left[:, None, 2] > right[:, 0])
            & (left[:, None, 0] < right[:, 2])
            & (left[:, None, 3] > right[:, 1])
            & (left[:, None, 1] < right[:, 3])
        )
        overlap = np.minimum(left[i, 2:], right[j, 2:]) - np.maximum(
            left[i, :2], right[j, :2]
        )
        common = overlap[:, 0] * overlap[:, 1]
        scores = common / (area[i] + area[n + j] - common)
        keep = np.flatnonzero(scores >= 0.5)
        # nonzero uses row-major order. Reversing a stable ascending sort
        # reproduces descending (IoU, original box index, detection index).
        order = keep[np.argsort(scores[keep], kind="stable")[::-1]]
        return zip(
            np.asarray(visible)[i[order]].tolist(), j[order].tolist(), strict=True
        )

    def iou(a, b):
        c = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        return c / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - c)

    candidates = dense_pairs()
    if candidates is None:
        scores = sorted(
            (
                (iou(a, b["box"]), i, j)
                for i, a in enumerate(gt)
                if a
                for j, b in enumerate(ds)
            ),
            reverse=True,
        )
        candidates = ((i, j) for score, i, j in scores if score >= 0.5)
    result = {}
    used = set()
    for i, j in candidates:
        if j not in used and i not in result:
            result[i] = ds[j]
            used.add(j)
    return result


def grade(directory, sequence, labels, returning):
    gt = json.loads((directory / "truth.json").read_text())
    if set(labels).intersection(gt["objects"]):
        raise ValueError("Expected held-out targets absent from the phrase list")
    memory = {}
    first = {}
    recovered = set()
    counts = Counter()
    for k, ds in sequence:
        refs = gt["frames"][k]
        counts["targets"] += sum(a is not None for a in refs)
        counts["regions"] += len(ds)
        counts["all_suggestions"] += sum("suggested_name" in d for d in ds)
        for i, det in pairs(refs, ds).items():
            counts["found"] += 1
            counts["raw_queries"] += "detector_candidate" in det
            counts["false_suggestions"] += "suggested_name" in det
            key = det["id"]
            if key is None:
                continue
            counts["assigned"] += 1
            if memory.setdefault(key, i) != i:
                counts["wrong_links"] += 1
            if returning:
                if k < gt["return_frame"]:
                    first.setdefault(i, set()).add(key)
                elif key in first.get(i, set()):
                    recovered.add(i)
    if returning:
        counts["returns"] = len(gt["objects"])
        counts["recovered"] = len(recovered)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--vocabulary",
        type=Path,
        required=True,
        help="One term per line, excluding test object names",
    )
    p.add_argument("--visual-memory", action="store_true")
    p.add_argument("--half", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    rigs = sorted(p.name[:-2] for p in (args.root / "dwell").glob("*-0") if p.is_dir())
    if not rigs:
        p.error("Missing camera replay directories")
    encoder = FastEmbedding()
    try:
        encoder.warmup()
        bank = OpenVocabulary(encoder, args.vocabulary.read_text().splitlines())
        proposer = RoomQueries(bank, half=args.half)
        times = []
        totals = {r: Counter() for r in rigs}
        for task, frames in [
            ("returnclips", [21, 22, 50, 51]),
            ("dwell", [21, 22, 61, 62]),
        ]:
            for rig in rigs:
                for number in range(2 if task == "returnclips" else 1):
                    path = args.root / task / f"{rig}-{number}"
                    seq = []
                    with RoomMapper(
                        ":memory:",
                        rig,
                        proposer=proposer,
                        vocabulary=bank,
                        visual_memory=args.visual_memory,
                    ) as mapper:
                        for k in frames:
                            image = path / f"{k}.png"
                            if not image.is_file():
                                raise FileNotFoundError(image)
                            rgb = cv2.imread(str(image))[:, :, ::-1]
                            start = perf_counter()
                            result = mapper.submit(rgb, stamp=k).result()
                            times.append((perf_counter() - start) * 1000)
                            seq.append((k, result["detections"]))
                    totals[rig].update(
                        grade(path, seq, bank.labels, task == "returnclips")
                    )
        print(
            json.dumps(
                {
                    "rigs": totals,
                    "total": sum(totals.values(), Counter()),
                    "warm_ms_p50_p95": np.percentile(times[1:], [50, 95]).tolist(),
                    "first_ms": times[0],
                },
                indent=2,
            )
        )
    finally:
        encoder.close()


if __name__ == "__main__":
    main()
