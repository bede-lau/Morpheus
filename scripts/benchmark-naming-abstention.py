"""Compare naming admission on frozen synthetic RGB and scripted caption responses.

Runs from a source archive. No VLM, assets or network.
"""

import json
import runpy
import sys
from collections import Counter
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.training import async_naming, temporal_names, track_views
from pipeline.training.instance_memory import appearance
from pipeline.training.vocabulary_learning import VocabularyDiscovery

BOX = (12, 12, 36, 36)
SECOND = (30, 28, 54, 52)

# Frozen measurements from running these fixtures in a clean 386e2c5 source
# archive (Python 3.12.16). Offline used select_views and the first selected
# crop's scripted vote; live used default AsyncNamer and LiveNames settings.
BASELINE = {
    "offline": {
        "clean_temporal": "exact",
        "mismatched": "wrong",
        "occluded": "wrong",
        "blurred": "wrong",
        "border_clipped": "wrong",
        "partial": "wrong",
        "disputed": "wrong",
        "vocabulary_conflict": "wrong",
    },
    "repeated_strict_exact": 0,
    "live": {
        "weak_unlabelled_observations": {
            "partial": 1,
            "identity_disputed": 1,
            "vocabulary_conflict": 1,
        },
        "stale_names": 1,
        "unbound_names": 0,
        "retained_requests_of_24": 24,
        "capacity_evicted": 0,
        "async_submissions_of_8": 8,
        "quality_rejected": 0,
        "budget_exhausted": 0,
        "repeated_live_suggestions": 8,
        "explicitly_provisional": 0,
        "promoted_to_named": 0,
        "confirmed_rows_written": 0,
        "vocabulary_mutations": 0,
    },
}


def frame(box=BOX, phase=0):
    x, y, u, v = box
    row, col = np.indices((v - y, u - x))
    gray = np.full((64, 64), 127, np.uint8)
    gray[y:v, x:u] = np.where((row // 4 + col // 4 + phase) % 2, 235, 20)
    return np.repeat(gray[..., None], 3, axis=2)


def tracks(ident=1, box=BOX, **flags):
    return [
        dict(id=ident, box=list(box), recognition="unknown", candidates=[], **flags)
    ]


def vector(i=0):
    out = np.zeros(768, np.float32)
    out[i] = 1
    return out


class Bank:
    labels = ("canvas shoe",)
    _calibrate = True
    min_score, min_margin, neutral_floor, neutral_gap, raw_lead = (
        0.115,
        0.02,
        0.125,
        0.02,
        0.02,
    )
    text = np.stack([vector(767)])
    _state = labels, text

    def _camera_prompts(self, _):
        return True

    def _embed(self, labels, *, camera):
        return np.stack([vector() for _ in labels])


def temporal_step(temporal, bank, rows, stamp, *, rgb=None, feature=None, look=None):
    rgb = frame() if rgb is None else rgb
    feature = vector() if feature is None else feature
    look = appearance(rgb, BOX) if look is None else look
    ids = [track["id"] for track in rows]
    ranking = SimpleNamespace(
        visible=dict.fromkeys(ids, feature), memory_matches={}, vocabulary=bank
    )
    instances = [SimpleNamespace(identity=i, seen=stamp, views=[look]) for i in ids]
    temporal.update(ranking, instances, rows, stamp, rgb)
    return rows


def offline_cases(agree):
    sharp, second = frame(), frame(SECOND, 1)
    flat = np.full_like(sharp, 127)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 7)
    clip_box = (52, 12, 85, 36)
    cases = {
        "clean_temporal": (
            sharp,
            second,
            BOX,
            SECOND,
            {},
            "canvas shoe",
            "canvas shoe",
            "canvas shoe",
        ),
        "mismatched": (sharp, second, BOX, SECOND, {}, "shoe", "mug", None),
        "occluded": (flat, flat, BOX, SECOND, {}, "book", "book", None),
        "blurred": (blurred, blurred, BOX, SECOND, {}, "book", "book", None),
        "border_clipped": (
            sharp,
            second,
            clip_box,
            (52, 38, 85, 62),
            {},
            "book",
            "book",
            None,
        ),
        "partial": (
            sharp,
            second,
            BOX,
            SECOND,
            {"partial": True},
            "shoe",
            "shoe",
            None,
        ),
        "disputed": (
            sharp,
            second,
            BOX,
            SECOND,
            {"identity_disputed": True},
            "shoe",
            "shoe",
            None,
        ),
        "vocabulary_conflict": (
            sharp,
            second,
            BOX,
            SECOND,
            {"vocabulary_conflict": True},
            "shoe",
            "shoe",
            None,
        ),
    }
    report = {}
    for name, case in cases.items():
        a, b, left, right, flags, first_word, second_word, truth = case
        rows = [{"tracks": tracks(box=left, **flags)}] * 4 + [
            {"tracks": tracks(box=right, **flags)}
        ]
        frames = [a] * 4 + [b]
        (new,) = track_views.select_quality_views(rows, frames)
        words = [first_word] * 4 + [second_word]
        new_votes = [words[view["frame"]] for view in new["views"]]
        report[name] = {
            "before": BASELINE["offline"][name],
            "after": grade(agree(new_votes), truth),
        }
    return report


def grade(name, truth):
    return "abstained" if name == "unknown" else "exact" if name == truth else "wrong"


def live_cases(folder):
    bank = Bank()
    memory = temporal_names.VisualMemory(folder / "confirmed.db", source="camera")
    discovery = VocabularyDiscovery(folder / "discovery.db", source="camera")
    temporal = temporal_names.TemporalNames(memory, discovery)
    weak = {}
    for flag in track_views.WEAK_EVIDENCE:
        temporal.clear()
        observed = len(discovery.pending)
        feature = vector(1 + len(weak))
        temporal_step(temporal, bank, tracks(**{flag: True}), 1.0, feature=feature)
        temporal_step(temporal, bank, tracks(**{flag: True}), 1.1, feature=feature)
        weak[flag] = len(discovery.pending) - observed

    def probe_worker(worker):
        return async_naming.LiveNames(worker, discovery, bank, max_requests=4)

    class ReadyWorker:
        max_age = 2.0

        def __init__(self):
            self.stats = Counter()

        def submit(self, *_args, **_kwargs):
            future = Future()
            future.set_result({"word": "shoe", "other_source": 0.96})
            return future

    worker = ReadyWorker()
    live = probe_worker(worker)
    robot_states = [SimpleNamespace(feature=vector(), recorded=True) for _ in range(24)]
    evidence = SimpleNamespace(
        confirmable={i: (state, None, None) for i, state in enumerate(robot_states)},
        _stable=lambda *_: True,
    )

    def update(at, ids):
        rows = [tracks(ident=i)[0] for i in ids]
        live.update(frame(), at, rows, evidence, bank)
        return rows

    update(1.0, [0])
    update(1.25, [0])
    (stale,) = update(1.2, [0])
    (unbound,) = update(1.3, [99])
    live.clear()
    update(2.0, range(24))
    update(2.25, range(24))
    queue_peak = len(live.requests)
    evictions = worker.stats["capacity_evicted"]
    other_source = [("prior", "shoe", vector())]
    discovery.nominations.extend(other_source)
    original_nominations = tuple(id(row) for row in discovery.nominations)
    original_labels = bank.labels
    repeated = []
    with async_naming.AsyncNamer(lambda _: "shoe") as namer:
        live = probe_worker(namer)
        for i in range(8):
            stamp = 3.0 + i
            update(stamp, [i])
            update(stamp + 0.25, [i])
            namer.drain_for_report()
            repeated.extend(update(stamp + 0.30, [i]))
    with async_naming.AsyncNamer(
        lambda _: "shoe", min_sharpness=12, min_contrast=6, max_submissions=3
    ) as namer:
        blank = np.full_like(frame(), 127)
        for rgb in [blank, *([frame()] * 7)]:
            future = namer.submit(rgb, BOX, vector(), bank, other_source)
            if future is not None:
                future.result()
        stats = namer.drain_for_report()
    return {
        "weak_unlabelled_observations": weak,
        "stale_names": int("suggested_name" in stale),
        "unbound_names": int("suggested_name" in unbound),
        "retained_requests_of_24": queue_peak,
        "capacity_evicted": evictions,
        "async_submissions_of_8": stats["submitted"],
        "quality_rejected": stats["quality_rejected"],
        "budget_exhausted": stats["budget_exhausted"],
        "repeated_live_suggestions": sum("suggested_name" in row for row in repeated),
        "explicitly_provisional": sum(
            row.get("provisional") is True for row in repeated
        ),
        "promoted_to_named": sum(row["recognition"] == "named" for row in repeated),
        "confirmed_rows_written": len(
            memory.store.snapshot(exclude_source="benchmark")
        ),
        "vocabulary_mutations": int(
            bank.labels != original_labels
            or tuple(id(row) for row in discovery.nominations) != original_nominations
        ),
    }


def benchmark():
    naming = runpy.run_path(str(ROOT / "scripts/name-camera-crops.py"))
    agree = naming["agree_temporal_names"]
    offline = offline_cases(agree)
    repeated = [("shoe", "canvas shoe")] * 7 + [("mug", "bottle")]
    with TemporaryDirectory() as temp:
        after = live_cases(Path(temp))
    return {
        "offline": offline,
        "repeated_identical_wrong_angles": {
            "opportunities": len(repeated),
            "before_strict_exact": BASELINE["repeated_strict_exact"],
            "after_strict_exact": sum(
                grade(agree([word, word]), truth) == "exact" for word, truth in repeated
            ),
            "broad_category_only": 7,
        },
        "live": {"before": BASELINE["live"], "after": after},
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
