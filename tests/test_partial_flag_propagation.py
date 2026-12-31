"""Partial visibility may retain an ID but never supply naming evidence."""

import json
import runpy
from collections import Counter
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from pipeline.training.active_view import ActiveView
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.partial_views import PartialViews, View
from pipeline.training.persistent_perception import (
    PersistentPerception,
    _overlap,
    _pixels,
)
from pipeline.training.temporal_names import VisualMemory
from pipeline.training.track_views import weak_evidence
from pipeline.training.vocabulary_learning import VocabularyDiscovery

BOX = [24, 24, 56, 56]


@pytest.fixture
def scene():
    full = np.full((112, 112), 127, np.uint8)
    full[24:56, 24:56] = np.random.default_rng(9).integers(
        0, 256, (32, 32), dtype=np.uint8
    )
    masked = full.copy()
    masked[24:56, 24:32] = 0
    return full, masked


@pytest.mark.parametrize("hit", [False, True])
def test_finish_publishes_partial_until_verified_return(scene, hit):
    full, masked = scene
    views = PartialViews()
    template = full[24:56, 24:56].copy()
    view = views.views[7] = View(7, BOX, template, 0.0, partial=True)

    def finish(gray, stamp):
        return views.finish(
            gray,
            stamp,
            1,
            gray.shape[::-1],
            [] if hit else [{"id": 7, "box": BOX}],
            [views.views[7]] if hit else [],
            _pixels,
            _overlap,
            10,
            None,
            [],
        )

    assert views.accepts(7, masked, BOX) is False
    assert finish(masked, 0.1) == [{"id": 7, "box": BOX, "partial": True}]
    assert view.partial and view.seen == 0
    assert np.array_equal(view.patch, template)
    assert views.accepts(7, full, BOX)
    assert finish(full, 0.2) == [{"id": 7, "box": BOX}]
    assert not views.views[7].partial and views.views[7].seen == 0.2


class Encoder:
    def __init__(self):
        self.calls = 0
        self.features = np.eye(2, 768, dtype=np.float32)
        self.source = SimpleNamespace(
            text=lambda words: np.tile(self.features[1], (len(words), 1))
        )

    def __call__(self, crops):
        self.calls += 1
        return np.tile(self.features[0], (len(crops), 1))


class Worker:
    max_age = 2.0
    early_stable = True

    def __init__(self):
        self.stats = Counter()
        self.jobs = []

    def submit(self, rgb, box, feature, bank, nominations, *, inspection):
        job = Future()
        self.jobs.append((job, inspection))
        return job


@pytest.mark.parametrize("mode", ["pending", "collected", "batch"])
def test_camera_to_report_breaks_evidence_on_partial(
    scene, tmp_path, monkeypatch, mode
):
    full, masked = scene
    for i in range(15):
        image = masked if i in (8, 9) else full
        Image.fromarray(image).save(tmp_path / f"{i}.png")
    (tmp_path / "truth.json").write_text(
        json.dumps({"camera": "synthetic", "frames": [[BOX]] * 15})
    )
    encoder = Encoder()
    labels = OpenVocabulary(encoder, ["canvas shoe"])
    batch_calls = []
    path = tmp_path / "discovery.db"
    batch = (
        SimpleNamespace(path=path, capture=lambda *args: batch_calls.append(args))
        if mode == "batch"
        else None
    )
    discovery = VocabularyDiscovery(path, source="clip", batch=batch)
    library = tmp_path / "memory.db"
    memory = VisualMemory(library, source="clip")
    worker = None if batch else Worker()
    active = None if batch else ActiveView()
    baseline_calls = None
    reply = {"word": "canvas shoe", "other_source": True}
    benchmark = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/benchmark-identity.py")
    )
    update = PersistentPerception.update

    def monitored(camera, rgb, stamp):
        nonlocal baseline_calls
        i = round(stamp * 20)
        if worker and i == 7 and mode == "collected":
            worker.jobs[0][0].set_result(reply)
        if worker and i == 14:
            worker.jobs[-1][0].set_result(reply)
        answer = update(camera, rgb, stamp)
        tracks = answer["tracks"]
        if i == 7:
            baseline_calls = encoder.calls
            assert len(discovery.pending) == 1
            assert len(batch_calls) == bool(batch)
            if worker:
                assert len(worker.jobs) == 1 and active.request(1) is not None
                assert bool(tracks[0].get("suggested_name")) == (mode == "collected")
        elif i in (8, 9):
            (track,) = tracks
            assert track["id"] == 1 and track["partial"] and weak_evidence(track)
            assert track["name"] is None and track["candidates"] == []
            assert (
                not {"suggested_name", "async_evidence", "memory_evidence"}
                & track.keys()
            )
            assert encoder.calls == baseline_calls
            assert not camera.ranking.decisions and not camera.ranking.visible
            assert (
                not camera.temporal_names.confirmable
                and not camera.temporal_names.pending
            )
            assert len(discovery.pending) == 1
            assert len(batch_calls) == bool(batch)
            with pytest.raises(ValueError, match="Confirm a stable track"):
                camera.confirm_name(1, stamp, "canvas shoe")
            assert VisualMemory(library, source="reader").labels == ()
            if worker:
                assert active.request(1) is None and not camera.live_names.requests
                assert len(worker.jobs) == 1
                if i == 8 and mode == "pending":
                    worker.jobs[0][0].set_result(reply)
        elif i >= 10:
            (track,) = tracks
            assert track["id"] == 1 and not weak_evidence(track)
            if worker and i == 14:
                assert track["suggested_name"] == "canvas shoe"
                assert track["provisional"] and not track["validated"]
            else:
                assert "suggested_name" not in track
            if i == 10:
                assert not camera.temporal_names.confirmable
            if i == 13:
                assert camera.confirm_name(1, stamp, "canvas shoe")
                assert len(discovery.pending) == 2
                if batch:
                    assert len(batch_calls) == 2
                else:
                    assert len(worker.jobs) == 2
                    assert len(worker.jobs[-1][1].views) == 2
        return answer

    monkeypatch.setattr(PersistentPerception, "update", monitored)
    monkeypatch.setitem(benchmark["evaluate"].__globals__, "sleep", lambda _: None)
    report = benchmark["evaluate"](
        tmp_path,
        "live",
        fps=20,
        continuous=True,
        swap_encoder=encoder,
        live_detector=lambda _: [{"box": BOX}],
        labels=labels,
        visual_memory=memory,
        discovery=discovery,
        namer=worker,
        active_view=active,
    )
    tracks = [row["tracks"] for row in json.loads(json.dumps(report))["rows"]]
    assert [tracks[i][0]["id"] for i in (7, 8, 9, 10)] == [1, 1, 1, 1]
    assert [bool(tracks[i][0].get("partial")) for i in (7, 8, 9, 10)] == [
        False,
        True,
        True,
        False,
    ]
    assert VisualMemory(library, source="reader").labels == ("canvas shoe",)
