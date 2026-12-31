"""Synthetic regression and property checks for non-enrolling camera suggestions."""

import json
import runpy
import sys
from collections import Counter
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from pipeline.training.async_naming import AsyncNamer, LiveNames
from pipeline.training.temporal_names import TemporalNames, VisualMemory
from pipeline.training.track_views import (
    extract_context_crop,
    is_occluded_or_low_quality,
    score_crop_quality,
    select_quality_views,
)
from pipeline.training.vocabulary_learning import VocabularyDiscovery

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BENCH = runpy.run_path(str(SCRIPTS / "benchmark-naming-abstention.py"))
STAGE = runpy.run_path(str(SCRIPTS / "inspect-track-views.py"))
NAME = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))
BOX, SECOND = BENCH["BOX"], BENCH["SECOND"]
Bank, frame, tracks, vector, temporal_step = (
    BENCH[key] for key in ("Bank", "frame", "tracks", "vector", "temporal_step")
)


def test_quality_over_area_and_wider_crop():
    sharp = frame()
    blank = frame((0, 0, 1, 1))
    rows = [{"tracks": tracks(box=(0, 0, 60, 60))}] * 4 + [{"tracks": tracks()}]
    runs = select_quality_views(rows, [blank] * 4 + [sharp])
    assert runs == [
        {"id": 1, "start": 0, "stop": 5, "views": [{"frame": 4, "box": list(BOX)}]}
    ]
    assert select_quality_views(rows, [blank] * 5)[0]["views"] == []
    narrow = extract_context_crop(sharp, BOX, pad_ratio=0.08, min_pad=2)
    wide = extract_context_crop(sharp, BOX)
    assert wide.size == narrow.size == (224, 224)
    assert np.count_nonzero(np.asarray(wide) == 127) > np.count_nonzero(
        np.asarray(narrow) == 127
    )
    assert select_quality_views([], []) == []
    with pytest.raises(ValueError):
        select_quality_views(rows, [])
    with pytest.raises(ValueError):
        extract_context_crop(sharp, (-20, -20, -2, -1))


@given(
    st.integers(-128, 128),
    st.integers(-128, 128),
    st.integers(1, 128),
    st.integers(1, 128),
)
def test_quality_respects_clipped_area(x, y, w, h):
    box = (x, y, x + w, y + h)
    q = score_crop_quality(frame(), box)
    inside = max(0, min(x + w, 64) - max(x, 0)) * max(0, min(y + h, 64) - max(y, 0))
    assert q["border_clip_ratio"] == pytest.approx(1 - inside / (w * h))
    assert q["aspect_ratio"] == w / h
    assert 0 <= q["quality"] <= 1
    if inside <= w * h / 2:
        assert is_occluded_or_low_quality(q, max_border_clip=0.49)


def test_async_admission_copies_one_crop_and_stops_at_budget():
    bank = Bank()
    entered, release = Event(), Event()
    calls = []

    def caption(png):
        calls.append(png)
        entered.set()
        assert release.wait(2)
        return "shoe"

    black = np.zeros_like(frame())
    with AsyncNamer(
        caption,
        context_pad=0.35,
        min_sharpness=12,
        min_contrast=6,
        max_submissions=2,
        max_crop_pixels=1650,
    ) as worker:
        try:
            assert worker.submit(black, BOX, vector(), bank) is None
            assert worker.submit(frame(), (0, 0, 64, 64), vector(), bank) is None
            actual = frame()
            job = worker.submit(actual, BOX, vector(), bank)
            assert entered.wait(2)
            actual[:] = 0
            assert worker.submit(actual, BOX, vector(), bank) is None
        finally:
            release.set()
        assert job.result()["word"] == "shoe"
        assert worker.submit(frame(), BOX, vector(), bank).result()["word"] == "shoe"
        assert worker.submit(frame(), BOX, vector(), bank) is None
        assert calls[0] == calls[1]
        stats = worker.drain_for_report()
    assert stats["quality_rejected"] == 1
    assert stats["budget_exhausted"] == 2
    assert stats["submitted"] == stats["completed"] == len(calls) == 2
    with pytest.raises(ValueError):
        AsyncNamer(caption, max_submissions=0)


@pytest.mark.parametrize("collected", [False, True])
def test_clock_rewind_expires_pending_or_collected(tmp_path, collected):
    bank = Bank()
    discovery = VocabularyDiscovery(tmp_path / "discovery.db", source="one")
    worker = SimpleNamespace(stats=Counter(), max_age=2.0)
    future = Future()
    future.set_result({"word": "shoe", "other_source": 0.99})
    worker.submit = lambda *_: future
    live = LiveNames(worker, discovery, bank)
    state = SimpleNamespace(feature=vector(), recorded=True)
    temporal = SimpleNamespace(
        confirmable={1: (state, None, None)}, _stable=lambda *_: True
    )
    live.update(frame(), 1.0, tracks(), temporal, bank)
    live.update(frame(), 1.25, tracks(), temporal, bank)
    if collected:
        before = tracks()
        live.update(frame(), 1.3, before, temporal, bank)
        assert before[0]["suggested_name"] == "shoe"
    rewind = tracks()
    live.update(frame(), 1.2, rewind, temporal, bank)
    assert "suggested_name" not in rewind[0]
    assert not live.requests
    assert worker.stats["retired" if collected else "expired"] == 1


@given(st.integers(1, 12), st.integers(0, 30))
def test_live_request_capacity_only_admits_available_slots(capacity, burst):
    with TemporaryDirectory() as tmp:
        discovery = VocabularyDiscovery(Path(tmp) / "discovery.db", source="camera")
        bank = Bank()
        worker = SimpleNamespace(stats=Counter(), submit=lambda *_: Future())
        live = LiveNames(worker, discovery, bank, max_requests=capacity)
        state = SimpleNamespace(feature=vector(), recorded=True)
        temporal = SimpleNamespace(
            confirmable=dict.fromkeys(range(burst), (state, None, None)),
            _stable=lambda *_: True,
        )
        rows = [tracks(ident=i)[0] for i in range(burst)]
        rgb = frame()
        live.update(rgb, 0.0, rows, temporal, bank)
        live.update(rgb, 0.25, rows, temporal, bank)
        assert list(live.requests) == list(range(min(capacity, burst)))
        assert worker.stats["discard_capacity"] == 0


def _dense_rows(count, order=lambda rows: rows):
    rows = [tracks(key, (key, 0, key + 12, 12))[0] for key in range(1, count + 1)]
    return order(rows)


def _evidence(ids):
    return SimpleNamespace(
        confirmable={
            key: (SimpleNamespace(feature=vector(), recorded=True), None, None)
            for key in ids
        },
        _stable=lambda *_: True,
    )


class _ReadyWorker:
    max_age = 2.0

    def __init__(self):
        self.stats = Counter()
        self.submissions = []

    def submit(self, _rgb, box, *args):
        self.submissions.append(box[0])
        future = Future()
        future.set_result({"word": "shoe", "other_source": 0.96})
        return future


@pytest.mark.parametrize("churn", [False, True])
def test_peripheral_churn_does_not_postpone_stable_track(tmp_path, churn):
    bank = Bank()
    worker = _ReadyWorker()
    discovery = VocabularyDiscovery(tmp_path / "discovery.db", source="camera")
    live = LiveNames(worker, discovery, bank)
    evidence = _evidence([1])
    rgb = frame()
    for j in range(60):
        count = 300 - (churn and j % 2 == 1)
        live.update(rgb, j / 30, _dense_rows(count), evidence, bank)
        if j < 6:
            assert not worker.submissions
    assert worker.submissions == [1]
    assert worker.stats["suggested"] == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_dense_ready_jobs_are_collected_and_scheduled_fairly(tmp_path, reverse):
    bank = Bank()
    worker = _ReadyWorker()
    discovery = VocabularyDiscovery(tmp_path / "discovery.db", source="camera")
    live = LiveNames(worker, discovery, bank)
    evidence = _evidence(range(1, 300))
    rgb = frame()
    offered = set()
    submissions_before_offer = []
    for j in range(330):
        rows = _dense_rows(299, list if not reverse else lambda rows: rows[::-1])
        live.update(rgb, j / 30, rows, evidence, bank)
        assert len(live.requests) <= 64
        for row in rows:
            if "suggested_name" in row:
                assert row["label_status"] == "provisional_category"
                assert row["recognition"] == "unknown"
                offered.add(row["id"])
        if j == 59:
            submissions_before_offer = worker.submissions.copy()
            assert offered == set(range(1, 65))
    assert submissions_before_offer == list(range(1, 65))
    assert worker.submissions == list(range(1, 300))
    assert offered == set(worker.submissions)
    assert worker.stats["suggested"] == 299
    assert worker.stats["capacity_evicted"] == worker.stats["discard_capacity"] == 0


@pytest.mark.parametrize("reason", ["expired", "left", "state"])
def test_real_single_flight_rotates_and_never_rebinds_late_reply(tmp_path, reason):
    bank = Bank()
    discovery = VocabularyDiscovery(tmp_path / "discovery.db", source="camera")
    discovery.nominations.append(("prior", "shoe", vector()))
    entered, release = Event(), Event()
    calls = []

    def caption(png):
        calls.append(png)
        entered.set()
        assert release.wait(5)
        return "shoe"

    rgb = frame()
    evidence = _evidence([1, 2, 3])
    with AsyncNamer(caption, max_age=0.5) as worker:
        live = LiveNames(worker, discovery, bank)
        live.update(rgb, 1.0, tracks(1) + tracks(2) + tracks(3), evidence, bank)
        try:
            live.update(rgb, 1.25, tracks(3) + tracks(2) + tracks(1), evidence, bank)
            assert entered.wait(5)
            assert list(live.requests) == [1]
            if reason == "left":
                rows = tracks(2) + tracks(3)
            else:
                rows = tracks(2) + tracks(1) + tracks(3)
            if reason == "state":
                evidence.confirmable[1] = _evidence([1]).confirmable[1]
            now = 1.9 if reason == "expired" else 1.3
            live.update(rgb, now, rows, evidence, bank)
            assert not live.requests
            assert worker.stats["submitted"] == 1 and len(calls) == 1
        finally:
            release.set()
        worker.drain_for_report()
        rows = tracks(1) + tracks(3) + tracks(2)
        live.update(rgb, now + 0.01, rows, evidence, bank)
        assert all("suggested_name" not in row for row in rows)
        assert list(live.requests) == [2]
        worker.drain_for_report()
        suggestions = tracks(1) + tracks(2) + tracks(3)
        live.update(rgb, now + 0.02, suggestions, evidence, bank)
        assert [row["id"] for row in suggestions if row.get("suggested_name")] == [2]
        assert suggestions[1]["provisional"] is True
        assert 3 in live.requests
        assert (
            worker.stats["expired" if reason == "expired" else f"discard_{reason}"] == 1
        )


@pytest.mark.parametrize("fault", ["clean", "blank", "duplicate"])
def test_pending_caption_requires_uninterrupted_appearance(tmp_path, fault):
    bank = Bank()
    discovery = VocabularyDiscovery(tmp_path / "discovery.db", source="camera")
    temporal = TemporalNames(None, discovery)
    feature = vector()
    jobs = []

    def submit(*_):
        jobs.append(Future())
        return jobs[-1]

    worker = SimpleNamespace(stats=Counter(), max_age=2.0, submit=submit)
    live = LiveNames(worker, discovery, bank)

    def step(index):
        rgb, rows = frame(), tracks()
        if index == 4:
            if fault == "blank":
                rgb.fill(127)
            if fault == "duplicate":
                rows.extend(tracks(box=SECOND))
        stamp = index / 10
        temporal_step(temporal, bank, rows, stamp, rgb=rgb, feature=feature)
        live.update(rgb, stamp, rows, temporal, bank)
        return rows[0]

    for index in range(7):
        assert "suggested_name" not in step(index)
    jobs[0].set_result({"word": "shoe", "other_source": 0.96})
    row = step(7)
    if fault == "clean":
        assert row["suggested_name"] == "shoe" and len(jobs) == 1
    else:
        assert "suggested_name" not in row
        assert worker.stats["discard_pending"] == 1
        assert len(jobs) == 2
        jobs[1].set_result({"word": "cup", "other_source": 0.97})
        row = step(8)
        assert row["suggested_name"] == "cup"
    assert row["provisional"] and not row["validated"]
    assert row["recognition"] == "unknown"


@given(st.permutations([0, 1, 2, 3]))
def test_duplicate_ids_only_interrupt_the_ambiguous_track(order):
    bank = Bank()
    feature = vector()
    temporal = TemporalNames(None)
    temporal_step(temporal, bank, tracks(1) + tracks(2), 1.0, feature=feature)
    rows = tracks(1) + tracks(1, SECOND, partial=True) + tracks(1, SECOND) + tracks(2)
    temporal_step(temporal, bank, [rows[i] for i in order], 1.1, feature=feature)
    assert set(temporal.confirmable) == {2}
    temporal_step(temporal, bank, tracks(1) + tracks(2), 1.2, feature=feature)
    assert set(temporal.confirmable) == {2}


@pytest.mark.parametrize(
    "flag", ["partial", "identity_disputed", "vocabulary_conflict"]
)
def test_weak_track_cannot_discover_capture_confirm_or_match(tmp_path, flag):
    path = tmp_path / "memory.db"
    other = vector() + 0.01 * vector(10)
    assert VisualMemory(path, source="a").confirm("canvas shoe", vector())
    assert VisualMemory(path, source="b").confirm("canvas shoe", other)
    assert VisualMemory(path, source="c").confirm("mug", vector(1))
    memory = VisualMemory(path, source="camera")
    calls = []
    batch = SimpleNamespace(capture=lambda *args: calls.append("capture"))
    discovery = SimpleNamespace(
        observe=lambda *_: calls.append("observe"), source="camera", batch=batch
    )
    temporal = TemporalNames(memory, discovery)
    bank = Bank()
    feature = vector()
    temporal_step(temporal, bank, tracks(), 1.0, feature=feature)
    (row,) = temporal_step(
        temporal, bank, tracks(**{flag: "truthy"}), 1.1, feature=feature
    )
    assert row["recognition"] == "unknown" and not calls
    with pytest.raises(ValueError):
        temporal.confirm(1, 1.1, "wrong")
    temporal_step(temporal, bank, tracks(), 1.2, feature=feature)
    assert not temporal.confirmable and not calls
    (row,) = temporal_step(temporal, bank, tracks(), 1.3, feature=feature)
    assert calls == ["observe", "capture"]
    assert row["name"] == "canvas shoe"
    assert row["recognition"] == "named"
    assert row["label_status"] == "validated_instance"
    assert row["validated"] and not row["provisional"]
    with pytest.raises(ValueError):
        temporal.confirm(1, 1.3, " - ")
    with pytest.raises(ValueError):
        temporal.confirm(1, 1.3, "Unknown")


@pytest.mark.parametrize(
    "barrier",
    ["partial", "identity_disputed", "vocabulary_conflict", "duplicate", "gap"],
)
@pytest.mark.parametrize("changed", [True, False])
def test_cached_features_keep_their_original_appearance(tmp_path, barrier, changed):
    path = tmp_path / "memory.db"
    assert VisualMemory(path, source="a").confirm("canvas shoe", vector())
    assert VisualMemory(path, source="b").confirm(
        "canvas shoe", vector() + 0.01 * vector(3)
    )
    assert VisualMemory(path, source="c").confirm("mug", vector(1))
    observed = []
    temporal = TemporalNames(
        VisualMemory(path, source="camera"), SimpleNamespace(observe=observed.append)
    )
    bank, cached = Bank(), vector()
    temporal_step(temporal, bank, tracks(), 0.0, feature=cached)
    if barrier != "gap":
        rows = (
            tracks() + tracks() if barrier == "duplicate" else tracks(**{barrier: True})
        )
        temporal_step(temporal, bank, rows, 0.1, feature=cached)
    rgb = frame(phase=int(changed))
    for stamp in (0.2, 0.3):
        (row,) = temporal_step(temporal, bank, tracks(), stamp, rgb=rgb, feature=cached)
    if not changed:
        assert row["name"] == "canvas shoe" and row["validated"]
        assert len(observed) == 1
        return
    assert row["recognition"] == "unknown" and not observed
    with pytest.raises(ValueError):
        temporal.confirm(1, 0.3, "replacement")
    fresh = vector(2)
    for stamp in (0.4, 0.5):
        temporal_step(temporal, bank, tracks(), stamp, rgb=rgb, feature=fresh)
    assert len(observed) == 1 and observed[0] is fresh
    assert temporal.confirm(1, 0.5, "replacement")


@pytest.mark.parametrize("weak", [False, True])
def test_new_feature_cannot_borrow_an_earlier_appearance(weak):
    observed = []
    temporal = TemporalNames(None, SimpleNamespace(observe=observed.append))
    bank, feature = Bank(), vector()
    temporal_step(temporal, bank, tracks(), 0.0)
    # The middle view introduces a different feature. Returning to the old
    # appearance must not turn it into evidence for the original object.
    temporal_step(
        temporal,
        bank,
        tracks(identity_disputed=weak),
        0.1,
        rgb=frame(phase=1),
        feature=feature,
    )
    for stamp in (0.2, 0.3):
        temporal_step(temporal, bank, tracks(), stamp, feature=feature)
    assert not observed


@given(st.booleans(), st.integers(1, 8))
def test_recovered_feature_is_bound_before_instance_memory_catches_up(changed, delay):
    observed = []
    temporal = TemporalNames(None, SimpleNamespace(observe=observed.append))
    bank, feature = Bank(), vector()
    ranking = SimpleNamespace(visible={1: feature}, memory_matches={}, vocabulary=bank)
    temporal.update(ranking, [], tracks(), 0.0, frame())
    for tick in range(1, delay):
        temporal.update(ranking, [], [], tick / 10, frame())
    for tick in range(delay, delay + 2):
        temporal_step(
            temporal,
            bank,
            tracks(),
            tick / 10,
            rgb=frame(phase=int(changed)),
            feature=feature,
        )
    assert len(observed) == (0 if changed else 1)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0, 1e-10])
def test_invalid_vectors_cannot_be_enrolled(tmp_path, bad):
    memory = VisualMemory(tmp_path / "memory.db", source="camera")
    with pytest.raises(ValueError):
        memory.confirm("shoe", np.full(768, bad, dtype=np.float32))
    assert memory.store.snapshot(exclude_source="elsewhere") == ()


def test_temporal_mode_repeated_wrong_predictions_and_unbound_views(
    tmp_path, monkeypatch
):
    camera, reports, output = (tmp_path / part for part in ("camera", "reports", "out"))
    clip = camera / "clip"
    clip.mkdir(parents=True)
    reports.mkdir()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    rows = []
    for index in range(45):
        item, view = divmod(index, 5)
        box = SECOND if view == 4 else BOX
        phase = int(view == 4)
        rgb = frame(box, phase).copy()
        rgb[:8, :] = 45 + item
        # Retain an independently decoded, distinct crop for each track.
        rgb[8:12, 10:36] = 40 + 5 * item
        Image.fromarray(rgb).save(clip / f"{index}.png")
        rows.append(
            {"tracks": tracks(item, box, **({"partial": True} if item == 8 else {}))}
        )
    (reports / "clip.json").write_text(
        json.dumps({"clip": "clip", "start_frame": 0, "rows": rows})
    )
    manifest = STAGE["stage"](camera, reports, output, temporal_context=True)
    assert [len(run["views"]) for run in manifest["clip"]] == [2] * 8 + [0]
    assert sorted(p.name for p in output.iterdir()) == ["manifest.json", "temporal"]

    backend, prompts = ModuleType("mlx_vlm"), ModuleType("mlx_vlm.prompt_utils")
    backend.load = lambda *args, **kwargs: (SimpleNamespace(config={}), None)
    prompts.apply_chat_template = lambda *args, **kwargs: args[2]
    seen = []

    def generate(*args, image, **kwargs):
        assert args[2] == NAME["TEMPORAL_CONTEXT_PROMPT"]
        (rgb,) = image
        assert rgb.size == (224, 224) and rgb.info == {}
        seen.append(rgb.tobytes())
        return "mug" if len(seen) > 14 else "shoe"

    backend.generate = generate
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    result = NAME["run"](model, output, temporal_context=True)
    assert result["errors"] == 0 and result["caption_calls"] == 16
    assert all(a != b for a, b in zip(seen[::2], seen[1::2], strict=True))
    expected = ["canvas shoe"] * 7 + ["bottle"]
    for row, exact in zip(result["results"][:8], expected, strict=True):
        assert row["votes"] == [row["name"]] * 2
        assert row["name"] != exact
        assert row["label_status"] == "provisional_category"
        assert row["provisional"] and not row["validated"]
    assert result["results"][8]["name"] == "unknown"
    assert NAME["agree_temporal_names"](["shoe", "mug"]) == "unknown"
    assert NAME["agree_temporal_names"](["shoe", "unknown"]) == "unknown"
    seen.clear()
    missing = output / "temporal" / manifest["clip"][0]["views"][0]["crop"]
    missing.unlink()
    damaged = NAME["run"](model, output, temporal_context=True)
    assert damaged["errors"] >= 1
    assert damaged["results"][0]["error"].startswith("ValueError:")
    assert damaged["results"][0]["name"] == "unknown"


def test_synthetic_abstention_calibration_and_bounded_requests():
    results = BENCH["benchmark"]()
    assert results["offline"]["clean_temporal"] == {"before": "exact", "after": "exact"}
    assert all(
        row["after"] == "abstained"
        for key, row in results["offline"].items()
        if key != "clean_temporal"
    )
    before, after = (results["live"][when] for when in ("before", "after"))
    assert (before["stale_names"], after["stale_names"]) == (1, 0)
    assert (before["retained_requests_of_24"], after["retained_requests_of_24"]) == (
        24,
        4,
    )
    assert after["capacity_evicted"] == 0 and after["unbound_names"] == 0
    assert (
        after["promoted_to_named"]
        == after["confirmed_rows_written"]
        == after["vocabulary_mutations"]
        == 0
    )
    assert after["repeated_live_suggestions"] == after["explicitly_provisional"] == 8
    assert results["repeated_identical_wrong_angles"]["after_strict_exact"] == 0
