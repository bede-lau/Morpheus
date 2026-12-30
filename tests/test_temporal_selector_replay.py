"""An abstention can expose a later wrong proposal for the same opportunity."""

import json
import sys
from hashlib import sha256
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import test_grade_temporal_context as replay_fixture
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from test_grade_temporal_context import GRADE, NAME, STAGE, write
from test_revisit_occupied import independent_pair

from pipeline.training.track_views import fragment_vetoes, select_quality_views

evidence = replay_fixture.evidence


def test_cannot_remove_a_wrong_opening_name_by_forging_a_sidecar(
    evidence, tmp_path, monkeypatch
):
    guarded = tmp_path / "guarded"
    options = {"consistent_pairs": True, "guard_fragments": True}
    manifest = STAGE["stage"](
        evidence.root, evidence.reports, guarded, temporal_context=True, **options
    )
    sidecar = guarded / "fragment-guard.json"
    policy = json.loads(sidecar.read_text())
    first = manifest["go2-0"][0]
    opening = ["go2-0", first["id"], first["start"], first["stop"]]
    assert len(first["views"]) == 2 and opening not in policy["withhold"]
    monkeypatch.setattr(sys.modules["mlx_vlm"], "generate", lambda *_, **__: "vase")

    def replay():
        report = NAME["run"](
            tmp_path / "model", guarded, temporal_context=True, guard_fragments=True
        )
        assert not report["errors"]
        write(guarded / "captions.json", report)
        return GRADE["grade"](
            evidence.root,
            evidence.reports,
            guarded / "manifest.json",
            guarded / "captions.json",
            **options,
        )

    assert replay()["totals"]["all"]["wrong"] > 0
    policy["withhold"].insert(0, opening)
    write(sidecar, policy)
    with pytest.raises(ValueError, match="recomputed evidence"):
        replay()


def test_intervening_conflict_exposes_later_wrong_pair(tmp_path, monkeypatch):
    root, reports, model = (tmp_path / name for name in ("frames", "reports", "model"))
    report, truth = independent_pair()
    report["start_frame"] = 0
    folder = root / report["clip"]
    folder.mkdir(parents=True)
    reports.mkdir()
    model.mkdir()
    write(model / "config.json", {})

    # Two fragments of the same physical target in the first return window.
    pattern = np.indices((10, 10)).sum(axis=0) // 2 % 2
    for t, row in enumerate(report["rows"]):
        row.update(tracks=[], matched=[None] * 3)
        rgb = np.full((20, 60, 3), 127, np.uint8)
        if 29 <= t < 39:
            ident = 1 if t < 34 else 2
            left = 21 if t in (33, 38) else 20
            row["tracks"] = [{"id": ident, "box": [left, 0, left + 10, 10]}]
            row["matched"][0] = ident
            colors = np.array([[115, 24, 24], [240, 190, 55]])
            if t == 31:
                colors = colors[:, ::-1]
            rgb[:10, left : left + 10] = colors[pattern] + (t - 29)
        Image.fromarray(rgb).save(folder / f"{t}.png")
    write(reports / "go2-0.json", report)

    def stage(dest, **options):
        return STAGE["stage"](root, reports, dest, temporal_context=True, **options)[
            "go2-0"
        ]

    legacy, gated = tmp_path / "legacy", tmp_path / "gated"
    early, late = stage(legacy)
    assert [[v["frame"] for v in run["views"]] for run in (early, late)] == [
        [29, 33],
        [34, 38],
    ]
    consistent = stage(gated, consistent_pairs=True)
    assert consistent == [dict(early, views=[]), late]
    guarded = tmp_path / "guarded"
    assert stage(guarded, consistent_pairs=True, guard_fragments=True) == consistent
    assert (guarded / "manifest.json").read_bytes() == (
        gated / "manifest.json"
    ).read_bytes()

    # Freeze replies by pixel digest so skipping a call cannot shift later votes.
    replies = {
        view["crop"]: name
        for run, name in ((early, "desk lamp"), (late, "vase"))
        for view in run["views"]
    }
    assert len(replies) == 4
    backend = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")
    prompts.apply_chat_template = lambda *args, **kwargs: "prompt"
    backend.load = lambda *args, **kwargs: (SimpleNamespace(config={}), None)
    backend.generate = lambda *args, image, **kwargs: replies[
        sha256(image[0].tobytes()).hexdigest() + ".png"
    ]
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    for dest in (legacy, gated):
        captions = NAME["run"](model, dest, temporal_context=True)
        assert captions["errors"] == 0
        write(dest / "captions.json", captions)
    reviewed = NAME["run"](model, guarded, temporal_context=True, guard_fragments=True)
    assert reviewed["errors"] == 0
    assert reviewed["caption_calls"] == captions["caption_calls"] == 2
    assert reviewed["fragment_review"] == [
        {
            "clip": "go2-0",
            "id": late["id"],
            "start": late["start"],
            "stop": late["stop"],
            "raw_votes": ["vase", "vase"],
        }
    ]
    assert reviewed["results"][1]["votes"] == ["unknown", "unknown"]
    write(guarded / "captions.json", reviewed)
    write(folder / "truth.json", truth)

    def grade(dest, **options):
        return GRADE["grade"](
            root, reports, dest / "manifest.json", dest / "captions.json", **options
        )["totals"]["all"]

    before = grade(legacy)
    after = grade(gated, consistent_pairs=True)
    assert before["opportunities"] == after["opportunities"] == 6
    assert before["missing"] == after["missing"] == 5
    assert before["strict_matches"] == after["wrong"] == after["false_acceptance"] == 1
    assert before["false_acceptance"] == after["strict_matches"] == 0
    assert before["validated_enrollments"] == after["validated_enrollments"] == 0
    with pytest.raises(ValueError, match="fragment guard"):
        grade(guarded, consistent_pairs=True)
    guarded_options = {"consistent_pairs": True, "guard_fragments": True}
    abstained = grade(guarded, **guarded_options)
    assert abstained == dict(
        after, wrong=0, false_acceptance=0, abstentions=1, provisional_suggestions=0
    )
    review = reviewed["fragment_review"][0]
    review["raw_votes"][0] = "book"
    write(guarded / "captions.json", reviewed)
    with pytest.raises(ValueError, match="fragment review"):
        grade(guarded, **guarded_options)
    review["raw_votes"][0] = "vase"
    reviewed["results"][1]["votes"][0] = "vase"
    write(guarded / "captions.json", reviewed)
    with pytest.raises(ValueError, match="must abstain"):
        grade(guarded, **guarded_options)
    reviewed["results"][1]["votes"][0] = "unknown"

    # Omitting the real veto must also fail, even when both records agree.
    fake_sidecar = gated / "fragment-guard.json"
    write(
        fake_sidecar,
        {
            "manifest_sha256": sha256(
                (gated / "manifest.json").read_bytes()
            ).hexdigest(),
            "withhold": [],
        },
    )
    forged = NAME["run"](model, gated, temporal_context=True, guard_fragments=True)
    assert forged["errors"] == 0 and forged["fragment_review"] == []
    write(gated / "captions.json", forged)
    with pytest.raises(ValueError, match="recomputed evidence"):
        grade(gated, **guarded_options)
    fake_sidecar.unlink()
    write(gated / "captions.json", captions)
    with pytest.raises(ValueError, match="recomputed temporal views"):
        grade(legacy, consistent_pairs=True)
    with pytest.raises(ValueError, match="recomputed temporal views"):
        grade(gated)
    with pytest.raises(ValueError, match="instruction"):
        grade(gated, consistent_pairs=True, neutral_prompt=True)
    neutral = NAME["run"](model, gated, temporal_context=True, neutral_prompt=True)
    write(gated / "captions.json", neutral)
    assert grade(gated, consistent_pairs=True, neutral_prompt=True) == after
    with pytest.raises(ValueError, match="instruction"):
        grade(gated, consistent_pairs=True)

    def fail(*args, **kwargs):
        raise RuntimeError("caption failed")

    backend.generate = fail
    failed = NAME["run"](model, guarded, temporal_context=True, guard_fragments=True)
    assert failed["errors"] == 1
    assert "caption failed" in failed["results"][1]["error"]

    # Missing, stale or malformed decisions must fail before model startup.
    backend.load = lambda *args, **kwargs: pytest.fail("unexpected model load")
    sidecar = guarded / "fragment-guard.json"
    saved = json.loads(sidecar.read_text())
    sidecar.unlink()
    for invalid in (
        None,
        dict(saved, manifest_sha256="0" * 64),
        dict(saved, withhold=saved["withhold"] * 2),
        dict(saved, withhold=[["go2-0", early["id"], early["start"], early["stop"]]]),
    ):
        if invalid is not None:
            write(sidecar, invalid)
        rejected = NAME["run"](
            model, guarded, temporal_context=True, guard_fragments=True
        )
        assert rejected["error"] and rejected["caption_calls"] == 0


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("chain", [5, 10]),
        ("gap", []),
        ("separate", []),
        ("rival_before", []),
        ("rival_after", []),
        ("clean", []),
        ("singleton", []),
    ],
)
@settings(max_examples=5, derandomize=True)
@given(ids=st.lists(st.integers(0, 10000), min_size=4, max_size=4, unique=True))
def test_only_unambiguous_adjacent_fragments_inherit_veto(case, expected, ids):
    rows = []
    for t in range(15):
        left = 10 + 2 * (t % 5 == 4) + 20 * (case == "separate" and t >= 5)
        track = {"id": ids[t // 5], "box": [left, 0, left + 20, 20]}
        if case != "clean" and t == 2:
            track["partial"] = True
        tracks = [track]
        if (case, t) in (("rival_before", 4), ("rival_after", 5)):
            tracks.insert(0, dict(track, id=ids[3], partial=True))
        if case == "singleton" and t < 4:
            tracks.clear()
        if case == "gap" and t == 5:
            rows.append({"tracks": []})
        rows.append({"tracks": tracks})

    pattern = np.indices((20, 60)).sum(axis=0) // 2 % 2
    frames = [
        np.repeat((pattern * 200 + t).astype("uint8")[..., None], 3, axis=2)
        for t in range(len(rows))
    ]
    original = select_quality_views(rows, frames)
    consistent = select_quality_views(rows, frames, consistent_pairs=True)
    vetoes = fragment_vetoes(rows, original, consistent)
    assert [consistent[i]["start"] for i in sorted(vetoes)] == expected
    assert all(consistent[i] == original[i] for i in vetoes)
