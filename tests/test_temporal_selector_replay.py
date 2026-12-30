"""An abstention can expose a later wrong proposal for the same opportunity."""

import sys
from hashlib import sha256
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_grade_temporal_context import GRADE, NAME, STAGE, write
from test_revisit_occupied import independent_pair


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
    assert stage(gated, consistent_pairs=True) == [dict(early, views=[]), late]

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
