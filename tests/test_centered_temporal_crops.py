"""Offline framing and evidence checks with synthetic RGB only."""

import json
import runpy
import sys
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from test_revisit_occupied import independent_pair

from pipeline.training.track_views import (
    extract_context_crop,
    is_occluded_or_low_quality,
    score_crop_quality,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LAB = runpy.run_path(str(SCRIPTS / "ablate-temporal-context.py"))
STAGE = runpy.run_path(str(SCRIPTS / "inspect-track-views.py"))


def test_visible_edge_targets_stay_under_the_prompt_center():
    misses = [0, 0, 0]
    for edge, short, long in product(range(4), (4, 8, 12, 16), (40, 64, 96)):
        x, y, w, h = (
            (32, 0, long, short),
            (32, 160 - short, long, short),
            (0, 32, short, long),
            (160 - short, 32, short, long),
        )[edge]
        box = (x, y, x + w, y + h)
        rgb = np.full((160, 160, 3), (0, 0, 180), np.uint8)
        target = rgb[y : y + h, x : x + w]
        target[:] = 0
        target[:, :, 0] = np.where(np.indices((h, w)).sum(axis=0) % 2, 255, 125)
        assert not is_occluded_or_low_quality(score_crop_quality(rgb, box))
        wide = extract_context_crop(rgb, box)
        tight = extract_context_crop(rgb, box, pad_ratio=0.08, min_pad=2)
        centered = LAB["_centered_crop"](rgb, box, wide)
        for i, image in enumerate((wide, tight, centered)):
            red, _, blue = image.getpixel((112, 112))
            misses[i] += blue > red
    assert misses == [44, 10, 0]


@settings(max_examples=32, derandomize=True)
@given(st.integers(0, 42), st.integers(0, 42), st.sampled_from([0, 0.25, 0.75]))
def test_matches_wide_crop_with_real_neutral_margins(x, y, fraction):
    rgb = np.random.default_rng(9).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    box = (x + fraction, y + fraction, x + 21, y + 21)
    wide = extract_context_crop(rgb, box)
    padded = np.pad(rgb, ((8, 8), (8, 8), (0, 0)), constant_values=127)
    expected = extract_context_crop(padded, [v + 8 for v in box])
    assert LAB["_centered_crop"](rgb, box, wide).tobytes() == expected.tobytes()


def test_clipped_target_is_unchanged_and_duplicate_centered_views_are_withheld(
    tmp_path,
):
    rows = []
    for t in range(5):
        x = 0 if t == 0 else 12
        rgb = np.full((40, 50, 3), 127, np.uint8)
        rgb[10:30, x : x + 20] = np.where(
            np.indices((20, 20)).sum(axis=0) % 2, 225, 25
        )[..., None]
        Image.fromarray(rgb).save(tmp_path / f"{t}.png")
        rows.append({"tracks": [{"id": 1, "box": [x, 10, x + 20, 30]}]})
    box = (-1, 10, 20, 30)
    wide = extract_context_crop(rgb, box)
    assert LAB["_centered_crop"](rgb, box, wide) is wide
    (run,) = LAB["_prepare"](tmp_path, rows, STAGE, centered=True)
    first, second = run["views"]
    assert first["wide"] != second["wide"]
    assert first["centered"] == second["centered"]
    for padding in ("wide", "centered"):
        assert LAB["_projection"]({"clip": [run]}, padding)["clip"][0]["views"] == []


def test_centered_comparison_keeps_unmodified_scoring_and_checks_pixels(
    tmp_path, monkeypatch
):
    root, reports, staged, model, captions = (
        tmp_path / p for p in ("raw", "reports", "staged", "model", "captions")
    )
    reports.mkdir()
    model.mkdir()
    (model / "config.json").write_text("{}")
    report, truth = independent_pair()
    folder = root / report["clip"]
    folder.mkdir(parents=True)
    report["start_frame"] = 0
    rng = np.random.default_rng(12)
    for t, row in enumerate(report["rows"]):
        # Simulate small box jitter independently of the fixed truth.
        for track in row["tracks"]:
            x, y, u, v = track["box"]
            track["box"] = [x + t % 2, y, u + t % 2, v]
        pixels = rng.integers(0, 256, (30, 70, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f"{t}.png")
    (reports / "go2-0.json").write_text(json.dumps(report))
    LAB["_stage"](root, reports, staged, centered=True)
    with pytest.raises(ValueError, match="manifests"):
        LAB["_caption"](staged, model, captions)

    backend = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")
    backend.load = lambda *_, **__: (SimpleNamespace(config={}), None)
    prompts.apply_chat_template = lambda *_, **__: "prompt"
    backend.generate = lambda *_, **__: "teapot"
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    LAB["_caption"](staged, model, captions, centered=True)
    (folder / "truth.json").write_text(json.dumps(truth))
    result = LAB["grade"](root, reports, staged, captions, centered=True)
    assert set(result["arms"]) == {"wide_temporal", "centered_temporal"}
    assert result["centered_exposures"] == {"changed": 14, "unchanged": 0}
    for arm in result["arms"].values():
        counts = arm["all"]
        assert counts["opportunities"] == counts["false_acceptance"] == 6
        assert counts["strict_matches"] == counts["validated_enrollments"] == 0
    (comparison,) = result["comparisons"].values()
    assert comparison["totals"]["all"]["opportunity_transitions"] == {"wrong->wrong": 6}
    path = next((staged / "centered" / "temporal").glob("*.png"))
    Image.new("RGB", (224, 224)).save(path)
    with pytest.raises(ValueError, match="Invalid staged temporal pixels"):
        LAB["grade"](root, reports, staged, captions, centered=True)
