"""Offline caption votes must express a single unqualified name."""

import json
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/name-camera-crops.py"
NAMER = runpy.run_path(str(SCRIPT))
normalize_offline = NAMER["normalize_offline"]


@pytest.mark.parametrize(
    "response",
    [
        "A mug?",
        '"An orange peeler?"',
        "Maybe a mug.",
        "Possibly a blue mug",
        "Probably a vase",
        "unclear object",
        "unsure which item",
        "looks like a cup",
        "could be bottle",
        "might be a vase",
        "appears to be pen",
        "mug or cup",
        "mug/cup",
        "unknown object",
        "An A frame tent",
        "An A line skirt.",
        "A a mug.",
    ],
)
def test_ambiguous_caption_abstains(response):
    assert normalize_offline(response) == "unknown"
    assert normalize_offline(SimpleNamespace(text=response)) == "unknown"


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The Corkscrew.", "corkscrew"),
        ("An orange peeler!", "orange peeler"),
        ("chef's knife", "chef's knife"),
        ("needle-nose pliers", "needle-nose pliers"),
        ("A salt and pepper shaker", "salt and pepper shaker"),
        ("a can opener", "can opener"),
        ("A mighty oak", "mighty oak"),
        ("An A-frame tent.", "a-frame tent"),
        ("An A-line skirt.", "a-line skirt"),
    ],
)
def test_clear_noun_phrase_survives(response, expected):
    assert normalize_offline(response) == expected
    assert normalize_offline(SimpleNamespace(text=response)) == expected


@settings(max_examples=40, derandomize=True)
@given(st.from_regex(r"[a-z]{2,10}( [a-z]{2,10}){0,3}", fullmatch=True))
def test_question_mark_never_becomes_an_affirmative_vote(phrase):
    assert normalize_offline(f"{phrase}?") == "unknown"


@pytest.mark.parametrize("response", ["Maybe a mug.", "An A frame tent"])
def test_repeated_unsafe_vote_never_becomes_a_suggestion(
    tmp_path, monkeypatch, response
):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    folder = tmp_path / "temporal"
    folder.mkdir()
    views = []
    for frame in (0, 4):
        image = Image.new("RGB", (224, 224), (50 + frame, 40, 60))
        crop = sha256(image.tobytes()).hexdigest() + ".png"
        image.save(folder / crop)
        views.append({"frame": frame, "crop": crop, "box": [2, 2, 30, 30]})
    run = {"id": 3, "start": 0, "stop": 5, "views": views}
    (tmp_path / "manifest.json").write_text(json.dumps({"clip": [run]}))
    backend = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")
    backend.load = lambda *_, **__: (SimpleNamespace(config={}), None)
    prompts.apply_chat_template = lambda *_, **__: "prompt"
    backend.generate = lambda *_, **__: SimpleNamespace(text=response)
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)

    report = NAMER["run"](model, tmp_path, temporal_context=True)
    assert report["errors"] == 0 and report["caption_calls"] == 2
    (row,) = report["results"]
    assert row["votes"] == ["unknown", "unknown"]
    assert row["name"] == "unknown" and "provisional" not in row
