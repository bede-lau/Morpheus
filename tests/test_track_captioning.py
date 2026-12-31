"""Offline captions stay tied to each measured track and to the six opportunities."""

import json
import runpy
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image
from test_revisit_occupied import independent_pair

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/grade-track-views.py"))
grade = api["grade"]
score = api["score"]
LABELS = ["desk-lamp", "cup", "toy"]


def _results(paths, name="desk-lamp", *, paired=False):
    prompt = api["PAIRED_PROMPT" if paired else "PROMPT"]
    rows = [
        {
            "path": p,
            "pixels_sha256": p.removesuffix(".png"),
            "pixel_size": [456 if paired else 224, 224],
            "name": name,
            "elapsed_s": 0.01,
            "error": None,
        }
        for p in sorted(paths)
    ]
    return {
        "model_dir": "local",
        "instruction_sha256": sha256(prompt.encode()).hexdigest(),
        "count": len(rows),
        "errors": 0,
        "error": None,
        "results": rows,
    }


def _run(start=10, stop=16, ident=1, prefix=""):
    return {
        "id": ident,
        "start": start,
        "stop": stop,
        "panel": prefix + "p",
        "views": [{"crop": prefix + "a"}, {"crop": prefix + "b"}],
    }


def test_canonical_exact_name_and_abstention():
    source = _results(["a", "b"])
    source["results"][1].update(name="unknown", elapsed_s=0.02)
    names, times = api["_captions"](source, {"a", "b"})
    assert names == {"a": "desk lamp", "b": None}
    assert times["calls"] == 2 and times["median_ms"] == pytest.approx(15)


@pytest.mark.parametrize(
    "damage",
    ["incomplete", "duplicate", "foreign", "error", "count", "errors", "empty"],
)
def test_invalid_or_incomplete_camera_evidence(damage):
    expected = {"a", "b"}
    data = _results(expected)
    if damage == "incomplete":
        data["results"].pop()
    elif damage in ("duplicate", "foreign"):
        data["results"][0]["path"] = "b" if damage == "duplicate" else "c"
    elif damage == "empty":
        expected = set()
        data = _results(expected)
    else:
        data[damage] = 1
    with pytest.raises(ValueError):
        api["_captions"](data, expected)


@pytest.mark.parametrize(
    "change",
    [
        {"name": None},
        {"name": "A Cup."},
        {"name": "cup or bottle"},
        {"name": "unknown."},
        {"error": "timeout"},
        {"elapsed_s": True},
        {"elapsed_s": 0},
        {"elapsed_s": -0.1},
        {"elapsed_s": float("nan")},
        {"elapsed_s": float("inf")},
        {"elapsed_s": 1e308},
        {"pixels_sha256": "replaced"},
    ],
)
def test_bad_caption_records_are_not_abstentions(change):
    data = _results(["a"])
    data["results"][0].update(change)
    with pytest.raises(ValueError):
        api["_captions"](data, {"a"})


@pytest.mark.parametrize(
    ("a", "b", "p", "agreement", "unanimous"),
    [
        (None, None, None, None, None),
        ("pan", "pan", "pan", "pan", "pan"),
        ("pan", None, "pan", None, None),
        ("pan", "pan", None, "pan", None),
        ("pan", "pan", "cup", "pan", None),
        (None, "cup", "cup", None, None),
    ],
)
def test_two_independent_votes_and_panel_consensus(a, b, p, agreement, unanimous):
    got = api["propose"](_run(), {"a": a, "b": b}, {"p": p})
    assert got == {
        "single": a,
        "paired": p,
        "agreement": agreement,
        "unanimous": unanimous,
    }


def test_duplicate_pixels_never_corroborate_without_a_panel():
    run = _run()
    run["panel"] = None
    run["views"][1]["crop"] = "a"
    result = api["propose"](run, {"a": "cup"}, {})
    assert result == {
        "single": "cup",
        "paired": None,
        "agreement": None,
        "unanimous": None,
    }


def test_earlier_unanimous_wrong_beats_later_exact_and_control_ignored():
    display = [[1, 2, 3] for _ in range(65)]
    runs = [_run(17, 23, 1, "next"), _run(14, 65, 3), _run()]
    singles = {"a": "lamp", "b": "lamp", "nexta": "desk lamp", "nextb": "desk lamp"}
    totals = score(runs, display, LABELS, singles, {"p": "lamp", "nextp": "desk lamp"})
    for mode in api["modes"]:
        assert totals[mode] == {
            "correct": 0,
            "wrong": 1,
            "withheld": 5,
            "unbound_names": 0,
        }


def test_absence_and_unknown_still_count_all_opportunities():
    empty = score([], [], LABELS, {}, {})
    unknown = score(
        [_run()], [[1, 2, 3]] * 65, LABELS, {"a": None, "b": None}, {"p": None}
    )
    assert empty == unknown
    for counts in empty.values():
        assert counts == {"correct": 0, "wrong": 0, "withheld": 6, "unbound_names": 0}


@pytest.mark.parametrize("broken", [[None, 2, 3], [2, 1, 3], [1, 1, 3], [3, 2, 1]])
def test_one_bad_frame_including_between_selected_crops_denies_credit(broken):
    display = [[1, 2, 3] for _ in range(65)]
    display[12] = broken
    result = score(
        [_run()],
        display,
        LABELS,
        {"a": "desk lamp", "b": "desk lamp"},
        {"p": "desk lamp"},
    )
    for counts in result.values():
        assert counts == {"correct": 0, "wrong": 0, "withheld": 6, "unbound_names": 1}


def test_names_cannot_cross_a_gap_and_each_valid_return_can_score():
    display = [[1, 2, 3] for _ in range(65)]
    runs = [_run(22, 30), _run(29, 50), _run(56, 65)]
    result = score(
        runs, display, LABELS, {"a": "desk lamp", "b": "desk lamp"}, {"p": "desk lamp"}
    )
    for counts in result.values():
        assert counts == {"correct": 2, "wrong": 0, "withheld": 4, "unbound_names": 1}


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    # Narrow the camera list, preserving both clips and every real grading step.
    monkeypatch.setitem(api["replay"]["pair"], "CAMERAS", ["go2"])
    root, reports = tmp_path / "frames", tmp_path / "reports"
    reports.mkdir()
    manifest = {}
    for clip in ("go2-0", "go2-1"):
        folder = root / clip
        folder.mkdir(parents=True)
        data, truth = independent_pair()
        data.update(clip=clip, start_frame=0, temporal_pairs=True)
        for i in range(65):
            Image.new("RGB", (60, 16), (i, 33, 71)).save(folder / f"{i}.png")
        (folder / "truth.json").write_text(json.dumps(truth))
        (reports / f"{clip}.json").write_text(json.dumps(data))
        manifest[clip] = api["prepare"](folder, data["rows"])
    runs = [r for group in manifest.values() for r in group]
    singles = _results({v["crop"] for r in runs for v in r["views"]})
    paired = _results({r["panel"] for r in runs if r["panel"]}, paired=True)
    return root, reports, manifest, singles, paired


def test_full_clip_grade_counts_exposures_not_model_calls(evidence):
    result = grade(*evidence)
    assert result["offline"] is True
    assert result["runs"] == 14
    assert result["totals"]["all"] == result["totals"]["go2"]
    assert result["totals"]["all"]["single"] == {
        "correct": 6,
        "wrong": 6,
        "withheld": 0,
        "unbound_names": 0,
    }
    assert result["totals"]["all"]["unanimous"] == {
        "correct": 2,
        "wrong": 2,
        "withheld": 8,
        "unbound_names": 0,
    }
    assert result["single"]["calls"] == evidence[3]["count"]


@pytest.mark.parametrize(
    "damage",
    [
        "missing_clip",
        "missing_prompt",
        "wrong_prompt",
        "wrong_pixels",
        "missing_manifest",
        "wrong_checkpoint",
        "pixels",
        "forged_frame",
        "wrong_clip",
        "assignments",
        "failed_pair",
        "missing_exposure",
    ],
)
def test_tampered_evidence_cannot_be_graded(evidence, damage):
    root, reports, manifest, _, paired = evidence
    clip = "go2-0"
    path = reports / f"{clip}.json"
    source = json.loads(path.read_text())
    view = manifest[clip][0]["views"][0]
    png = root / clip / (str(view["frame"]) + ".png")
    if damage == "missing_clip":
        path.unlink()
    elif damage == "missing_manifest":
        manifest.pop(clip)
    elif damage == "wrong_checkpoint":
        paired["model_dir"] = "other"
    elif damage == "missing_prompt":
        del paired["instruction_sha256"]
    elif damage == "wrong_prompt":
        paired["instruction_sha256"] = evidence[3]["instruction_sha256"]
    elif damage == "wrong_pixels":
        paired["results"][0]["pixels_sha256"] = "0" * 64
    elif damage == "pixels":
        Image.new("RGB", (60, 16), (200, 99, 88)).save(png)
    elif damage == "missing_exposure":
        png.unlink()
    elif damage == "forged_frame":
        view["frame"] += 1
    elif damage == "failed_pair":
        paired["results"][0]["error"] = "timeout"
    else:
        if damage == "wrong_clip":
            source["clip"] = "go2-1"
        else:
            source["rows"][29]["matched"] = [2, 1, 3]
        path.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        grade(*evidence)


@pytest.mark.parametrize("change", [{"count": True}, {"errors": False}])
def test_boolean_totals_are_invalid(change):
    data = _results(["a"])
    data.update(change)
    with pytest.raises(ValueError):
        api["_captions"](data, {"a"})


@pytest.mark.parametrize(
    ("arm", "shape"),
    [
        ("single", None),
        ("paired", None),
        ("single", [456, 224]),
        ("paired", [224, 224]),
        ("single", [112, 448]),
        ("paired", [224, 456]),
    ],
)
def test_grade_rejects_missing_or_reshaped_images_even_with_matching_digest(
    evidence, arm, shape
):
    _, _, _, single, paired = evidence
    # Alter only the last record. A digest of RGB bytes alone cannot bind shape.
    row = (single if arm == "single" else paired)["results"][-1]
    if shape is None:
        del row["pixel_size"]
    else:
        row["pixel_size"] = shape
    with pytest.raises(ValueError, match="dimensions"):
        grade(*evidence)
