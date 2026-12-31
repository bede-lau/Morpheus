"""Verify panel admission and timing independently of the single-view grader."""

import json
import runpy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from test_paired_orbits import api, fixture
from test_revisit_occupied import independent_pair
from test_track_captioning import _results

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def orbit_report(tmp_path, monkeypatch):
    first, other = tmp_path / "first", tmp_path / "other"
    for folder in (first, other):
        rows = fixture(folder)
        for i, row in enumerate(rows):
            # Opposite trials disagree. Five paired exposures disagree as well.
            color = (225, i, 20) if i % 2 else (20, i, 225)
            if folder == other and i % 2 == 0 and i < 10:
                color = (20, i, 20)
            image = Image.new("RGB", (224, 224), color)
            image.putpixel((0, 0), (0, 0, int(folder == other)))
            row["path"] = sha256(image.tobytes()).hexdigest() + ".png"
            image.save(folder / "images" / row["path"])
        (folder / "manifest.json").write_text(json.dumps(rows))

    def run_path(path):
        if Path(path).name != "compare-orbits.py":
            return runpy.run_path(path)
        bound = [
            {"clip": row["clip"], "expected": "mug" if i % 2 else "box"}
            for i, row in enumerate(rows)
        ]
        return {"compare": lambda *_: {"rows": bound, "metrics": {}}}

    grade = api["grade"]
    monkeypatch.setitem(grade.__globals__, "runpy", SimpleNamespace(run_path=run_path))
    prompt = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))["PAIRED_PROMPT"]
    results, withheld = [], []
    for clip, kind, key, _ in api["batches"](first, other):
        skip = kind == "negative" or clip in {f"rig{i}-0" for i in range(5)}
        if skip:
            withheld.append(key[:-4])
        results.append(
            {
                "path": key,
                "pixels_sha256": key[:-4],
                "pixel_size": [456, 224],
                "name": "unknown",
                "elapsed_s": 1.0 if skip else 0.02,
                "error": None,
            }
        )
    report = {
        "count": 40,
        "errors": 0,
        "error": None,
        "model_dir": "local",
        "results": results,
        "withheld_panels": withheld,
        "instruction_sha256": sha256(prompt.encode()).hexdigest(),
    }
    model = tmp_path / "single.json"
    model.write_text(json.dumps({"model_dir": "local"}))
    names = tmp_path / "pairs.json"

    def check(**kwargs):
        names.write_text(json.dumps(report))
        return grade(
            SCRIPTS, first, other, None, None, model, model, names, True, **kwargs
        )

    return report, check


def test_guard_counts_called_abstentions_but_excludes_vetoes(orbit_report):
    report, check = orbit_report
    result = check(guard_panel=True)
    positive, negative = result["metrics"]["paired"], result["negatives"]
    assert positive["processed"] == negative["processed"] == 20
    assert positive["calls"] == 15 and positive["named"] == 0
    assert positive["model_p50_p95_ms"] == [20, 20]
    assert negative["calls"] == 0 and negative["model_p50_p95_ms"] is None
    assert negative["confirmed_different"] == 20
    with pytest.raises(ValueError, match="explicit"):
        check()

    # Keep the same count and every name unknown, but exchange one veto.
    report["withheld_panels"][0] = report["results"][2]["pixels_sha256"]
    with pytest.raises(ValueError, match="recomputed"):
        check(guard_panel=True)


def test_legacy_orbit_timing_and_shape_are_unchanged(orbit_report):
    report, check = orbit_report
    del report["withheld_panels"]
    result = check()
    assert result["metrics"]["paired"]["model_p50_p95_ms"] == [20, 1000]
    assert "processed" not in result["metrics"]["paired"]
    assert "model_p50_p95_ms" not in result["negatives"]
    with pytest.raises(ValueError):
        check(guard_panel=True)


def test_neutral_orbit_requires_guard_and_counts_both_votes(orbit_report):
    report, check = orbit_report
    with pytest.raises(ValueError, match="requires --guard-panel"):
        check(neutral_prompt=True)
    with pytest.raises(ValueError, match="Wrong prompt"):
        check(guard_panel=True, neutral_prompt=True)

    prompt = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))["PROMPT"]
    report["instruction_sha256"] = sha256(prompt.encode()).hexdigest()
    report["caption_calls"] = 30
    for row in report["results"]:
        veto = row["pixels_sha256"] in report["withheld_panels"]
        row["votes"] = [] if veto else ["mug", "box"]
    report["results"][2].update(name="mug", votes=["mug", "mug"])
    result = check(guard_panel=True, neutral_prompt=True)
    positive, negative = result["metrics"]["paired"], result["negatives"]
    assert positive["processed"] == negative["processed"] == 20
    assert positive["calls"] == 30 and positive["strict"] == 1
    assert positive["panel_p50_p95_ms"] == [20, 20]
    assert negative["calls"] == 0 and negative["panel_p50_p95_ms"] is None
    assert "model_p50_p95_ms" not in positive and "model_p50_p95_ms" not in negative
    with pytest.raises(ValueError, match="Wrong prompt"):
        check(guard_panel=True)
    report["caption_calls"] = 15
    with pytest.raises(ValueError):
        check(guard_panel=True, neutral_prompt=True)


def test_reuse_verifies_original_halves_before_exact_agreement(tmp_path):
    # Exercise the real single-view verifier, including all 20 track bindings.
    grader = runpy.run_path(str(SCRIPTS / "grade-track-views.py"))
    select = runpy.run_path(str(SCRIPTS / "render-track-orbits.py"))["select"]
    root, reports, first, other = (
        tmp_path / p for p in ("root", "reports", "first", "other")
    )
    reports.mkdir()
    for folder in (first, other):
        (folder / "images").mkdir(parents=True)
    records = [[], []]
    cameras = sorted(grader["replay"]["pair"]["CAMERAS"])
    for i in range(20):
        camera = cameras[i // 2]
        clip = f"{camera}-{i % 2}"
        report, truth = independent_pair()
        report.update(camera=camera, clip=clip)
        truth.update(camera=camera)
        run, view = select(report["rows"], i)
        (root / clip).mkdir(parents=True)
        (root / clip / "truth.json").write_text(json.dumps(truth))
        (reports / f"{clip}.json").write_text(json.dumps(report))
        native = Image.new("RGB", (60, 16), (i, 30, 60))
        native.save(root / clip / f"{view['frame']}.png")
        for j, folder in enumerate((first, other)):
            # Only the first right exposure conflicts with its left counterparts.
            color = (20, 20, 225) if j and i == 0 else (225, 20, 20)
            image = Image.new("RGB", (224, 224), color)
            image.putpixel((0, 0), (i, j, 0))
            path = sha256(image.tobytes()).hexdigest() + ".png"
            image.save(folder / "images" / path)
            records[j].append(
                {
                    "clip": clip,
                    "run": run,
                    "path": path,
                    "seed": i,
                    "render_ms": 1,
                    "native_sha256": sha256(native.tobytes()).hexdigest(),
                    "azimuth_offset_deg": -45 if j else 45,
                }
            )
    for folder, rows in zip((first, other), records, strict=True):
        (folder / "manifest.json").write_text(json.dumps(rows))
        names = {
            row["path"]: "cup" if i % 2 else "desk-lamp" for i, row in enumerate(rows)
        }
        if folder == other:
            names[rows[2]["path"]] = "desk lamp"  # Alias only, not an exact vote.
            names[rows[4]["path"]] = "cup"  # Agrees only with the rival trial.
        data = _results(names)
        for row in data["results"]:
            row["name"] = names[row["path"]]
        (folder / "names.json").write_text(json.dumps(data))

    args = (
        SCRIPTS,
        first,
        other,
        root,
        reports,
        first / "names.json",
        other / "names.json",
    )
    options = {
        "negatives": True,
        "guard_panel": True,
        "neutral_prompt": True,
        "reuse_single": True,
    }
    result = api["grade"](*args, **options)
    paired, negative = result["metrics"]["paired"], result["negatives"]
    assert result["metrics"]["agree"]["named"] == 19
    assert paired["named"] == 17 and negative["named"] == 1
    assert result["rows"][5]["negative"] == "cup"
    for metrics in (paired, negative):
        assert metrics["processed"] == 20 and metrics["calls"] == 0
        assert metrics["reused_votes"] == 38 and metrics["panel_p50_p95_ms"] is None

    with pytest.raises(ValueError, match="--names"):
        api["grade"](*args)
    with pytest.raises(ValueError, match="--names"):
        api["grade"](*args, names=tmp_path / "pairs.json", **options)
    for flag in ("neutral_prompt", "guard_panel"):
        with pytest.raises(ValueError, match="requires"):
            api["grade"](*args, **(options | {flag: False}))
    data["results"][0]["pixels_sha256"] = "0" * 64
    (other / "names.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid caption result"):
        api["grade"](*args, **options)
    for invalid in ({}, {"model_dir": "  "}):
        (other / "names.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match="Missing single-view model"):
            api["grade"](*args, **options)
