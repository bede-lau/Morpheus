"""Use only synthetic pixels and scripted captions for blind grading."""

import json
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from test_revisit_occupied import independent_pair

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
GRADE = runpy.run_path(str(SCRIPTS / "grade-temporal-context.py"))
STAGE = runpy.run_path(str(SCRIPTS / "inspect-track-views.py"))
NAME = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))


def write(path, data):
    path.write_text(json.dumps(data))


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    root, reports, staged, model = (
        tmp_path / name for name in ("frames", "reports", "staged", "model")
    )
    reports.mkdir()
    model.mkdir()
    write(model / "config.json", {})
    truths = {}
    for camera in ("go2", "panda"):
        report, truth = independent_pair()
        clip = camera + "-0"
        folder = root / clip
        folder.mkdir(parents=True)
        report.update(clip=clip, camera=camera, start_frame=0)
        truth.update(camera=camera, objects=["desk-lamp", "canvas-shoe", "secret-toy"])
        for t, (row, boxes) in enumerate(
            zip(report["rows"], truth["frames"], strict=True)
        ):
            delta = t % 5 * 3

            def move(box, delta=delta):
                return [
                    2 * box[0] + delta,
                    2 * box[1] + 5,
                    2 * box[2] + delta,
                    2 * box[3] + 5,
                ]

            boxes[:] = [move(box) if box else None for box in boxes]
            for track in row["tracks"]:
                track["box"] = move(track["box"])
            row["tracks"] = [
                track
                for track in row["tracks"]
                if not (
                    track["id"] == 1 and t >= 56 or track["id"] == 2 and 10 <= t < 23
                )
            ]
            if t >= 56:
                row["matched"][0] = None
            if 10 <= t < 23:
                row["matched"][1] = None
            if camera == "panda" and t == 31:
                for track in row["tracks"]:
                    if track["id"] == 1:
                        track["identity_disputed"] = True

            rgb = np.full((36, 142, 3), 127, np.uint8)
            y, x = np.indices((20, 20))
            pattern = np.where((x // 3 + y // 3 + t) % 2, 225 - t, 25)
            for i, box in enumerate(boxes):
                if box is None or (i == 1 and t >= 56):
                    continue
                lx, ly, rx, ry = box
                rgb[ly:ry, lx:rx, :] = pattern[..., None]
            rgb[-1, 0] = (t, 0, 0)
            metadata = PngImagePlugin.PngInfo()
            metadata.add_text("truth", "secret-toy canvas-shoe")
            Image.fromarray(rgb).save(folder / f"{t}.png", pnginfo=metadata)
        truths[folder / "truth.json"] = truth
        write(reports / f"{clip}.json", report)

    # Stage and infer before the truth files exist, then release them to grading.
    manifest = STAGE["stage"](root, reports, staged, temporal_context=True)
    for runs in manifest.values():
        assert "secret" not in json.dumps(runs)
    responses = []
    for _, runs in sorted(manifest.items()):
        for run in runs:
            name = {1: "desk lamp", 2: "shoe"}.get(run["id"], "unknown")
            responses.extend([name] * len(run["views"]))
    replies = iter(responses)
    backend = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")
    backend.load = lambda *_, **__: (SimpleNamespace(config={}), None)

    def template(processor, config, prompt, *, num_images):
        assert prompt == NAME["TEMPORAL_CONTEXT_PROMPT"] and num_images == 1
        assert all(label not in prompt for label in ("shoe", "secret-toy", "desk lamp"))
        return prompt

    def generate(model, processor, prompt, *, image, **options):
        assert prompt == NAME["TEMPORAL_CONTEXT_PROMPT"]
        (crop,) = image
        assert crop.size == (224, 224) and not crop.info
        assert not hasattr(crop, "filename")
        return next(replies)

    prompts.apply_chat_template = template
    backend.generate = generate
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    captions = NAME["run"](model, staged, temporal_context=True)
    assert captions["errors"] == 0
    assert next(replies, None) is None
    for path, truth in truths.items():
        write(path, truth)
    path = tmp_path / "captions.json"
    write(path, captions)
    return SimpleNamespace(
        root=root,
        reports=reports,
        staged=staged,
        captions=captions,
        manifest=manifest,
        path=path,
    )


def grade(evidence):
    return GRADE["grade"](
        evidence.root,
        evidence.reports,
        evidence.staged / "manifest.json",
        evidence.path,
    )


def test_end_to_end_camera_breakdown(evidence, capsys):
    result = grade(evidence)
    assert result["clips"] == 2
    control = {
        "opportunities": 6,
        "wrong": 1,
        "missing": 1,
        "abstentions": 2,
        "provisional_suggestions": 4,
        "validated_enrollments": 0,
    }
    assert result["totals"]["go2"] == {
        **control,
        "strict_matches": 2,
        "unbound": 0,
        "false_acceptance": 1,
    }
    assert result["totals"]["panda"] == {
        **control,
        "strict_matches": 1,
        "unbound": 1,
        "abstentions": 3,
        "false_acceptance": 2,
    }
    assert result["totals"]["all"] == {
        k: result["totals"]["go2"][k] + result["totals"]["panda"][k]
        for k in control | {"strict_matches": 0, "unbound": 0, "false_acceptance": 0}
    }
    singletons = [
        row
        for row in evidence.captions["results"]
        if row["id"] == 2 and row["start"] == 9
    ]
    assert len(singletons) == 2
    assert all(row["votes"] == ["shoe"] for row in singletons)
    occluded = [
        row
        for row in evidence.captions["results"]
        if row["id"] == 2 and row["start"] == 56
    ]
    assert len(occluded) == 2
    assert all(not row["views"] and row["name"] == "unknown" for row in occluded)
    GRADE["main"](
        [
            "--root",
            str(evidence.root),
            "--reports",
            str(evidence.reports),
            "--manifest",
            str(evidence.staged / "manifest.json"),
            "--captions",
            str(evidence.path),
        ]
    )
    assert json.loads(capsys.readouterr().out) == result


def test_repeated_wrong_words_never_get_exact_or_enrollment_credit(evidence):
    for row in evidence.captions["results"]:
        if row["name"] == "desk lamp":
            row.update(name="lamp", votes=["lamp"] * len(row["views"]))
    write(evidence.path, evidence.captions)
    totals = grade(evidence)["totals"]["all"]
    assert totals["strict_matches"] == totals["validated_enrollments"] == 0
    assert totals["wrong"] == 5
    assert totals["unbound"] == 1 and totals["false_acceptance"] == 6
    assert totals["provisional_suggestions"] == 8


def test_disagreeing_views_abstain(evidence):
    row = evidence.captions["results"][0]
    row.update(name="unknown", votes=["desk lamp", "mug"])
    for field in ("label_status", "provisional", "validated"):
        row.pop(field)
    write(evidence.path, evidence.captions)
    totals = grade(evidence)["totals"]["go2"]
    assert totals["strict_matches"] == 1 and totals["abstentions"] == 3
    assert totals["false_acceptance"] == 1 and totals["provisional_suggestions"] == 3


def test_empty_track_sequence_reports_missing(evidence, tmp_path):
    for path in evidence.reports.glob("*.json"):
        report = json.loads(path.read_text())
        for row in report["rows"]:
            row.update(tracks=[], matched=[None] * 3)
        write(path, report)
    staged = tmp_path / "empty"
    STAGE["stage"](evidence.root, evidence.reports, staged, temporal_context=True)
    captions = NAME["run"](tmp_path / "no-model", staged, temporal_context=True)
    write(evidence.path, captions)
    result = GRADE["grade"](
        evidence.root, evidence.reports, staged / "manifest.json", evidence.path
    )
    assert result["runs"] == captions["caption_calls"] == 0
    totals = result["totals"]["all"]
    assert totals["opportunities"] == totals["missing"] == 12
    assert all(
        not count
        for key, count in totals.items()
        if key not in ("opportunities", "missing")
    )


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("manifest-id", "recomputed temporal views"),
        ("manifest-start", "recomputed temporal views"),
        ("manifest-frame", "recomputed temporal views"),
        ("manifest-crop", "recomputed temporal views"),
        ("manifest-missing-clip", "Clip population"),
        ("manifest-duplicate-clip", "Duplicate key"),
        ("missing-truth-clip", "Clip population"),
        ("missing-report", "Clip population"),
        ("raw-pixels", "recomputed temporal views"),
        ("crop-pixels", "Invalid staged temporal pixels"),
        ("crop-dimensions", "Invalid staged temporal pixels"),
        ("prompt", "temporal caption instruction"),
        ("caption-frame", "stale caption run"),
        ("caption-digest", "stale caption run"),
        ("caption-missing", "Incomplete temporal caption"),
        ("caption-duplicate", "duplicate or stale"),
        ("caption-disagreement", "disagrees with its votes"),
        ("caption-validation", "provenance"),
        ("caption-vote", "Invalid temporal caption result"),
        ("caption-error", "Invalid temporal caption result"),
        ("forged-assignment", "assignments disagree"),
    ],
)
def test_reject_incomplete_or_tampered_evidence(evidence, tamper, error):
    manifest_path = evidence.staged / "manifest.json"
    first = evidence.manifest["go2-0"][0]
    view = first["views"][0]
    row = evidence.captions["results"][0]
    if tamper == "manifest-id":
        first["id"] += 1
    elif tamper == "manifest-start":
        first["start"] += 1
    elif tamper == "manifest-frame":
        view["frame"] += 1
    elif tamper == "manifest-crop":
        view["crop"] = "0" * 64 + ".png"
    elif tamper == "manifest-missing-clip":
        evidence.manifest.pop("panda-0")
    elif tamper == "manifest-duplicate-clip":
        manifest_path.write_text('{"go2-0": [], "go2-0": []}')
    elif tamper == "missing-truth-clip":
        (evidence.root / "go2-0" / "truth.json").unlink()
    elif tamper == "missing-report":
        (evidence.reports / "go2-0.json").unlink()
    elif tamper == "raw-pixels":
        path = evidence.root / "go2-0" / f"{view['frame']}.png"
        Image.new("RGB", (142, 36)).save(path)
    elif tamper.startswith("crop-"):
        path = evidence.staged / "temporal" / view["crop"]
        size = (224, 224) if tamper == "crop-pixels" else (112, 448)
        Image.new("RGB", size).save(path)
    elif tamper == "prompt":
        evidence.captions["instruction_sha256"] = "0" * 64
    elif tamper == "caption-frame":
        row["views"][0]["frame"] += 1
    elif tamper == "caption-digest":
        row["views"][0]["crop"] = "0" * 64 + ".png"
    elif tamper == "caption-missing":
        evidence.captions["results"].pop()
    elif tamper == "caption-duplicate":
        evidence.captions["results"][-1] = row
    elif tamper == "caption-disagreement":
        row["votes"][0] = "mug"
    elif tamper == "caption-validation":
        row["validated"] = True
    elif tamper == "caption-vote":
        row["votes"][0] = " The Lamp! "
    elif tamper == "caption-error":
        row["error"] = "timeout"
    else:
        path = evidence.reports / "go2-0.json"
        report = json.loads(path.read_text())
        report["rows"][4]["matched"][0] = None
        write(path, report)
    if tamper.startswith("manifest-") and tamper != "manifest-duplicate-clip":
        write(manifest_path, evidence.manifest)
    write(evidence.path, evidence.captions)
    with pytest.raises(ValueError, match=error):
        grade(evidence)
