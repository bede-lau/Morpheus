"""Exercise the fixed matrix without a backend installation or real captures."""

import json
import runpy
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image, PngImagePlugin
from test_revisit_occupied import independent_pair

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
LAB = runpy.run_path(str(SCRIPTS / "ablate-temporal-context.py"))
STAGE = runpy.run_path(str(SCRIPTS / "inspect-track-views.py"))
NAME = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))
BASE = runpy.run_path(str(SCRIPTS / "grade-temporal-context.py"))


def write(path, data):
    path.write_text(json.dumps(data))


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root, reports, staged, model, captions = (
        tmp_path / name for name in ("raw", "reports", "staged", "model", "captions")
    )
    reports.mkdir()
    model.mkdir()
    write(model / "config.json", {})
    truths = {}
    y, x = np.indices((20, 20))
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("hidden", "desk-lamp canvas-shoe")
    for camera in ("go2", "panda"):
        report, truth = independent_pair()
        clip = camera + "-0"
        folder = root / clip
        folder.mkdir(parents=True)
        truth.update(camera=camera, objects=["desk-lamp", "canvas-shoe", "control"])
        report.update(clip=clip, camera=camera, start_frame=0)
        for t, (row, boxes) in enumerate(
            zip(report["rows"], truth["frames"], strict=True)
        ):

            def move(box, shift=t % 5 * 3):
                a, b, c, d = box
                return [2 * a + shift, 2 * b + 5, 2 * c + shift, 2 * d + 5]

            boxes[:] = [move(box) if box else None for box in boxes]
            for track in row["tracks"]:
                track["box"] = move(track["box"])
                if camera == "panda" and track["id"] == 1 and t == 31:
                    track["identity_disputed"] = True
            rgb = np.full((40, 150, 3), 127, np.uint8)
            for i, box in enumerate(boxes):
                if box is not None:
                    a, b, c, d = box
                    rgb[b:d, a:c] = np.where(
                        (x // 3 + y // 3 + t) % 2, 225 - t - 3 * i, 25
                    )[..., None]
            Image.fromarray(rgb).save(folder / f"{t}.png", pnginfo=metadata)
        truths[folder / "truth.json"] = truth
        write(reports / f"{clip}.json", report)

    LAB["main"](
        [
            "stage",
            "--root",
            str(root),
            "--reports",
            str(reports),
            "--output",
            str(staged),
        ]
    )
    # Only the scripted backend knows the intended test outputs.
    responses = {
        "wide_temporal": {(1, 4): "desk lamp", (1, 29): "lamp", (2, 29): "shoe"},
        "wide_neutral": {(1, 29): "desk lamp", (2, 29): "canvas shoe"},
        "tight_temporal": {(1, 4): "desk lamp", (1, 29): "desk lamp", (2, 29): "shoe"},
        "tight_neutral": {(1, 4): "lamp", (2, 29): "canvas shoe"},
    }
    script = []
    instructions = {
        "temporal": NAME["TEMPORAL_CONTEXT_PROMPT"],
        "neutral": NAME["PROMPT"],
    }
    for arm, (padding, prompt) in LAB["ARMS"].items():
        for _, runs in sorted(read(staged / padding / "manifest.json").items()):
            for run in runs:
                for view in run["views"]:
                    script.append(
                        (
                            instructions[prompt],
                            view["crop"],
                            responses[arm].get((run["id"], run["start"]), "unknown"),
                        )
                    )
    replies = iter(script)
    backend = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")

    def load(path, *, local_files_only, trust_remote_code):
        assert path == str(model) and local_files_only and not trust_remote_code
        return SimpleNamespace(config={}), None

    def template(processor, config, prompt, *, num_images):
        assert num_images == 1 and prompt in instructions.values()
        assert not list(root.glob("*/truth.json"))
        return prompt

    def generate(model, processor, prompt, *, image, **options):
        instruction, digest, reply = next(replies)
        (crop,) = image
        assert prompt == instruction and crop.size == (224, 224) and not crop.info
        assert sha256(crop.tobytes()).hexdigest() + ".png" == digest
        return reply

    backend.load = load
    backend.generate = generate
    prompts.apply_chat_template = template
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    LAB["main"](
        [
            "caption",
            "--staged",
            str(staged),
            "--model",
            str(model),
            "--output",
            str(captions),
        ]
    )
    assert next(replies, None) is None
    for path, truth in truths.items():
        write(path, truth)
    return SimpleNamespace(root=root, reports=reports, staged=staged, captions=captions)


def grade(lab):
    return LAB["grade"](lab.root, lab.reports, lab.staged, lab.captions)


def test_paired_arms_and_factor_contrasts(lab):
    shared = read(lab.staged / "manifest.json")
    result = grade(lab)
    assert result["clips"] == 2 and result["shared_duplicate_runs_withheld"] == 0
    for arm, (padding, prompt) in LAB["ARMS"].items():
        report = read(lab.captions / f"{arm}.json")
        instruction = NAME[
            "PROMPT" if prompt == "neutral" else "TEMPORAL_CONTEXT_PROMPT"
        ]
        assert report["instruction_sha256"] == sha256(instruction.encode()).hexdigest()
        for row in report["results"]:
            expected = next(
                run
                for run in shared[row["clip"]]
                if (run["id"], run["start"]) == (row["id"], row["start"])
            )
            assert row["views"] == [
                {"frame": view["frame"], "box": view["box"], "crop": view[padding]}
                for view in expected["views"]
            ]
            assert all(view["wide"] != view["tight"] for view in expected["views"])
        total = result["arms"][arm]
        assert total["all"] == total["go2"] + total["panda"]
        assert all(row["validated_enrollments"] == 0 for row in total.values())
    baseline = BASE["grade"](
        lab.root,
        lab.reports,
        lab.staged / "wide" / "manifest.json",
        lab.captions / "wide_temporal.json",
    )
    assert result["arms"]["wide_temporal"] == baseline["totals"]

    comparison = result["comparisons"]["baseline_to_wide_neutral"]["totals"]
    assert comparison["all"]["opportunity_transitions"]["exact->abstention"] == 2
    assert comparison["all"]["opportunity_transitions"]["wrong->exact"] == 3
    assert comparison["all"]["delta"]["gained_exact"] == 3
    assert comparison["all"]["delta"]["lost_exact"] == 2
    assert comparison["all"]["delta"]["lost_wrong"] == 3
    assert comparison["go2"]["delta"]["gained_exact"] == 2
    assert comparison["panda"]["delta"]["gained_exact"] == 1
    assert result["comparisons"]["prompt_at_tight"]["from"] == "tight_temporal"
    assert result["comparisons"]["crop_at_neutral"]["from"] == "wide_neutral"
    tight = result["comparisons"]["baseline_to_tight_neutral"]["totals"]["all"]["delta"]
    assert tight["gained_wrong"] == 2 and tight["lost_wrong"] == 3
    assert tight["gained_false_acceptance"] == 2 and tight["lost_false_acceptance"] == 4


def test_duplicate_tight_exposures_withheld_for_both_paddings(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    y, x = np.indices((20, 20))
    rows = []
    for t in range(5):
        left = 12 + t * 3
        rgb = np.full((50, 80, 3), 127, np.uint8)
        rgb[12:32, left : left + 20] = np.where((x // 3 + y // 3) % 2, 220, 25)[
            ..., None
        ]
        rgb[7, left] = (80 + t, 0, 0)
        Image.fromarray(rgb).save(folder / f"{t}.png")
        rows.append({"tracks": [{"id": 1, "box": [left, 12, left + 20, 32]}]})
    (run,) = LAB["_prepare"](folder, rows, STAGE)
    a, b = run["views"]
    assert a["wide"] != b["wide"] and a["tight"] == b["tight"]
    assert run["duplicate_pixels"]
    for padding in ("wide", "tight"):
        assert LAB["_projection"]({"clip": [run]}, padding)["clip"][0]["views"] == []


@pytest.mark.parametrize(
    ("tamper", "error"),
    [
        ("swap-prompts", "instruction"),
        ("swap-caption-padding", "stale caption run"),
        ("swap-crop-dirs", "Invalid ablation evidence"),
        ("crop-size", "Invalid staged temporal pixels"),
        ("stale-frame", "recomputed views"),
        ("shared-manifest", "recomputed views"),
        ("padding-manifest", "shared views"),
        ("ownership", "assignments disagree"),
        ("model", "checkpoints differ"),
        ("missing-arm", "one caption report"),
    ],
)
def test_tampered_ablation_rejected(lab, tamper, error):
    wide = lab.captions / "wide_temporal.json"
    tight = lab.staged / "tight"
    master = lab.staged / "manifest.json"
    view = read(master)["go2-0"][0]["views"][0]
    if tamper in ("swap-prompts", "swap-caption-padding"):
        other = "wide_neutral" if tamper == "swap-prompts" else "tight_temporal"
        write(wide, read(lab.captions / f"{other}.json"))
    elif tamper == "swap-crop-dirs":
        wide_crops = lab.staged / "wide" / "temporal"
        spare = lab.staged / "spare"
        wide_crops.rename(spare)
        (tight / "temporal").rename(wide_crops)
        spare.rename(tight / "temporal")
    elif tamper == "crop-size":
        Image.new("RGB", (112, 448)).save(tight / "temporal" / view["tight"])
    elif tamper == "stale-frame":
        Image.new("RGB", (150, 40)).save(lab.root / "go2-0" / f"{view['frame']}.png")
    elif tamper.endswith("manifest"):
        path = master if tamper == "shared-manifest" else tight / "manifest.json"
        manifest = read(path)
        manifest["go2-0"][0]["views"][0]["frame"] += 1
        write(path, manifest)
    elif tamper == "ownership":
        path = lab.reports / "go2-0.json"
        report = read(path)
        report["rows"][4]["matched"][0] = None
        write(path, report)
    elif tamper == "model":
        data = read(wide)
        data["model_dir"] += "-different"
        write(wide, data)
    else:
        wide.unlink()
    with pytest.raises(ValueError, match=error):
        grade(lab)


def test_neutral_prompt_requires_temporal_mode(tmp_path):
    with pytest.raises(ValueError, match="requires temporal context"):
        NAME["run"](tmp_path, tmp_path, neutral_prompt=True)
