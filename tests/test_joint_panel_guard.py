"""Exercise joint captions with synthetic camera panels and a scripted backend."""

import runpy
import sys
from hashlib import sha256

import numpy as np
import pytest
import test_name_camera_crops as existing
import test_track_captioning as track
from PIL import Image

crops = existing.crops
workspace = existing.workspace
mlx = existing.mlx
evidence = track.evidence
grade_captions = runpy.run_path(str(existing.SCRIPT.with_name("grade-track-views.py")))[
    "_captions"
]


def panel(left, right):
    image = Image.new("RGB", (456, 224), (127, 127, 127))
    image.paste(Image.fromarray(left))
    image.paste(Image.fromarray(right), (232, 0))
    return image


@pytest.fixture
def backend(monkeypatch, mlx):
    monkeypatch.setattr(
        sys.modules["mlx_vlm.prompt_utils"],
        "apply_chat_template",
        lambda model, config, prompt, **kwargs: prompt,
    )
    return mlx.module


@pytest.fixture
def generated(monkeypatch, backend):
    calls = []

    def generate(model, processor, prompt, *, image, **kwargs):
        (joint,) = image
        assert prompt == crops.PAIRED_PROMPT and joint.size == (456, 224)
        calls.append(joint.tobytes())
        return "A flask."

    monkeypatch.setattr(backend, "generate", generate)
    return calls


def synthetic_views():
    y, x = np.indices((224, 224))
    checks = (x // 16 + y // 16) % 2
    original = np.array([[110, 20, 20], [230, 180, 50]], np.uint8)[checks]
    mismatch = np.array([[5, 22, 130], [40, 215, 230]], np.uint8)[checks]
    covered = original.copy()
    covered[32:-32, 32:-32] = original.mean(axis=(0, 1))
    variants = [np.roll(original, 5, axis=1), original + 20, np.rot90(original)]
    return original, variants, [mismatch, covered]


@pytest.mark.parametrize("reverse", [False, True])
def test_guard_only_sends_compatible_panels_to_joint_captioner(
    workspace, generated, reverse
):
    original, variants, conflicts = synthetic_views()
    pixels = []
    for i, other in enumerate([*variants, *conflicts]):
        image = panel(other, original) if reverse else panel(original, other)
        image.save(workspace.images / f"{i}.png")
        pixels.append(image.tobytes())

    baseline = crops.run(workspace.model_dir, workspace.images, paired=True)
    assert generated == pixels
    assert "withheld_panels" not in baseline
    assert all(row["name"] == "flask" for row in baseline["results"])
    generated.clear()
    assert crops.main([*workspace.args, "--paired", "--guard-panel"]) == 0
    report = workspace.report()
    rows = report["results"]
    assert "caption_calls" not in report and all("votes" not in row for row in rows)
    assert report["withheld_panels"] == [
        sha256(data).hexdigest() for data in pixels[len(variants) :]
    ]
    assert generated == pixels[: len(variants)]
    assert [r["name"] for r in rows] == ["flask"] * len(variants) + ["unknown"] * 2
    for row, data in zip(rows, pixels, strict=True):
        assert row["error"] is None
        assert row["pixels_sha256"] == sha256(data).hexdigest()


@pytest.mark.parametrize("neutral", [False, True])
def test_guard_reports_malformed_panels_as_errors(workspace, generated, neutral):
    left = np.full((224, 224, 3), 30, np.uint8)
    panel(left, left).save(workspace.images / "duplicate.png")
    panel(left, np.full_like(left, 127)).save(workspace.images / "missing.png")
    broken = panel(left, left + 20)
    broken.putpixel((230, 10), (0, 0, 0))
    broken.save(workspace.images / "divider.png")
    Image.fromarray(left).save(workspace.images / "single.png")
    report = crops.run(
        workspace.model_dir,
        workspace.images,
        paired=True,
        guard_panel=True,
        neutral_prompt=neutral,
    )
    if neutral:
        assert report["caption_calls"] == 0
        assert all(row["votes"] == [] for row in report["results"])
    assert report["error"] is None and report["withheld_panels"] == []
    assert not generated and report["errors"] == report["count"] == 4
    assert all(r["name"] == "unknown" and r["error"] for r in report["results"])


@pytest.mark.parametrize(
    "options", [[], ["paired", "independent_views"], ["paired", "specific_type"]]
)
def test_guard_requires_joint_paired_mode(workspace, mlx, options):
    Image.new("RGB", (456, 224)).save(workspace.images / "panel.png")
    flags = ["--" + option.replace("_", "-") for option in options]
    with pytest.raises(SystemExit) as exc:
        crops.main([*workspace.args, "--guard-panel", *flags])
    assert exc.value.code == 2 and not workspace.output.exists()
    with pytest.raises(ValueError):
        crops.run(
            workspace.model_dir,
            workspace.images,
            guard_panel=True,
            **dict.fromkeys(options, True),
        )
    assert not mlx.calls


def stage_panels(workspace, *, all_withheld=False):
    original, variants, conflicts = synthetic_views()

    def stage(other):
        image = panel(original, other)
        path = sha256(image.tobytes()).hexdigest() + ".png"
        image.save(workspace.images / path)
        return path

    withheld = {stage(other) for other in conflicts}
    expected = withheld.copy()
    if not all_withheld:
        expected.add(stage(variants[0]))
    return expected, withheld


def guarded_inputs(workspace, *, all_withheld=False, neutral_prompt=False):
    expected, withheld = stage_panels(workspace, all_withheld=all_withheld)
    data = crops.run(
        workspace.model_dir,
        workspace.images,
        paired=True,
        guard_panel=True,
        neutral_prompt=neutral_prompt,
    )
    return data, expected, withheld


@pytest.mark.parametrize("all_withheld", [True, False])
def test_grade_counts_only_actual_joint_inferences(workspace, generated, all_withheld):
    data, expected, withheld = guarded_inputs(workspace, all_withheld=all_withheld)
    for row in data["results"]:
        row["elapsed_s"] = 0.001 if row["path"] in withheld else 0.125
    names, stats = grade_captions(data, expected, withheld_panels=withheld)
    assert stats["processed"] == len(expected)
    assert stats["calls"] == len(generated) == (0 if all_withheld else 1)
    assert stats["median_ms"] == (None if all_withheld else 125)
    assert {key for key, name in names.items() if name is None} == withheld
    with pytest.raises(ValueError):
        grade_captions(data, expected)


@pytest.mark.parametrize(
    "mutation", ["missing", "altered", "extra", "duplicate", "named"]
)
def test_grade_rejects_inconsistent_guard_evidence(workspace, generated, mutation):
    data, expected, withheld = guarded_inputs(workspace)
    recorded = data["withheld_panels"]
    if mutation == "missing":
        del data["withheld_panels"]
    elif mutation == "altered":
        recorded[0] = next(iter(expected - withheld)).removesuffix(".png")
    elif mutation == "extra":
        recorded.append("0" * 64)
    elif mutation == "duplicate":
        recorded.append(recorded[0])
    else:
        next(r for r in data["results"] if r["path"] in withheld)["name"] = "flask"
    with pytest.raises(ValueError):
        grade_captions(data, expected, withheld_panels=withheld)


@pytest.fixture
def staged_guard(evidence, tmp_path):
    root, reports, manifest, _, _ = evidence
    # Change one camera exposure before staging, leaving all assignments fixed.
    run = next(r for r in manifest["go2-0"] if r["panel"] and r["id"] == 1)
    frame = run["views"][0]["frame"]
    Image.new("RGB", (60, 16), (255, 30, 0)).save(root / "go2-0" / f"{frame}.png")
    staged = tmp_path / "staged"
    stage = runpy.run_path(str(existing.SCRIPT.with_name("inspect-track-views.py")))
    manifest = stage["stage"](root, reports, staged)
    single = track._results({p.name for p in (staged / "single").glob("*.png")})
    return root, reports, manifest, single, staged / "paired"


def test_guarded_grade_recomputes_vetoes_from_staged_rgb(staged_guard):
    root, reports, manifest, single, panel_dir = staged_guard
    paths = list(panel_dir.glob("*.png"))
    paired = track._results({p.name for p in paths}, name="unknown", paired=True)
    vetoes = [
        p.stem
        for p in paths
        if crops.panel_conflict(*crops.split_views(crops.read_pixels(p)))
    ]
    assert vetoes
    paired["withheld_panels"] = vetoes

    def grade():
        return track.grade(
            root,
            reports,
            manifest,
            single,
            paired,
            guard_panel=True,
            panel_dir=panel_dir,
        )

    assert grade()["paired"]["calls"] == len(paths) - len(vetoes)
    paired["withheld_panels"] = []
    with pytest.raises(ValueError, match="vetoes"):
        grade()
    paired["withheld_panels"] = vetoes
    Image.new("RGB", (456, 224)).save(paths[0])
    with pytest.raises(ValueError, match="panel pixels"):
        grade()


@pytest.fixture
def neutral_backend(monkeypatch, backend):
    calls, replies = [], ["A desk lamp!", "The Desk Lamp."]

    def generate(model, processor, prompt, *, image, **kwargs):
        (view,) = image
        calls.append(view.tobytes())
        assert prompt == crops.PROMPT and view.size == (224, 224)
        return replies[len(calls) - 1]

    monkeypatch.setattr(backend, "generate", generate)
    return calls, replies


@pytest.mark.parametrize("second", ["desk lamp", "desk-lamp"])
def test_neutral_guard_votes_before_grading_aliases(workspace, neutral_backend, second):
    calls, replies = neutral_backend
    replies[1] = f"The {second}."
    expected, withheld = stage_panels(workspace)
    flags = ["--paired", "--guard-panel", "--neutral-prompt"]
    assert crops.main([*workspace.args, *flags]) == 0
    data = workspace.report()
    original, variants, _ = synthetic_views()
    assert calls == [original.tobytes(), variants[0].tobytes()]
    assert data["instruction_sha256"] == sha256(crops.PROMPT.encode()).hexdigest()
    names, stats = grade_captions(
        data, expected, withheld_panels=withheld, neutral_prompt=True
    )
    assert data["caption_calls"] == stats["calls"] == len(calls)
    assert stats["processed"] == len(expected) == 3
    with pytest.raises(ValueError):
        grade_captions(data, expected, withheld_panels=withheld)
    for row in data["results"]:
        if row["path"] in withheld:
            assert row["votes"] == [] and row["name"] == "unknown"
        else:
            assert row["votes"] == ["desk lamp", second]
            assert row["name"] == ("desk lamp" if second == "desk lamp" else "unknown")
        assert names[row["path"]] == (None if row["name"] == "unknown" else "desk lamp")


def test_neutral_guard_skips_all_conflicts(workspace, neutral_backend):
    calls, _ = neutral_backend
    data, expected, withheld = guarded_inputs(
        workspace, all_withheld=True, neutral_prompt=True
    )
    _, stats = grade_captions(
        data, expected, withheld_panels=withheld, neutral_prompt=True
    )
    assert not calls and data["caption_calls"] == stats["calls"] == 0
    assert stats["processed"] == 2 and stats["median_panel_ms"] is None


def test_neutral_guard_failed_second_caption_is_an_error(workspace, neutral_backend):
    calls, replies = neutral_backend
    replies[1] = None
    data, expected, withheld = guarded_inputs(workspace, neutral_prompt=True)
    assert len(calls) == data["caption_calls"] == 2 and data["errors"] == 1
    row = next(r for r in data["results"] if r["path"] not in withheld)
    assert row["error"] and row["name"] == "unknown"
    with pytest.raises(ValueError):
        grade_captions(data, expected, withheld_panels=withheld, neutral_prompt=True)


@pytest.mark.parametrize(
    "mutation", ["disagree", "short", "veto_vote", "count", "guard"]
)
def test_neutral_grade_rejects_tampering(workspace, neutral_backend, mutation):
    data, expected, withheld = guarded_inputs(workspace, neutral_prompt=True)
    row = next(r for r in data["results"] if r["path"] not in withheld)
    if mutation == "disagree":
        row["votes"][1] = "desk-lamp"
    elif mutation == "short":
        row["votes"].pop()
    elif mutation == "veto_vote":
        next(r for r in data["results"] if r["path"] in withheld)["votes"] = ["unknown"]
    elif mutation == "count":
        data["caption_calls"] = 1
    else:
        data["withheld_panels"].pop()
    with pytest.raises(ValueError):
        grade_captions(data, expected, withheld_panels=withheld, neutral_prompt=True)


@pytest.fixture
def reuse_evidence(staged_guard):
    root, reports, manifest, single, panel_dir = staged_guard
    # The grader aliases "desk-lamp" and "desk lamp" after exact vote agreement.
    alias = next(r for r in manifest["go2-1"] if r["panel"] and r["id"] == 2)
    key = alias["views"][0]["crop"]
    next(r for r in single["results"] if r["path"] == key)["name"] = "desk lamp"
    return (root, reports, manifest, single), {
        "guard_panel": True,
        "neutral_prompt": True,
        "panel_dir": panel_dir,
    }


def test_reused_singles_match_direct_guarded_votes_before_aliasing(
    reuse_evidence, workspace, backend, monkeypatch
):
    args, options = reuse_evidence
    single = args[-1]
    single["model_dir"] = str(workspace.model_dir)
    replies = {r["pixels_sha256"]: r["name"] for r in single["results"]}

    def generate(*_, image, **kwargs):
        (view,) = image
        return replies[sha256(view.tobytes()).hexdigest()]

    monkeypatch.setattr(backend, "generate", generate)
    paired = crops.run(
        workspace.model_dir,
        options["panel_dir"],
        paired=True,
        guard_panel=True,
        neutral_prompt=True,
    )
    direct = track.grade(*args, paired, **options)
    reused = track.grade(*args, None, **options, reuse_single=True)
    assert reused["totals"] == direct["totals"]
    totals = reused["totals"]["all"]["paired"]
    assert totals["correct"] == 1 and totals["wrong"] == 0
    assert reused["single"] == direct["single"]
    stats = reused["paired"]
    assert stats["processed"] == paired["count"]
    assert stats["calls"] == 0 and stats["median_panel_ms"] is None
    assert stats["reused_votes"] == paired["caption_calls"] > 0
    vetoes = len(paired["withheld_panels"])
    assert vetoes and stats["reused_votes"] == 2 * (stats["processed"] - vetoes)
    with pytest.raises(ValueError):
        track.grade(*args, paired, **options, reuse_single=True)


@pytest.mark.parametrize("missing", ["guard_panel", "neutral_prompt"])
def test_single_reuse_requires_both_flags(reuse_evidence, missing):
    args, options = reuse_evidence
    del options[missing]
    with pytest.raises(ValueError):
        track.grade(*args, None, **options, reuse_single=True)


@pytest.mark.parametrize("damage", ["missing", "digest", "tentative", "model"])
def test_single_reuse_rejects_bad_source_votes(reuse_evidence, damage):
    args, options = reuse_evidence
    single = args[-1]
    row = next(r for r in single["results"] if r["name"] == "desk lamp")
    if damage == "missing":
        single["results"].remove(row)
        single["count"] -= 1
    elif damage == "digest":
        row["pixels_sha256"] = "0" * 64
    elif damage == "model":
        single["model_dir"] = " "
    else:
        row["name"] = "maybe-desk-lamp"
    with pytest.raises(ValueError):
        track.grade(*args, None, **options, reuse_single=True)
