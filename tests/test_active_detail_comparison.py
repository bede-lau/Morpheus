import json
import runpy
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_revisit_occupied import independent_pair

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
DETAIL = runpy.run_path(str(SCRIPTS / "compare-active-detail.py"))
NAME = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))


def write(path, data):
    path.write_text(json.dumps(data))


def read(path):
    return json.loads(path.read_text())


def exposure(rgb):
    # Sample a deterministic subpixel signal not present in the native raster.
    detail = np.repeat(np.repeat(rgb, 3, axis=0), 3, axis=1).astype(np.int16)
    detail[::3, :, 0] += 12
    detail[1::3, :, 0] -= 12
    return detail.astype(np.uint8)


@pytest.fixture
def clips(tmp_path):
    root, reports = tmp_path / "frames", tmp_path / "reports"
    reports.mkdir()
    truths = {}
    for seed, camera in enumerate(("go2", "panda")):
        report, truth = independent_pair()
        clip = camera + "-0"
        folder = root / clip
        folder.mkdir(parents=True)
        truth.update(camera=camera, objects=["desk-lamp", "canvas-shoe", "control"])
        report.update(clip=clip, camera=camera, start_frame=0)
        rng = np.random.default_rng(seed)
        textures = rng.integers(55, 180, (3, 20, 20, 3), dtype=np.uint8)
        for t, (row, boxes) in enumerate(
            zip(report["rows"], truth["frames"], strict=True)
        ):

            def move(box, shift=t % 8 + 10):
                a, b, c, d = box
                return [2 * a + shift, 2 * b + 10, 2 * c + shift, 2 * d + 10]

            boxes[:] = [move(box) if box else None for box in boxes]
            for track in row["tracks"]:
                track["box"] = move(track["box"])
            rgb = np.full((52, 156, 3), 127, np.uint8)
            for i, box in enumerate(boxes):
                if box:
                    a, b, c, d = box
                    rgb[b:d, a:c] = textures[i] + t // 2
            Image.fromarray(rgb).save(folder / f"{t}.png")
        truths[folder / "truth.json"] = truth
        write(reports / f"{clip}.json", report)
    planner = DETAIL["_prepare_batch"]
    _, plan = planner(
        root, reports, DETAIL["_script"]("ablate-temporal-context"), plan_only=True
    )
    for clip, requests in plan.items():
        for t in {r["frame"] for r in requests}:
            folder = root / clip
            with Image.open(folder / f"{t}.png") as native:
                Image.fromarray(exposure(np.asarray(native))).save(
                    folder / f"detail-{t}.png"
                )
    return root, reports, truths, plan


@pytest.fixture
def replay(clips, tmp_path, monkeypatch):
    root, reports, truths, _ = clips
    staged, captions, model = (
        tmp_path / name for name in ("staged", "captions", "model")
    )
    model.mkdir()
    write(model / "config.json", {})
    DETAIL["stage"](root, reports, staged)
    replies = []
    for arm in DETAIL["ARMS"]:
        for runs in read(staged / arm / "manifest.json").values():
            for run in runs:
                if run["id"] == 1 and run["start"] == 29:
                    text = "desk lamp" if arm == "detail" else "unknown"
                elif run["id"] == 2 and run["start"] == 29:
                    text = "canvas shoe" if arm == "native" else "bottle"
                elif run["id"] == 1 and run["start"] == 56:
                    text = "desk lamp" if arm == "detail" else "unknown"
                else:
                    text = "unknown"
                replies.extend((v["crop"], text) for v in run["views"])
    replies = iter(replies)
    backend = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")

    def load(path, *, local_files_only, trust_remote_code):
        assert path == str(model) and local_files_only and not trust_remote_code
        return SimpleNamespace(config={}), None

    def template(processor, config, prompt, *, num_images):
        assert prompt == NAME["TEMPORAL_CONTEXT_PROMPT"] and num_images == 1
        assert not list(root.glob("*/truth.json"))
        return prompt

    def generate(model, processor, prompt, *, image, **options):
        digest, reply = next(replies)
        (crop,) = image
        assert crop.size == (224, 224) and not crop.info
        assert sha256(crop.tobytes()).hexdigest() + ".png" == digest
        return reply

    backend.load = load
    backend.generate = generate
    prompts.apply_chat_template = template
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    DETAIL["caption"](staged, model, captions)
    assert next(replies, None) is None
    for path, truth in truths.items():
        write(path, truth)
    return root, reports, staged, captions


def test_paired_offline_replay(replay):
    result = DETAIL["grade"](*replay)
    for scope, n in (("go2", 1), ("panda", 1), ("all", 2)):
        totals = result["totals"][scope]
        assert totals["native"]["strict_matches"] == n
        assert totals["detail"]["strict_matches"] == 2 * n
        assert totals["delta"]["gained_exact"] == 2 * n
        assert totals["delta"]["lost_exact"] == n
        assert totals["delta"]["gained_false_acceptance"] == n
        assert totals["detail"]["validated_enrollments"] == 0
        costs = totals["requests"]
        assert (
            0
            < costs["detail_crops_captioned"]
            <= costs["fulfilled"]
            == costs["planned"]
        )
        assert costs["planned"] <= costs["request_budget"]
    _, _, staged, _ = replay
    for clip, runs in read(staged / "native" / "manifest.json").items():
        other = read(staged / "detail" / "manifest.json")[clip]
        for native, detail in zip(runs, other, strict=True):
            for a, b in zip(native["views"], detail["views"], strict=True):
                assert (a["frame"], a["box"]) == (b["frame"], b["box"])
                assert a["crop"] != b["crop"]


@pytest.mark.parametrize("drift", ["pixels", "truth", "extra-frame"])
def test_regenerated_captures_are_checked_before_grading(replay, tmp_path, drift):
    root, _, _, _ = replay
    archive = tmp_path / "archive"
    shutil.copytree(root, archive, ignore=shutil.ignore_patterns("detail-*.png"))
    assert DETAIL["grade"](*replay, archive_root=archive) == DETAIL["grade"](*replay)
    # Frame zero is not requested, so only the full archive check detects drift.
    if drift == "pixels":
        path = root / "go2-0" / "0.png"
        with Image.open(path) as image:
            changed = image.copy()
        changed.putpixel((0, 0), (1, 2, 3))
        changed.save(path)
        reason = "native pixels differ"
    elif drift == "truth":
        path = root / "go2-0" / "truth.json"
        path.write_text(path.read_text() + "\n")
        reason = "truth differs"
    else:
        shutil.copyfile(root / "go2-0" / "0.png", root / "go2-0" / "65.png")
        reason = "complete native timeline"
    with pytest.raises(ValueError, match=reason):
        DETAIL["grade"](*replay, archive_root=archive)


def test_reuses_only_matching_native_report(replay, tmp_path, monkeypatch):
    _, _, staged, captions = replay
    native = captions / "native.json"
    model = Path(read(native)["model_dir"])
    original = sys.modules["mlx_vlm"]
    expected = read(captions / "detail.json")
    replies = iter(
        (view["crop"], vote)
        for run in expected["results"]
        for view, vote in zip(run["views"], run["votes"], strict=True)
    )

    def detail_only(model, processor, prompt, *, image, **options):
        digest, vote = next(replies)
        assert sha256(image[0].tobytes()).hexdigest() + ".png" == digest
        return vote

    monkeypatch.setattr(original, "generate", detail_only)
    monkeypatch.setattr(
        sys.modules["mlx_vlm.prompt_utils"],
        "apply_chat_template",
        lambda *args, **kwargs: NAME["TEMPORAL_CONTEXT_PROMPT"],
    )
    reused = tmp_path / "reused"
    DETAIL["caption"](staged, model, reused, baseline_captions=native)
    assert read(reused / "native.json") == read(native)
    assert next(replies, None) is None
    with pytest.raises(ValueError):
        DETAIL["caption"](
            staged,
            model,
            tmp_path / "rejected",
            baseline_captions=captions / "detail.json",
        )


def test_no_detail_does_not_load_a_model(clips, tmp_path):
    root, reports, truths, _ = clips
    for path in root.glob("*/detail-*.png"):
        path.unlink()
    stage, captions = tmp_path / "empty-stage", tmp_path / "empty-captions"
    DETAIL["stage"](root, reports, stage)
    DETAIL["caption"](stage, tmp_path / "nonexistent-model", captions)
    for path, truth in truths.items():
        write(path, truth)
    totals = DETAIL["grade"](root, reports, stage, captions)["totals"]["all"]
    assert totals["requests"]["planned"] == totals["requests"]["absent"] > 0
    assert totals["requests"]["detail_crops_captioned"] == 0
    assert totals["native"]["abstentions"] == totals["detail"]["abstentions"] == 12


def test_missing_invalid_and_misregistered_are_not_captionable(clips, tmp_path):
    root, reports, _, plan = clips
    folder = root / "go2-0"
    absent, native, shifted, resized = sorted({r["frame"] for r in plan[folder.name]})[
        :4
    ]
    (folder / f"detail-{absent}.png").unlink()
    for frame, method in (
        (native, "native"),
        (shifted, "shifted"),
        (resized, "resized"),
    ):
        with Image.open(folder / f"{frame}.png") as image:
            rgb = np.asarray(image)
            if method == "native":
                pixels = rgb
            elif method == "shifted":
                pixels = np.roll(exposure(rgb), 42, axis=1)
            else:
                pixels = np.asarray(
                    image.resize(
                        (3 * image.width, 3 * image.height), Image.Resampling.BICUBIC
                    )
                )
        Image.fromarray(pixels).save(folder / f"detail-{frame}.png")
    staged = tmp_path / "negative"
    DETAIL["stage"](root, reports, staged)
    requests = [
        r
        for run in read(staged / "manifest.json")[folder.name]
        for r in run["requests"]
    ]
    for frame, status in (
        (absent, "absent"),
        (native, "invalid_resolution_or_file"),
        (shifted, "misregistered"),
        (resized, "no_independent_detail"),
    ):
        at_frame = [r for r in requests if r["frame"] == frame]
        assert at_frame and all(
            r["status"] == status and "detail" not in r for r in at_frame
        )
    for arm in DETAIL["ARMS"]:
        views = [
            v["frame"]
            for r in read(staged / arm / "manifest.json")[folder.name]
            for v in r["views"]
        ]
        assert not set(views) & {absent, native, shifted, resized}


@pytest.mark.parametrize("kind", ["detail", "manifest", "prompt"])
def test_stale_evidence_rejected(replay, kind):
    root, _, staged, captions = replay
    path = staged / "manifest.json"
    manifest = read(path)
    request = next(
        r
        for run in manifest["go2-0"]
        for r in run["requests"]
        if r["status"] == "fulfilled"
    )
    if kind == "detail":
        path = root / "go2-0" / f"detail-{request['frame']}.png"
        with Image.open(path) as image:
            changed = image.copy()
        changed.putpixel((0, 0), (1, 2, 3))
        changed.save(path)
    elif kind == "manifest":
        request["frame"] += 1
        write(path, manifest)
    else:
        path = captions / "detail.json"
        data = read(path)
        data["instruction_sha256"] = "0" * 64
        write(path, data)
    with pytest.raises(ValueError):
        DETAIL["grade"](*replay)


@pytest.mark.parametrize(
    "barrier", ["partial", "gap", "identity_disputed", "vocabulary_conflict", "swap"]
)
def test_causal_budget_and_reset(barrier):
    rng = np.random.default_rng(3)
    seen = []
    rows = []
    texture = rng.integers(45, 210, (16, 16, 3), dtype=np.uint8)
    for t in range(14):
        track = {"id": 3, "box": [8 + t, 8, 24 + t, 24]}
        if t == 6 and barrier not in ("gap", "swap"):
            track[barrier] = True
        rows.append({"tracks": [] if t == 6 and barrier == "gap" else [track]})

    def frames():
        for t in range(14):
            seen.append(t)
            rgb = np.full((40, 48, 3), 127, np.uint8)
            rgb[8:24, 8 + t : 24 + t] = (
                240 - texture if barrier == "swap" and t >= 6 else texture
            )
            yield rgb

    planner = DETAIL["_plan"](rows, frames(), cap=3)
    assert next(planner)[-1] == [] and seen == [0]
    assert next(planner)[-1][0]["frame"] == 1 and seen == [0, 1]
    requests = [r for _, _, _, group in planner for r in group]
    assert [r["frame"] for r in requests] == [5, 7 if barrier == "swap" else 8]
    assert [r["start"] for r in requests] == [0, 6 if barrier == "swap" else 7]
