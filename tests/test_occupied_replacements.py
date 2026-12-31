"""Keep control objects out of replacement counts and reject misaligned pairs."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
api = runpy.run_path(str(SCRIPTS / "build-occupied-replacements.py"))
score = runpy.run_path(str(SCRIPTS / "summarize-continuous.py"))["score"]


@pytest.fixture
def clips(tmp_path, request):
    changed = getattr(request, "param", (0, 1))
    left, right, out = [tmp_path / name for name in ("first", "second", "out")]
    for n, folder in enumerate((left, right)):
        clip = folder / "go2-0"
        clip.mkdir(parents=True)
        frames = []
        for t in range(40):
            rgb = np.full((8, 12, 3), t, dtype=np.uint8)
            boxes = []
            for i, start in enumerate((4, 9, 14)):
                visible = t >= start and (i == 2 or not 23 <= t < 29)
                x = 4 * (1 - i if t >= 29 and i != 2 else i)
                boxes.append([x, 1, x + 3, 7] if visible else None)
                if visible:
                    rgb[1:7, x : x + 3, :] = 70 + i + (60 * n if i in changed else 0)
            frames.append(boxes)
            Image.fromarray(rgb).save(clip / f"{t}.png")
            if t in (15, 24, 29):
                np.savez(
                    clip / f"{t}.npz",
                    rgb=rgb,
                    depth=np.ones((8, 12)),
                    intrinsics=np.eye(3),
                    world_from_camera=np.eye(4),
                )
            if t in (15, 29):
                Image.fromarray(rgb).resize((36, 24)).save(clip / f"detail-{t}.png")
        truth = {
            "camera": "go2",
            "objects": [
                ["pan", "lamp"][i] if n and i in changed else old
                for i, old in enumerate(["bottle", "tea-cup", "book"])
            ],
            "seed": 123,
            "frames": frames,
            "return_frame": 29,
            "miniature": False,
            "textured": True,
            "relocated": True,
            "continuous_distractor": True,
        }
        (clip / "truth.json").write_text(json.dumps(truth))
    return left, right, out


def test_scores_match_real_replacement_order(clips):
    left, right, out = clips
    assert api["build"](*clips) == 1
    clip = out / "go2-0"
    truth = json.loads((clip / "truth.json").read_text())
    assert truth["objects"] == ["bottle", "tea-cup", "book", "pan", "lamp"]
    assert truth["replacements"]
    for p in clip.iterdir():
        if p.suffix == ".json":
            continue
        time = int(p.stem.removeprefix("detail-"))
        assert p.samefile((left if time < 29 else right) / "go2-0" / p.name)
    for reuse in (False, True):
        rows = []
        for t, boxes in enumerate(truth["frames"]):
            assert [b is not None for b in boxes] == [
                4 <= t < 23,
                9 <= t < 23,
                t >= 14,
                t >= 29,
                t >= 29,
            ]
            matched = [
                (1 if reuse and i == 3 else i + 1) if b else None
                for i, b in enumerate(boxes)
            ]
            rows.append(
                {
                    "matched": matched,
                    "tracks": [{"id": i} for i in matched if i],
                    "late_ms": 0,
                }
            )
        counts, _ = score({"rows": rows, "fps": 30, "detector_seconds": []}, truth)
        assert counts["replacement_hits"] == 22 and counts["replacement_frames"] == 11
        assert (
            counts["false_reuse_frames"] == counts["wrong_target_frames"] == 11 * reuse
        )
        assert counts["returns"] == 0
    with pytest.raises(FileExistsError):
        api["build"](*clips)


@pytest.mark.parametrize(
    "field,value",
    [
        ("objects", ["pan", "Tea Cup", "book"]),
        ("objects", ["pan", "lamp", "fork"]),
        ("seed", 124),
        ("camera", "iiwa"),
        ("textured", False),
        ("miniature", True),
        ("return_frame", 30),
        ("continuous_distractor", False),
        ("replacements", True),
        ("relocated", False),
        ("stationary", True),
    ],
)
def test_mismatched_inputs_fail(clips, field, value):
    _, right, out = clips
    p = right / "go2-0/truth.json"
    record = json.loads(p.read_text())
    record[field] = value
    p.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        api["build"](*clips)
    assert not out.exists()


@pytest.mark.parametrize(
    "problem",
    [
        "visible",
        "bad_box",
        "control",
        "gap",
        "pose",
        "intrinsics",
        "depth",
        "nan",
        "rgb",
        "registration",
        "native",
        "detail",
        "small_detail",
    ],
)
def test_invalid_inputs_never_publish_partial_clip(clips, problem):
    _, right, out = clips
    p = right / "go2-0"
    if problem in {"visible", "bad_box", "control"}:
        truth = json.loads((p / "truth.json").read_text())
        if problem == "visible":
            truth["frames"][23][1] = [1, 1, 2, 2]
        else:
            truth["frames"][38][2] = (
                [1, 1, 3, 4] if problem == "control" else [1, 2, 99, 99]
            )
        (p / "truth.json").write_text(json.dumps(truth))
    elif problem in {"pose", "intrinsics", "depth", "nan", "rgb"}:
        path = p / "24.npz"
        with np.load(path) as f:
            data = dict(f)
        if problem == "pose":
            data["world_from_camera"][0, 3] += 0.01
        elif problem == "intrinsics":
            data["intrinsics"][0, 0] += 0.01
        elif problem == "depth":
            data["depth"][0, 0] += 0.02
        elif problem == "nan":
            data["depth"][0, 0] = np.nan
        else:
            data["rgb"][0, 0, 0] += 1
        np.savez(path, **data)
    elif problem == "gap":
        Image.new("RGB", (12, 8)).save(p / "25.png")
    elif problem == "small_detail":
        Image.new("RGB", (12, 8)).save(p / "detail-29.png")
    else:
        (
            p
            / {"native": "15.png", "registration": "29.npz", "detail": "detail-29.png"}[
                problem
            ]
        ).unlink()
    with pytest.raises(ValueError):
        api["build"](*clips)
    assert not out.exists()


def test_all_ten_required_when_specified(clips):
    with pytest.raises(ValueError):
        api["build"](*clips, require_ten=True)
    assert not clips[-1].exists()


@pytest.mark.parametrize("clips", [(0,), (1,)], indirect=True)
def test_one_replacement_keeps_survivor_and_control_owners(clips):
    out = clips[-1]
    with pytest.raises(ValueError):
        api["build"](*clips)
    assert not out.exists()
    assert api["build"](*clips, replace_one=True) == 1
    first, second, truth = [
        json.loads((p / "go2-0/truth.json").read_text()) for p in clips
    ]
    changed = 0 if second["objects"][0] == "pan" else 1
    survivor = 1 - changed
    assert truth["objects"] == first["objects"] + [second["objects"][changed]]
    for reused in (False, True):
        rows = []
        for t, boxes in enumerate(truth["frames"]):
            if t < 29:
                assert boxes == first["frames"][t] + [None]
            else:
                current = second["frames"][t]
                assert boxes[2] == current[2]
                assert boxes[survivor] == current[survivor]
                assert boxes[changed] is None and boxes[3] == current[changed]
            matched = [
                (changed + 1 if reused and i == 3 else i + 1) if b else None
                for i, b in enumerate(boxes)
            ]
            rows.append(
                {
                    "matched": matched,
                    "tracks": [{"id": i} for i in matched if i],
                    "late_ms": 0,
                }
            )
        counts, _ = score({"rows": rows, "fps": 30, "detector_seconds": []}, truth)
        assert (
            counts["returns"] == counts["retained"] == counts["relocated_retained"] == 1
        )
        assert counts["replacement_hits"] == counts["replacement_frames"] == 11
        assert counts["replacement_detected"] == 1
        assert (
            counts["false_reuse_frames"] == counts["wrong_target_frames"] == 11 * reused
        )


@pytest.mark.parametrize(
    "objects",
    [
        ["bottle", "tea-cup", "book"],
        ["pan", "lamp", "book"],
        ["tea-cup", "lamp", "book"],
        ["bottle", "lamp", "other"],
        ["bottle", "Tea Cup", "book"],
        ["bottle", "Bottle", "book"],
        ["bottle", "book", "book"],
    ],
)
def test_mixed_requires_one_fresh_object_and_one_exact_return_in_place(clips, objects):
    p = clips[1] / "go2-0/truth.json"
    truth = json.loads(p.read_text())
    truth["objects"] = objects
    p.write_text(json.dumps(truth))
    with pytest.raises(ValueError):
        api["build"](*clips, replace_one=True)
    assert not clips[-1].exists()
