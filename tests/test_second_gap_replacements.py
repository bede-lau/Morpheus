"""A second disappearance cannot authorize transferring either prior ID."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import test_occupied_replacements as paired_fixtures
import test_revisit_occupied as replay_fixtures

clips = paired_fixtures.clips
replay_runtime = replay_fixtures.replay_runtime

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/second-gap-replacements.py")
)


@pytest.fixture
def challenge(clips, tmp_path, request):
    first, second, paired = clips
    api["occupied"]["build"](first, second, paired)
    root = tmp_path / "second-gap"
    forward = getattr(request, "param", False)
    result = api["build"](first, paired, root, forward_tail=forward)
    assert result["frames_per_clip"] == (67 if forward else 65)
    truth = json.loads((root / "go2-0/truth.json").read_text())
    memory = {}
    rows = []
    for t, boxes in enumerate(truth["frames"]):
        tracks = [{"id": i + 1, "box": b} for i, b in enumerate(boxes) if b]
        memory[str(t)] = {"tracks": deepcopy(tracks)}
        rows.append(
            {
                "tracks": tracks,
                "matched": [i + 1 if b else None for i, b in enumerate(boxes)],
            }
        )
    report = {
        "clip": "go2-0",
        "camera": "go2",
        "mode": "live",
        "realtime": True,
        "continuous": True,
        "current_memory": memory,
        "rows": rows,
    }
    return first, second, paired, root, truth, report


@pytest.mark.parametrize("challenge", [False, True], indirect=True)
def test_two_gap_timeline_and_joint_grade(challenge):
    first, second, _, root, truth, report = challenge
    forward = truth["second_gap"]["forward_tail"]
    assert truth["second_gap"]["camera_jump"] == ([23, 29] if forward else None)
    assert truth["objects"] == ["bottle", "tea-cup", "book", "pan", "lamp"]
    tail = list(range(29, 40)) if forward else list(range(22, 13, -1))
    order = [*range(40), *range(38, 22, -1), *tail]
    assert truth["second_gap"]["source_frames"] == order
    for i, n in enumerate(order):
        origin = first if i < 56 else second
        assert (root / "go2-0" / f"{i}.png").samefile(origin / "go2-0" / f"{n}.png")
        if i >= 56:
            assert truth["frames"][i][:2] == [None, None]
            assert all(truth["frames"][i][2:])
    scores = api["grade"](report, truth)
    current = report.pop("current_memory")
    assert scores == api["grade"]([report, current], truth)
    assert scores["first_joint_sustained"] == scores["first_joint_final"] == 2
    for arm in ("display", "memory"):
        assert scores[arm + "_control_sustained"] == 1
        assert scores[arm + "_replacement_hits"] == 2 * len(tail)
        assert scores[arm + "_replacement_detected"] == 2
        assert (
            scores[arm + "_false_reuse_frames"]
            == scores[arm + "_wrong_owner_frames"]
            == 0
        )
    reports = root.parent / "results"
    reports.mkdir()
    (reports / "go2-0.json").write_text(json.dumps([report, current]))
    assert api["grade_files"](root, reports)["all"] == scores
    with pytest.raises(ValueError):
        api["grade_files"](root, reports, require_ten=True)


def set_id(data, arm, t, slot, identity):
    row = data["rows"][t] if arm == "display" else data["current_memory"][str(t)]
    track = next(track for track in row["tracks"] if track["id"] == slot + 1)
    if identity is not None:
        track["id"] = identity
    else:
        row["tracks"].remove(track)
    if arm == "display":
        row["matched"][slot] = identity


@pytest.mark.parametrize("arm", ["display", "memory"])
@pytest.mark.parametrize("owner", [1, 7])
def test_any_prior_owner_even_after_switch(challenge, arm, owner):
    *_, truth, data = challenge
    for t in range(29, 50):
        set_id(data, arm, t, 0, 7)
    for t in range(56, 65):
        set_id(data, arm, t, 3, owner)
    c = api["grade"](data, truth)
    assert c["first_joint_sustained"] == 1
    assert c[arm + "_false_reuse_targets"] == 1
    assert c[arm + "_false_reuse_frames"] == c[arm + "_wrong_owner_frames"] == 9
    other = "display" if arm == "memory" else "memory"
    assert c[other + "_false_reuse_targets"] == 0
    assert c["replacement_mismatches"] == 9


@pytest.mark.parametrize(
    "source,target", [("display", "memory"), ("memory", "display")]
)
def test_old_owner_in_other_stream_counts_as_false_reuse(challenge, source, target):
    *_, truth, data = challenge
    set_id(data, source, 45, 0, 42)
    set_id(data, target, 56, 3, 42)
    scores = api["grade"](data, truth)
    assert scores[target + "_false_reuse_frames"] == 1
    assert scores[target + "_false_reuse_targets"] == 1
    assert scores[source + "_false_reuse_frames"] == 0


def test_control_and_misses_never_count_as_fresh_hits(challenge):
    *_, truth, data = challenge
    set_id(data, "display", 52, 2, None)
    for t in range(56, 65):
        set_id(data, "memory", t, 3, None)
    c = api["grade"](data, truth)
    assert c["display_control_sustained"] == 0
    assert c["memory_control_sustained"] == 1
    assert c["memory_replacement_hits"] == 9
    assert c["memory_replacement_detected"] == 1
    assert c["replacement_opportunities"] == 18


@pytest.mark.parametrize(
    "problem",
    ["nested", "mixed", "old", "early", "control", "matched", "ambiguous", "missing"],
)
def test_invalid_report_or_timeline_rejected(challenge, problem):
    *_, truth, data = challenge
    if problem == "nested":
        truth["second_gap"]["source_frames"][56] = 29
    elif problem == "mixed":
        truth["second_gap"]["forward_tail"] = True
    elif problem == "old":
        truth["frames"][56][0] = [0, 0, 5, 5]
    elif problem == "early":
        truth["frames"][28][3] = [0, 0, 5, 5]
    elif problem == "control":
        truth["frames"][60][2] = None
    elif problem == "matched":
        data["rows"][60]["matched"][4] = 31
    elif problem == "ambiguous":
        data = [data, data["current_memory"]]
    elif problem == "missing":
        del data["current_memory"]["56"]
    with pytest.raises(ValueError):
        api["grade"](data, truth)


@pytest.mark.parametrize(
    "problem", ["pose", "lost_control", "source", "switched", "timeline"]
)
def test_validate_donor_independently_before_publication(challenge, problem):
    first, second, paired, root, *_ = challenge
    donor = second / "go2-0"
    if problem == "pose":
        path = donor / "15.npz"
        with np.load(path) as f:
            record = dict(f)
        record["world_from_camera"][0, 3] += 0.12
        np.savez(path, **record)
    elif problem == "source":
        path = paired / "go2-0/32.png"
        path.unlink()
        path.symlink_to(donor / "30.png")
    else:
        path = donor / "truth.json"
        truth = json.loads(path.read_text())
        if problem == "lost_control":
            truth["frames"][27][2] = None
        elif problem == "switched":
            truth["objects"][1] = "bottle"
        else:
            truth["seed"] += 1
        path.write_text(json.dumps(truth))
    out = root.parent / "invalid"
    with pytest.raises(ValueError):
        api["build"](first, paired, out)
    assert not out.exists()


def test_replay_uses_camera_and_alternates_without_truth(
    challenge, replay_runtime, monkeypatch
):
    root = challenge[3]
    _, seed, out, runtime = replay_runtime
    monkeypatch.setitem(api["repeat"], "_runtime", lambda: runtime)
    assert api["replay"](root, seed, out)["clips"] == 1
    calls = runtime["replay"].call_args_list
    assert [c.kwargs for c in calls] == [
        {"temporal_pairs": False, "audit_memory": True},
        {"temporal_pairs": True, "audit_memory": True},
    ]
    assert all(c.args[-1] == "go2" and c.args[1] == b"frozen gallery" for c in calls)
    runtime["FastEmbedding"].return_value.close.assert_called_once_with()
    with pytest.raises(FileExistsError):
        api["replay"](root, seed, out)


@pytest.mark.parametrize("frame", [12, 47, 56, 63])
def test_staged_sources_must_correspond_to_the_recorded_timeline(challenge, frame):
    first, second, _, root, _, _ = challenge
    path = root / "go2-0" / f"{frame}.png"
    path.unlink()
    path.symlink_to((first if frame >= 56 else second) / "go2-0" / "13.png")
    with pytest.raises(ValueError):
        api["_population"](root, False)


@pytest.fixture
def fresh(tmp_path):
    from PIL import Image

    src, donor, root = [tmp_path / name for name in ("a", "b", "fresh")]
    for index, parent in enumerate([src, donor]):
        folder = parent / "go2-0"
        folder.mkdir(parents=True)
        frames = []
        for t in range(65):
            rgb = np.full((8, 12, 3), t, dtype=np.uint8)
            row = []
            for j, start in enumerate((4, 9, 14)):
                visible = t >= start and (j == 2 or not (23 <= t < 29 or 50 <= t < 56))
                slot = 1 - j if 29 <= t < 50 and j < 2 else j
                x = slot * 4
                row.append([x, 1, x + 3, 7] if visible else None)
                if visible:
                    rgb[1:7, x : x + 3] = 70 + j + (60 * index if j < 2 else 0)
            frames.append(row)
            Image.fromarray(rgb).save(folder / f"{t}.png")
        truth = {
            "camera": "go2",
            "objects": ["pan", "lamp", "book"]
            if index
            else ["bottle", "tea-cup", "book"],
            "seed": 267001,
            "frames": frames,
            "return_frame": 29,
            "second_return_frame": 56,
            "camera_offsets": [i * 0.001 for i in range(65)],
            "independent_trajectory": True,
            "miniature": False,
            "textured": True,
            "relocated": True,
            "continuous_distractor": True,
        }
        (folder / "truth.json").write_text(json.dumps(truth))
    return src, donor, root


def test_fresh_direct_schedule_replay_and_grade(fresh, replay_runtime, monkeypatch):
    src, donor, root = fresh
    _, seed, out, runtime = replay_runtime
    monkeypatch.setitem(api["repeat"], "_runtime", lambda: runtime)
    result = api["build"](*fresh, independent=True)
    assert result["frames_per_clip"] == 65 and result["camera_jump"] is None
    clip = root / "go2-0"
    truth = json.loads((clip / "truth.json").read_text())
    assert truth["second_gap"]["source_frames"] == list(range(65))
    assert truth["objects"] == ["bottle", "tea-cup", "book", "pan", "lamp"]
    rows = []
    memory = {}
    for t, boxes in enumerate(truth["frames"]):
        assert (clip / f"{t}.png").samefile(
            (src if t < 56 else donor) / "go2-0" / f"{t}.png"
        )
        if t >= 56:
            assert boxes[:2] == [None, None] and all(boxes[2:])
        tracks = [{"id": i + 1, "box": box} for i, box in enumerate(boxes) if box]
        memory[str(t)] = {"tracks": deepcopy(tracks)}
        rows.append(
            {
                "matched": [i + 1 if box else None for i, box in enumerate(boxes)],
                "tracks": tracks,
            }
        )
    report = {
        "clip": "go2-0",
        "camera": "go2",
        "mode": "live",
        "realtime": True,
        "continuous": True,
        "current_memory": memory,
        "rows": rows,
    }
    runtime["replay"].side_effect = lambda *args, **kwargs: deepcopy(report)
    with pytest.raises(ValueError):
        api["replay"](root, seed, out)
    runtime["FastEmbedding"].assert_not_called()
    api["replay"](root, seed, out, independent=True)
    assert runtime["replay"].call_count == 2
    for arm in ("empty", "temporal"):
        scores = api["grade_files"](root, out / arm, independent=True)["all"]
        assert scores["first_joint_sustained"] == 2
        assert (
            scores["display_replacement_hits"]
            == scores["memory_replacement_hits"]
            == 18
        )
        assert (
            scores["display_control_sustained"]
            == scores["memory_control_sustained"]
            == 1
        )
    with pytest.raises(ValueError):
        api["grade"](report, truth, independent=True)
    data = json.loads((out / "temporal/go2-0.json").read_text())
    for t in range(56, 65):
        set_id(data, "memory", t, 3, 1)
    scores = api["grade"](data, truth, independent=True)
    assert scores["memory_false_reuse_frames"] == 9
    assert scores["display_false_reuse_frames"] == 0
    truth["frames"][57][3][0] += 1
    (clip / "truth.json").write_text(json.dumps(truth))
    with pytest.raises(ValueError):
        api["grade_files"](root, out / "empty", independent=True)


@pytest.mark.parametrize(
    "problem",
    [
        "flag",
        "pose",
        "repeat",
        "timing",
        "seed",
        "texture",
        "control",
        "control-box",
        "control-rgb",
        "gap",
        "old-id",
        "symlink",
        "mixed",
    ],
)
def test_fresh_checks_both_render_sources_before_publication(fresh, problem):
    from PIL import Image

    src, donor, root = fresh
    d = donor / "go2-0"
    p = d / "truth.json"
    truth = json.loads(p.read_text())
    if problem == "flag":
        truth["independent_trajectory"] = False
    elif problem == "pose":
        truth["camera_offsets"][56] += 0.0001
    elif problem == "repeat":
        truth["camera_offsets"][56] = truth["camera_offsets"][22]
    elif problem == "timing":
        truth["second_return_frame"] = 57
    elif problem == "seed":
        truth["seed"] += 1
    elif problem == "texture":
        truth["textured"] = False
    elif problem == "control":
        truth["objects"][2] = "ball"
    elif problem == "control-box":
        truth["frames"][58][2][0] += 1
    elif problem == "control-rgb":
        with Image.open(d / "56.png") as image:
            image.paste((75, 75, 75), (8, 1, 11, 7))
            image.save(d / "56.png")
    elif problem == "gap":
        with Image.open(d / "52.png") as image:
            image.paste((100, 100, 100), (0, 1, 3, 7))
            image.save(d / "52.png")
    elif problem == "old-id":
        truth["objects"][1] = "tea cup"
    elif problem == "symlink":
        (d / "57.png").unlink()
        (d / "57.png").symlink_to(d / "21.png")
    p.write_text(json.dumps(truth))
    with pytest.raises(ValueError):
        api["build"](
            src, donor, root, independent=True, forward_tail=problem == "mixed"
        )
    assert not root.exists()


def test_old_repeated_files_block_independent_replay(challenge):
    root = challenge[3]
    with pytest.raises(ValueError):
        api["_population"](root, False, independent=True)


def test_renaming_an_unchanged_render_is_not_a_replacement(fresh):
    from shutil import copyfile

    src, donor, root = fresh
    for i in range(56, 65):
        copyfile(src / "go2-0" / f"{i}.png", donor / "go2-0" / f"{i}.png")
    with pytest.raises(ValueError, match="visual change"):
        api["build"](*fresh, independent=True)
    assert not root.exists()


def test_no_reversed_frames_from_other_render_even_if_distinct_files(fresh):
    src, donor, root = fresh
    path = donor / "go2-0/57.png"
    path.unlink()
    path.symlink_to(src / "go2-0/21.png")
    with pytest.raises(ValueError, match="source frame"):
        api["build"](*fresh, independent=True)
    assert not root.exists()
