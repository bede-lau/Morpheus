"""The second replay must recover the first identity, not a later replacement."""

import json
import runpy
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from PIL import Image
from test_return_memory import fixture

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/revisit-occupied.py"))
grade = api["grade"]
source_indices = [*range(40), *range(38, 13, -1)]


def replay():
    report, truth = fixture()
    truth["frames"] = [deepcopy(truth["frames"][i]) for i in source_indices]
    truth["replay"] = {
        "source_frames": source_indices.copy(),
        "repeated_exposures": True,
        "independent_novelty_evidence": False,
    }
    report["rows"] = [deepcopy(report["rows"][i]) for i in source_indices]
    report["current_memory"] = {
        str(i): deepcopy(report["current_memory"][str(n)])
        for i, n in enumerate(source_indices)
    }
    return report, truth


def test_synchronized_memory_and_display():
    data, truth = replay()
    result = grade(data, truth)
    assert result["targets"] == result["joint_both_sustained"] == 2
    assert result["first_opportunities"] == 42 and result["second_opportunities"] == 18
    assert result["memory_control_sustained"] == 1
    memory = data.pop("current_memory")
    assert grade([data, memory], truth) == result


@pytest.mark.parametrize(
    "t,period",
    [
        (29, "first"),
        (39, "first"),
        (40, "first"),
        (49, "first"),
        (56, "second"),
        (57, "second"),
        (64, "second"),
    ],
)
def test_dropout_at_any_exposure_breaks_sustained(t, period):
    data, truth = replay()
    data["current_memory"][str(t)]["tracks"].pop(0)
    c = grade(data, truth)
    assert c["joint_both_sustained"] == 1
    assert c[period + "_memory_missed_frames"] == 1
    assert c[period + "_joint_missed_frames"] == 1
    assert c[period + "_joint_correct_frames"] == c[period + "_opportunities"] - 1
    assert c[period + "_memory_wrong_id_frames"] == 0
    assert c[period + "_display_sustained"] == 2
    assert c[period + "_joint_immediate"] == (1 if t in (29, 56) else 2)
    assert c[period + "_joint_final"] == (1 if t in (49, 64) else 2)


def test_replacement_never_becomes_a_new_reference():
    data, truth = replay()
    for t in [*range(29, 50), *range(56, 65)]:
        data["current_memory"][str(t)]["tracks"][0]["id"] = 17
        data["rows"][t]["tracks"][0]["id"] = 17
        data["rows"][t]["matched"][0] = 17
    c = grade(data, truth)
    assert c["first_joint_sustained"] == c["second_joint_sustained"] == 1
    assert c["first_display_switches"] == 1 and c["second_display_switches"] == 0
    assert c["second_memory_wrong_id_frames"] == 9
    assert c["second_joint_wrong_id_frames"] == 9
    assert c["second_memory_wrong_owner_frames"] == 0
    assert c["second_memory_missed_frames"] == 0


def test_wrong_owners_and_disagreement_at_final_frame():
    data, truth = replay()
    row = data["current_memory"]["64"]
    row["tracks"][0]["id"], row["tracks"][1]["id"] = 2, 1
    c = grade(data, truth)
    assert c["second_mismatch_frames"] == c["second_memory_wrong_owner_frames"] == 2
    assert c["second_memory_switches"] == 2
    assert c["second_joint_final"] == c["joint_both_sustained"] == 0
    assert c["first_joint_final"] == 2


def test_missing_reference_and_continuous_control_drop():
    data, truth = replay()
    data["current_memory"]["22"]["tracks"].pop(0)
    data["current_memory"]["53"]["tracks"].clear()
    c = grade(data, truth)
    assert c["before_agreed"] == c["joint_both_sustained"] == 1
    assert c["second_memory_unreferenced_frames"] == 9
    assert c["second_joint_unreferenced_frames"] == 9
    assert c["memory_control_sustained"] == 0
    assert c["display_control_sustained"] == 1


@pytest.mark.parametrize(
    "damage",
    [
        "duplicate",
        "matched",
        "hidden",
        "replacement",
        "timeline",
        "novelty",
        "memory",
        "partial",
        "twice",
    ],
)
def test_incomplete_or_fabricated_results_are_rejected(damage):
    data, truth = replay()
    if damage == "duplicate":
        data["current_memory"]["64"]["tracks"][0]["id"] = 2
    elif damage == "matched":
        data["rows"][-1]["matched"][0] = 22
    elif damage == "hidden":
        truth["frames"][53][2] = None
    elif damage == "replacement":
        truth["replacements"] = True
    elif damage == "timeline":
        truth["replay"]["source_frames"][40] = 39
    elif damage == "novelty":
        truth["replay"]["independent_novelty_evidence"] = True
    elif damage == "memory":
        del data["current_memory"]["48"]
    elif damage == "partial":
        data["rows"].pop()
    elif damage == "twice":
        data = [data, data["current_memory"]]
    with pytest.raises(ValueError):
        grade(data, truth)


def test_assemble_real_exposure_order_and_grade(tmp_path):
    src = tmp_path / "source"
    clip = src / "go2-0"
    clip.mkdir(parents=True)
    (clip / "truth.json").write_text(json.dumps(fixture()[1]))
    for t in range(40):
        Image.new("RGB", (50, 10), (t, 0, 0)).save(clip / f"{t}.png")
    root = tmp_path / "out"
    assert api["build"](src, root) == {
        "clips": 1,
        "frames_per_clip": 65,
        "repeated_per_clip": 25,
    }
    built = root / "go2-0"
    report, truth = replay()
    assert json.loads((built / "truth.json").read_text()) == truth
    for t, original in enumerate(source_indices):
        assert (built / f"{t}.png").samefile(clip / f"{original}.png")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "go2-0.json").write_text(json.dumps(report))
    assert api["grade_files"](root, reports)["all"]["joint_both_sustained"] == 2
    with pytest.raises(ValueError):
        api["grade_files"](root, reports, require_ten=True)
    with pytest.raises(FileExistsError):
        api["build"](src, root)
    (built / "64.png").unlink()
    (built / "64.png").symlink_to(clip / "15.png")
    with pytest.raises(ValueError):
        api["grade_files"](root, reports)
    (clip / "39.png").unlink()
    with pytest.raises(ValueError):
        api["build"](src, tmp_path / "incomplete")
    assert not (tmp_path / "incomplete").exists()


@pytest.fixture
def replay_runtime(tmp_path, monkeypatch):
    root = tmp_path / "recordings"
    seed = tmp_path / "labels.txt"
    output = tmp_path / "reports"
    seed.write_text("cup")
    for clip in ("go2-0", "go2-1"):
        folder = root / clip
        folder.mkdir(parents=True)
        # The orchestrator must never read or forward annotations to inference.
        (folder / "truth.json").write_text("unavailable until after tracking")
        for i, original in enumerate(source_indices):
            path = folder / f"{i}.png"
            if i == original:
                path.touch()
            else:
                path.symlink_to(folder / f"{original}.png")
    frozen = b"frozen gallery"

    def initialize(db, source):
        assert source == "initialization"
        db.write_bytes(frozen)

    runtime = {
        "cv2": Mock(),
        "object_proposals": Mock(),
        "FastEmbedding": Mock(),
        "OpenVocabulary": Mock(),
        "VocabularyDiscovery": Mock(side_effect=initialize),
        "grade": {
            "_seed": Mock(return_value=["cup"]),
            "_snapshot": Mock(return_value=(sha256(frozen).hexdigest(), [], 1)),
        },
        "replay": Mock(return_value={"current_memory": {}, "rows": []}),
    }
    monkeypatch.setitem(api["replay"].__globals__, "_runtime", lambda: runtime)
    return root, seed, output, runtime


def test_replay_cli_shared_encoder_and_alternating_order(replay_runtime):
    root, seed, out, runtime = replay_runtime
    api["main"](
        ["replay", "--root", str(root), "--seed", str(seed), "--output", str(out)]
    )
    runtime["cv2"].setNumThreads.assert_called_once_with(1)
    runtime["grade"]["_seed"].assert_called_once_with(seed)
    runtime["VocabularyDiscovery"].assert_called_once_with(
        out / "empty.sqlite", source="initialization"
    )
    detector = runtime["object_proposals"].compact_detector
    detector.assert_called_once_with()
    enc = runtime["FastEmbedding"]
    enc.assert_called_once_with()
    enc.return_value.warmup.assert_called_once_with()
    enc.return_value.close.assert_called_once_with()
    bank = runtime["OpenVocabulary"]
    bank.assert_called_once_with(enc.return_value, ["cup"])
    expected = []
    for clip, temporal in [
        ("go2-0", False),
        ("go2-0", True),
        ("go2-1", True),
        ("go2-1", False),
    ]:
        expected.append(
            call(
                root / clip,
                b"frozen gallery",
                bank.return_value,
                enc.return_value,
                detector.return_value,
                "go2",
                temporal_pairs=temporal,
                audit_memory=True,
            )
        )
        arm = "temporal" if temporal else "empty"
        assert (
            json.loads((out / arm / (clip + ".json")).read_text())
            == runtime["replay"].return_value
        )
    assert runtime["replay"].call_args_list == expected
    with pytest.raises(FileExistsError):
        api["replay"](root, seed, out)
    enc.assert_called_once_with()


@pytest.mark.parametrize(
    "problem", ["changed", "nominations", "missing", "require-ten"]
)
def test_replay_invalid_inputs_never_start_model(replay_runtime, problem):
    root, seed, out, runtime = replay_runtime
    if problem == "nominations":
        runtime["grade"]["_snapshot"].return_value = (
            sha256(b"frozen gallery").hexdigest(),
            ["word"],
            1,
        )
    elif problem == "changed":
        runtime["grade"]["_snapshot"].return_value = ("wrong", [], 1)
    elif problem == "missing":
        (root / "go2-0/61.png").unlink()
    with pytest.raises(ValueError):
        api["replay"](root, seed, out, require_ten=problem == "require-ten")
    runtime["FastEmbedding"].assert_not_called()
    runtime["replay"].assert_not_called()


def test_replay_closes_shared_encoder_on_failure(replay_runtime):
    root, seed, out, runtime = replay_runtime
    runtime["replay"].side_effect = RuntimeError("replay failed")
    with pytest.raises(RuntimeError, match="replay failed"):
        api["replay"](root, seed, out)
    runtime["FastEmbedding"].return_value.close.assert_called_once_with()
    assert not list(out.glob("*/*.json"))


def independent_pair():
    report, truth = replay()
    del truth["replay"]
    report["independent_trajectory"] = True
    truth.update(
        independent_trajectory=True,
        second_return_frame=56,
        camera_offsets=[(i - 32) * 0.00025 for i in range(65)],
    )
    # A real sweep need not have the same boxes as the reversed recording.
    for i in range(40, 65):
        for box in truth["frames"][i]:
            if box:
                box[0] += 2
                box[2] += 2
        for row in (report["rows"][i], report["current_memory"][str(i)]):
            for track in row["tracks"]:
                track["box"][0] += 2
                track["box"][2] += 2
    return report, truth


def test_no_crossover_between_independent_and_reverse_grading():
    data, truth = independent_pair()
    with pytest.raises(ValueError):
        grade(data, truth)
    with pytest.raises(ValueError):
        grade(*replay(), independent=True)
    c = grade(data, truth, independent=True)
    assert c["joint_both_sustained"] == 2
    data["current_memory"]["64"]["tracks"][0]["id"] = 42
    c = grade(data, truth, independent=True)
    assert c["first_joint_sustained"] == 2 and c["second_joint_sustained"] == 1
    assert c["second_memory_wrong_id_frames"] == 1


@pytest.mark.parametrize(
    "invalid",
    [
        "nan",
        "infinite",
        "bool",
        "missing",
        "count",
        "duplicate",
        "nonmonotonic",
        "marker",
        "replay",
        "first",
        "second",
        "short",
        "visibility",
        "control",
    ],
)
def test_invalid_independent_metadata_fails(invalid):
    data, truth = independent_pair()
    offsets = truth["camera_offsets"]
    if invalid == "nan":
        offsets[0] = float("nan")
    elif invalid == "infinite":
        offsets[0] = float("-inf")
    elif invalid == "bool":
        offsets[0] = True
    elif invalid == "missing":
        del truth["camera_offsets"]
    elif invalid == "count":
        offsets.pop()
    elif invalid == "duplicate":
        offsets[-1] = offsets[0]
    elif invalid == "nonmonotonic":
        offsets[3], offsets[4] = offsets[4], offsets[3]
    elif invalid == "marker":
        truth["independent_trajectory"] = 1
    elif invalid == "replay":
        truth["replay"] = api["REPLAY"]
    elif invalid == "first":
        truth["return_frame"] = 30
    elif invalid == "second":
        truth["second_return_frame"] = 57
    elif invalid == "short":
        truth["frames"].pop()
    elif invalid == "visibility":
        truth["frames"][55][0] = [2, 2, 6, 6]
    elif invalid == "control":
        truth["frames"][54][2] = None
    with pytest.raises(ValueError):
        grade(data, truth, independent=True)


@pytest.fixture
def original_files(replay_runtime):
    root, seed, out, runtime = replay_runtime
    folder = root / "go2-0"
    report, truth = independent_pair()
    (folder / "truth.json").write_text(json.dumps(truth))
    for clip in (folder, root / "go2-1"):
        (clip / "truth.json").write_text(json.dumps(truth))
        for i in range(65):
            p = clip / f"{i}.png"
            p.unlink()
            Image.new("RGB", (54, 12), (i, 0, 0)).save(p)
    del report["independent_trajectory"]
    return root, seed, out, runtime, report


def test_independent_replay_and_grade_cli(original_files, capsys):
    root, seed, out, runtime, report = original_files

    def play(folder, *args, **kwargs):
        return dict(report, clip=folder.name)

    runtime["replay"].side_effect = play
    api["main"](
        [
            "replay",
            "--root",
            str(root),
            "--output",
            str(out),
            "--seed",
            str(seed),
            "--independent",
        ]
    )
    assert runtime["replay"].call_count == 4
    capsys.readouterr()
    api["main"](
        [
            "grade",
            "--root",
            str(root),
            "--reports",
            str(out / "temporal"),
            "--independent",
        ]
    )
    scores = json.loads(capsys.readouterr().out)
    assert scores["all"]["joint_both_sustained"] == 4
    with pytest.raises(ValueError):
        api["grade_files"](root, out / "temporal")


@pytest.mark.parametrize(
    "issue",
    [
        "hardlink",
        "symlink",
        "missing",
        "extra",
        "dimensions",
        "reused_pose",
        "wrong_color",
    ],
)
def test_distinct_original_exposures_required_before_inference(original_files, issue):
    root, seed, out, runtime, _ = original_files
    d = root / "go2-0"
    p = d / "56.png"
    if issue in {"hardlink", "symlink", "missing"}:
        p.unlink()
        if issue == "hardlink":
            p.hardlink_to(d / "22.png")
        if issue == "symlink":
            p.symlink_to(d / "22.png")
    elif issue == "extra":
        (d / "65.png").touch()
    elif issue == "dimensions":
        Image.new("RGB", (55, 12)).save(p)
    elif issue == "wrong_color":
        Image.new("L", (54, 12)).save(p)
    else:
        file = d / "truth.json"
        truth = json.loads(file.read_text())
        truth["camera_offsets"][56] = truth["camera_offsets"][22]
        file.write_text(json.dumps(truth))
    with pytest.raises(ValueError):
        api["replay"](root, seed, out, independent=True)
    runtime["FastEmbedding"].assert_not_called()
    assert not out.exists()


@pytest.mark.parametrize("value", [False, None, 1, "yes"])
def test_independent_grading_requires_explicit_truth_and_report_mode(value):
    data, truth = independent_pair()
    if value is None:
        del data["independent_trajectory"]
    else:
        data["independent_trajectory"] = value
    with pytest.raises(ValueError, match="trajectory"):
        grade(data, truth, independent=True)
    prior, reverse = replay()
    prior["independent_trajectory"] = True
    with pytest.raises(ValueError, match="trajectory"):
        grade(prior, reverse)
