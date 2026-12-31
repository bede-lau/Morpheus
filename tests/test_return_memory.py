"""Current memory must corroborate a restored ID on every return frame."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest
from test_continuous_returns import clip

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/grade-return-memory.py"))
grade = api["grade"]


def fixture(replaced=()):
    report, truth = clip()
    if replaced:
        truth["objects"].extend(["bag", "hat"][: len(replaced)])
        truth["replacements"] = True
    memory = {}
    for t, (boxes, row) in enumerate(zip(truth["frames"], report["rows"], strict=True)):
        for new, prior in enumerate(replaced, 3):
            boxes.append(boxes[prior] if t >= 29 else None)
            row["matched"].append(new + 1 if t >= 29 else None)
            if t >= 29:
                boxes[prior] = row["matched"][prior] = None
                row["tracks"][prior]["id"] = new + 1
        memory[str(t)] = {"tracks": deepcopy(row["tracks"]), "matches": []}
    report["current_memory"] = memory
    return report, truth


@pytest.mark.parametrize("changed", [(), (0,), (1,), (0, 1)])
def test_only_original_returning_slots_count(changed):
    report, truth = fixture(changed)
    score = grade(report, truth)
    old = report.pop("current_memory")
    assert score == grade([report, old], truth)
    assert score["joint_sustained"] == score["returns"] == 2 - len(changed)
    assert score["replacements"] == len(changed)
    assert score["memory_replacement_hits"] == 11 * len(changed)
    assert (
        score["memory_false_reuse_frames"] == score["display_false_reuse_frames"] == 0
    )
    assert score["post_opportunities"] == 22


@pytest.mark.parametrize("when", [22, 29, 30, 39])
def test_display_only_success(when):
    report, truth = fixture()
    current = report["current_memory"][str(when)]
    current["tracks"][1]["id"] = 7
    current["matches"] = [[2, current["tracks"][1]["box"]]]
    c = grade(report, truth)
    assert c["display_sustained"] == 2
    assert c["display_only_sustained"] == c["joint_sustained"] == 1
    assert c["display_only_recovered_frames"] == (11 if when == 22 else 1)
    assert c["joint_immediate"] == (1 if when <= 29 else 2)


def test_different_stable_ids_never_agree():
    report, truth = fixture()
    for row in report["current_memory"].values():
        for track in row["tracks"]:
            track["id"] += 100
    result = grade(report, truth)
    assert result["memory_sustained"] == result["display_sustained"] == 2
    assert result["joint_sustained"] == 0


def test_missing_memory_box_and_swapped_owners():
    report, truth = fixture()
    current = report["current_memory"]
    current["30"]["tracks"].pop(0)
    current["31"]["tracks"][0]["box"], current["31"]["tracks"][1]["box"] = (
        current["31"]["tracks"][1]["box"],
        current["31"]["tracks"][0]["box"],
    )
    c = grade(report, truth)
    assert c["display_only_sustained"] == 2
    assert c["memory_wrong_owner_frames"] == 2
    assert c["post_id_mismatches"] == 3


@pytest.mark.parametrize("replaced", [(0,), (1,), (0, 1)])
def test_replacement_reuses_previously_seen_id_even_if_absent_at_22(replaced):
    report, truth = fixture(replaced)
    current = report["current_memory"]
    i = replaced[0]
    current["22"]["tracks"].pop(i)
    for t in range(29, 40):
        current[str(t)]["tracks"][i]["id"] = i + 1
    c = grade(report, truth)
    assert c["memory_false_reuse_frames"] == c["memory_wrong_owner_frames"] == 11
    assert c["display_false_reuse_frames"] == 0


@pytest.mark.parametrize(
    "fault", ["duplicate", "fake", "visibility", "missing", "label", "box", "ambiguous"]
)
def test_reject_incomplete_or_inconsistent_capture(fault):
    report, truth = fixture()
    memory = report["current_memory"]
    if fault == "duplicate":
        memory["29"]["tracks"][0]["id"] = 2
    elif fault == "fake":
        report["rows"][29]["matched"] = [2, 1, 3]
    elif fault == "visibility":
        truth["frames"][28][0] = [1, 1, 10, 10]
    elif fault == "missing":
        del memory["22"]
    elif fault == "label":
        truth["replacements"] = True
    elif fault == "box":
        memory["29"]["tracks"][0]["box"] = [0, 0, 0, 0]
    else:
        report = [report, memory]
    with pytest.raises(ValueError):
        grade(report, truth)


def test_file_coverage(tmp_path):
    report, truth = fixture()
    folder = tmp_path / "go2-0"
    folder.mkdir()
    (folder / "truth.json").write_text(json.dumps(truth))
    with pytest.raises(ValueError, match="report"):
        api["grade_files"](tmp_path, tmp_path)
    folder.with_suffix(".json").write_text(json.dumps(report))
    assert api["grade_files"](tmp_path, tmp_path)["all"]["joint_sustained"] == 2
    with pytest.raises(ValueError, match="ten cameras"):
        api["grade_files"](tmp_path, tmp_path, require_ten=True)


def test_duplicate_snapshot_keys_fail(tmp_path):
    report, truth = fixture()
    folder = tmp_path / "go2-0"
    folder.mkdir()
    (folder / "truth.json").write_text(json.dumps(truth))
    folder.with_suffix(".json").write_text(
        json.dumps(report).replace('"22":', '"22": {}, "22":')
    )
    with pytest.raises(ValueError, match="Duplicate key"):
        api["grade_files"](tmp_path, tmp_path)


@pytest.mark.parametrize("delay", [1, 3, 4, 5, 10])
def test_late_confirmation_keeps_immediate_failure_and_has_a_deadline(delay):
    report, truth = fixture()
    for t in range(29, 29 + delay):
        report["current_memory"][str(t)]["tracks"].pop(0)
    c = grade(report, truth)
    assert c["joint_immediate"] == c["joint_sustained"] == 1
    assert c["joint_by_four"] == 1 + int(delay <= 4)
    assert c["joint_final"] == 2
    assert c["displayed_with_other_memory_id"] == 0


def test_an_alias_at_return_never_counts_as_clean_delayed_confirmation():
    report, truth = fixture()
    report["current_memory"]["29"]["tracks"][0]["id"] = 99
    c = grade(report, truth)
    assert c["joint_by_four"] == 1
    assert c["joint_final"] == 2
    assert c["displayed_with_other_memory_id"] == 1


def test_duplicate_memory_assignment_is_invalid():
    report, truth = fixture()
    items = report["current_memory"]["30"]["tracks"]
    items[0]["id"] = items[1]["id"]
    with pytest.raises(ValueError, match="Duplicate identities"):
        grade(report, truth)


@pytest.mark.parametrize(
    "metric",
    [
        "joint_sustained",
        "joint_by_four",
        "memory_replacement_hits",
        "display_sustained",
    ],
)
def test_comparison_rejects_a_single_camera_regression(metric):
    report, truth = fixture((0,))
    score = grade(report, truth)
    before = {"all": score, "go2": score}
    after = {"all": score, "go2": dict(score)}
    assert api["compare_scores"](before, after)["passed"]
    after["go2"][metric] -= 1
    assert metric in api["compare_scores"](before, after)["failures"]["go2"]


def test_new_hidden_reuse_and_different_populations_fail():
    report, truth = fixture((0,))
    base = grade(report, truth)
    after = dict(base, memory_false_reuse_frames=1)
    assert not api["compare_scores"]({"all": base}, {"all": after})["passed"]
    with pytest.raises(ValueError):
        api["compare_scores"]({"all": base}, {"all": dict(after, returns=17)})


@pytest.mark.parametrize("when", [18, 25, 29])
def test_control_theft_disqualifies_recovery_even_if_original_returns(when):
    report, truth = fixture()
    baseline = grade(report, truth)
    row = report["rows"][when]
    current = report["current_memory"][str(when)]
    if when != 25:
        row["tracks"].pop(0)
        row["matched"][0] = None
        current["tracks"].pop(0)
    current["tracks"][-1]["id"] = 1
    row["tracks"][-1]["id"] = row["matched"][2] = 1
    c = grade(report, truth)
    assert c["joint_by_four"] == 1
    assert c["joint_sustained"] == 1
    assert c["raw_joint_immediate"] == 1 + (when != 29)
    assert c["joint_immediate"] == 1
    assert c["ambiguous_before"] == int(when == 18)
    assert c["conflicting_ids"] == 1
    assert not api["compare_scores"]({"all": baseline}, {"all": c})["passed"]


def test_same_id_used_for_different_owners_in_distinct_streams():
    report, truth = fixture()
    for frame in report["current_memory"].values():
        for track in frame["tracks"]:
            if track["id"] != 3:
                track["id"] = 3 - track["id"]
    c = grade(report, truth)
    assert c["conflicting_ids"] == 2
    assert c["memory_wrong_owner_frames"] == c["display_wrong_owner_frames"] == 0
    assert c["joint_by_four"] == 0


@pytest.mark.parametrize("when", [23, 28, 29])
def test_ghost_or_unmatched_box_is_not_a_missing_observation(when):
    report, truth = fixture()
    frame = report["current_memory"][str(when)]
    if when == 29:
        frame["tracks"].pop(0)
    frame["tracks"].append({"id": 1, "box": [93, 0, 103, 10]})
    c = grade(report, truth)
    assert c["joint_by_four"] == 1
    assert c["off_target_returns"] == 1


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_early_joint_confirmation_then_dropout_cannot_restart_timer(delay):
    report, truth = fixture()
    for t in range(29, 29 + delay):
        report["current_memory"][str(t)]["tracks"].pop(0)
    report["current_memory"][str(30 + delay)]["tracks"].pop(0)
    c = grade(report, truth)
    assert c["joint_by_four"] == 1
    assert c["joint_final"] == 2


def test_control_wrong_owner_blocks_comparison_with_replacement_only():
    report, truth = fixture((0, 1))
    baseline = grade(report, truth)
    report["current_memory"]["29"]["tracks"][-1]["id"] = 1
    c = grade(report, truth)
    assert c["returns"] == 0 and c["replacements"] == 2
    assert c["conflicting_ids"] == 1
    assert not api["compare_scores"]({"all": baseline}, {"all": c})["passed"]
