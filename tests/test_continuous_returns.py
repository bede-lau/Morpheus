"""Offline swaps must not count the always-visible prop as a return."""

import json
import runpy
from pathlib import Path

import pytest

qa = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/grade-continuous-returns.py")
)


def clip():
    frames, rows = [], []
    for t in range(40):
        boxes = []
        tracks = []
        ids = []
        for i, arrival in enumerate((4, 9, 14)):
            seen = t >= arrival and not (i < 2 and 23 <= t < 29)
            slot = 1 - i if i < 2 and t >= 29 else i
            box = [20 * slot, 0, 20 * slot + 10, 10] if seen else None
            boxes.append(box)
            ids.append(i + 1 if seen else None)
            if seen:
                tracks.append({"id": i + 1, "box": box})
        frames.append(boxes)
        rows.append({"matched": ids, "tracks": tracks, "late_ms": 0})
    truth = {
        "camera": "go2",
        "objects": ["desk-lamp", "cup", "toy"],
        "return_frame": 29,
        "continuous_distractor": True,
        "relocated": True,
        "frames": frames,
    }
    report = {
        "camera": "go2",
        "clip": "go2-0",
        "fps": 30,
        "continuous": True,
        "realtime": True,
        "mode": "live",
        "open_vocabulary": True,
        "rows": rows,
        "detector_seconds": [],
    }
    return report, truth


def test_perfect():
    score = qa["grade"](*clip())
    assert score["retained"] == score["returns"] == score["sustained"] == 2
    assert (
        score["all_sustained"] == score["controls"] == score["control_sustained"] == 1
    )
    assert score["control_gap_hits"] == score["control_gap_frames"] == 6
    assert score["visible_targets"] == 3
    assert score["exact_named"] == score["ever_wrong"] == 0


@pytest.mark.parametrize("t", [22, 29, 30, 39])
def test_missing_swapped_detection(t):
    report, truth = clip()
    row = report["rows"][t]
    row["tracks"].pop(0)
    row["matched"][0] = None
    score = qa["grade"](report, truth)
    assert score["retained"] == (1 if t <= 29 else 2)
    assert score["returns"] == 2 and score["sustained"] == 1
    assert score["all_sustained"] == 0 and score["control_sustained"] == 1


@pytest.mark.parametrize("t", [22, 23, 28, 29, 39])
def test_control_dropout(t):
    report, truth = clip()
    row = report["rows"][t]
    row["tracks"].pop()
    row["matched"][2] = None
    score = qa["grade"](report, truth)
    assert score["control_gap_retained"] == int(t >= 29)
    assert score["control_sustained"] == score["all_sustained"] == 0
    assert score["sustained"] == score["returns"] == 2


def test_swapped_ids_and_ghost():
    report, truth = clip()
    for row in report["rows"][29:]:
        row["tracks"][0]["id"], row["tracks"][1]["id"] = 2, 1
        row["matched"] = [2, 1, 3]
    report["rows"][26]["tracks"].append({"id": 1, "box": [0, 0, 10, 10]})
    score = qa["grade"](report, truth)
    assert score["retained"] == score["sustained"] == 0
    assert score["wrong_target_frames"] == 22
    assert score["ghosts"] == 1


def test_names_include_late_corrections_and_early_control():
    report, truth = clip()
    rows = report["rows"]
    rows[16]["tracks"][2]["name"] = "clock"
    rows[29]["tracks"][0]["name"] = "light"
    rows[30]["tracks"][0]["name"] = "desk lamp"
    rows[31]["tracks"][1]["suggested_name"] = "cup"
    rows[32]["tracks"].append({"id": 5, "box": [120, 0, 123, 3], "name": "cup"})
    score = qa["grade"](report, truth)
    assert score["ever_wrong"] == 2
    assert score["unmatched_named_frames"] == 1
    assert score["return_exact"] == score["return_wrong"] == score["exact_named"] == 1
    assert score["control_wrong"] == 0


@pytest.mark.parametrize(
    "error", ["fabricated", "missing", "wrong-camera", "empty-gap", "flag", "duplicate"]
)
def test_inconsistent_evidence(error):
    report, truth = clip()
    if error == "fabricated":
        report["rows"][29]["matched"] = [2, 1, 3]
    elif error == "missing":
        report["rows"].pop()
    elif error == "wrong-camera":
        truth["camera"] = "panda"
    elif error == "empty-gap":
        truth["frames"][25][2] = None
    elif error == "flag":
        truth.pop("continuous_distractor")
    elif error == "duplicate":
        report["rows"][29]["tracks"][1]["id"] = 1
    with pytest.raises(ValueError):
        qa["grade"](report, truth)


def test_file_coverage(tmp_path):
    report, truth = clip()
    folder = tmp_path / "go2-0"
    folder.mkdir()
    (folder / "truth.json").write_text(json.dumps(truth))
    with pytest.raises(ValueError, match="each fixture"):
        qa["grade_files"](tmp_path, tmp_path)
    (tmp_path / "go2-0.json").write_text(json.dumps(report))
    assert qa["grade_files"](tmp_path, tmp_path)["all"]["returns"] == 2
    with pytest.raises(ValueError, match="ten cameras"):
        qa["grade_files"](tmp_path, tmp_path, require_ten=True)
