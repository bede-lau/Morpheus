import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

audit = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/audit-seed-abstention.py")
)
Bank = audit["Bank"]
labels = [f"seed {i}" for i in range(64)]
text = np.eye(64, 768)
text[1, :2] = [0.8, 0.6]
text[2, [0, 2]] = [0.6, 0.8]
anchors = np.tile(text[0], (12, 1))
boxes = [[i * 30, 0, i * 30 + 20, 20] for i in range(4)]


def prediction(slot, name=0, runners=(4, 5)):
    return {
        "id": slot + 1,
        "box": boxes[slot],
        "name": labels[name],
        "candidates": [labels[i] for i in (name, *runners)],
        "calibrated": True,
        "recognition": "named",
    }


def fixture(n=20):
    frames = []
    rows = []
    for t in range(n):
        frames.append(
            [
                b
                if start <= t < 23
                or 29 <= t < 50
                or t >= 56
                or (n == 65 and i == 2 and t >= 14)
                else None
                for i, (b, start) in enumerate(zip(boxes[:3], (4, 9, 14), strict=True))
            ]
        )
        rows.append({"tracks": [], "matched": [None] * 3})
    truth = {
        "camera": "go2",
        "frames": frames,
        "objects": ["seed-3", "unknown", "seed-0"],
        "return_frame": 29,
    }
    data = {
        "camera": "go2",
        "clip": "go2-0",
        "mode": "live",
        "realtime": True,
        "start_frame": 0,
        "labels": labels.copy(),
        "rows": rows,
        "open_vocabulary": {"calibration": {"camera_prompts": True}},
    }
    if n == 65:
        truth.update(
            independent_trajectory=True,
            camera_offsets=list(range(n)),
            second_return_frame=56,
            continuous_distractor=True,
            relocated=True,
        )
        data.update(
            continuous=True,
            independent_trajectory=True,
            current_memory={str(i): {"tracks": []} for i in range(n)},
        )
    return data, truth


def put(data, t, slot, name=0):
    row = data["rows"][t]
    row["tracks"].append(prediction(slot, name))
    if slot < 3:
        row["matched"][slot] = slot + 1


def test_rule_uses_text_neighborhood_and_prior(tmp_path):
    np.savez(tmp_path / "panel.npz", seed=text, labels=labels)
    np.savez(tmp_path / "ref.npz", shape=anchors)
    bank = audit["load_bank"](tmp_path / "panel.npz", None, tmp_path / "ref.npz")
    assert bank.veto(prediction(0))
    assert not bank.veto(prediction(0, runners=(1, 4)))
    assert not bank.veto(prediction(0, runners=(4, 2)))
    assert not bank.veto(prediction(0, 3))
    assert not bank.veto({"name": None})


def test_recompute_first_survivor_and_count_correct_harm():
    data, truth = fixture()
    put(data, 4, 0)
    put(data, 5, 0, 3)
    put(data, 9, 1)
    put(data, 14, 2)
    put(data, 15, 3)
    saved = deepcopy(data)
    c, _, _ = audit["grade"](Bank(labels, text, anchors), data, truth)
    assert data == saved
    assert c["events"] == 3 and c["baseline_wrong"] == 2
    assert c["baseline_correct"] == c["shadow_correct"] == 1
    assert c["lost_correct"] == c["wrong_to_correct"] == c["delayed"] == 1
    assert c["baseline_absent_accepted"] == c["wrong_to_abstain"] == c["absent"] == 1
    assert c["shadow_absent_accepted"] == c["shadow_wrong"] == 0
    assert c["baseline_off_box"] == 1 and c["shadow_off_box"] == 0


@pytest.mark.parametrize("n", [40, 65])
def test_returns_count_misses_and_exclude_fixed_control(n):
    data, truth = fixture(n)
    put(data, 14, 2)
    put(data, 29, 0, 3)
    if n == 65:
        put(data, 56, 1)
    c, phases, targets = audit["grade"](
        Bank(labels, text, anchors), data, truth, two_gap=n == 65
    )
    assert c["events"] == 6
    assert phases["first"]["shadow_correct"] == 1
    if n == 65:
        assert targets == ["seed 3", "unknown"]
        assert (
            c["lost_correct"] == 0 and phases["second"]["baseline_absent_accepted"] == 1
        )
    else:
        assert c["lost_correct"] == 1 and "second" not in phases


@pytest.mark.parametrize(
    "field", ["gallery", "rank", "candidate", "boxes", "order", "schedule"]
)
def test_fail_closed(field):
    data, truth = fixture()
    put(data, 4, 0)
    row = data["rows"][4]
    track = row["tracks"][0]
    if field == "gallery":
        track["memory_evidence"] = True
    elif field == "rank":
        track["name"] = labels[3]
    elif field == "candidate":
        track["candidates"][2] = "outside bank"
    elif field == "boxes":
        row["matched"][0] = None
    elif field == "order":
        data["labels"].reverse()
    else:
        truth["frames"][5][0] = None
    with pytest.raises(ValueError):
        audit["grade"](Bank(labels, text, anchors), data, truth)


def test_panel_and_clip_integrity(tmp_path):
    with pytest.raises(ValueError):
        Bank(labels, text, np.full_like(anchors, np.nan))
    with pytest.raises(ValueError):
        Bank(labels, text * 2, anchors)
    with pytest.raises(ValueError):
        Bank([*labels[:-1], "seed-0"], text, anchors)
    root, reports = tmp_path / "truth", tmp_path / "reports"
    (root / "go2-0").mkdir(parents=True)
    reports.mkdir()
    data, truth = fixture()
    (root / "go2-0/truth.json").write_text(json.dumps(truth))
    args = Bank(labels, text, anchors), [(root, reports)]
    with pytest.raises(ValueError, match="one report"):
        audit["audit"](*args)
    (reports / "go2-0.json").write_text(json.dumps(data))
    result = audit["audit"](*args)
    assert result["pooled"]["shadow_abstained"] == 3 and result["shadow_only"]
    with pytest.raises(ValueError, match="ten profiles"):
        audit["audit"](*args, require_ten=True)
    with pytest.raises(ValueError, match="Repeated"):
        audit["audit"](args[0], args[1] * 2)


@given(st.lists(st.tuples(st.sampled_from(["yes", "no"]), st.booleans()), max_size=65))
def test_veto_never_creates_an_acceptance(observations):
    events = [(i, name, veto) for i, (name, veto) in enumerate(observations)]
    c = audit["_score"]("yes", True, events)
    assert c["shadow_abstained"] >= c["baseline_abstained"]
    assert c["shadow_correct"] + c["shadow_wrong"] + c["shadow_abstained"] == 1
    assert (
        c["baseline_correct"] - c["lost_correct"] + c["wrong_to_correct"]
        == c["shadow_correct"]
    )
