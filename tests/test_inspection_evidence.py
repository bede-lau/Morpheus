"""Offline moved-surface claims must survive all three registered exposures."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_relocated_surfaces import scene

from pipeline.training import inspection_evidence as grading
from pipeline.training.relocated_surfaces import measure

verify = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-mapper-return.py")
)["_owner_evidence"]


def _sample(frame):
    mask = frame["depth"] < 0.99
    y, x = np.nonzero(mask)
    box = (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))
    bounds = {0: np.array([[0.15, -0.14, 0], [0.47, 0.14, 0.08]])}
    return frame, [box], bounds, np.where(mask, 0, -1)


@pytest.fixture
def case():
    args = scene(assigned=False)
    reading = measure(*args)
    assert "relocated_surface" in reading["regions"][0]
    return {
        "samples": [_sample(args[0]), _sample(args[2])],
        "previews": [args[1], args[3]],
        "sides": [_sample(args[4])],
        "readings": [reading],
        "owners": [{0: 1}, {0: 1}],
        "persistent": [[0, 1]],
        "changed": set(),
        "owner_evidence": verify,
    }


def test_real_anonymous_side_and_independent_owner_ray(case):
    row = grading.grade_moved(**case)
    assert row["passed"] and row["measured_moved"] == 1
    assert row["errors_mm"] == pytest.approx([80.0])
    assert row["measured_ids"] == [1]
    json.dumps(row, allow_nan=False)
    case["persistent"] = []
    row = grading.grade_moved(**case)
    assert row["nonpersistent_moved"] == 1 and row["measured_moved"] == 0
    assert not row["errors_mm"]
    case["sides"][0][-1].fill(3)
    row = grading.grade_moved(**case)
    assert not row["passed"] and row["wrong_ids"] == [1]


@pytest.mark.parametrize(
    "key,value",
    [
        ("relocated_side_stamp", 6.0),
        ("relocated_previous_stamp", True),
        ("relocated_side_stamp", 5),
        ("relocated_previous_stamp", 3),
        ("relocated_surface", {}),
        ("relocated_side_box", [1, 2, 3, 4]),
    ],
)
def test_unsupported_claim_never_counts(case, key, value):
    case["readings"][0]["regions"][0][key] = value
    row = grading.grade_moved(**case)
    assert not row["passed"] and row["unverified_ids"] == [1] and not row["errors_mm"]


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "partial",
        "disputed",
        "owner",
        "extent",
        "baseline",
        "renamed",
        "embedded_stamp",
    ],
)
def test_missing_evidence_or_ambiguous_geometry(case, fault):
    prev = case["previews"][0]["regions"]
    if fault == "duplicate":
        prev.append(deepcopy(prev[0]))
    elif fault == "partial":
        prev[0]["partial"] = True
    elif fault == "disputed":
        prev[0]["identity_disputed"] = True
    elif fault == "owner":
        case["owners"][0].clear()
    elif fault == "extent":
        case["samples"][0][2][0][1, 1] += 0.001
    elif fault == "baseline":
        case["samples"][0][0]["world_from_camera"] = case["samples"][1][0][
            "world_from_camera"
        ]
    elif fault == "renamed":
        prev[0]["preview_id"] = 3
    else:
        case["readings"][0]["regions"][0]["relocated_surface"]["stamp"] = 6
    row = grading.grade_moved(**case)
    assert row["unverified_ids"] == [1] and row["measured_moved"] == 0


def test_unclaimed_competitor_can_block_a_match(case, monkeypatch):
    capture = grading._Capture(case["sides"][0][0], geometry_only=True)
    other = deepcopy(capture.rows[0])
    left, top, right, bottom = other["box"]
    other["box"] = (left + 1, top, right, bottom)
    capture.rows.append(other)
    monkeypatch.setattr(grading, "_Capture", lambda *args, **kwargs: capture)
    row = grading.grade_moved(**case)
    assert row["unverified_ids"] == [1] and not row["passed"]


def test_one_score_per_id_and_a_later_conflict_vetoes_it(case):
    side = deepcopy(case["sides"][0])
    side[0]["stamp"] = 7
    reading = deepcopy(case["readings"][0])
    reading["regions"][0]["relocated_side_stamp"] = 7
    case["sides"].append(side)
    case["readings"].append(reading)
    row = grading.grade_moved(**case)
    assert row["claims"] == 2 and row["measured_moved"] == 1
    side[-1].fill(2)
    row = grading.grade_moved(**case)
    assert row["wrong_ids"] == [1] and row["measured_moved"] == 0


def test_replaced_owner_or_slot_change_cannot_receive_credit(case):
    case["changed"] = {0}
    assert grading.grade_moved(**case)["wrong_ids"] == [1]
    case["changed"].clear()
    case["owners"][0] = {1: 1}
    assert grading.grade_moved(**case)["wrong_ids"] == [1]


def test_measurement_must_not_rewrite_source(case):
    case["readings"][0]["regions"][0]["box"] = [0, 0, 1, 1]
    with pytest.raises(ValueError, match="source preview"):
        grading.grade_moved(**case)


def test_abstention_and_duplicate_exposure(case):
    case["readings"] = [case["previews"][-1]]
    row = grading.grade_moved(**case)
    assert row["passed"] and row["claims"] == row["measured_moved"] == 0
    case["sides"][0][0]["stamp"] = 5
    with pytest.raises(ValueError, match="ordered"):
        grading.grade_moved(**case)


@pytest.mark.parametrize("i", [0, 1])
def test_cached_owner_does_not_certify_a_new_anchor_ray(case, i):
    case["samples"][i][-1].fill(-1)
    row = grading.grade_moved(**case)
    assert row["unverified_ids"] == [1] and row["measured_moved"] == 0


def test_single_post_restart_exposure_can_abstain(case):
    for key in ("samples", "previews", "owners"):
        case[key] = case[key][-1:]
    case["sides"] = []
    case["readings"] = []
    row = grading.grade_moved(**case)
    assert row["passed"] and not row["measured_ids"]


@pytest.mark.parametrize(
    "field, value",
    [
        ("span_m", [0.001, 0.001, 0.001]),
        ("height_above_support_m", 13.0),
        ("samples", 1),
        ("separation_deg", 175.0),
    ],
)
def test_plausible_payload_with_matching_stamps_must_replay(case, field, value):
    surface = case["readings"][0]["regions"][0]["relocated_surface"]
    assert surface.get(field) != value
    surface[field] = value
    result = grading.grade_moved(**case)
    assert not result["passed"]
    assert result["unverified_ids"] == [1] and not result["measured_ids"]
