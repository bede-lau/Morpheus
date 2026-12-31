"""The paired audit must fail on lost evidence even with unchanged counts."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training import inspection_cloud

SCRIPTS = Path(__file__).parents[1] / "scripts"
qa = runpy.run_path(str(SCRIPTS / "qa-pr55-paired.py"))


@given(
    st.permutations(range(5)), st.sampled_from(["xyz", "rgb", "witness", "preview_id"])
)
def test_reordered_cores_require_every_original_byte(order, field):
    core = np.zeros(4, dtype=inspection_cloud._POINT)
    core["preview_id"] = [1, 1, 2, 2]
    core["pixel"][:, 0] = np.arange(4)
    core["witness"] = 1
    expanded = np.concatenate([core, core[:1]])
    expanded["pixel"][-1, 0] = 4
    compare = qa["compare_clouds"]
    shape = (3, 1, 5)
    assert not any(compare(core, expanded[list(order)], shape).values())
    expanded[field][0] = 2
    result = compare(core, expanded[list(order)], shape)
    assert result == {"lost_core_points": 1, "lost_ids": [], "new_ids": []}
    assert compare(core, core[:2], shape)["lost_ids"] == [2]
    with pytest.raises(ValueError, match="Duplicate"):
        compare(core, np.repeat(core[:1], 2), shape)


def test_paired_order_and_p95_use_samples_not_medians():
    assert list(qa["order"](2)) == ["before", "after", "after", "before"]
    times = qa["paired_times"]({"before": [1, 2, 10], "after": [10, 2, 1]})
    assert times["p95_change"] == 0
    assert times["paired_delta"]["p95"] == pytest.approx(8.1)
    assert times["before"]["p95"] == pytest.approx(9.2)
    with pytest.raises(ValueError, match="at least one"):
        qa["benchmark"](0)


def test_inclusive_limits_without_rounding_or_vacuous_success():
    score = qa["accuracy"]
    errors = {"span_mm": [5] * 10 + [17] * 2, "center_mm": [2.5] * 10 + [7.25] * 2}
    assert not score(errors)["missed"]
    errors["center_mm"][:10] = [2.50004] * 10
    assert score(errors)["missed"] == ["center_mm.median"]
    assert len(score({"span_mm": [], "center_mm": []})["missed"]) == 4


def test_preview_pair_changes_are_detected_even_when_counts_match():
    steps = iter([0, 1, 0, 1, 1, 0])

    def run(frame, module):
        arm = next(steps)
        return {
            "initial_pairs": [[3, 7], [4, 8]],
            "pairs": [[3 + arm, 7 + arm]],
            "all_camera_ms": [1.0, 2.0],
            "passed": True,
        }

    summary, _ = qa["preview_profile"](None, run, 2)
    assert not summary["preserved"]
    assert summary["lost_pairs"] == [(3, 7)]
    assert summary["camera_ms"]["before"]["n"] == 4


def test_archive_roundtrip_and_strata_with_identical_arms():
    # No Git history needed in a shallow CI checkout.
    scenes = runpy.run_path(str(SCRIPTS / "qa-pr55-scenes.py"))
    grade = runpy.run_path(str(SCRIPTS / "benchmark-mapper-inventory.py"))[
        "grade_cloud"
    ]
    modules = dict.fromkeys(qa["ARMS"], inspection_cloud)
    result, _, _ = qa["archive_profile"](
        scenes["scene"]("coarse"), modules, grade, 1, scenes["gap_groups"]()
    )
    assert result["preserved"] and result["before"] == result["after"]
    assert result["after"]["verified"] == 320 and result["lost_core_points"] == 0
    groups = result["after"]["by_depth_gap"]
    assert groups["clean"]["span_mm"]["n"] == 100
    assert groups["severe"]["span_mm"]["n"] == 40
    assert groups["clean"]["span_mm"]["p95"] < groups["severe"]["span_mm"]["median"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "preserved,strict,code", [(False, False, 1), (True, False, 0), (True, True, 1)]
)
def test_cli_separates_preservation_from_quality(
    monkeypatch, capsys, preserved, strict, code
):
    result = {
        "preserved": preserved,
        "geometry_misses": ["wide"],
        "preview_p95_increases": [],
    }
    monkeypatch.setitem(qa["main"].__globals__, "benchmark", lambda n: result)
    monkeypatch.setattr(sys, "argv", ["qa"] + (["--require-targets"] if strict else []))
    assert qa["main"]() == code
    assert json.loads(capsys.readouterr().out) == result
