"""The timing coordinator pairs exact exposures, keeping quality counts per scene."""

import json
import runpy
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_pr57_identity import _row

qa = runpy.run_path(str(Path(__file__).parents[1] / "scripts/qa-pr57-paired.py"))
SEED = 346892001


def _rows(arm, seed=SEED):
    rows = []
    for i, profile in enumerate(qa["PROFILES"]):
        row = _row([14, 84], [84] if arm == "guard" else [14, 84])
        row.update(
            seed=seed + i,
            base_seed=seed,
            profile=profile,
            sensor_sha256=f"{i:064x}",
            frame_sha256=[str(j) for j in range(15)],
            native_votes=True,
            numpy="test",
            opencv="test",
            all_camera_ms=[i * 15 + j + (arm == "guard") for j in range(15)],
        )
        rows.append(row)
    return rows


def test_fingerprint_includes_calibration_pose_colour_and_depth():
    frame = {
        "rgb": np.zeros((3, 4, 3), np.uint8),
        "depth": np.ones((3, 4), np.float32),
        "intrinsics": np.eye(3),
        "world_from_camera": np.eye(4),
    }
    fingerprint = qa["fingerprint"]
    assert fingerprint(frame) == fingerprint(deepcopy(frame))
    for field in frame:
        changed = deepcopy(frame)
        changed[field].flat[0] += 1
        assert fingerprint(changed) != fingerprint(frame)


def test_time_all_calls_keep_outliers_and_match_by_role():
    panel = {arm: _rows(arm) for arm in ("guard", "parent")}
    result = qa["paired"](panel, SEED)
    assert result["order"] == ["guard", "parent"]
    assert result["paired_calls"] == 150
    assert result["enrollment"]["paired_calls"] == 10
    assert result["enrollment"]["parent_p95_ms"] == np.percentile(
        np.arange(0, 150, 15), 95
    )
    assert result["parent_p95_ms"] == np.percentile(np.arange(150), 95)
    assert result["guard_p95_ms"] == np.percentile(np.arange(1, 151), 95)
    assert result["median_paired_delta_ms"] == result["p95_paired_delta_ms"] == 1
    again = deepcopy(panel)
    again["guard"][0]["all_camera_ms"][0] += 1000
    qa["paired"](again, SEED, panel)
    again["guard"][0]["identity_error_ids"] = [35]
    with pytest.raises(ValueError, match="Replay changed"):
        qa["paired"](again, SEED, panel)


@pytest.mark.parametrize(
    "fault",
    ["missing", "duplicate", "seed", "frame", "native", "nan", "short", "control"],
)
def test_no_partial_or_mismatched_timing_pairs(fault):
    panel = {arm: _rows(arm) for arm in ("guard", "parent")}
    rows = panel["guard"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[2] = rows[1]
    elif fault == "seed":
        rows[1]["seed"] = SEED
    elif fault == "frame":
        rows[2]["frame_sha256"][-1] = "mismatch"
    elif fault == "native":
        rows[3]["native_votes"] = False
    elif fault == "nan":
        rows[4]["all_camera_ms"][0] = float("nan")
    elif fault == "short":
        rows[5]["all_camera_ms"].pop()
    else:
        rows[6]["reuse_by_exposure"].pop()
    with pytest.raises(ValueError):
        qa["paired"](panel, SEED)


def test_default_three_panels_reversed_repeats_without_inflating_quality(
    monkeypatch, tmp_path
):
    output = tmp_path / "report"
    env = qa["main"].__globals__
    monkeypatch.setitem(env, "snapshot", lambda revision, target: None)
    monkeypatch.setattr(sys, "argv", ["qa-pr57-paired.py", str(output)])

    def fake_run(cmd, *, check, env, cwd=None, stdout=None):
        assert check
        if stdout is None:
            return
        assert cmd[2] == "--worker"
        arm = cwd.name
        rows = _rows(arm, int(cmd[-1]))
        if arm == "parent":
            rows[0].update(
                identity_error_ids=[3], donor_reuse=2, reuse_by_exposure=[2, 0, 0, 0]
            )
        for row in rows:
            print(json.dumps(row), file=stdout)

    monkeypatch.setattr(env["subprocess"], "run", fake_run)
    qa["main"]()
    report = json.loads((output / "summary.json").read_text())
    assert set(report["panels"]) == {"248701020", "248703020", "346892001"}
    assert report["recall"] and report["follow_requests"]
    assert len(list(output.glob("*.jsonl"))) == 12
    for panel in report["panels"].values():
        a, b = panel["timings"]
        assert a["order"] == b["order"][::-1]
        totals = panel["totals"]
        assert totals["enrolled"]["eligible"] == 3200
        assert totals["persistent"]["eligible"] == 3080
        assert totals["moved"]["eligible"] == 680
        assert totals["stationary"]["eligible"] == 2400
        assert totals["witness"]["lost_on_retained"] == 10
        assert totals["persistent"]["lost"] == 0
        assert totals["parent"]["identity_errors"] == 1
        assert totals["identity_error_ids"] == {"added": 0, "removed": 1}
        assert totals["parent"]["donor_exposures"] == 40
        assert totals["parent"]["donor_id_claims"] == 2
        assert totals["parent"]["donor_exposures_with_reuse"] == 1
    with pytest.raises(FileExistsError):
        qa["main"]()
