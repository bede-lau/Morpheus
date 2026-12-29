"""Synthetic report checks only. No rendering or model loads."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import pytest
from test_revisit_occupied import replay
from test_summarize_return_views import pair

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check-room-release.py"))
check = api["check"]
rgb = api["rgb"]


def _recognition():
    arm = {
        "temporal_pairs": False,
        "independent_trajectory": True,
        "counts": {},
        "timings": {},
        "targets": [],
    }
    report, truth = replay()
    report["labels"] = ["desk lamp", "cup"]
    for row in report["rows"]:
        for track in row["tracks"]:
            name = truth["objects"][track["id"] - 1]
            track.update(name=name, candidates=[name])
    c, items = rgb["grade"](report, truth)
    sample = rgb["_timings"](report, truth)
    for rig in sorted(api["cameras"] | {"all"}):
        count = 20 if rig == "all" else 2
        arm["counts"][rig] = {k: n * count for k, n in c.items()}
        arm["timings"][rig] = rgb["_pool"]([sample] * count)
        if rig != "all":
            arm["targets"].extend(
                dict(item, clip=f"{rig}-{i}") for i in (0, 1) for item in items
            )
    d = {
        "baseline": arm,
        "candidate": deepcopy(arm),
        "changes": {
            k: {"fixed": [], "regressed": []} for k in ("first", "second", "both")
        },
    }
    d["candidate"]["temporal_pairs"] = True
    d["gate"] = rgb["compare_regressions"](d)
    return d


def _persistent_report(n=200, *, donor=False):
    moved = max(0, n - 240)
    owners = [*range(moved), *range(80, 80 + n - moved)]
    return {
        "eligible": 240 if donor else 308,
        "visible_all": n,
        "initial": n,
        "primary": n,
        "revisit": n,
        "primary_original": n,
        "revisit_original": n,
        "persistent": n,
        "moved": moved,
        "stationary": n - moved,
        "owners": owners,
        "pairs": [[i, {1: 42, 3: 43}.get(i, 1000 + i)] for i in owners],
        "excluded_ids": [],
    }


@pytest.fixture
def evidence():
    manifest = []
    batches = []
    for n in range(2):
        pos, neg = [], []
        for i, rig in enumerate(sorted(api["cameras"]), 1):
            a, b = pair(n * 10 + i)
            if not n:
                manifest.append(
                    {
                        "profile": {"pantry": "G1 pantry", "so101": "SO-101"}.get(
                            rig, rig
                        ),
                        "sha256": a["sensor_sha256"],
                    }
                )
            for r in (a, b):
                r["sensor_sha256"] = manifest[i - 1]["sha256"]
                r["revisit_offset_mm"] = r["revisit"]["offset_mm"] = 60
                for frame in r["native"]:
                    frame.update(unique_meshes=300, original_owners=256)
                r["history_count"] = 300
                r["history_audit"].update(records=300, unresolved=2)
                for field in (
                    "unscored",
                    "wrong_owner",
                    "wrong_anchor",
                    "replacement_reuse",
                    "invalid_pair",
                    "wrong_displacement",
                    "wrong_dimensions",
                ):
                    r["preview"][field] = 0
                r["revisit"]["unique_meshes"] = 209
                r["revisit"]["persistent_owners"] = _persistent_report(donor=r is b)
                r["measured"] = [1, 3]
                r["preview"].update(verified_owners=[1, 3], verified=2, passed=True)
                r["preview_faults"].update(
                    wrong_anchor=0, replacement_reuse=0, bad_recall=0
                )
            b["revisit"].update(linked_visible_ids=[43], linked_visible_owners=[3])
            pos.append(a)
            neg.append(b)
        batches.append((pos, neg))
    return manifest, batches, _recognition()


def test_persistent_and_single_frame_denominators(evidence):
    out = check(*evidence)
    assert out["passed"], out["reasons"]
    assert out["scope"] == "simulation_smoke"
    assert out["release"]["status"] == "unevaluated"
    assert any("remeasured" in x for x in out["release"]["unmeasured"])
    d = out["dense"]
    assert d["shifted_hit_200"] == d["trials"]
    assert d["persistent_hit_200"] == 20 and d["persistent_hit_300"] == 0
    assert d["persistent_owners"] == 4000 and d["peak_persistent_owners"] == 200
    assert d["persistent_missing"] == 0
    assert d["moved_survivors"] == 1360
    assert d["native_hit_300"] == 20 and d["peak_shifted_owners"] == 209
    assert d["linked_recovered"] == d["linked_exposed_and_recovered"] == 20
    assert d["measured_before_visit"] == 40 and d["measured_and_recovered"] == 20
    assert out["rgb"]["first_names"]["correct_first_accepts"] == 120


@pytest.mark.parametrize(
    "bad",
    [
        "positive",
        "duplicate",
        "hash",
        "seed",
        "pose",
        "identity",
        "camera",
        "targets",
        "latency",
        "aggregate",
        "tampered",
        "wrong_arms",
        "incomplete",
    ],
)
def test_fail_closed(evidence, bad):
    manifest, batches, report = evidence
    a, b = batches[0]
    cand = report["candidate"]
    if bad == "positive":
        a.pop()
    elif bad == "duplicate":
        manifest[0]["profile"] = manifest[1]["profile"]
    elif bad == "hash":
        manifest[0]["sha256"] = "f" * 64
    elif bad == "seed":
        a[0]["seed"] = b[0]["seed"] = 11
    elif bad == "pose":
        for row in a + b:
            row["revisit_offset_mm"] = row["revisit"]["offset_mm"] = 0
    elif bad == "identity":
        a[0]["measured"] = []
    elif bad == "camera":
        del cand["counts"]["so101"]
    elif bad == "targets":
        cand["targets"][0] = cand["targets"][1]
    elif bad == "latency":
        cand["timings"]["iiwa"]["first"]["p95_ms"] = float("nan")
    elif bad == "aggregate":
        cand["timings"]["all"]["initial"]["first_accepts"] -= 1
    elif bad == "tampered":
        report["changes"]["both"]["regressed"].append({})
    elif bad == "wrong_arms":
        cand["temporal_pairs"] = False
    elif bad == "incomplete":
        batches.pop()
    with pytest.raises(ValueError):
        check(*evidence)


@pytest.mark.parametrize("fault", ["arm", "layout", "dependency", "integer"])
def test_reject_mixed_stationary_tracking(evidence, fault):
    for batch in evidence[1]:
        for rows in batch:
            for row in rows:
                row["cell_landmarks"] = fault != "dependency"
                row["stationary_revisit"] = 1 if fault == "integer" else True
    if fault == "arm":
        del evidence[1][0][1][0]["stationary_revisit"]
    elif fault == "layout":
        for rows in evidence[1][0]:
            for row in rows:
                del row["stationary_revisit"]
    with pytest.raises(ValueError, match="stationary_revisit|Mixed dense"):
        check(*evidence)


def test_separately_exposed_and_recovered_not_same_owner(evidence):
    donor = evidence[1][0][1][0]["revisit"]
    donor.update(linked_visible_ids=[42], linked_visible_owners=[1])
    result = check(*evidence)
    assert not result["passed"]
    assert result["dense"]["linked_exposed_and_recovered"] == 19
    assert (
        result["dense"]["linked_recovered"] == result["dense"]["linked_exposed"] == 20
    )


def test_missing_recovery_cannot_hide_in_other_batch(evidence):
    visit = evidence[1][1][0][0]["revisit"]
    visit.update(reacquired_owners=[], reacquired=0)
    result = check(*evidence)
    assert not result["passed"]
    assert any("zero linked_recovered" in s for s in result["reasons"])


def test_conflict_already_in_previsit_counts_once(evidence):
    for rows in evidence[1][0]:
        rows[0]["native"][3]["wrong"] = [[241, 45, 75]]
    result = check(*evidence)
    assert not result["passed"]
    assert result["dense"]["wrong_native_observations"] == 1


def test_stored_pass_cannot_hide_rgb_regression(evidence):
    timings = evidence[2]["candidate"]["timings"]
    timings["go2"]["second"].update(p95_ms=103, ranked_under_100ms=3)
    timings["all"]["second"]["ranked_under_100ms"] -= 1
    result = check(*evidence)
    assert not result["passed"] and not result["rgb"]["reported_gate_matches"]
    assert result["rgb"]["gate"]["failures"] == {
        "go2": ["second.ranked_under_100ms", "second.p95_ms"],
        "all": ["second.ranked_under_100ms"],
    }


@pytest.mark.parametrize("fault", ["conflict", "wrong", "absent"])
def test_regression_parity_alone_insufficient(evidence, fault):
    for arm in ("baseline", "candidate"):
        for camera, multiplier in (("all", 40), *((r, 4) for r in api["cameras"])):
            if fault == "conflict":
                evidence[2][arm]["counts"][camera]["conflicting_ids"] = multiplier
            else:
                for phase in rgb["phases"]:
                    m = evidence[2][arm]["timings"][camera][phase]
                    errors = multiplier if fault == "wrong" else 0
                    m.update(
                        first_accepts=errors,
                        correct_first_accepts=0,
                        wrong_first_accepts=errors,
                        first_accept_confusions=[
                            {
                                "expected": label,
                                "accepted": "boot",
                                "count": errors // 2,
                            }
                            for label in ("cup", "desk lamp")
                            if errors
                        ],
                    )
    result = check(*evidence)
    assert result["rgb"]["gate"]["passed"]
    assert not result["passed"]


def test_cli_rejects_truncated_input(tmp_path, capsys):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([]))
    assert (
        api["main"](
            [
                "--manifest",
                str(path),
                "--rgb",
                str(path),
                "--batch",
                str(path),
                str(path),
            ]
        )
        == 2
    )
    assert "Invalid release evidence" in capsys.readouterr().err


@pytest.mark.parametrize(
    "fault", ["unchecked", "history", "anchors", "unscored", "off_box"]
)
def test_inconsistent_evidence_cannot_pass(evidence, fault):
    for arm in evidence[1][0]:
        row = arm[0]
        if fault == "unchecked":
            row["preview"]["wrong_dimensions"] = 1
        elif fault == "history":
            row["history_count"] -= 1
        elif fault == "anchors":
            row["native"][0]["original_owners"] = 321
        elif fault == "unscored":
            row["revisit"]["unique_meshes"] = -1
        else:
            evidence[2]["candidate"]["timings"]["iiwa"][
                "off_box_named_observations"
            ] = 1
    with pytest.raises(ValueError):
        check(*evidence)


@pytest.mark.parametrize(
    "bad",
    [
        "agreement",
        "raw",
        "conflict",
        "ghost",
        "ghost_count",
        "pair",
        "pair_total",
        "latency",
        "preview",
        "owners",
    ],
)
def test_contradictions_are_malformed(evidence, bad):
    candidate = evidence[2]["candidate"]
    slot = candidate["targets"][0]
    if bad == "agreement":
        slot["before_agreed"] = False
    elif bad == "raw":
        slot["first_raw"] = False
    elif bad == "conflict":
        slot["first_conflicted"] = True
    elif bad == "ghost":
        slot["first_ghost_frames"] = 1
    elif bad == "ghost_count":
        candidate["counts"]["go2"]["first_ghost_frames"] = 1
        candidate["counts"]["all"]["first_ghost_frames"] = 1
    elif bad == "pair":
        candidate["timings"]["go2"]["first"]["first_accept_confusions"] = [
            {"expected": "cup", "accepted": "boot", "count": 1}
        ]
    elif bad == "pair_total":
        for r in ("go2", "all"):
            m = candidate["timings"][r]["first"]
            m["correct_first_accepts"] -= 1
            m["wrong_first_accepts"] += 1
            m["first_accept_confusions"] = [
                {"expected": "cup", "accepted": r, "count": 1}
            ]
    elif bad == "latency":
        for row in candidate["timings"].values():
            row["first"].update(ranked_under_100ms=0, p95_ms=10)
    elif bad == "preview":
        for rows in evidence[1][0]:
            rows[0]["preview"]["passed"] = False
    elif bad == "owners":
        evidence[1][0][0][0]["revisit"]["unique_meshes"] = 1
    with pytest.raises(ValueError):
        check(*evidence)


@pytest.mark.parametrize(
    "poor,reason",
    [
        ("low", "200 distinct"),
        ("geometry", "measured_and_recovered"),
        ("pooled", "correct RGB first names"),
        ("offbox", "outside matched boxes"),
    ],
)
def test_honest_shortfalls_are_blocked_not_malformed(evidence, poor, reason):
    for left, right in evidence[1]:
        for row in left + right:
            if poor == "low":
                row["revisit"]["unique_meshes"] = 199
                row["revisit"]["persistent_owners"] = _persistent_report(
                    199, donor=row.get("replace_on_revisit", False)
                )
            elif poor == "geometry":
                row["measured"] = []
                row["preview"].update(verified_owners=[], verified=0, passed=False)
                row["passed"] = False
    for arm in ("baseline", "candidate"):
        timings = evidence[2][arm]["timings"]
        if poor == "pooled":
            for rig, data in timings.items():
                for phase in rgb["phases"]:
                    credit = int(rig in ("all", "go2") and phase == "initial")
                    data[phase].update(
                        first_accepts=credit, correct_first_accepts=credit
                    )
        elif poor == "offbox":
            for rig in ("all", "go2"):
                timings[rig].update(
                    off_box_named_observations=70, gap_off_box_named_observations=70
                )
    out = check(*evidence)
    assert not out["passed"] and out["release"]["status"] == "blocked"
    assert any(reason in msg for msg in out["reasons"])


def test_latency_interpolation_matches_scorer():
    for n in range(1, 41):
        for fast in range(n + 1):
            values = [0.0] * fast + [100.0] * (n - fast)
            api["_check_latency"](
                {
                    "ranked": n,
                    "ranked_under_100ms": fast,
                    "p95_ms": float(rgb["np"].percentile(values, 95)),
                }
            )


def test_legacy_snapshots_remain_readable_but_unmeasured(evidence):
    for positive, negative in evidence[1]:
        for row in positive + negative:
            del row["revisit"]["persistent_owners"]
    result = check(*evidence)
    assert not result["passed"]
    assert result["dense"]["persistent_missing"] == 20
    assert result["dense"]["peak_persistent_owners"] is None
    assert result["dense"]["persistent_hit_200"] is None
    assert result["dense"]["persistent_hit_300"] is None
    assert any("rerun" in reason for reason in result["reasons"])
    assert any("persistence" in m for m in result["release"]["unmeasured"])


def test_missing_replacement_evidence_cannot_hide_in_a_complete_positive(evidence):
    del evidence[1][0][1][0]["revisit"]["persistent_owners"]
    result = check(*evidence)
    assert not result["passed"] and result["dense"]["persistent_missing"] == 1
    assert result["dense"]["persistent_owners"] is None
    assert result["batches"][0]["profiles"]["go2"]["persistent_hit_200"] is None


def test_many_visible_objects_do_not_prove_persistence(evidence):
    for positive, _ in evidence[1]:
        for row in positive:
            row["revisit"]["persistent_owners"] = dict(
                _persistent_report(199), initial=200, primary=200, primary_original=200
            )
    result = check(*evidence)
    assert not result["passed"] and result["dense"]["shifted_hit_200"] == 20
    assert result["dense"]["persistent_hit_200"] == 0
    assert result["dense"]["peak_persistent_owners"] == 199
    assert any("200 original" in reason for reason in result["reasons"])


def test_300_threshold_is_per_trial_and_excludes_donor_counts(evidence):
    positive, negative = evidence[1][0]
    for row in (positive[0], negative[0]):
        row["native"][5].update(
            original_owners=300, original_moved_owners=list(range(60))
        )
        row["revisit"].update(primary_moved_owners=list(range(60)), unique_meshes=300)
    positive[0]["revisit"].update(
        original_moved_owners=list(range(60)),
        reacquired_owners=list(range(60)),
        reacquired=60,
        persistent_owners=_persistent_report(300),
    )
    negative[0]["revisit"]["persistent_owners"] = _persistent_report(240, donor=True)
    result = check(*evidence)
    totals = result["dense"]
    assert totals["persistent_hit_300"] == 1 and totals["persistent_hit_200"] == 20
    assert totals["persistent_owners"] == 19 * 200 + 300
    assert totals["persistent_stationary"] == 19 * 200 + 240
    assert totals["persistent_moved"] == 60
    assert result["batches"][0]["profiles"]["go2"]["persistent_hit_300"] is True


@pytest.mark.parametrize(
    "bad",
    [
        "id",
        "owner",
        "malformed",
        "noninteger",
        "counts",
        "intersection",
        "missing_owner",
        "visible",
        "excluded",
        "moved",
        "donor",
        "mismatch",
        "denominator",
        "out_of_room",
        "early",
        "reused_id",
    ],
)
def test_invalid_persistence_evidence_is_rejected(evidence, bad):
    positive, negative = evidence[1][0]
    data = positive[0]["revisit"]["persistent_owners"]
    control = negative[0]["revisit"]["persistent_owners"]
    if bad == "id":
        data["pairs"][0][1] = data["pairs"][1][1]
    elif bad == "owner":
        data["pairs"][0][0] = data["pairs"][1][0]
    elif bad == "malformed":
        data["pairs"][0] = [100]
    elif bad == "noninteger":
        data["pairs"][0][1] = True
    elif bad == "counts":
        data["persistent"] -= 1
    elif bad == "intersection":
        data["primary_original"] -= 1
    elif bad == "missing_owner":
        data["owners"].pop()
    elif bad == "visible":
        data["visible_all"] -= 1
    elif bad == "excluded":
        data["excluded_ids"] = [data["pairs"][0][1]]
    elif bad == "moved":
        data["moved"] = 1
    elif bad == "donor":
        control["owners"][0] = control["pairs"][0][0] = 2
        control.update(moved=1, stationary=199)
    elif bad == "mismatch":
        control["pairs"][0][1] += 9999
    elif bad == "denominator":
        data["eligible"] = 320
    elif bad == "early":
        control["initial"] += 1
    elif bad == "reused_id":
        control["owners"][-1] = control["pairs"][-1][0] = 319
    else:
        data["owners"][-1] = data["pairs"][-1][0] = 320
    with pytest.raises(ValueError):
        check(*evidence)


def _claim(owner, error=-6.0):
    return {
        "owner": owner,
        "native_id": 43 if owner == 3 else 1000 + owner,
        "stamp": 10.0,
        "side_stamp": 11.0,
        "position": [0, 0, 1],
        "side_position": [0.01, 0, 1],
        "box": [10, 20, 50, 60],
        "side_box": [20, 20, 60, 60],
        "axis_error_mm": [1, error, 2],
        "anchor_outside_mm": [0.0, 1.0],
        "surface": {"span_m": [0.1, 0.12, 0.1], "samples": 64, "separation_deg": 23},
    }


def _survey(*claims):
    return {
        "captured": True,
        "claims": len(claims),
        "wrong_owner": 0,
        "unverified": 0,
        "persistent": list(claims),
    }


def test_optional_surveys_do_not_confuse_missing_empty_and_unverified(evidence):
    positive, negative = evidence[1][0]
    for rows in (positive, negative):
        rows[0]["revisit"]["fresh_survey"] = _survey()
        rows[1]["revisit"]["fresh_survey"] = dict(_survey(), captured=False)
        rows[2]["revisit"]["fresh_survey"] = dict(_survey(), claims=4, unverified=3)
    result = check(*evidence)
    assert result["passed"]
    for summary in result["fresh_survey"].values():
        assert summary["missing"] == 17
        assert summary["not_captured"] == summary["empty"] == 1
        assert summary["unresolved"] == 3 and summary["nonpersistent"] == 1
        assert summary["verified_persistent"] == 0
        assert (
            summary["worst_axis_abs_p95_mm"] is summary["anchor_outside_p95_mm"] is None
        )
    assert any("remeasured" in m for m in result["release"]["unmeasured"])


def test_fresh_surveys_pool_raw_errors_and_track_moved_owners_separately(evidence):
    positive, negative = evidence[1][0]
    original = positive[0]["revisit"]["persistent_owners"]
    original["pairs"][0] = [3, 43]
    original["owners"][0] = 3
    original.update(moved=1, stationary=199)
    for row in (positive[0], negative[0]):
        row["cell_landmarks"] = True
    positive[0]["revisit"]["fresh_survey"] = _survey(_claim(3, -20), _claim(81, 10))
    positive[1]["revisit"]["fresh_survey"] = _survey(
        dict(_claim(80, -5), anchor_outside_mm=[2, 4])
    )
    negative[0]["revisit"]["fresh_survey"] = _survey(_claim(80, -99))
    negative[1]["revisit"]["fresh_survey"] = _survey()
    result = check(*evidence)
    assert result["passed"] and result["dense"]["cell_landmarks"] == 1
    main, donor = [result["fresh_survey"][k] for k in ("positive", "replacement")]
    assert main["verified_trials"] == 2 and main["verified_persistent"] == 3
    assert main["verified_moved"] == 1 and donor["verified_moved"] == 0
    assert main["worst_axis_abs_p95_mm"] == pytest.approx(19)
    assert main["anchor_outside_p95_mm"] == pytest.approx(3.5)
    assert donor["worst_axis_abs_p95_mm"] == 99
    rig = result["batches"][0]["profiles"]["go2"]
    assert rig["fresh_survey"]["positive"]["verified_persistent"] == 2
    assert any("Full physical dimensions" in m for m in result["release"]["unmeasured"])


@pytest.mark.parametrize("arm", [0, 1])
def test_wrong_survey_owner_blocks_even_if_passed_flag_is_stale(evidence, arm):
    for rows in evidence[1][0]:
        rows[0]["revisit"]["fresh_survey"] = _survey()
    evidence[1][0][arm][0]["revisit"]["fresh_survey"].update(claims=1, wrong_owner=1)
    result = check(*evidence)
    assert not result["passed"] and any("wrong owner" in r for r in result["reasons"])


@pytest.mark.parametrize(
    "bad",
    [
        "presence",
        "mode",
        "bool",
        "capture",
        "count",
        "duplicate",
        "owner",
        "id",
        "stale",
        "side",
        "box",
        "position",
        "nan",
        "negative",
        "length",
        "size",
        "missing",
        "donor",
    ],
)
def test_reject_inconsistent_survey_pairs(evidence, bad):
    positive, negative = evidence[1][0]
    p, n = positive[0], negative[0]
    claim = _claim(80)
    survey = p["revisit"]["fresh_survey"] = _survey(claim)
    n["revisit"]["fresh_survey"] = _survey()
    if bad == "presence":
        del n["revisit"]["fresh_survey"]
    elif bad == "mode":
        n["cell_landmarks"] = True
    elif bad == "bool":
        p["cell_landmarks"] = n["cell_landmarks"] = 1
    elif bad == "capture":
        survey["captured"] = False
    elif bad == "count":
        survey["unverified"] = 1
    elif bad == "duplicate":
        survey.update(claims=2, persistent=[claim, claim])
    elif bad == "owner":
        claim["owner"] = 319
    elif bad == "id":
        claim["native_id"] += 1
    elif bad == "stale":
        claim["stamp"] -= 1
    elif bad == "side":
        claim["side_stamp"] -= 1
    elif bad == "box":
        claim["side_box"][0] = 90
    elif bad == "position":
        claim["position"][1] = False
    elif bad == "nan":
        claim["axis_error_mm"][1] = float("nan")
    elif bad == "negative":
        claim["anchor_outside_mm"][1] = -0.1
    elif bad == "length":
        claim["axis_error_mm"].pop()
    elif bad == "size":
        claim["axis_error_mm"][0] = 101
    elif bad == "missing":
        del p["revisit"]["persistent_owners"]
    else:
        n["revisit"]["fresh_survey"] = _survey(_claim(3))
    with pytest.raises(ValueError):
        check(*evidence)


def test_paired_support_z_pooling_preserves_raw_xyz_and_cohorts(evidence):
    positive, negative = evidence[1][0]
    original = positive[0]["revisit"]["persistent_owners"]
    original["pairs"][0] = [3, 43]
    original["owners"][0] = 3
    original.update(moved=1, stationary=199)
    a, b, c, unpaired = _claim(3), _claim(81), _claim(80), _claim(82)
    for claim, z in zip((a, b, c, unpaired), (-9, 2, 3, -99), strict=True):
        claim["axis_error_mm"][2] = z
    positive[0]["revisit"]["fresh_survey"] = _survey(a, b, unpaired)
    positive[1]["revisit"]["fresh_survey"] = _survey(c)
    donor = _claim(80)
    negative[0]["revisit"]["fresh_survey"] = _survey(donor)
    negative[1]["revisit"]["fresh_survey"] = _survey()
    before = check(*evidence)
    no_height = before["fresh_survey"]["positive"]["support_z"]
    assert no_height["without_height"] == 4 and no_height["paired"] == 0
    assert no_height["raw_span"] is no_height["support_height"] is None
    # Three paired raw errors of -9, +2 and +3 mm become +2, +2 and +7 mm.
    for claim, h in ((a, 0.111), (b, 0.100), (c, 0.104), (donor, 0.102)):
        claim["surface"]["height_above_support_m"] = h
    saved = deepcopy(evidence)
    result = check(*evidence)
    assert evidence == saved
    assert (
        result["passed"] == before["passed"] and result["reasons"] == before["reasons"]
    )
    raw = result["fresh_survey"]["positive"]
    assert raw["worst_axis_abs_max_mm"] == 99
    assert (
        raw["worst_axis_abs_p95_mm"]
        == before["fresh_survey"]["positive"]["worst_axis_abs_p95_mm"]
    )
    z = raw["support_z"]
    assert z["paired"] == 3 and z["paired_trials"] == 2
    assert z["paired_moved"] == z["without_height"] == 1
    assert z["improved"] == z["tied"] == z["worse"] == 1
    assert z["raw_span"] == pytest.approx(
        {
            "signed_mean_mm": -4 / 3,
            "mae_mm": 14 / 3,
            "abs_p90_mm": 7.8,
            "abs_p95_mm": 8.4,
            "abs_max_mm": 9,
        }
    )
    assert z["support_height"] == pytest.approx(
        {
            "signed_mean_mm": 11 / 3,
            "mae_mm": 11 / 3,
            "abs_p90_mm": 6,
            "abs_p95_mm": 6.5,
            "abs_max_mm": 7,
        }
    )
    assert result["fresh_survey"]["replacement"]["support_z"]["paired"] == 1
    by_profile = result["batches"][0]["profiles"]["go2"]["fresh_survey"]["positive"]
    assert by_profile["support_z"]["paired"] == 2
    assert by_profile["support_z"]["paired_trials"] == 1


@pytest.mark.parametrize(
    "height",
    [None, True, 0, -0.01, float("nan"), float("inf"), float("-inf"), 1e308, "0.1"],
)
@pytest.mark.parametrize("arm", [0, 1])
def test_paired_support_z_invalid_present_height_is_not_missing(evidence, arm, height):
    claim = _claim(80)
    claim["surface"]["height_above_support_m"] = height
    for rows in evidence[1][0]:
        rows[0]["revisit"]["fresh_survey"] = _survey()
    evidence[1][0][arm][0]["revisit"]["fresh_survey"] = _survey(claim)
    with pytest.raises(ValueError, match="support"):
        check(*evidence)


def _oblique(owner, *, second=False):
    claim = _claim(owner)
    claim["side_stamp"] += int(second)
    x = owner * 2
    claim["box"] = [x, 5, x + 2, 9]
    claim["side_box"] = [x, 10, x + 2, 14]
    return claim


def _dual(evidence, first, second, *, index=0, arm=0):
    rows = evidence[1][0]
    for batch in rows:
        batch[index]["revisit"].update(fresh_survey=_survey(), extra_survey=_survey())
    visit = rows[arm][index]["revisit"]
    visit["fresh_survey"] = _survey(*(_oblique(i) for i in first))
    visit["extra_survey"] = _survey(*(_oblique(i, second=True) for i in second))
    return visit


def test_union_per_seed_new_moved_and_repeated_claims(evidence):
    visit = _dual(evidence, [81, 82], [3, 81])
    owners = visit["persistent_owners"]
    owners["pairs"][0] = [3, 43]
    owners["owners"][0] = 3
    owners.update(moved=1, stationary=199)
    _dual(evidence, [81], [81], index=1)
    _dual(evidence, [81], [82], index=2, arm=1)
    saved = deepcopy(evidence)
    result = check(*evidence)
    assert evidence == saved
    assert result["passed"]
    union = result["survey_union"]["positive"]
    assert union["verified_trials"] == 2 and union["missing_extra"] == 17
    assert union["missing_combined_reports"] == 3
    assert union["verified_persistent"] == 4 and union["verified_moved"] == 1
    assert union["extra_only"] == union["extra_only_moved"] == 1
    assert union["repeated"] == union["consistent_repeats"] == 2
    assert result["survey_union"]["replacement"]["verified_persistent"] == 2
    rig = result["batches"][0]["profiles"]["go2"]
    assert rig["survey_union"]["positive"]["verified_persistent"] == 3
    assert rig["extra_survey"]["positive"]["verified_moved"] == 1
    assert result["fresh_survey"]["positive"]["verified_persistent"] == 3
    assert result["extra_survey"]["positive"]["verified_persistent"] == 3


@pytest.mark.parametrize("fault", ["span", "height", "anchor", "cross_id"])
def test_inconsistent_measurements_withheld_but_raw_audits_preserved(evidence, fault):
    visit = _dual(evidence, [80], [81] if fault == "cross_id" else [80])
    a, b = [visit[f]["persistent"][0] for f in ("fresh_survey", "extra_survey")]
    if fault == "span":
        b["surface"]["span_m"][0] += 0.009
        b["axis_error_mm"][0] += 9
    elif fault == "height":
        a["surface"]["height_above_support_m"] = 0.11
        b["surface"]["height_above_support_m"] = 0.115
    elif fault == "anchor":
        b["position"][0] += 0.001
    else:
        b["box"] = a["box"]
    result = check(*evidence)
    assert result["fresh_survey"]["positive"]["verified_persistent"] == 1
    assert result["extra_survey"]["positive"]["verified_persistent"] == 1
    union = result["survey_union"]["positive"]
    assert union["conflicts"] == (2 if fault == "cross_id" else 1)
    assert union["consistent_repeats"] == union["verified_persistent"] == 0
    assert any("remeasured" in r for r in result["release"]["unmeasured"])


def test_actual_combined_ids_veto_against_unverified_or_missing_repeat(evidence):
    visit = _dual(evidence, [80, 81, 82], [81, 83])
    visit["extra_survey"].update(claims=3, unverified=1)
    visit["survey_combined_ids"] = [1081, 1082, 1083, 99999]
    evidence[1][0][1][0]["revisit"]["survey_combined_ids"] = []
    result = check(*evidence)
    union = result["survey_union"]["positive"]
    assert union["verified_persistent"] == 3
    assert union["missing_combined_ids"] == 1
    assert union["consistent_repeats"] == 1
    assert union["extra_only"] == 1
    assert union["missing_combined_reports"] == union["conflicts"] == 0
    assert result["extra_survey"]["positive"]["unresolved"] == 1


def test_optional_second_unrequested_or_unverified(evidence):
    visit = _dual(evidence, [80], [])
    visit["extra_survey"].update(claims=1, unverified=1)
    evidence[1][0][0][1]["revisit"]["fresh_survey"] = _survey(_claim(80))
    evidence[1][0][1][1]["revisit"]["fresh_survey"] = _survey()
    result = check(*evidence)
    union = result["survey_union"]["positive"]
    assert union["verified_persistent"] == 2
    assert union["repeated"] == union["extra_only"] == 0
    assert union["missing_extra"] == 19
    assert result["extra_survey"]["positive"]["unresolved"] == 1


@pytest.mark.parametrize("arm", [0, 1])
def test_wrong_or_reused_second_measurement_is_blocked(evidence, arm):
    visit = _dual(evidence, [], [80], arm=arm)
    visit["extra_survey"].update(claims=2, wrong_owner=1)
    visit.update(false_reuse=1, false_reuse_ids=[1080])
    result = check(*evidence)
    assert not result["passed"] and any("wrong owner" in r for r in result["reasons"])
    summary = result["survey_union"][("positive", "replacement")[arm]]
    assert summary["verified_persistent"] == 0 and summary["false_reuse"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        "id",
        "stamp",
        "side",
        "duplicate",
        "unpaired",
        "no_first",
        "unpaired_combined",
        "duplicate_combined",
        "combined_without_extra",
        "angle",
    ],
)
def test_invalid_second_exposure_or_combined_ids_rejected(evidence, bad):
    visit = _dual(evidence, [80], [80])
    other = evidence[1][0][1][0]["revisit"]
    second = visit["extra_survey"]["persistent"][0]
    if bad == "id":
        second["native_id"] += 1
    elif bad == "stamp":
        second["stamp"] += 1
    elif bad == "side":
        second["side_stamp"] -= 1
    elif bad == "duplicate":
        visit["extra_survey"] = _survey(second, second)
    elif bad == "unpaired":
        del other["extra_survey"]
    elif bad == "no_first":
        for r in (visit, other):
            del r["fresh_survey"]
    elif bad == "unpaired_combined":
        visit["survey_combined_ids"] = []
    elif bad == "duplicate_combined":
        visit["survey_combined_ids"] = [1080, 1080]
        other["survey_combined_ids"] = []
    elif bad == "combined_without_extra":
        for r in (visit, other):
            del r["extra_survey"]
            r["survey_combined_ids"] = []
    else:
        second["surface"]["separation_deg"] = 1
    with pytest.raises(ValueError):
        check(*evidence)
