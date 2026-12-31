"""Audit two shifted simulation batches and a complete two-gap RGB comparison.

A profile manifest binds sensor file hashes to camera names. Native counts
describe visible owners. Persistence requires the same ID on a verified box
and ray in three separate views. Optional fresh surveys measure visible
surfaces at the shifted visit. They do not establish full object dimensions.
The RGB report covers a separate task on the same profiles.
Exit 0 means the recorded smoke checks passed, 1 means a measured blocker,
and 2 means malformed evidence. These summaries cannot certify a release.
"""

import argparse
import json
import math
import runpy
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
dense = runpy.run_path(str(HERE / "summarize-return-views.py"))
rgb = runpy.run_path(str(HERE / "grade-repeat-transitions.py"))
cameras = rgb["replay"]["pair"]["CAMERAS"]
count = dense["count"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _profiles(manifest):
    profiles = {}
    for row in manifest:
        name = row["profile"].lower().replace("-", "")
        name = "pantry" if name == "g1 pantry" else name
        profiles[row["sha256"]] = name
    require(
        len(manifest) == len(profiles) == 10 and set(profiles.values()) == cameras,
        "Expected ten distinct camera profiles and sensor files",
    )
    return profiles


def _owners(view):
    n = count(view["unique_meshes"])
    require(n <= 320, "More owners than objects")
    require(isinstance(view["wrong"], list), "Missing native owner audit")
    return n


def _persistent(row, *, donor):
    """Validate the original-owner intersection independently of visible counts."""
    visit, native = row["revisit"], row["native"]
    if "persistent_owners" not in visit:
        return None
    data = visit["persistent_owners"]
    require(isinstance(data, dict), "Invalid persistent owner report")
    eligible = 240 if donor else 308
    require(count(data["eligible"]) == eligible, "Invalid persistent denominator")
    initial, primary, shifted = (
        count(data[k]) for k in ("initial", "primary", "revisit")
    )
    before, after = count(data["primary_original"]), count(data["revisit_original"])
    require(
        initial <= min(eligible, _owners(native[0]))
        and primary <= min(eligible, _owners(native[5]))
        and shifted <= min(eligible, _owners(visit))
        and before <= min(initial, primary, native[5]["original_owners"])
        and after <= min(initial, shifted),
        "Invalid persistent frame coverage",
    )
    owners, pairs = data["owners"], data["pairs"]
    require(isinstance(owners, list) and isinstance(pairs, list), "Missing owner pairs")
    verified = {}
    for pair in pairs:
        require(isinstance(pair, list) and len(pair) == 2, "Invalid owner pair")
        owner, key = map(count, pair)
        require(
            owner < 320 and key > 0 and owner not in verified, "Invalid owner or ID"
        )
        verified[owner] = key
    n = count(data["persistent"])
    excluded = dense["_ids"](data["excluded_ids"])
    common = n + len(excluded)
    require(
        n == len(verified) == len(set(verified.values()))
        and [count(i) for i in owners] == sorted(verified)
        and not excluded.intersection(verified.values())
        and max(0, before + after - initial) <= common <= min(before, after)
        and common <= count(data["visible_all"]) <= eligible,
        "Inconsistent persistent identity intersection",
    )
    moved = {i for i in verified if i < 80}
    require(
        count(data["moved"]) == len(moved)
        and count(data["stationary"]) == n - len(moved)
        and moved <= set(visit["reacquired_owners"])
        and len(moved) <= eligible - 240,
        "Inconsistent persistent moved or stationary owners",
    )
    for key, owner in zip(
        native[5]["registered_ids"], native[5]["registered_owners"], strict=True
    ):
        require(verified.get(owner, key) == key, "Mismatched persistent linked ID")
    return verified


def _persistence(positive, replacement):
    actual = _persistent(positive, donor=False)
    control = _persistent(replacement, donor=True)
    missing = actual is None or control is None
    data = positive["revisit"].get("persistent_owners")
    if not missing:
        donor = replacement["revisit"]["persistent_owners"]
        # Both arms start from the same sweep. The donor score excludes the
        # 68 moved originals, even on the frames before the substitution.
        for field in ("initial", "primary", "primary_original"):
            require(
                0 <= data[field] - donor[field] <= 68,
                "Inconsistent pre-substitution coverage",
            )
        combined = actual | control
        require(
            all(actual[i] == control[i] for i in actual.keys() & control.keys())
            and len(set(combined.values())) == len(combined)
            and set(combined.values()).isdisjoint(
                data["excluded_ids"] + donor["excluded_ids"]
            ),
            "Conflicting native IDs between arms",
        )
    return {
        "persistent_missing": missing,
        "persistent_owners": None if missing else len(actual),
        "persistent_moved": None if missing else data["moved"],
        "persistent_stationary": None if missing else data["stationary"],
        "persistent_visible_all": None if missing else data["visible_all"],
        "persistent_eligible": None if missing else data["eligible"],
        "persistent_hit_200": None if missing else len(actual) >= 200,
        "persistent_hit_300": None if missing else len(actual) >= 300,
    }


def _vector(values, length):
    require(
        isinstance(values, list)
        and len(values) == length
        and all(type(x) in (int, float) and math.isfinite(x) for x in values),
        "Invalid survey vector",
    )
    return values


def _z_errors(errors):
    if not errors:
        return None
    absolute = np.abs(errors)
    p90, p95 = np.percentile(absolute, [90, 95])
    return {
        "signed_mean_mm": float(np.mean(errors)),
        "mae_mm": float(absolute.mean()),
        "abs_p90_mm": float(p90),
        "abs_p95_mm": float(p95),
        "abs_max_mm": float(absolute.max()),
    }


def _paired_z(pairs, trials, verified):
    """Compare the two estimates only where both were observed."""
    raw = [z for z, _, _ in pairs]
    support = [h for _, h, _ in pairs]
    return {
        "paired": len(pairs),
        "without_height": verified - len(pairs),
        "paired_trials": trials,
        "paired_moved": sum(owner < 80 for _, _, owner in pairs),
        "improved": sum(abs(h) < abs(z) for z, h, _ in pairs),
        "tied": sum(abs(h) == abs(z) for z, h, _ in pairs),
        "worse": sum(abs(h) > abs(z) for z, h, _ in pairs),
        "raw_span": _z_errors(raw),
        "support_height": _z_errors(support),
    }


def _fresh_survey(rows, *, extra=False):
    """Pool individual measurements, never per-camera percentiles."""
    totals = dict.fromkeys(
        (
            "missing",
            "not_captured",
            "empty",
            "claims",
            "unresolved",
            "wrong_owner",
            "nonpersistent",
            "verified_persistent",
            "verified_moved",
            "verified_trials",
        ),
        0,
    )
    field, delta = ("extra_survey", 2) if extra else ("fresh_survey", 1)
    worst, outside = [], []
    paired_z, paired_trials = [], 0
    for row in rows:
        visit = row["revisit"]
        if field not in visit:
            totals["missing"] += 1
            continue
        report = visit[field]
        require(
            isinstance(report, dict) and "persistent_owners" in visit,
            "Expected survey and persistent owner evidence",
        )
        captured, verified = report["captured"], report["persistent"]
        claims = count(report["claims"])
        wrong, unresolved = count(report["wrong_owner"]), count(report["unverified"])
        require(
            type(captured) is bool
            and (captured or not claims)
            and isinstance(verified, list)
            and len(verified) + wrong + unresolved <= claims,
            "Invalid fresh survey counts",
        )
        totals["not_captured"] += not captured
        totals["empty"] += captured and not claims
        totals["claims"] += claims
        totals["wrong_owner"] += wrong
        totals["unresolved"] += unresolved
        totals["nonpersistent"] += claims - len(verified) - wrong - unresolved
        totals["verified_trials"] += bool(verified)
        expected = dict(visit["persistent_owners"]["pairs"])
        seen = set()
        previous_pairs = len(paired_z)
        for claim in verified:
            owner, key = count(claim["owner"]), count(claim["native_id"])
            require(
                owner not in seen and expected.get(owner) == key,
                "Survey identity absent or repeated in persistent owners",
            )
            seen.add(owner)
            require(
                _vector([claim["stamp"], claim["side_stamp"]], 2)
                == [visit["stamp"], visit["stamp"] + delta],
                "Expected fresh revisit and side exposures",
            )
            for prefix in ("", "side_"):
                _vector(claim[prefix + "position"], 3)
                x, y, x2, y2 = _vector(claim[prefix + "box"], 4)
                require(0 <= x < x2 and 0 <= y < y2, "Invalid survey box")
            spans = _vector(claim["surface"]["span_m"], 3)
            errors = _vector(claim["axis_error_mm"], 3)
            anchors = _vector(claim["anchor_outside_mm"], 2)
            require(
                min(anchors) >= 0
                and min(spans) >= 0
                and all(e <= 1000 * span + 1e-6 for e, span in zip(errors, spans)),
                "Impossible survey span or anchor distance",
            )
            if "height_above_support_m" in claim["surface"]:
                height = claim["surface"]["height_above_support_m"]
                require(
                    type(height) in (int, float)
                    and height > 0
                    and math.isfinite(height),
                    "Invalid support height",
                )
                # Both estimates use the same renderer extent. Preserve the
                # signed raw errors and never substitute a height in the XYZ gate.
                z = errors[2]
                support = z + 1000.0 * (height - spans[2])
                require(math.isfinite(support), "Nonfinite support error")
                paired_z.append((z, support, owner))
            worst.append(max(map(abs, errors)))
            outside.extend(anchors)
            totals["verified_moved"] += owner < 80
            totals["verified_persistent"] += 1
        paired_trials += len(paired_z) > previous_pairs
    return {
        **totals,
        "support_z": _paired_z(paired_z, paired_trials, totals["verified_persistent"]),
        "worst_axis_abs_max_mm": max(worst, default=None),
        "worst_axis_abs_p95_mm": float(np.percentile(worst, 95)) if worst else None,
        "anchor_outside_max_mm": max(outside, default=None),
        "anchor_outside_p95_mm": float(np.percentile(outside, 95)) if outside else None,
    }


def _survey_union(visit):
    """Combine individually validated views within one scene only."""

    def claims(field):
        return {c["owner"]: c for c in visit.get(field, {}).get("persistent", [])}

    first, extra = claims("fresh_survey"), claims("extra_survey")
    repeated = first.keys() & extra.keys()
    candidates = first | extra
    conflicts = set()
    if "extra_survey" in visit:
        # The runtime invokes inconsistent() for each repeat and also rejects
        # different IDs assigned to an identical primary footprint.
        from pipeline.training.return_survey import combine

        approved = combine(first.values(), extra.values())
        conflicts = candidates.keys() - {claim["owner"] for claim in approved}
    reused = set(visit["false_reuse_ids"])
    rejected = {owner for owner, c in candidates.items() if c["native_id"] in reused}
    verified = candidates.keys() - conflicts - rejected
    missing = set()
    if "survey_combined_ids" in visit:
        require("extra_survey" in visit, "Combined IDs without second survey")
        # A conflicting unverified observation does not appear in either
        # graded list, but can still veto the first claim in the actual mapper.
        combined = dense["_ids"](visit["survey_combined_ids"])
        missing = {
            owner
            for owner in verified
            if candidates[owner]["native_id"] not in combined
        }
        verified -= missing
    additional = verified - first.keys()
    return {
        "missing_extra": int("extra_survey" not in visit),
        "missing_combined_reports": int(
            "extra_survey" in visit and "survey_combined_ids" not in visit
        ),
        "missing_combined_ids": len(missing),
        "verified_trials": int(bool(verified)),
        "verified_persistent": len(verified),
        "verified_moved": sum(owner < 80 for owner in verified),
        "extra_only": len(additional),
        "extra_only_moved": sum(owner < 80 for owner in additional),
        "repeated": len(repeated),
        "consistent_repeats": len(repeated & verified),
        "conflicts": len(conflicts),
        "false_reuse": len(rejected),
    }


def _surveys(positive, replacement):
    """Keep both raw audits, even when the combined survey must abstain."""
    arms = {"positive": positive, "replacement": replacement}
    result = {
        field: {
            arm: _fresh_survey(rows, extra=field == "extra_survey")
            for arm, rows in arms.items()
        }
        for field in ("fresh_survey", "extra_survey")
    }
    union = {}
    for arm, rows in arms.items():
        pooled = Counter()
        for row in rows:
            pooled.update(_survey_union(row["revisit"]))
        union[arm] = dict(pooled)
    return {**result, "survey_union": union}


def _batch(profiles, positive, negative):
    score = dense["summarize"](positive, negative, require_ten=True)
    require(score["revisit_offset_mm"] != 0, "An identical-pose replay is not a shift")
    require(
        {r["sensor_sha256"] for r in positive} == profiles.keys(),
        "Unknown dense sensor",
    )
    rows = {}
    for p, n, run in zip(positive, negative, score["runs"], strict=True):
        rig = profiles[p["sensor_sha256"]]
        for field in ("native", "history_audit", "preview", "extra", "measured"):
            require(p[field] == n[field], f"{rig} differs before substitution: {field}")
        landmarks = p.get("cell_landmarks", False)
        require(
            type(landmarks) is bool and n.get("cell_landmarks", False) is landmarks,
            "Mismatched cell_landmarks mode",
        )
        stationary = p.get("stationary_revisit", False)
        require(
            type(stationary) is bool
            and n.get("stationary_revisit", False) is stationary
            and (not stationary or landmarks),
            "Invalid or mismatched stationary_revisit mode",
        )
        for field in ("fresh_survey", "extra_survey", "survey_combined_ids"):
            require(
                (field in p["revisit"]) == (field in n["revisit"]),
                "Mismatched survey presence",
            )
        require(
            "extra_survey" not in p["revisit"] or "fresh_survey" in p["revisit"],
            "Extra survey requires a first survey",
        )
        native = p["native"]
        require(
            count(p["history_count"])
            == count(p["history_audit"]["records"])
            == count(n["history_count"]),
            "Inconsistent preview history length",
        )
        require(
            all(
                len(t["original_moved_owners"])
                <= count(t["original_owners"])
                <= _owners(t)
                for t in native
            ),
            "Invalid original owner counts",
        )
        for arm in (p, n):
            visit = arm["revisit"]
            require(
                len(visit["original_moved_owners"]) <= _owners(visit),
                "More original moved owners than shifted observations",
            )
            for fault in (
                "wrong_owner",
                "wrong_anchor",
                "replacement_reuse",
                "bad_recall",
            ):
                count(arm["preview_faults"][fault])
        measured = set()
        for event in [p["preview"], *p["extra"]]:
            owners = dense["_ids"](event["verified_owners"], owners=True)
            require(count(event["verified"]) == len(owners), "Invalid verified owners")
            measured.update(owners)
            errors = sum(
                count(event[k])
                for k in (
                    "unscored",
                    "wrong_owner",
                    "wrong_anchor",
                    "replacement_reuse",
                    "invalid_pair",
                    "wrong_displacement",
                    "wrong_dimensions",
                )
            )
            require(errors == count(event["errors"]), "Invalid surface errors")
            require(
                event["passed"]
                is (
                    bool(owners)
                    and not errors
                    and not count(event["side_identity_errors"])
                ),
                "Inconsistent surface verdict",
            )
        require(
            measured == dense["_ids"](p["measured"], owners=True),
            "Inconsistent measurements",
        )
        restored = set(p["revisit"]["reacquired_owners"])
        linked = set(native[5]["registered_owners"])
        exposed = set(n["revisit"]["linked_visible_owners"])
        require(
            len(linked & restored & exposed) == run["linked_reacquired_and_exposed"],
            "Inconsistent linked owner intersection",
        )
        peak = max(map(_owners, native))
        row = {
            "seed": run["seed"],
            **_persistence(p, n),
            "cell_landmarks": landmarks,
            "stationary_revisit": stationary,
            **_surveys([p], [n]),
            "native_peak_owners": peak,
            "native_hit_300": peak >= 300,
            "native_peak_originals": max(t["original_owners"] for t in native),
            "shifted_owners": _owners(p["revisit"]),
            "shifted_hit_200": p["revisit"]["unique_meshes"] >= 200,
            "moved_survivors": n["revisit"]["challenged"],
            "linked": run["linked"],
            "linked_recovered": run["linked_reacquired"],
            "linked_exposed": run["linked_visible"],
            "linked_exposed_and_recovered": len(linked & restored & exposed),
            "measured_before_visit": len(measured),
            "measured_and_linked": len(measured & linked),
            "measured_and_recovered": len(measured & linked & restored),
            # Native history is common to both arms. Count it just once.
            "wrong_native_observations": sum(len(t["wrong"]) for t in native),
            "invalid_links": sum(t["invalid_links"] for t in native),
            "wrong_revisit_observations": sum(
                len(x["revisit"]["wrong"]) for x in (p, n)
            ),
            "history_unresolved": count(p["history_audit"]["unresolved"]),
            "false_reuse": run["false_reuse"],
            "preview_reuse": run["preview_reuse"],
            "passed": run["passed"],
        }
        rows[rig] = row
    return {
        "profiles": rows,
        "offset_mm": score["revisit_offset_mm"],
        "passed": score["passed"],
        "suggestions": score["suggestions"],
    }


def _check_targets(selected, counts):
    # The grader retains per-target evidence for both streams, but not every
    # active ID. Only check implications supported by that evidence.
    outcomes = Counter()
    for t in selected:
        require(type(t["before_agreed"]) is bool, "Invalid reference agreement")
        for phase, gap in rgb["gaps"].items():
            raw, conflict = t[phase + "_raw"], t[phase + "_conflicted"]
            ghosts = count(t[phase + "_ghost_frames"])
            require(
                type(raw) is bool
                and type(conflict) is bool
                and (not raw or t["before_agreed"])
                and ghosts <= len(gap)
                and t[phase] is (raw and not conflict and not ghosts),
                "Inconsistent RGB return evidence",
            )
            for suffix in ("_raw", "_conflicted", "_ghost_frames"):
                outcomes[phase + suffix] += t[phase + suffix]
        require(
            not t["first_conflicted"] or t["second_conflicted"],
            "Lost cumulative conflict",
        )
        outcomes["first_only"] += t["first"] and not t["second"]
        outcomes["second_only"] += t["second"] and not t["first"]
        outcomes["neither"] += not t["second"] and not t["first"]
    require(
        all(counts[k] == n for k, n in outcomes.items()),
        "Inconsistent RGB outcome counts",
    )
    require(
        counts["control_conflicts"] <= counts["conflicting_ids"]
        and (not outcomes["second_conflicted"] or counts["conflicting_ids"])
        and counts["control_sustained"] <= counts["clips"]
        and all(
            not outcomes[p + "_ghost_frames"] or counts[p + "_all_gap_reuse"]
            for p in rgb["gaps"]
        ),
        "Inconsistent RGB identity audit",
    )


def _confusions(m):
    pairs = Counter()
    errors = m["first_accept_confusions"]
    require(isinstance(errors, list), "Missing first-name confusions")
    words = rgb["replay"]["pair"]["words"]
    for e in errors:
        key = (e["expected"], e["accepted"])
        require(
            all(isinstance(x, str) and x and words([x]) == {x} for x in key)
            and key[0] != key[1]
            and key not in pairs
            and count(e["count"]) > 0,
            "Invalid first-name confusion",
        )
        pairs[key] = e["count"]
    require(pairs.total() == m["wrong_first_accepts"], "Inconsistent first-name errors")
    return pairs


def _check_latency(m):
    # NumPy's linear p95 is between sorted ranks floor(i) and ceil(i).
    # If those straddle 100ms, interpolation may legitimately lie either side.
    n, fast, p95 = m["ranked"], m["ranked_under_100ms"], m["p95_ms"]
    if not n:
        return
    lo, fraction = divmod(95 * (n - 1), 100)
    if fast <= lo:
        valid = p95 >= 100
    elif fast > lo + bool(fraction):
        valid = p95 < 100
    else:
        valid = p95 >= fraction - 1e-9
    require(valid, "Inconsistent RGB p95 and sub-100ms counts")


def _rgb_arm(arm, temporal):
    require(
        arm["temporal_pairs"] is temporal
        and arm["independent_trajectory"] is True
        and "target_set" not in arm,
        "Expected both sets of independent RGB clips",
    )
    counts, timing = arm["counts"], arm["timings"]
    require(
        set(counts) == set(timing) == cameras | {"all"},
        "Missing or unexpected RGB camera",
    )
    targets = {(t["clip"], count(t["slot"])): t for t in arm["targets"]}
    expected = {(f"{r}-{i}", j) for r in cameras for i in (0, 1) for j in (0, 1)}
    require(
        len(arm["targets"]) == len(expected) and targets.keys() == expected,
        "Expected two distinct RGB targets in each of twenty clips",
    )
    for t in targets.values():
        require(
            all(type(t[k]) is bool for k in ("first", "second", "both"))
            and t["both"] == (t["first"] and t["second"]),
            "Inconsistent RGB recovery",
        )
    for rig, c in counts.items():
        require(set(c) == set(counts["all"]), "Inconsistent camera metrics")
        raw = timing[rig]
        require(
            count(raw["off_box_named_observations"])
            == count(raw["gap_off_box_named_observations"])
            + sum(
                count(raw[phase]["off_box_named_observations"])
                for phase in rgb["phases"]
            ),
            "Inconsistent off-box names",
        )
        if rig == "all":
            require(
                raw["off_box_named_observations"]
                == sum(timing[r]["off_box_named_observations"] for r in cameras),
                "Invalid pooled off-box names",
            )
        selected = [
            t
            for (clip, _), t in targets.items()
            if rig == "all" or clip.startswith(rig + "-")
        ]
        size = len(selected)
        _check_targets(selected, c)
        words = rgb["replay"]["pair"]["words"]
        labels = Counter(words([t["object"]]).pop() for t in selected)
        require("" not in labels, "Empty target label")
        require(
            count(c["targets"]) == size == count(c["clips"]) * 2
            and all(
                count(c[metric]) == sum(t[phase] for t in selected)
                for phase, metric in (
                    ("first", "first_clean"),
                    ("second", "second_clean"),
                    ("both", "both"),
                )
            ),
            "Inconsistent RGB target totals",
        )
        for k, v in c.items():
            count(v)
            if rig == "all":
                require(
                    v == sum(counts[r][k] for r in cameras),
                    f"Invalid pooled RGB count: {k}",
                )
        for phase in rgb["phases"]:
            m = timing[rig][phase]
            for key in (
                "targets",
                "first_accepts",
                "correct_first_accepts",
                "wrong_first_accepts",
                "absent",
                "ranked",
                "missing",
                "ranked_under_100ms",
                "off_box_named_observations",
            ):
                count(m[key])
                if rig == "all":
                    require(
                        m[key] == sum(timing[r][phase][key] for r in cameras),
                        "Invalid pooled RGB timing counts",
                    )
            p95 = m["p95_ms"]
            require(
                m["targets"] == size == m["ranked"] + m["missing"]
                and m["absent"] <= m["missing"]
                and m["ranked_under_100ms"] <= m["ranked"]
                and m["wrong_first_accepts"] + m["correct_first_accepts"]
                == m["first_accepts"]
                <= size - m["absent"]
                and (
                    (not m["ranked"] and p95 is None)
                    or (
                        m["ranked"]
                        and type(p95) in (int, float)
                        and math.isfinite(p95)
                        and p95 >= 0
                    )
                ),
                "Invalid RGB coverage or latency",
            )
            _check_latency(m)
            pairs = _confusions(m)
            errors = Counter()
            for (expected, _), amount in pairs.items():
                errors[expected] += amount
            require(errors <= labels, "Confusions exceed expected RGB target slots")
            if rig == "all":
                require(
                    pairs
                    == sum((_confusions(timing[r][phase]) for r in cameras), Counter()),
                    "Invalid pooled first-name confusions",
                )
    return targets


def _recognition(report):
    old = _rgb_arm(report["baseline"], False)
    new = _rgb_arm(report["candidate"], True)
    # Do not trust a saved 'passed' bit, lost-target list or aggregate count.
    for phase in ("first", "second", "both"):
        expected = {"fixed": [], "regressed": []}
        for k, t in old.items():
            other = new[k]
            require(t["object"] == other["object"], "Unpaired RGB objects")
            if t[phase] != other[phase]:
                expected["fixed" if other[phase] else "regressed"].append(
                    {key: t[key] for key in ("clip", "slot", "object")}
                )
        require(expected == report["changes"][phase], "Inconsistent RGB transitions")
    gate = rgb["compare_regressions"](report)
    arm = report["candidate"]
    total = arm["timings"]["all"]
    counts = arm["counts"]["all"]
    metrics = {
        key: sum(total[p][key] for p in rgb["phases"])
        for key in (
            "targets",
            "correct_first_accepts",
            "wrong_first_accepts",
            "missing",
        )
    }
    metrics["missing_rankings"] = metrics.pop("missing")
    metrics["abstained"] = (
        metrics["targets"]
        - metrics["wrong_first_accepts"]
        - metrics["correct_first_accepts"]
    )
    return {
        "gate": gate,
        "reported_gate_matches": gate == report["gate"],
        "zero_recovery": sorted(r for r in cameras if not arm["counts"][r]["both"]),
        "conflicting_ids": counts["conflicting_ids"],
        "control_conflicts": counts["control_conflicts"],
        "gap_id_reuse": counts["first_all_gap_reuse"] + counts["second_all_gap_reuse"],
        "both_returns": counts["both"],
        "returning_targets": counts["targets"],
        "off_box_named_observations": total["off_box_named_observations"],
        "first_names": metrics,
        "no_correct_names": sorted(
            r
            for r in cameras
            if not any(
                arm["timings"][r][p]["correct_first_accepts"] for p in rgb["phases"]
            )
        ),
    }


def check(manifest, batches, recognition):
    profiles = _profiles(manifest)
    require(len(batches) == 2, "Expected exactly two dense batches")
    scores = [_batch(profiles, *batch) for batch in batches]
    require(
        len({r["seed"] for b in scores for r in b["profiles"].values()}) == 20,
        "Repeated layout seed",
    )
    require(
        len({r["vocabulary_sha256"] for pair in batches for r in pair[0]}) == 1,
        "Inconsistent dense vocabulary",
    )
    observed = [r for s in scores for r in s["profiles"].values()]
    require(
        len({r["stationary_revisit"] for r in observed}) == 1,
        "Mixed dense tracking modes",
    )
    totals = {
        k: sum(r[k] for r in observed)
        if all(r[k] is not None for r in observed)
        else None
        for k in observed[0]
        if k
        not in (
            "fresh_survey",
            "extra_survey",
            "survey_union",
            "native_peak_owners",
            "native_peak_originals",
            "shifted_owners",
            "passed",
            "seed",
        )
    }
    totals.update(
        peak_persistent_owners=max(
            (r["persistent_owners"] for r in observed if not r["persistent_missing"]),
            default=None,
        ),
        peak_native_owners=max(r["native_peak_owners"] for r in observed),
        peak_shifted_owners=max(r["shifted_owners"] for r in observed),
        peak_native_originals=max(r["native_peak_originals"] for r in observed),
        zero_recovery_profiles=sorted(
            k
            for k in cameras
            if not any(s["profiles"][k]["linked_recovered"] for s in scores)
        ),
        trials=len(observed),
    )
    surveys = _surveys(
        [row for positive, _ in batches for row in positive],
        [row for _, negative in batches for row in negative],
    )
    result = _recognition(recognition)
    reasons = []
    for field in ("fresh_survey", "extra_survey"):
        for arm, survey in surveys[field].items():
            if survey["wrong_owner"]:
                reasons.append(
                    f"{field} {arm} assigned a measurement to the wrong owner"
                )
    for i, s in enumerate(scores, 1):
        for key in (
            "linked_recovered",
            "linked_exposed_and_recovered",
            "measured_and_recovered",
        ):
            missing = sorted(k for k, v in s["profiles"].items() if not v[key])
            if missing:
                reasons.append(f"Dense batch {i} zero {key}: {', '.join(missing)}")
        incomplete = sorted(
            k for k, v in s["profiles"].items() if v["persistent_missing"]
        )
        if incomplete:
            reasons.append(
                f"Dense batch {i} missing persistent owner evidence, rerun: {', '.join(incomplete)}"
            )
        failed = sorted(k for k, v in s["profiles"].items() if not v["passed"])
        if failed:
            reasons.append(f"Dense batch {i} failed paired checks: {', '.join(failed)}")
        elif not s["passed"]:
            reasons.append(
                f"Dense batch {i} lacks paired recovery or replacement evidence"
            )
    if totals["persistent_hit_200"] == 0:
        reasons.append("No single shifted trial retained 200 original identities")
    if not totals["shifted_hit_200"]:
        reasons.append("No single shifted observation reached 200 distinct owners")
    if not totals["native_hit_300"]:
        reasons.append("No single native observation reached 300 distinct owners")
    if not result["gate"]["passed"]:
        reasons.append("Strict RGB regression check failed")
    if not result["reported_gate_matches"]:
        reasons.append("Stored and recomputed RGB gates disagree")
    if result["zero_recovery"]:
        reasons.append(
            "Zero sustained RGB recovery: " + ", ".join(result["zero_recovery"])
        )
    if (
        result["conflicting_ids"]
        or result["control_conflicts"]
        or result["gap_id_reuse"]
    ):
        reasons.append("Conflicting or falsely reused RGB identities")
    if result["off_box_named_observations"]:
        reasons.append("Named RGB observations outside matched boxes")
    if result["no_correct_names"]:
        reasons.append(
            "No verified correct RGB first names: "
            + ", ".join(result["no_correct_names"])
        )
    if result["first_names"]["wrong_first_accepts"]:
        reasons.append("Incorrect RGB first names")
    return {
        "scope": "simulation_smoke",
        "passed": not reasons,
        "release": {
            "status": "blocked" if reasons else "unevaluated",
            "unmeasured": [
                *(
                    [
                        "Simultaneous persistence of 200–300 original identities at the shifted visit"
                    ]
                    if totals["persistent_missing"]
                    else []
                ),
                *(
                    []
                    if surveys["survey_union"]["positive"]["verified_persistent"]
                    else ["Dimensions remeasured at the shifted visit"]
                ),
                "Full physical dimensions of objects",
                "Validated dense object names",
            ],
        },
        "reasons": reasons,
        "dense": totals,
        **surveys,
        "batches": scores,
        "dense_naming": {
            "advisory_suggestions": sum(b["suggestions"] for b in scores),
            "validated_names": None,
        },
        "rgb": result,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--batch",
        type=Path,
        nargs=2,
        metavar=("POSITIVE", "REPLACEMENT"),
        action="append",
        required=True,
    )
    parser.add_argument("--rgb", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        read = rgb["replay"]["_read"]
        result = check(
            read(args.manifest),
            [(dense["read"](p), dense["read"](n)) for p, n in args.batch],
            read(args.rgb),
        )
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OSError,
        OverflowError,
        AttributeError,
    ) as error:
        print(f"Invalid release evidence: {error}", file=sys.stderr)
        return 2
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
