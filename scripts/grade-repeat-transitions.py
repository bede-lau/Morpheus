"""Compare saved occupied-room replays by clip and physical slot.

Raw retention follows revisit-occupied. A clean window also requires that
the reference ID never served another slot through the end of that window
and was absent from both streams during its preceding gap. A later error
does not invalidate the first window. The control remains visible throughout.

Timing output includes exact vocabulary coverage and first accepted errors.
Coverage uses the reported label list (which may include learned phrases),
not evidence that a label was available on a specific frame. Control names
never enter the two-target accuracy counts.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

import numpy as np

replay = runpy.run_path(str(Path(__file__).with_name("revisit-occupied.py")))
windows = replay["WINDOWS"]
leave = replay["LEAVE"]
gaps = {
    "first": range(leave, windows["first"].start),
    "second": range(windows["first"].stop, windows["second"].start),
}


def grade(data, truth, *, independent=False):
    display, current = replay["_inputs"](data, truth, independent=independent)
    report, memory = replay["audit"]["_unpack"](data)
    owners = defaultdict(set)
    active = []
    control_off_box = 0
    gap_reuse = Counter()
    conflicts = {}
    for t, (a, b) in enumerate(zip(display, current, strict=True)):
        for ids in (a, b):
            for slot, key in enumerate(ids):
                if key is not None:
                    owners[key].add(slot)
        active.append(
            {
                r["id"]
                for frame in (report["rows"][t], memory[str(t)])
                for r in frame["tracks"]
            }
        )
        frames = (report["rows"][t], memory[str(t)])
        for frame, ids in zip(frames, (a, b), strict=True):
            if t >= leave:
                control_off_box += sum(
                    2 in owners.get(track["id"], ()) and track["id"] not in ids
                    for track in frame["tracks"]
                )
        for window, times in windows.items():
            if t in gaps[window]:
                # Count hidden identities from any earlier assignment, including
                # fragments that lost their ID before the reference exposure.
                gap_reuse[window] += sum(
                    bool(owners.get(key, set()) & {0, 1}) for key in active[-1]
                )
            if t == times.stop - 1:
                conflicts[window] = {k for k, v in owners.items() if len(v) > 1}
    counts = Counter(clips=1, targets=2, conflicting_ids=len(conflicts["second"]))
    counts["control_conflicts"] = sum(len(v) > 1 and 2 in v for v in owners.values())
    counts["control_off_box_sightings"] = control_off_box
    for window in windows:
        counts[window + "_all_gap_reuse"] = gap_reuse[window]
    targets = []
    for slot, label in enumerate(truth["objects"]):
        old = display[leave - 1][slot]
        agreed = old is not None and old == current[leave - 1][slot]
        if slot == 2:
            counts["control_sustained"] = int(
                agreed
                and old not in conflicts["second"]
                and all(
                    display[t][2] == current[t][2] == old
                    for t in range(leave, len(active))
                )
            )
            continue
        item = {
            "clip": report["clip"],
            "slot": slot,
            "object": label,
            "before_agreed": agreed,
        }
        for window, times in windows.items():
            # Either stream can reveal a ghost, even when the two original IDs
            # disagree. Count each affected frame once per returning target.
            refs = {display[leave - 1][slot], current[leave - 1][slot]} - {None}
            ghosts = sum(bool(refs & active[t]) for t in gaps[window])
            stolen = bool(refs & conflicts[window])
            raw = agreed and all(
                display[t][slot] == current[t][slot] == old for t in times
            )
            item[window] = raw and not stolen and not ghosts
            counts[f"{window}_raw"] += raw
            counts[f"{window}_clean"] += item[window]
            counts[f"{window}_ghost_frames"] += ghosts
            counts[f"{window}_conflicted"] += stolen
            item[window + "_raw"] = raw
            item[window + "_ghost_frames"] = ghosts
            item[window + "_conflicted"] = stolen
        item["both"] = item["first"] and item["second"]
        targets.append(item)
        for field, x, y in (
            ("both", True, True),
            ("first_only", True, False),
            ("second_only", False, True),
            ("neither", False, False),
        ):
            counts[field] += item["first"] == x and item["second"] == y
    return counts, targets


phases = {"initial": range(leave), **windows}


def _timings(report, truth):
    """Use the independently verified assignments from grade(), including misses."""
    rows = report["rows"]
    lookups, off_box = [], []
    words = replay["pair"]["words"]
    for row in rows:
        late = row.get("late_ms")
        if type(late) not in (int, float) or not isfinite(late) or late < 0:
            raise ValueError("Invalid or missing exposure latency")
        tracks = {o["id"]: o for o in row["tracks"]}
        for track in tracks.values():
            candidates = track.get("candidates")
            if (
                not isinstance(candidates, list)
                or "name" not in track
                or any(
                    not isinstance(label, str) or "" in words([label])
                    for label in candidates
                    + ([] if track["name"] is None else [track["name"]])
                )
            ):
                raise ValueError("Invalid or missing recognition evidence")
        lookups.append([tracks.get(key) for key in row["matched"][:2]])
        off_box.append(
            sum(
                o["name"] is not None and key not in row["matched"]
                for key, o in tracks.items()
            )
        )

    # Retain the existing scorer's normalization, including hyphen handling.
    # A broader class is still a mismatch, even if the exact term was absent.
    labels = report["labels"]
    if not isinstance(labels, list) or any(not isinstance(s, str) for s in labels):
        raise ValueError("Invalid reported vocabulary")
    vocabulary = words(labels)
    targets = words(truth["objects"][:2])
    controls = words(truth["objects"][2:])
    if "" in vocabulary | targets | controls:
        raise ValueError("Empty normalized label")
    result = {"vocabulary": vocabulary, "targets": targets, "controls": controls}
    for phase, times in phases.items():
        ranks = []
        errors = Counter()
        c = Counter(
            targets=2, off_box_named_observations=sum(off_box[t] for t in times)
        )
        for slot, label in enumerate(truth["objects"][:2]):
            start = next(t for t in times if truth["frames"][t][slot] is not None)
            seen = [
                (t, lookups[t][slot]) for t in times if lookups[t][slot] is not None
            ]
            c["absent"] += not seen
            rank = next((t for t, o in seen if o["candidates"]), None)
            if rank is not None:
                delay = (rank - start) * 1000 / report["fps"] + rows[rank]["late_ms"]
                if not isfinite(delay):
                    raise ValueError("Invalid first ranking latency")
                ranks.append(delay)
            name = next((o["name"] for _, o in seen if o["name"] is not None), None)
            expected = words([label]).pop()
            accepted = None if name is None else words([name]).pop()
            correct = accepted == expected
            if accepted is not None and not correct:
                errors[expected, accepted] += 1
            c["first_accepts"] += name is not None
            c["correct_first_accepts"] += correct
            c["wrong_first_accepts"] += name is not None and not correct
        result[phase] = (c, ranks, errors)
    return result, sum(off_box)


def _pool(samples):
    """Pool individual ranked arrivals, never percentiles of clips or cameras."""
    total = sum(n for _, n in samples)
    # _arm has already verified that all clips report the same vocabulary.
    vocabulary = samples[0][0]["vocabulary"]
    targets = set().union(*(s["targets"] for s, _ in samples))
    controls = set().union(*(s["controls"] for s, _ in samples))
    pooled = {
        "off_box_named_observations": total,
        "vocabulary": {
            "distinct_labels": len(vocabulary),
            "target_labels": sorted(targets),
            "control_labels": sorted(controls),
            "absent_exact_targets": sorted(targets - vocabulary),
            "absent_exact_controls": sorted(controls - vocabulary),
            "absent_target_slots": sum(
                len(s["targets"] - vocabulary) for s, _ in samples
            ),
        },
    }
    for phase in phases:
        counts, ranks, errors = Counter(), [], Counter()
        for sample, _ in samples:
            c, delays, pairs = sample[phase]
            counts.update(c)
            errors.update(pairs)
            ranks.extend(delays)
        total -= counts["off_box_named_observations"]
        pooled[phase] = dict(
            counts,
            first_accept_confusions=[
                {"expected": expected, "accepted": accepted, "count": count}
                for (expected, accepted), count in sorted(errors.items())
            ],
            ranked=len(ranks),
            missing=counts["targets"] - len(ranks),
            ranked_under_100ms=sum(ms < 100 for ms in ranks),
            p95_ms=float(np.percentile(ranks, 95)) if ranks else None,
        )
    pooled["gap_off_box_named_observations"] = total
    return pooled


def _arm(root, reports, clips, *, independent, timings, target_set):
    if sorted(p.stem for p in reports.glob("*.json")) != clips:
        raise ValueError("Expected one report for every replay clip")
    groups = defaultdict(Counter)
    samples = defaultdict(list)
    records = []
    settings = None
    treatment = None
    for clip in clips:
        folder = root / clip
        replay["_check_exposures"](folder, independent=independent)
        truth = replay["_read"](folder / "truth.json")
        data = replay["_read"](reports / f"{clip}.json")
        report = data[0] if isinstance(data, list) else data
        if report["clip"] != clip or report.get("transfer_source") != truth["camera"]:
            raise ValueError("Mismatched clip or source")
        config = tuple(
            report[field]
            for field in ("fps", "labels", "open_vocabulary", "transfer_db_sha256")
        )
        flag = report.get("temporal_pairs")
        if (
            type(flag) is not bool
            or type(config[0]) not in (int, float)
            or not isfinite(config[0])
            or config[0] <= 0
            or not config[1]
            or not config[2]
            or not isinstance(config[3], str)
            or len(config[3]) != 64
            or any(c not in "0123456789abcdef" for c in config[3])
            or settings is not None
            and (config != settings or treatment != flag)
        ):
            raise ValueError("Inconsistent replay settings")
        settings, treatment = config, flag
        counts, items = grade(data, truth, independent=independent)
        if timings:
            sample = _timings(report, truth)
        # Selection affects aggregates only. All supplied clips must still
        # have matching exposures, reports, settings and valid evidence.
        if target_set is not None and not clip.endswith(f"-{target_set}"):
            continue
        if timings:
            for key in ("all", truth["camera"]):
                samples[key].append(sample)
        records.extend(items)
        groups["all"].update(counts)
        groups[truth["camera"]].update(counts)
    result = {
        "temporal_pairs": treatment,
        "independent_trajectory": independent,
        "counts": dict(groups),
        "targets": records,
    }
    if target_set is not None:
        result["target_set"] = target_set
    if timings:
        result["timings"] = {k: _pool(v) for k, v in samples.items()}
    return result, settings


def grade_files(
    root,
    reports,
    candidate=None,
    *,
    require_ten=False,
    independent=False,
    timings=False,
    target_set=None,
):
    if target_set is not None and (
        type(target_set) is not int or target_set not in (0, 1)
    ):
        raise ValueError("Expected target set 0 or 1")
    clips = replay["_population"](root, require_ten and target_set is None)
    if target_set is not None:
        expected = {f"{camera}-{target_set}" for camera in replay["pair"]["CAMERAS"]}
        if not expected.intersection(clips) or (
            require_ten and not expected.issubset(clips)
        ):
            raise ValueError("Incomplete replay target set")
    before, config = _arm(
        root,
        reports,
        clips,
        independent=independent,
        timings=timings,
        target_set=target_set,
    )
    if candidate is None:
        return before
    after, other = _arm(
        root,
        candidate,
        clips,
        independent=independent,
        timings=timings,
        target_set=target_set,
    )
    if config != other:
        raise ValueError("Incompatible paired replay settings")
    changes = {
        key: {"fixed": [], "regressed": []} for key in ("first", "second", "both")
    }
    for old, new in zip(before["targets"], after["targets"], strict=True):
        target = {field: old[field] for field in ("clip", "slot", "object")}
        if any(new[field] != v for field, v in target.items()):
            raise ValueError("Mismatched targets")
        for key, buckets in changes.items():
            if old[key] != new[key]:
                buckets["fixed" if new[key] else "regressed"].append(target)
    return {"baseline": before, "candidate": after, "changes": changes}


def compare_regressions(result):
    """A better average cannot erase a lost target or a slower camera."""
    old, new = result["baseline"], result["candidate"]
    lost = {
        phase: changes["regressed"]
        for phase, changes in result["changes"].items()
        if changes["regressed"]
    }
    failures = {}
    for rig, counts in old["counts"].items():
        current = new["counts"][rig]
        reasons = [
            key
            for key in (
                "conflicting_ids",
                "control_conflicts",
                "control_off_box_sightings",
                "first_all_gap_reuse",
                "second_all_gap_reuse",
                "first_ghost_frames",
                "second_ghost_frames",
            )
            if current[key] > counts[key]
        ]
        if current["control_sustained"] < counts["control_sustained"]:
            reasons.append("control_sustained")
        previous, proposed = old["timings"][rig], new["timings"][rig]
        for key in ("off_box_named_observations", "gap_off_box_named_observations"):
            if proposed[key] > previous[key]:
                reasons.append(key)
        for phase in phases:
            a, b = previous[phase], proposed[phase]
            for key in (
                "absent",
                "missing",
                "wrong_first_accepts",
                "off_box_named_observations",
            ):
                if b[key] > a[key]:
                    reasons.append(f"{phase}.{key}")
            for key in ("correct_first_accepts", "ranked_under_100ms"):
                if b[key] < a[key]:
                    reasons.append(f"{phase}.{key}")
            before, after = a["p95_ms"], b["p95_ms"]
            if after is None or after >= 100 or (before is not None and after > before):
                reasons.append(f"{phase}.p95_ms")
        if reasons:
            failures[rig] = reasons
    return {
        "passed": not (lost or failures),
        "lost_targets": lost,
        "failures": failures,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--require-ten", action="store_true")
    parser.add_argument(
        "--target-set",
        type=int,
        choices=(0, 1),
        help="Score only clips with this suffix, validating all supplied clips. Both target slots count.",
    )
    parser.add_argument(
        "--independent",
        action="store_true",
        help="Require separately rendered forward exposures instead of reverse replay",
    )
    parser.add_argument(
        "--timings",
        action="store_true",
        help="Pool ranking latency, exact vocabulary gaps, first naming errors and off-box names",
    )
    parser.add_argument(
        "--require-no-regression",
        action="store_true",
        help="Fail on lost targets or camera regressions. Includes timing checks.",
    )
    args = parser.parse_args()
    if args.require_no_regression and args.candidate is None:
        parser.error("--require-no-regression needs --candidate")
    result = grade_files(
        args.root,
        args.reports,
        args.candidate,
        require_ten=args.require_ten,
        independent=args.independent,
        timings=args.timings or args.require_no_regression,
        target_set=args.target_set,
    )
    if args.require_no_regression:
        result["gate"] = compare_regressions(result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    if args.require_no_regression and not result["gate"]["passed"]:
        raise SystemExit(1)
