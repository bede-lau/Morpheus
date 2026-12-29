"""Compare held-out registered camera replays. A pass only means no observed regression."""

import argparse
import json
import math
import runpy
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CAMERAS = {
    "pantry",
    "go2",
    "so101",
    "stretch",
    "kinova3",
    "panda",
    "iiwa",
    "jaco",
    "ur5e",
    "xarm7",
}
score = runpy.run_path(str(HERE / "summarize-continuous.py"))["score"]
camera = runpy.run_path(str(HERE / "benchmark-room-cameras.py"))
grade = camera["grade"]


def words(labels):
    return {" ".join(s.casefold().replace("-", " ").split()) for s in labels}


def sustained(truth, offered, matches):
    """Require the last pre-gap ID at every subsequent visible opportunity.

    The reference schedule includes dropped frames so skipping a difficult
    exposure cannot make a fragmented track look continuous.
    """
    if truth.get("replacements"):
        return 0
    back = truth["return_frame"]
    count = 0
    for i in range(len(truth["objects"])):
        visible = [k for k in sorted(offered) if truth["frames"][k][i] is not None]
        before = [k for k in visible if k < back]
        after = [k for k in visible if k >= back]
        if not before or not after:
            continue
        key = matches.get(before[-1], {}).get(i)
        if key is not None and all(matches.get(k, {}).get(i) == key for k in after):
            count += 1
    return count


def grade_witness(truth, keyframes, offered):
    """Score first-reference links separately from committed room records."""
    counts = Counter(survey_clips=1)
    ref = None
    matches = defaultdict(set)
    frames = {r["stamp"]: r for r in keyframes}

    def assigned(stamp, report):
        rows = report["detections"]
        ids = [d["id"] for d in rows if d["id"] is not None]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate survey identity")
        pairs = camera["pairs"](truth["frames"][stamp], rows)
        return {d["id"]: i for i, d in pairs.items() if d["id"] is not None}

    for t, frame in frames.items():
        witness = frame.get("survey_observation")
        if "survey_skipped" in frame:
            reason = frame["survey_skipped"]
            if reason not in ("busy", "no_reference") or witness is not None:
                raise ValueError("Invalid survey skip")
            counts["survey_" + reason] += 1
        if witness is None:
            continue
        start = witness["reference_stamp"]
        if start >= t or start not in frames or witness["stamp"] != t:
            raise ValueError("Invalid survey reference")
        if ref is None:
            ref = start
            owners = assigned(ref, frames[ref])
        if start != ref:
            raise ValueError("Changed survey reference")
        counts["survey_frames"] += 1
        links = assigned(t, witness)
        counts["survey_unscored"] += sum(
            d["id"] is not None for d in witness["detections"]
        ) - len(links)
        for key, i in links.items():
            if owners.get(key) != i:
                counts["survey_wrong_links"] += 1
            else:
                matches[i].add(t)
    if not truth.get("replacements"):
        back = truth["return_frame"]
        for i in range(len(truth["objects"])):
            visible = [
                t
                for t in sorted(offered)
                if t >= back and truth["frames"][t][i] is not None
            ]
            counts["survey_returns"] += 1
            if ref is None or ref >= back:
                continue
            counts["survey_recovered"] += bool(matches[i].intersection(visible))
            # The first returning view proposes a translation. Every subsequent
            # opportunity, including any dropped exposure, has to confirm it.
            counts["survey_confirmed"] += len(visible) >= 2 and matches[i].issuperset(
                visible[1:]
            )
    return counts


def exact_names(data, truth):
    """First accepted exact name since first visibility, including delayed returns.

    A ranked word or a caption suggestion alone is not an accepted name.
    Keep every visible target in the denominator, including untracked items.
    """
    first, delays, wrong = {}, {}, set()
    labels = [words([s]) for s in truth["objects"]]
    for t, (row, boxes) in enumerate(zip(data["rows"], truth["frames"], strict=True)):
        names = {track["id"]: track.get("name") for track in row["tracks"]}
        for i, (box, key) in enumerate(zip(boxes, row["matched"], strict=True)):
            if box is None:
                continue
            first.setdefault(i, t)
            name = names.get(key) if key is not None else None
            if not name:
                continue
            if words([name]) != labels[i]:
                wrong.add(i)
            elif i not in delays:
                delays[i] = (t - first[i]) * 1000 / data["fps"] + row["late_ms"]
    return Counter(
        visible_targets=len(first),
        exact_named=len(delays),
        exact_under_100ms=sum(ms < 100 for ms in delays.values()),
        ever_wrong=len(wrong),
    ), list(delays.values())


@cache
def _identity_grade():
    return runpy.run_path(str(HERE / "benchmark-identity.py"))["grade"]


def _valid_box(box):
    return (
        isinstance(box, list)
        and len(box) == 4
        and all(type(v) in (int, float) and math.isfinite(v) for v in box)
        and 0 <= box[0] < box[2]
        and 0 <= box[1] < box[3]
    )


def _raw_rows(data, truth, *, candidate):
    """Reproduce assignments on the very same tracks and recognition timings."""
    localized = data.get("localize_entries", False)
    if type(localized) is not bool:
        raise ValueError("Invalid localization flag")
    rows = data["rows"]
    raw = []
    for frame, row in enumerate(rows):
        tracks = row["tracks"]
        boxes = row.get("mapping_boxes")
        if "mapping_boxes" not in row and not candidate and not localized:
            boxes = [track["box"] for track in tracks]
        if not isinstance(boxes, list) or len(boxes) != len(tracks):
            raise ValueError(f"Missing or misaligned mapping_boxes at frame {frame}")
        originals = []
        for track, box in zip(tracks, boxes, strict=True):
            visible = track["box"]
            if (
                not _valid_box(box)
                or not _valid_box(visible)
                or not (
                    box[0] <= visible[0]
                    and box[1] <= visible[1]
                    and box[2] >= visible[2]
                    and box[3] >= visible[3]
                )
            ):
                raise ValueError(
                    f"Invalid mapping_boxes or display crop at frame {frame}"
                )
            originals.append({**track, "box": box})
        raw.append({**row, "tracks": originals})
    # The saved match list is derived evidence, not an independent label.
    display = [row.copy() for row in rows]
    grade_tracks = _identity_grade()
    grade_tracks(display, truth["frames"])
    if any(
        a["matched"] != b.get("matched") for a, b in zip(display, rows, strict=True)
    ):
        raise ValueError("Stored display assignments disagree with track boxes")
    grade_tracks(raw, truth["frames"])
    return raw


def read_clip(path, folder, truth, queries, *, strict_arm=None):
    data = json.loads(path.read_text())
    rows = data["rows"]
    if (
        data["camera"] != truth["camera"]
        or data["clip"] != folder.name
        or data["mode"] != "live"
        or not data["realtime"]
        or not data["room_rgbd"]
        or not data["open_vocabulary"]
        or data.get("start_frame", 0)
        or len(rows) != len(truth["frames"])
        or not rows
        or not math.isfinite(data["fps"])
        or data["fps"] <= 0
        or any(not math.isfinite(row["late_ms"]) for row in rows)
    ):
        raise ValueError(f"Incompatible live replay {path}")
    if "room_labels" in data and words(data["room_labels"]) != queries:
        raise ValueError(f"Different room vocabulary for {path}")
    if words(truth["objects"]) & (queries | words(data["labels"])):
        raise ValueError(f"Target in vocabulary for {path}")
    offered = {int(p.stem) for p in folder.glob("*.npz") if p.stem.isdigit()}
    sequence = [(r["stamp"], r["detections"]) for r in data["keyframes"]]
    stamps = [k for k, _ in sequence]
    if (
        not offered
        or stamps != sorted(set(stamps))
        or not offered.issuperset(stamps)
        or len(offered) != len(stamps) + data["room_dropped"]
    ):
        raise ValueError(f"Invalid keyframe accounting for {path}")
    room = grade(folder, sequence, [], not truth.get("replacements"))
    if strict_arm is None:
        return _score_clip(data, truth, offered, sequence, room)
    raw = _raw_rows(data, truth, candidate=strict_arm == 1)
    display_result = _score_clip(data, truth, offered, sequence, room)
    raw_result = _score_clip({**data, "rows": raw}, truth, offered, sequence, room)
    for shown, original in zip(rows, raw, strict=True):
        for a, b in zip(shown["matched"], original["matched"], strict=True):
            display_result[0]["lost_matches"] += a is None and b is not None
            display_result[0]["gained_matches"] += a is not None and b is None
            display_result[0]["reassigned_matches"] += (
                a is not None and b is not None and a != b
            )
    return display_result, raw_result


def _score_clip(data, truth, offered, sequence, room):
    rows = data["rows"]
    times = []
    live, _ = score(data, truth, rankings=times)
    if data.get("room_follow_moves"):
        live.update(grade_witness(truth, data["keyframes"], offered))
    live["sustained"] = sustained(
        truth,
        range(len(rows)),
        {k: dict(enumerate(row["matched"])) for k, row in enumerate(rows)},
    )
    live["room_sustained"] = sustained(
        truth,
        offered,
        {
            k: {i: d["id"] for i, d in camera["pairs"](truth["frames"][k], ds).items()}
            for k, ds in sequence
        },
    )
    live["wrong_accepts"] = live["accepted"] - live["accepted_correct"]
    naming, exact_times = exact_names(data, truth)
    live.update(naming)
    live["wrong_async"] = live["async_suggestions"] - live["async_correct"]
    live["room_frames"] = len(sequence)
    for key in ("assigned", "recovered", "wrong_links", "false_suggestions"):
        live["room_" + key] = room[key]
    return (
        live,
        times,
        exact_times,
        tuple(
            data.get(k)
            for k in (
                "fps",
                "continuous",
                "labels",
                "open_vocabulary",
                "discovery",
                "visual_memory",
                "async_model",
            )
        ),
    )


def summarize(counts, times, exact_times=()):
    keys = (
        "arrivals hits ranked ranked_under_100ms wrong_accepts ever_wrong wrong_async "
        "accepted_correct top1 visible_targets exact_named exact_under_100ms "
        "returns retained sustained room_sustained wrong_target_frames replacement_hits false_reuse_frames "
        "room_frames room_assigned room_recovered room_wrong_links room_false_suggestions"
    )
    result = {k: int(counts[k]) for k in keys.split()}
    if "lost_matches" in counts:
        for k in ("lost_matches", "gained_matches", "reassigned_matches"):
            result[k] = int(counts[k])
    if counts["survey_clips"]:
        for k in (
            "clips",
            "frames",
            "returns",
            "recovered",
            "confirmed",
            "wrong_links",
            "unscored",
            "busy",
            "no_reference",
        ):
            result["survey_" + k] = int(counts["survey_" + k])
    result["p95_ms"] = float(np.percentile(times, 95)) if times else None
    result["exact_name_p95_ms"] = (
        float(np.percentile(exact_times, 95)) if exact_times else None
    )
    return result


def regressions(old, new):
    # Abstaining on every frame must never be counted as a latency win.
    errors = []
    if new.get("survey_clips"):
        if not new["survey_frames"] or not new["survey_returns"]:
            errors.append("missing_survey")
        if new["survey_wrong_links"]:
            errors.append("survey_wrong_links")
    if not old["ranked"] or not new["ranked"] or new["p95_ms"] > old["p95_ms"]:
        errors.append("p95_ms")
    if not min(old["returns"], new["returns"]):
        errors.append("missing_returns")
    for key in (
        "ranked",
        "ranked_under_100ms",
        "accepted_correct",
        "top1",
        "exact_named",
        "exact_under_100ms",
        "retained",
        "room_recovered",
        "sustained",
        "room_sustained",
    ):
        if new[key] < old[key]:
            errors.append(key)
    before, after = old["exact_name_p95_ms"], new["exact_name_p95_ms"]
    if before is not None and (after is None or after > before):
        errors.append("exact_name_p95_ms")
    for key, denominator in (
        ("wrong_accepts", "arrivals"),
        ("ever_wrong", "arrivals"),
        ("wrong_async", "arrivals"),
        ("wrong_target_frames", "hits"),
        ("false_reuse_frames", "replacement_hits"),
        ("room_wrong_links", "room_assigned"),
        ("room_false_suggestions", "room_assigned"),
    ):
        if (
            not min(new[denominator], old[denominator])
            or new[key] > old[key]
            or new[key] * old[denominator] > old[key] * new[denominator]
        ):
            errors.append(key)
    return errors


def recognition_blockers(report):
    """Absolute checks are separate from relative tracking regressions."""
    errors = []
    if report["p95_ms"] is None or report["p95_ms"] >= 100:
        errors.append("rank_budget")
    if not report["exact_named"]:
        errors.append("no_exact_names")
    elif report["exact_name_p95_ms"] >= 100:
        errors.append("exact_name_budget")
    return errors


def compare(
    trials,
    labels,
    *,
    require_ten=False,
    require_recognition=False,
    strict_assignments=False,
):
    seen = set()
    groups = defaultdict(lambda: [(Counter(), [], []), (Counter(), [], [])])
    raw_groups = defaultdict(groups.default_factory)
    settings = None
    for root, control, candidate in trials:
        if control.resolve() == candidate.resolve():
            raise ValueError("Need both reports in separate directories")
        clips = {p.parent.name for p in root.glob("*/truth.json")}
        if not clips or any(
            {p.stem for p in d.glob("*.json")} != clips for d in (control, candidate)
        ):
            raise ValueError(f"Need both reports for every clip in {root}")
        for clip in sorted(clips):
            folder = (root / clip).resolve()
            if folder in seen:
                raise ValueError(f"Duplicate clip {folder}")
            seen.add(folder)
            truth = json.loads((folder / "truth.json").read_text())
            for arm, directory in enumerate((control, candidate)):
                result = read_clip(
                    directory / (clip + ".json"),
                    folder,
                    truth,
                    words(labels),
                    strict_arm=arm if strict_assignments else None,
                )
                tables = (
                    ((groups, result[0]), (raw_groups, result[1]))
                    if strict_assignments
                    else ((groups, result),)
                )
                for table, (counts, ranks, exact_times, config) in tables:
                    if settings is not None and settings != config:
                        raise ValueError(
                            "Mixed frame rates, tracking or ranking settings"
                        )
                    settings = config
                    for key in ("all", truth["camera"]):
                        totals, times, names = table[key][arm]
                        totals.update(counts)
                        times.extend(ranks)
                        names.extend(exact_times)
    if require_ten and set(groups) != CAMERAS | {"all"}:
        raise ValueError("Expected all ten registered camera fixtures")

    def comparison(pair):
        old, new = (summarize(*s) for s in pair)
        failed = regressions(old, new)
        if require_recognition:
            failed.extend(recognition_blockers(new))
        if strict_assignments:
            failed.extend(k for k in ("hits", "replacement_hits") if new[k] < old[k])
        return {"control": old, "candidate": new, "failed": failed}

    output = {}
    for key, pair in sorted(groups.items()):
        report = comparison(pair)
        if strict_assignments:
            report["raw"] = comparison(raw_groups[key])
            report["failed"].extend("raw." + k for k in report["raw"]["failed"])
        output[key] = report
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        action="append",
        nargs=3,
        type=Path,
        required=True,
        metavar=("FIXTURES", "CONTROL", "CANDIDATE"),
    )
    parser.add_argument("--room-vocabulary", required=True, type=Path)
    parser.add_argument("--require-ten", action="store_true")
    parser.add_argument(
        "--strict-assignments",
        action="store_true",
        help="Require non-regression for both published crops and original mapping boxes",
    )
    parser.add_argument(
        "--require-recognition",
        action="store_true",
        help="Also require accepted exact names and both p95 times under 100 ms per camera",
    )
    args = parser.parse_args()
    reports = compare(
        args.pair,
        args.room_vocabulary.read_text().splitlines(),
        require_ten=args.require_ten,
        strict_assignments=args.strict_assignments,
        require_recognition=args.require_recognition,
    )
    print(json.dumps(reports, indent=2, allow_nan=False))
    raise SystemExit(int(any(r["failed"] for r in reports.values())))
