"""Summarize discovery and return events after inference, including unseen replacements."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def score(report, truth, *, rankings=None, async_delays=None):
    rows = report["rows"]
    boxes = truth["frames"][report.get("start_frame", 0) :]
    fps = report["fps"]
    counts = Counter()
    latencies = []
    owners = {}
    first_visible = {}
    suggested = set()
    previous = {}
    for k, (row, targets) in enumerate(zip(rows, boxes, strict=True)):
        ids = row["matched"]
        active = {t["id"] for t in row["tracks"]}
        if len(active) != len(row["tracks"]) or len(ids) != len(targets):
            raise ValueError("Inconsistent identities")
        for j, box in enumerate(targets):
            if box is not None:
                first_visible.setdefault(j, k)
        for track in row["tracks"]:
            if track.get("suggested_name"):
                if track["id"] not in ids:
                    counts["async_unmatched_frames"] += 1
                else:
                    j = ids.index(track["id"])
                    label = " ".join(
                        truth["objects"][j].replace("-", " ").casefold().split()
                    )
                    correct = track["suggested_name"] == label
                    counts["async_frames"] += 1
                    counts["async_wrong_frames"] += not correct
                    if j not in suggested:
                        suggested.add(j)
                        counts["async_suggestions"] += 1
                        counts["async_correct"] += correct
                        if async_delays is not None:
                            async_delays.append(
                                (k - first_visible[j]) * 1000 / fps
                                + (row.get("late_ms") or 0)
                            )
            if not track.get("memory_evidence"):
                continue
            if track["id"] not in ids:
                counts["memory_unmatched_frames"] += 1
                continue
            actual = truth["objects"][ids.index(track["id"])]
            actual = " ".join(actual.replace("-", " ").casefold().split())
            counts["memory_matched_frames"] += 1
            counts["memory_wrong_frames"] += track.get("name") != actual
        counts["frames"] += 1
        counts["reported"] += len(active)
        if not any(targets):
            counts["empty_frames"] += 1
            counts["empty_reports"] += len(active)
        if truth.get("replacements") and any(targets[3:]):
            counts["replacement_frames"] += 1
        for j, (target, identity) in enumerate(zip(targets, ids, strict=True)):
            if target is None:
                if j in previous:
                    counts["after_exit"] += 1
                    counts["ghosts"] += previous[j] in active
                continue
            counts["visible"] += 1
            # Grade in native input pixels. Resolution must match between runs.
            if max(target[2] - target[0], target[3] - target[1]) <= 32:
                counts["small_visible"] += 1
                counts["small_hits"] += identity is not None
            if k and boxes[k - 1][j] is None:
                last = k - 1
                while last >= 0 and boxes[last][j] is None:
                    last -= 1
                end = k + 1
                while end < len(rows) and boxes[end][j] is not None:
                    end += 1
                if last < 0:
                    counts["arrivals"] += 1
                    # Keep the original tiny-window criterion. Count each
                    # arrival once, including missed and unnamed targets.
                    tiny = any(
                        max(u - x, v - y) <= 32
                        for x, y, u, v in (boxes[i][j] for i in range(k, end))
                    )
                    counts["tiny_arrivals"] += tiny
                    first = next(
                        (i for i in range(k, end) if rows[i]["matched"][j] is not None),
                        None,
                    )
                    if first is not None:
                        counts["detected"] += 1
                        delay = (first - k) * 1000 / fps + (
                            rows[first].get("late_ms") or 0.0
                        )
                        latencies.append(delay)
                        counts["within_second"] += delay <= 1000.0
                        counts["under_100ms"] += delay < 100.0
                        if report.get("labels"):
                            # A confirmed track can still be waiting for a
                            # ranking. Grade the first nonempty list, even
                            # when the first suggested name is incorrect.
                            for i in range(first, end):
                                track_id = rows[i]["matched"][j]
                                names = next(
                                    (
                                        t.get("candidates")
                                        for t in rows[i]["tracks"]
                                        if t["id"] == track_id
                                    ),
                                    None,
                                )
                                if names:
                                    ms = (i - k) * 1000 / fps + (
                                        rows[i].get("late_ms") or 0.0
                                    )
                                    if rankings is not None:
                                        rankings.append(ms)
                                    counts["ranked"] += 1
                                    counts["ranked_under_100ms"] += ms < 100
                                    label = truth["objects"][j]
                                    if report.get("open_vocabulary"):
                                        label = " ".join(
                                            label.replace("-", " ").casefold().split()
                                        )
                                        track = next(
                                            t
                                            for t in rows[i]["tracks"]
                                            if t["id"] == track_id
                                        )
                                        accepted = track.get("name")
                                        if track.get("similar_views"):
                                            counts["visual_retrievals"] += 1
                                        for field in (
                                            "first_sight",
                                            "learned_evidence",
                                            "vocabulary_evidence",
                                        ):
                                            if track.get(field):
                                                counts[field + "_accepted"] += 1
                                                counts[field + "_correct"] += (
                                                    accepted == label
                                                )
                                        if track.get("memory_evidence"):
                                            counts["memory_accepted"] += 1
                                            counts["memory_correct"] += (
                                                accepted == label
                                            )
                                        counts["accepted"] += accepted is not None
                                        counts["accepted_correct"] += accepted == label
                                        counts["abstained"] += (
                                            track.get("recognition") == "unknown"
                                        )
                                        counts["absent"] += (
                                            label not in report["labels"]
                                        )
                                        counts["absent_accepted"] += (
                                            label not in report["labels"]
                                            and accepted is not None
                                        )
                                    counts["top1"] += label == names[0]
                                    counts["top3"] += label in names[:3]
                                    counts["top1_under_100ms"] += (
                                        label == names[0] and ms < 100
                                    )
                                    if tiny:
                                        counts["tiny_ranked"] += 1
                                        counts["tiny_top1"] += label == names[0]
                                        counts["tiny_top3"] += label in names[:3]
                                    break
                else:
                    counts["returns"] += 1
                    was = rows[last]["matched"][j]
                    counts["retained"] += was is not None and was == identity
                    counts["relocated_returns"] += bool(truth.get("relocated"))
                    counts["relocated_retained"] += (
                        bool(truth.get("relocated"))
                        and was is not None
                        and was == identity
                    )
            if identity is not None:
                if identity not in active:
                    raise ValueError("Matched identity missing from frame")
                counts["hits"] += 1
                counts["switches"] += j in previous and previous[j] != identity
                counts["wrong_target_frames"] += owners.setdefault(identity, j) != j
                if truth.get("replacements") and j >= 3:
                    counts["replacement_hits"] += 1
                    counts["false_reuse_frames"] += owners[identity] < 3
                    counts["replacement_detected"] += j not in previous
                previous[j] = identity
    counts["calls"] = len(report["detector_seconds"])
    counts["late"] = sum((q["late_ms"] or 0) > 1000 / fps for q in rows[1:])
    return counts, latencies


def _reports(pairs):
    """Pool individual observations, never averages of per-clip percentiles."""
    seen = set()
    settings = None
    for root, output in pairs:
        files = sorted(output.glob("*.json"))
        if not files:
            raise ValueError(f"No benchmark reports in {output}")
        for path in files:
            fixture = (root / path.stem / "truth.json").resolve()
            if fixture in seen:
                raise ValueError(f"Duplicate clip {fixture}")
            seen.add(fixture)
            report = json.loads(path.read_text())
            truth = json.loads(fixture.read_text())
            if report["camera"] != truth["camera"]:
                raise ValueError(f"Camera mismatch for {fixture}")
            config = tuple(
                report.get(key)
                for key in (
                    "fps",
                    "mode",
                    "continuous",
                    "realtime",
                    "labels",
                    "open_vocabulary",
                )
            )
            config += (bool(report.get("visual_memory")),)
            config += (bool(report.get("discovery")),)
            config += (report.get("async_model"),)
            if settings is not None and settings != config:
                raise ValueError("Cannot pool different playback or naming settings")
            settings = config
            yield report, truth


def summarize(root, output, *, additional=()):
    groups = {}
    for report, truth in _reports([(root, output), *additional]):
        ranked = []
        async_delays = []
        counts, delays = score(
            report, truth, rankings=ranked, async_delays=async_delays
        )
        for key in ("all", report["camera"]):
            totals, waits, updates, starts, detector, suggestions, async_times = (
                groups.setdefault(key, (Counter(), [], [], [], [], [], []))
            )
            async_times.extend(async_delays)
            suggestions.extend(ranked)
            totals.update(counts)
            waits.extend(delays)
            updates.extend(r["ms"] for r in report["rows"][1:])
            starts.append(report["rows"][0]["ms"])
            detector.extend(1000 * v for v in report["detector_seconds"])
    if not groups:
        raise ValueError("No benchmark reports")

    def timing(values):
        return np.percentile(values, [50, 95, 100]).round(2).tolist() if values else []

    return {
        name: {
            "scores": dict(counter),
            "entry_ms": timing(waits),
            "ranking_ms": timing(suggestions),
            "async_suggestion_ms": timing(async_times),
            "update_ms": timing(updates),
            "startup_ms": timing(starts),
            "detector_ms": timing(detector),
            "all_updates_ms": timing(starts + updates),
        }
        for name, (
            counter,
            waits,
            updates,
            starts,
            detector,
            suggestions,
            async_times,
        ) in groups.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument(
        "--include",
        type=Path,
        nargs=2,
        metavar=("ROOT", "REPORTS"),
        action="append",
        default=[],
        help="Pool another disjoint benchmark set. Repeat as needed.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.root, args.reports, additional=args.include), indent=2
        )
    )
