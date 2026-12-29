"""Grade two disappearing props and one continuously visible prop separately.

Edge retention compares the final visible frame before disappearance to the
first return. Sustained retention requires that ID at *every* return frame.
The visible control must keep its pre-gap ID throughout the gap and beyond.
Misses stay in the denominator. Names are exact accepted labels, not rankings.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
pair = runpy.run_path(str(HERE / "grade-room-pair.py"))
schedule = runpy.run_path(str(HERE / "render-continuous.py"))
LEAVE = schedule["LEAVE"]
BACK = LEAVE + 6
COUNT = BACK + schedule["COUNT"] - schedule["RETURN"]


def _validate(report, truth):
    frames, rows = truth["frames"], report["rows"]
    if (
        truth.get("continuous_distractor") is not True
        or truth.get("replacements")
        or truth.get("relocated") is not True
        or truth["return_frame"] != BACK
        or len(truth["objects"]) != 3
        or len(pair["words"](truth["objects"])) != 3
        or len(frames) != COUNT
        or len(rows) != COUNT
        or report["camera"] != truth["camera"]
        or report.get("start_frame", 0) != 0
        or report["mode"] != "live"
        or report["realtime"] is not True
        or report["continuous"] is not True
        or not report["open_vocabulary"]
    ):
        raise ValueError("Expected a complete live continuous-distractor replay")
    for t, (boxes, row) in enumerate(zip(frames, rows, strict=True)):
        if len(boxes) != 3 or any(
            (box is not None)
            != schedule["visible"](t, i, BACK, continuous_distractor=True)
            or (box is not None and not pair["_valid_box"](box))
            for i, box in enumerate(boxes)
        ):
            raise ValueError(f"Invalid visibility or box at frame {t}")
        if any(
            not pair["_valid_box"](track["box"]) or type(track["id"]) is not int
            for track in row["tracks"]
        ):
            raise ValueError(f"Invalid track at frame {t}")
    # Score the actual displayed boxes, independent of the saved counters.
    display = [r.copy() for r in rows]
    pair["_identity_grade"]()(display, frames)
    if any(
        a["matched"] != b.get("matched") for a, b in zip(display, rows, strict=True)
    ):
        raise ValueError("Stored assignments disagree with track boxes")


def grade(report, truth):
    _validate(report, truth)
    rows = report["rows"]
    matches = [row["matched"] for row in rows]
    before = matches[LEAVE - 1]
    counts = Counter(clips=1, returns=2, controls=1)
    for i, key in enumerate(before[:2]):
        counts["before_hits"] += key is not None
        counts["return_hits"] += matches[BACK][i] is not None
        counts["retained"] += key is not None and matches[BACK][i] == key
        counts["sustained"] += key is not None and all(
            m[i] == key for m in matches[BACK:]
        )
    counts["both_sustained"] = int(counts["sustained"] == 2)
    counts["control_gap_hits"] = sum(m[2] is not None for m in matches[LEAVE:BACK])
    counts["control_gap_frames"] = BACK - LEAVE
    for field, end in (("control_gap_retained", BACK), ("control_sustained", COUNT)):
        counts[field] = int(
            before[2] is not None and all(m[2] == before[2] for m in matches[LEAVE:end])
        )
    counts["all_sustained"] = counts["both_sustained"] * counts["control_sustained"]
    standard, _ = pair["score"](report, truth)
    for field in (
        "hits",
        "visible",
        "wrong_target_frames",
        "switches",
        "ghosts",
        "after_exit",
    ):
        counts[field] = standard[field]
    # Count every target once across the clip, even a control named only
    # before the gap. Phase counters below may double-count a returning prop.
    names, _ = pair["exact_names"](report, truth)
    for field in ("visible_targets", "exact_named", "ever_wrong"):
        counts[field] = names[field]
    # Phase-level exact names preserve both failure and eventual success.
    for phase, indices, section in (
        ("before", (0, 1), rows[:LEAVE]),
        ("return", (0, 1), rows[BACK:]),
        ("control", (2,), rows[LEAVE:]),
    ):
        for i in indices:
            names = pair["words"](
                [
                    track["name"]
                    for row in section
                    for track in row["tracks"]
                    if track["id"] == row["matched"][i] and track.get("name")
                ]
            )
            expected = pair["words"]([truth["objects"][i]])
            counts[phase + "_exact"] += bool(names & expected)
            counts[phase + "_wrong"] += bool(names - expected)
    counts["unmatched_named_frames"] = sum(
        bool(t.get("name")) and t["id"] not in row["matched"]
        for row in rows
        for t in row["tracks"]
    )
    return counts


def grade_files(root, reports, *, require_ten=False):
    clips = {p.parent.name for p in root.glob("*/truth.json")}
    if not clips or clips != {p.stem for p in reports.glob("*.json")}:
        raise ValueError("Expected a report for each fixture")
    groups = defaultdict(Counter)
    for clip in sorted(clips):
        truth = json.loads((root / clip / "truth.json").read_text())
        report = json.loads((reports / (clip + ".json")).read_text())
        camera = truth["camera"]
        if (
            report["clip"] != clip
            or camera not in pair["CAMERAS"]
            or clip not in {f"{camera}-0", f"{camera}-1"}
        ):
            raise ValueError("Mismatched clip or camera")
        counts = grade(report, truth)
        groups[camera].update(counts)
        groups["all"].update(counts)
    if require_ten and any(groups[c]["clips"] != 2 for c in pair["CAMERAS"]):
        raise ValueError("Expected both clips on all ten cameras")
    return dict(groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--require-ten", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            grade_files(args.root, args.reports, require_ten=args.require_ten),
            indent=2,
            sort_keys=True,
        )
    )
