"""Compare current InstanceMemory sightings with displayed IDs after a swap.

Use frame 22 as the reference for each stream. Measure immediate recovery
and uninterrupted retention, with missed detections in the denominator.
Only a joint recovery confirms that the displayed ID was also in memory
before and after the gap. The continuously visible control supplies possible
conflicting owners but never counts toward return or replacement coverage.
Raw joint endpoints do not imply continuity. A clean recovery excludes
conflicting owners and off-target sightings from disappearance onward.
"""

import argparse
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

base = runpy.run_path(str(Path(__file__).with_name("grade-continuous-returns.py")))
pair = base["pair"]
LEAVE, BACK, COUNT = base["LEAVE"], base["BACK"], base["COUNT"]


def _assign(rows, frames):
    for row in rows:
        if not isinstance(row.get("tracks"), list) or any(
            type(track.get("id")) is not int or not pair["_valid_box"](track.get("box"))
            for track in row["tracks"]
        ):
            raise ValueError("Invalid current tracks")
        if len({r["id"] for r in row["tracks"]}) != len(row["tracks"]):
            raise ValueError("Duplicate identities in one exposure")
    # Recompute both sets independently. Internal tracker matches are proposals.
    scored = [{"tracks": row["tracks"]} for row in rows]
    pair["_identity_grade"]()(scored, frames)
    return [row["matched"] for row in scored]


def _unpack(data):
    if isinstance(data, list):
        report, memory = data
        if "current_memory" in report:
            raise ValueError("Ambiguous memory source")
    else:
        report, memory = data, data.get("current_memory")
    return report, memory


def _inputs(data, truth):
    report, memory = _unpack(data)
    rows, frames = report["rows"], truth["frames"]
    n = len(truth["objects"])
    if (
        not isinstance(memory, dict)
        or set(memory) != {str(t) for t in range(COUNT)}
        or len(frames) != COUNT
        or len(rows) != COUNT
        or report.get("start_frame", 0) != 0
        or report["camera"] != truth["camera"]
        or report["mode"] != "live"
        or report.get("continuous") is not True
        or report.get("realtime") is not True
        or truth.get("continuous_distractor") is not True
        or truth.get("relocated") is not True
        or truth["return_frame"] != BACK
        or n not in (3, 4, 5)
        or len(pair["words"](truth["objects"])) != n
        or truth.get("replacements", False) is not (n > 3)
    ):
        raise ValueError("Expected complete synchronized occupied-room replay")
    after = {i for i, box in enumerate(frames[BACK]) if box is not None}
    if len(after) != 3 or not set(range(2, n)) <= after:
        raise ValueError("Unexpected return or replacement slots")
    for t, boxes in enumerate(frames):
        visible = (
            after
            if t >= BACK
            else {
                i
                for i in range(3)
                if base["schedule"]["visible"](t, i, BACK, continuous_distractor=True)
            }
        )
        if len(boxes) != n or any(
            (i in visible) != (box is not None)
            or box is not None
            and not pair["_valid_box"](box)
            for i, box in enumerate(boxes)
        ):
            raise ValueError("Inconsistent truth visibility")
    display = _assign(rows, frames)
    current = _assign([memory[str(t)] for t in range(COUNT)], frames)
    if any(row.get("matched") != ids for row, ids in zip(rows, display, strict=True)):
        raise ValueError("Displayed assignment inconsistent with boxes")
    return display, current, after - {2}


def _conflicts(display, memory, end):
    owners = defaultdict(set)
    for stream in (display, memory):
        for ids in stream[:end]:
            for slot, key in enumerate(ids):
                if key is not None:
                    owners[key].add(slot)
    return {key for key, slots in owners.items() if len(slots) > 1}


def _confirmed_by_four(display, memory, slot, old):
    # Once both streams agree, the grace window closes immediately.
    confirmed = False
    for t in range(BACK, COUNT):
        a, b = display[t][slot], memory[t][slot]
        if a == b == old:
            confirmed = True
        elif confirmed or t >= BACK + 4 or a not in (None, old) or b not in (None, old):
            return False
    return confirmed


def grade(data, truth):
    display, memory, targets = _inputs(data, truth)
    report, snapshots = _unpack(data)
    conflicts = _conflicts(display, memory, COUNT)
    ambiguous = _conflicts(display, memory, LEAVE)
    early_conflicts = _conflicts(display, memory, BACK + 1)
    # A missing IoU assignment may still be a live claim on background.
    unassigned = set()
    early_unassigned = set()
    for t in range(LEAVE, COUNT):
        for frame, slots in (
            (report["rows"][t], display[t]),
            (snapshots[str(t)], memory[t]),
        ):
            unassigned.update(
                track["id"] for track in frame["tracks"] if track["id"] not in slots
            )
        if t == BACK:
            early_unassigned = unassigned.copy()
    c = Counter(
        clips=1,
        ambiguous_before=0,
        conflicting_ids=len(conflicts),
        off_target_returns=0,
        raw_joint_immediate=0,
        raw_joint_sustained=0,
        returns=0,
        replacements=0,
        before_agreed=0,
        joint_immediate=0,
        joint_sustained=0,
        joint_by_four=0,
        joint_final=0,
        displayed_with_other_memory_id=0,
        display_only_immediate=0,
        display_only_sustained=0,
        display_only_recovered_frames=0,
    )
    for name, stream in (("display", display), ("memory", memory)):
        for field in (
            "before",
            "immediate",
            "sustained",
            "post_hits",
            "wrong_owner_frames",
            "replacement_hits",
            "false_reuse_frames",
        ):
            c[f"{name}_{field}"] = 0
        owners = {}
        for ids in stream[:BACK]:
            for j, key in enumerate(ids):
                if key is not None:
                    owners.setdefault(key, j)
        prior = set(owners)
        for ids in stream[BACK:]:
            for j, key in enumerate(ids):
                if key is None:
                    continue
                wrong = owners.setdefault(key, j) != j
                if j not in targets:
                    continue
                c[name + "_post_hits"] += 1
                c[name + "_wrong_owner_frames"] += wrong
                if j >= 3:
                    c[name + "_replacement_hits"] += 1
                    c[name + "_false_reuse_frames"] += key in prior
        for j in targets & {0, 1}:
            old = stream[LEAVE - 1][j]
            c[name + "_before"] += old is not None
            c[name + "_immediate"] += old is not None and stream[BACK][j] == old
            c[name + "_sustained"] += old is not None and all(
                ids[j] == old for ids in stream[BACK:]
            )

    for j in targets:
        c["post_opportunities"] += COUNT - BACK
        c["post_id_mismatches"] += sum(
            display[t][j] != memory[t][j] for t in range(BACK, COUNT)
        )
        if j >= 3:
            c["replacements"] += 1
            continue
        c["returns"] += 1
        old = display[LEAVE - 1][j]
        agreed = old is not None and memory[LEAVE - 1][j] == old
        c["before_agreed"] += agreed
        displayed = old is not None and display[BACK][j] == old
        joint = displayed and agreed and memory[BACK][j] == old
        c["ambiguous_before"] += old in ambiguous or memory[LEAVE - 1][j] in ambiguous
        c["off_target_returns"] += old in unassigned
        clean = old not in conflicts and old not in unassigned
        c["raw_joint_immediate"] += joint
        c["joint_immediate"] += (
            joint and old not in early_conflicts and old not in early_unassigned
        )
        c["display_only_immediate"] += displayed and not joint
        sustained = displayed and all(ids[j] == old for ids in display[BACK:])
        verified = sustained and agreed and all(ids[j] == old for ids in memory[BACK:])
        c["raw_joint_sustained"] += verified
        c["joint_sustained"] += verified and clean
        c["display_only_sustained"] += sustained and not verified
        c["joint_by_four"] += (
            agreed and clean and _confirmed_by_four(display, memory, j, old)
        )
        c["joint_final"] += agreed and display[-1][j] == memory[-1][j] == old
        c["displayed_with_other_memory_id"] += old is not None and any(
            display[t][j] == old and memory[t][j] not in (None, old)
            for t in range(BACK, COUNT)
        )
        c["display_only_recovered_frames"] += sum(
            old is not None
            and display[t][j] == old
            and (not agreed or memory[t][j] != old)
            for t in range(BACK, COUNT)
        )
    return c


def _unique(items):
    data = dict(items)
    if len(items) != len(data):
        raise ValueError("Duplicate key in memory audit")
    return data


def grade_files(root, reports, *, require_ten=False):
    clips = {p.parent.name for p in root.glob("*/truth.json")}
    if not clips or clips != {p.stem for p in reports.glob("*.json")}:
        raise ValueError("Expected a report for each fixture")
    totals = defaultdict(Counter)
    for clip in sorted(clips):
        truth = json.loads((root / clip / "truth.json").read_text())
        data = json.loads(
            (reports / f"{clip}.json").read_text(), object_pairs_hook=_unique
        )
        report = data[0] if isinstance(data, list) else data
        camera = truth["camera"]
        if (
            camera not in pair["CAMERAS"]
            or clip not in {camera + "-0", camera + "-1"}
            or report["clip"] != clip
        ):
            raise ValueError("Mismatched camera or clip")
        counts = grade(data, truth)
        totals["all"].update(counts)
        totals[camera].update(counts)
    if require_ten and any(totals[k]["clips"] != 2 for k in pair["CAMERAS"]):
        raise ValueError("Expected both clips for ten cameras")
    return dict(totals)


def compare_scores(before, after):
    """Flag per-camera regressions, even when the pooled result improves."""
    if before.keys() != after.keys() or "all" not in before:
        raise ValueError("Expected the same camera coverage")
    failures = {}
    for rig, old in before.items():
        new = after[rig]
        if any(
            old[key] != new[key]
            for key in ("clips", "returns", "replacements", "post_opportunities")
        ):
            raise ValueError("Different evaluation populations")
        lost = [
            key
            for key in (
                "display_sustained",
                "joint_sustained",
                "joint_by_four",
                "joint_final",
                "display_replacement_hits",
                "memory_replacement_hits",
            )
            if new[key] < old[key]
        ]
        for stream in ("display", "memory"):
            for metric, denominator in (
                ("false_reuse_frames", "replacement_hits"),
                ("wrong_owner_frames", "post_hits"),
            ):
                field = f"{stream}_{metric}"
                total = f"{stream}_{denominator}"
                if (
                    new[field] > old[field]
                    or new[field] * old[total] > old[field] * new[total]
                ):
                    lost.append(field)
        for key in (
            "displayed_with_other_memory_id",
            "conflicting_ids",
            "ambiguous_before",
            "off_target_returns",
        ):
            if new[key] > old[key]:
                lost.append(key)
        if lost:
            failures[rig] = lost
    return {"passed": not failures, "failures": failures}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--reports", required=True, type=Path)
    parser.add_argument("--require-ten", action="store_true")
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    baseline = grade_files(args.root, args.reports, require_ten=args.require_ten)
    if args.candidate is None:
        print(json.dumps(baseline, indent=2, sort_keys=True))
    else:
        candidate = grade_files(args.root, args.candidate, require_ten=args.require_ten)
        gate = compare_scores(baseline, candidate)
        print(
            json.dumps(
                {"baseline": baseline, "candidate": candidate, "gate": gate},
                indent=2,
                sort_keys=True,
            )
        )
        if not gate["passed"]:
            raise SystemExit(1)
