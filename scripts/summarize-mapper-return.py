"""Pair unlinked and linked mapper runs in sensor order. Return times cover
the full inspection, not live recognition. Advisory differences do not tell
us whether a name is correct. An empty suggestion list means abstention.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return row


def read(path):
    return [
        json.loads(line, object_pairs_hook=_unique)
        for line in path.read_text().splitlines()
    ]


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative integer")
    return n


def _events(row):
    events = Counter()
    if "suggestions" not in row:
        raise ValueError("Missing advisory events. Rerun with suggestion logging.")
    if not isinstance(row["suggestions"], list):
        raise TypeError("Expected a list of advisory events")
    for stamp, box, word in row["suggestions"]:
        if (
            _count(stamp) >= len(row["native"])
            or not isinstance(box, list)
            or len(box) != 4
            or not 0 <= _count(box[0]) < _count(box[2]) <= 640
            or not 0 <= _count(box[1]) < _count(box[3]) <= 480
            or not isinstance(word, str)
            or not word.strip()
        ):
            raise ValueError("Invalid native suggestion")
        events[stamp, tuple(box), word] += 1
    return events


def _metrics(row, *, linked):
    views = row["native"]
    seconds = row["return_seconds"]
    if not isinstance(views, list) or len(views) < 7:
        raise ValueError("Expected the complete mapper return sequence")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid return_seconds")
    moved = set()
    wrong = invalid = duplicates = 0
    for t, view in enumerate(views):
        owners = view["original_moved_owners"]
        if (
            not isinstance(owners, list)
            or len(set(owners)) != len(owners)
            or any(_count(i) >= 80 for i in owners)
            or (t < 3 and owners)
            or not isinstance(view["wrong"], list)
        ):
            raise ValueError("Invalid native audit")
        moved.update(owners)
        wrong += len(view["wrong"])
        invalid += _count(
            view["invalid_links"] if linked else view.get("invalid_links", 0)
        )
        if t >= 3:
            duplicates += _count(view["extra_ids"])
    events = _events(row)
    persisted = row.get("native_roundtrip", not linked) is True
    clean = (
        row["passed"] is True
        and row["history_roundtrip"] is True
        and persisted
        and not wrong
        and not invalid
    )
    metrics = {
        "moved_originals": len(moved),
        "primary_originals": len(views[5]["original_moved_owners"]),
        "also_seen_from_side": len(
            set(views[5]["original_moved_owners"]).intersection(
                owner for view in views[6:] for owner in view["original_moved_owners"]
            )
        ),
        "final_originals": len(views[-1]["original_moved_owners"]),
        "also_measured": len(moved.intersection(row.get("measured", ()))),
        "duplicate_id_exposures": duplicates,
        "return_seconds": seconds,
        "wrong_ids": wrong,
        "invalid_links": invalid,
        "suggestions": events.total(),
    }
    return metrics, clean, moved, events


def summarize(control, candidate, *, require_ten=False):
    seeds, runs = set(), []
    sensors = set()
    totals = {"control": Counter(), "candidate": Counter()}
    for left, right in zip(control, candidate, strict=True):
        seed = _count(left["seed"])
        if seed != _count(right["seed"]) or seed in seeds:
            raise ValueError("Expected distinct integer seeds in identical order")
        seeds.add(seed)
        if left.get("link_returns", "native_roundtrip" in left) is not False or (
            right.get("link_returns", "native_roundtrip" in right) is not True
        ):
            raise ValueError("Expected an unlinked control and a linked candidate")
        if ("revisit" in left) != ("revisit" in right):
            raise ValueError("Mismatched revisit mode")
        if "sensor_sha256" in left or "sensor_sha256" in right:
            for field in ("sensor_sha256", "vocabulary_sha256"):
                value = left.get(field)
                if (
                    not isinstance(value, str)
                    or value != right.get(field)
                    or len(value) != 64
                    or any(c not in "0123456789abcdef" for c in value)
                ):
                    raise ValueError("Mismatched sensor or vocabulary")
            sensors.add(left["sensor_sha256"])
        modes = [r.get("replace_before_return", False) for r in (left, right)]
        if (
            type(modes[0]) is not bool
            or modes[0] is not modes[1]
            or len(left["native"]) != len(right["native"])
        ):
            raise ValueError("Mismatched replacement mode or exposure count")
        a, ok_a, old, prior = _metrics(left, linked=False)
        b, ok_b, new, current = _metrics(right, linked=True)
        totals["control"].update(a)
        totals["candidate"].update(b)
        runs.append(
            {
                "seed": seed,
                "passed": ok_a and ok_b and current <= prior,
                "control": a,
                "candidate": b,
                "native_roundtrip": right.get("native_roundtrip") is True,
                "gained_owners": sorted(new - old),
                "lost_owners": sorted(old - new),
                "new_suggestions": sorted((current - prior).elements()),
                "missing_suggestions": sorted((prior - current).elements()),
            }
        )
    if require_ten and sensors and len(sensors) != 10:
        raise ValueError("Expected ten distinct sensor recordings")
    if not runs or (require_ten and len(runs) != 10):
        raise ValueError(
            "Expected ten pairs with --require-ten, otherwise at least one"
        )
    return {
        "passed": all(r["passed"] for r in runs),
        "runs": runs,
        "distinct_sensor_files": len(sensors) if sensors else None,
        **totals,
        **{
            k: sum(len(r[k]) for r in runs)
            for k in ("new_suggestions", "missing_suggestions")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require-ten", action="store_true")
    args = parser.parse_args()
    try:
        result = summarize(
            read(args.control), read(args.candidate), require_ten=args.require_ten
        )
    except (
        KeyError,
        ValueError,
        TypeError,
        OSError,
        AttributeError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
