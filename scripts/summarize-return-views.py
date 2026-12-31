"""Pair linked revisits with post-link substitutions at the same offset. Counts are
per seed, never pooled by owner number. No advisory is graded as a true name.
"""

import argparse
import json
import math
import runpy
from collections import Counter
from pathlib import Path

mapper = runpy.run_path(str(Path(__file__).with_name("summarize-mapper-return.py")))
read, count = mapper["read"], mapper["_count"]


def _ids(values, *, owners=False):
    if (
        not isinstance(values, list)
        or len(set(values)) != len(values)
        or any(count(i) >= 80 if owners else count(i) == 0 for i in values)
    ):
        raise ValueError("Expected distinct valid owner slots or native IDs")
    return set(values)


def _check(row, negative):
    if (
        row["link_returns"] is not True
        or row.get("replace_before_return", False) is not False
        or row.get("replace_on_revisit", False) is not negative
    ):
        raise ValueError("Expected linked positive then replace-on-revisit")
    metrics, clean, moved, events = mapper["_metrics"](row, linked=True)
    views, visit = row["native"], row["revisit"]
    if count(visit["stamp"]) != len(views) or not isinstance(
        visit["suggestions"], list
    ):
        raise ValueError("Invalid revisit exposure")
    primary = _ids(visit["primary_moved_owners"], owners=True)
    returned = _ids(visit["original_moved_owners"], owners=True)
    retained = _ids(visit["reacquired_owners"], owners=True)
    if (
        not primary <= set(views[5]["original_moved_owners"])
        or not retained <= primary & returned
        or len(retained) != count(visit["reacquired"])
        or count(visit["false_reuse"]) != len(_ids(visit["false_reuse_ids"]))
    ):
        raise ValueError("Inconsistent revisit evidence")
    errors = (
        sum(count(v) for v in row["preview_faults"].values())
        + sum(
            count(row["history_audit"][k])
            for k in ("wrong", "wrong_measurements", "missing", "replacements")
        )
        + sum(
            count(v["errors"]) + count(v["side_identity_errors"])
            for v in [row["preview"], *row["extra"]]
        )
    )
    ok = (
        clean
        and visit["passed"] is True
        and not (errors or visit["wrong"] or visit["false_reuse"])
    )
    return ok, metrics, moved, events, primary, returned, retained


def _pair(left, right):
    for key in ("sensor_sha256", "vocabulary_sha256"):
        value = left[key]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
            or value != right[key]
        ):
            raise ValueError("Mismatched camera or vocabulary")
    ok, metrics, moved, events, primary, returned, retained = _check(left, False)
    safe, other_metrics, other, other_events, before, replaced, _ = _check(right, True)
    views = left["native"]
    close = count(left["close_exposures"])
    if (
        close != right["close_exposures"]
        or close > len(views) - 7
        or primary != before
        or moved != other
        or events != other_events
    ):
        raise ValueError("Mismatched pre-visit sequence")
    for t, (a, b) in enumerate(zip(views, right["native"], strict=True)):
        if any(
            a[k] != b[k]
            for k in ("registered_ids", "registered_owners", "original_moved_owners")
        ):
            raise ValueError("Mismatched pre-visit links")
        if t != 5 and (a["registered_ids"] or a["registered_owners"]):
            raise ValueError("Unexpected link outside final primary")
    frame = views[5]
    ids = _ids(frame["registered_ids"])
    linked = _ids(frame["registered_owners"], owners=True)
    links = dict(zip(frame["registered_ids"], frame["registered_owners"], strict=True))
    visit, donor = left["revisit"], right["revisit"]
    visible = _ids(donor["linked_visible_ids"])
    exposed = _ids(donor["linked_visible_owners"], owners=True)
    reused = _ids(donor["linked_reuse_ids"])
    if (
        donor["challenged"] != 68
        or not linked <= primary
        or not visible <= ids
        or count(donor["linked_visible"]) != len(visible)
        or exposed != {links[k] for k in visible}
        or reused != ids.intersection(donor["false_reuse_ids"])
    ):
        raise ValueError("Inconsistent donor exposure or linked identity")
    # A closer primary opens the optional final sequence and is not a side.
    side = {
        owner
        for t, view in enumerate(views)
        if t >= 6 and t != len(views) - close
        for owner in view["original_moved_owners"]
    }
    suggestions = events.total() + len(visit["suggestions"]) + len(donor["suggestions"])
    return {
        "passed": bool(
            ok
            and safe
            and not replaced
            and not count(donor["preview_reuse"])
            and not suggestions
        ),
        "moved_originals": len(moved),
        "primary_originals": metrics["primary_originals"],
        "linked": len(linked),
        "linked_seen_from_side": len(linked & side),
        "primary_seen_from_side": len(primary & side),
        "revisit_eligible": len(primary),
        "revisit_originals": len(returned),
        "reacquired": len(retained),
        "linked_reacquired": len(linked & retained),
        "linked_visible": len(exposed),
        "linked_reacquired_and_exposed": len(linked & retained & exposed),
        "wrong_ids": metrics["wrong_ids"] + other_metrics["wrong_ids"],
        "invalid_links": metrics["invalid_links"] + other_metrics["invalid_links"],
        "false_reuse": visit["false_reuse"] + donor["false_reuse"],
        "linked_reuse": len(reused),
        "preview_reuse": donor["preview_reuse"],
        "suggestions": suggestions,
    }


def summarize(positive, replacement, *, require_ten=False):
    runs, totals, sensors, seeds = [], Counter(), set(), set()
    offset = None
    for left, right in zip(positive, replacement, strict=True):
        for row in (left, right):
            # Original same-pose records predate the two offset fields.
            value = row.get("revisit_offset_mm", 0)
            nested = row["revisit"].get("offset_mm", 0)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or type(nested) not in (int, float)
                or nested != value
                or (offset is not None and offset != value)
            ):
                raise ValueError("Mismatched or invalid revisit offset")
            offset = value
        seed = count(left["seed"])
        if seed != count(right["seed"]) or seed in seeds:
            raise ValueError("Expected matching, distinct seeds in sensor order")
        seeds.add(seed)
        metrics = _pair(left, right)
        sensors.add(left["sensor_sha256"])
        runs.append({"seed": seed, "sensor_sha256": left["sensor_sha256"], **metrics})
        totals.update({k: v for k, v in metrics.items() if k != "passed"})
    if not runs or (require_ten and (len(runs) != 10 or len(sensors) != 10)):
        raise ValueError(
            "Expected ten distinct cameras with --require-ten, otherwise at least one pair"
        )
    return {
        "passed": bool(
            totals["linked_visible"]
            and totals["linked_reacquired"]
            and all(r["passed"] for r in runs)
        ),
        "distinct_sensor_files": len(sensors),
        "runs_with_links": sum(r["linked"] > 0 for r in runs),
        "runs_with_exposure": sum(r["linked_visible"] > 0 for r in runs),
        "runs_with_recovery": sum(r["linked_reacquired"] > 0 for r in runs),
        "runs_with_reacquired_and_exposed": sum(
            r["linked_reacquired_and_exposed"] > 0 for r in runs
        ),
        "revisit_offset_mm": offset,
        "runs": runs,
        **totals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positive", type=Path)
    parser.add_argument("replacement", type=Path)
    parser.add_argument("--require-ten", action="store_true")
    args = parser.parse_args()
    try:
        report = summarize(
            read(args.positive), read(args.replacement), require_ten=args.require_ten
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OSError,
        OverflowError,
    ) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if report["passed"] else 1)
