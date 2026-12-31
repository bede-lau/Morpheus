"""Score secondary survey links after inference, in the evaluator's mesh space.

The first report enrolls regions after any substitutions. changed identifies
slots replaced since the primary reference, not replacements during this survey.
"""

import runpy
from collections import Counter
from numbers import Integral
from pathlib import Path

geometry = runpy.run_path(str(Path(__file__).with_name("grade-preview-geometry.py")))
_EVENTS = (
    "links",
    "new_links",
    "historical_links",
    "primary_collision",
    "false_link",
    "wrong_anchor",
    "unresolved",
    "duplicate_physical",
)


def _observe(report, frame, boxes, pixels):
    if frame["stamp"] != report["stamp"] or pixels.shape != frame["depth"].shape:
        raise ValueError("Mismatched camera observation")
    rows = report["regions"]
    matches = {id(row): i for i, row in geometry["pairs"](boxes, rows).items()}
    observations = []
    for row in rows:
        point = geometry["_xyz"](row.get("position"))
        owner = geometry["_owner"](frame, pixels, point)
        observations.append((row, matches.get(id(row)), owner))
    return observations


def _verdict(source, dest, start, stamp, bounds, primary):
    for row, match, owner in (source, dest):
        if row.get("preview_id") is not None or match in primary or owner in primary:
            return "primary_collision"
    if source[0].get("supplemental_id") is not None:
        return "false_link"
    for row, match, owner in (source, dest):
        if (
            row.get("partial")
            or row.get("identity_disputed")
            or "translation_m" in row
            or row.get("position") is None
        ):
            return "false_link"
        if owner is not None and match is not None and owner != match:
            return "wrong_anchor"
    if any(
        a is not None and b is not None and a != b
        for a, b in zip(source[1:], dest[1:], strict=True)
    ):
        return "false_link"
    for (_, match, owner), t in ((source, start), (dest, stamp)):
        if match is None or owner is None or owner not in bounds[t]:
            return "unresolved"
    return None


def _counts(events, new, historical, changed):
    return {
        **{key: events[key] for key in _EVENTS},
        "verified_new": len(new),
        "historical": len(historical),
        "new_owners": sorted(new),
        "historical_owners": sorted(historical),
        "replacement_owners": sorted(new & changed),
    }


def grade(reports, frames, boxes, bounds, owners, reference_owners, changed=()):
    """Audit links to 1-based enrollment rows using registered rays and boxes.

    Each link receives one verdict. Counts ending in _links and error counts
    sum over views. Owner totals are distinct across the entire survey.
    Primary sightings veto supplemental credit from that observation onward.
    An unlinked original mesh is a possible rediscovery, not a new object.
    """
    changed = set(changed)
    historical_slots = set(reference_owners) - changed
    primary, identities = set(), {}
    per_stamp, totals = [], Counter()
    all_new, all_historical = set(), set()
    enrollment = None
    for report in reports:
        t = report["stamp"]
        if per_stamp and t <= per_stamp[-1]["stamp"]:
            raise ValueError("Expected ordered observation stamps")
        observations = _observe(report, frames[t], boxes[t], owners[t])
        if enrollment is None:
            enrollment, start = observations, t
        # Include the whole current exposure before judging any of its rows.
        # A primary fragment may have a valid ray but no one-to-one box match.
        for row, match, owner in observations:
            if row.get("preview_id") is not None:
                primary.update(i for i in (match, owner) if i is not None and i >= 0)
        links = [
            obs for obs in observations if obs[0].get("supplemental_id") is not None
        ]
        keys = Counter(
            row["supplemental_id"]
            for row, _, _ in links
            if isinstance(row["supplemental_id"], Integral)
            and not isinstance(row["supplemental_id"], bool)
        )
        # A wrong ray aimed at its neighbour is an anchor error, not
        # another physical identity on that neighbour's valid detection.
        physical = Counter(
            owner
            for _, match, owner in links
            if owner is not None and owner >= 0 and match in (owner, None)
        )
        events, new, historical = Counter(links=len(links)), set(), set()
        for dest in links:
            row, _, owner = dest
            key = row["supplemental_id"]
            enrolled = row.get("enrollment_stamp", report.get("enrollment_stamp"))
            if (
                t == start
                or isinstance(key, bool)
                or not isinstance(key, Integral)
                or not 1 <= key <= len(enrollment)
                or isinstance(enrolled, bool)
                or enrolled != start
                or keys[key] != 1
            ):
                events["false_link"] += 1
                continue
            verdict = _verdict(enrollment[key - 1], dest, start, t, bounds, primary)
            if verdict in (None, "unresolved") and (
                physical[owner] > 1 or identities.get(owner, key) != key
            ):
                verdict = "duplicate_physical"
            if verdict:
                events[verdict] += 1
                continue
            identities[owner] = key
            if owner in historical_slots:
                historical.add(owner)
                events["historical_links"] += 1
            else:
                new.add(owner)
                events["new_links"] += 1
        per_stamp.append({"stamp": t, **_counts(events, new, historical, changed)})
        totals.update(events)
        all_new.update(new)
        all_historical.update(historical)
    if not per_stamp:
        raise ValueError("Expected a supplemental enrollment frame")
    return {"per_stamp": per_stamp, **_counts(totals, all_new, all_historical, changed)}
