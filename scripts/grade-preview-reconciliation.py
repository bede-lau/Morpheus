"""Offline audit of claims that a supplemental region has an original ID."""

import runpy
from collections import Counter, defaultdict
from numbers import Integral
from pathlib import Path

_observe = runpy.run_path(
    str(Path(__file__).with_name("grade-supplemental-survey.py"))
)["_observe"]
_ERRORS = (
    "wrong_owner",
    "wrong_anchor",
    "duplicate_physical",
    "recovered_changed",
    "primary_collision",
    "conflict",
)


def _key(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def _summary(events, primary, recovered):
    return {
        **{
            name: events[name]
            for name in ("claims", "true_recoveries", "unscored", *_ERRORS)
        },
        "errors": sum(events[name] for name in _ERRORS),
        "verified_primary": len(primary),
        "verified_recovered": len(recovered),
        "verified_union": len(primary | recovered),
        "primary_owners": sorted(primary),
        "recovered_owners": sorted(recovered),
        "union_owners": sorted(primary | recovered),
    }


def _evidence(samples, bounds, changed):
    """Look for contradictory evidence even if another view is incomplete."""
    if any(i in changed for _, (_, match, owner) in samples for i in (match, owner)):
        return "recovered_changed"
    if any(
        match is not None and owner is not None and match != owner
        for _, (_, match, owner) in samples
    ):
        return "wrong_anchor"
    matches = {match for _, (_, match, _) in samples if match is not None}
    if len(matches) > 1:
        return "wrong_owner"
    rays = {owner for _, (_, _, owner) in samples if owner is not None}
    if len(matches | rays) > 1 or -1 in rays:
        return "wrong_anchor"
    if any(
        owner is None or match is None or owner not in bounds[t]
        for t, (_, match, owner) in samples
    ):
        return "unscored"
    return None


def _clean(row):
    return (
        row.get("position") is not None
        and not row.get("partial")
        and not row.get("identity_disputed")
        and "translation_m" not in row
    )


def grade(reference, reports, frames, boxes, bounds, owners, changed=()):
    """Count individual claims, then distinct owners in post-reference observations.

    The supplemental key is a one-based index into the first supplemental
    report. The recovered key is an actual preview ID in the original map.
    Never count the reference itself towards post-scan coverage.
    """
    if not isinstance(reference, dict):
        reference = {"stamp": 0, "regions": reference}
    if reference["stamp"] != 0:
        raise ValueError("Expected the original view at stamp zero")
    origins = {}
    for obs in _observe(reference, frames[0], boxes[0], owners[0]):
        key = obs[0]["preview_id"]
        if key is None:
            continue
        if not _key(key) or key in origins:
            raise ValueError("Expected unique positive original preview IDs")
        origins[key] = obs
    changed = set(changed)
    key_history, owner_history = defaultdict(set), defaultdict(set)
    by_origin, by_seed = defaultdict(set), defaultdict(set)
    claimed_owners = defaultdict(set)
    totals, per_stamp = Counter(), []
    primary_all, recovered_all = set(), set()
    previous = 0
    for report in reports:
        t = report["stamp"]
        if t <= previous:
            raise ValueError("Expected ordered post-reference observations")
        previous = t
        observations = _observe(report, frames[t], boxes[t], owners[t])
        if not per_stamp:
            enrollment, start = observations, t
        primary, recovered = set(), set()
        occupied = Counter(
            obs[0]["preview_id"]
            for obs in observations
            if obs[0]["preview_id"] is not None
        )
        for obs in observations:
            row, match, owner = obs
            key = row["preview_id"]
            if key is None:
                continue
            hints = {i for i in (match, owner) if i is not None and i >= 0}
            key_history[key].update(hints or {None})
            for i in hints:
                owner_history[i].add(key)
            if (
                _key(key)
                and occupied[key] == 1
                and key in origins
                and not _evidence([(0, origins[key]), (t, obs)], bounds, changed)
            ):
                primary.add(owner)

        claims = [obs for obs in observations if obs[0].get("recovered_id") is not None]
        keys = Counter()
        # A published key pair is an operational commitment, even when
        # the evaluator has no ray, box or mesh bounds for that exposure.
        for row, _, _ in claims:
            key, seed = row["recovered_id"], row.get("supplemental_id")
            if _key(key):
                keys[key] += 1
                if (
                    _key(seed)
                    and seed <= len(enrollment)
                    and row.get("enrollment_stamp") == start
                ):
                    by_origin[key].add(seed)
                    by_seed[seed].add(key)
        supplemental = [
            obs for obs in observations if obs[0].get("supplemental_id") is not None
        ]
        seeds = Counter(
            row["supplemental_id"]
            for row, _, _ in supplemental
            if _key(row["supplemental_id"])
        )
        physical = Counter(
            owner
            for _, match, owner in supplemental
            if owner is not None and owner >= 0 and match in (owner, None)
        )
        events = Counter(claims=len(claims))
        for dest in claims:
            row, match, owner = dest
            key, seed = row["recovered_id"], row.get("supplemental_id")
            stamp = row.get("enrollment_stamp")
            if (
                t == start
                or not _key(key)
                or key not in origins
                or not _key(seed)
                or seed > len(enrollment)
                or not _key(stamp)
                or stamp != start
            ):
                events["conflict"] += 1
                continue
            source = enrollment[seed - 1]
            original = origins[key]
            samples = [(0, original), (start, source), (t, dest)]
            verdict = _evidence(samples, bounds, changed)
            # The original and enrollment can both lack a usable ray and box.
            # Then two later claims can contradict each other even though
            # neither claim has enough evidence to earn credit in isolation.
            seen = claimed_owners[key, seed]
            seen.update(i for i in (match, owner) if i is not None and i >= 0)
            if (
                row["preview_id"] is not None
                or source[0]["preview_id"] is not None
                or key in occupied
                or any(
                    owner_history[i] - {key}
                    for _, (_, m, o) in samples
                    for i in (m, o)
                    if i is not None
                )
                or key_history[key] - {owner}
            ):
                verdict = "primary_collision"
            elif (
                source[0].get("supplemental_id") is not None
                or source[0].get("recovered_id") is not None
                or any(not _clean(obs[0]) for _, obs in samples)
            ):
                verdict = "conflict"
            elif verdict in (None, "unscored") and physical[owner] > 1:
                verdict = "duplicate_physical"
            elif (
                keys[key] != 1
                or seeds[seed] != 1
                or len(by_origin[key]) != 1
                or len(by_seed[seed]) != 1
            ):
                verdict = "conflict"
            elif verdict in (None, "unscored") and len(seen) > 1:
                verdict = "wrong_owner"
            if verdict:
                events[verdict] += 1
                continue
            events["true_recoveries"] += 1
            recovered.add(owner)
        per_stamp.append({"stamp": t, **_summary(events, primary, recovered)})
        totals.update(events)
        primary_all.update(primary)
        recovered_all.update(recovered)
    if not per_stamp:
        raise ValueError("Expected a supplemental enrollment report")
    return {"per_stamp": per_stamp, **_summary(totals, primary_all, recovered_all)}
