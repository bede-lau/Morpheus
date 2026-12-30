"""Paired diagnostics for benchmark-preview-inventory.py, after inference only.

A positive is a verified (original slot, preview ID), never just a count.
An unmatched slot can mean occlusion, conflict or abstention. A witness is
a retained pair with a measurement credited by the benchmark's source check.
"""

SLOTS = 320
MOVING = 80
REPLACED = 12


def _pairs(items):
    return [list(pair) for pair in sorted(items)]


def run(benchmark, *args, **kwargs):
    """Keep evidence discarded by run(), using a private serial benchmark instance."""
    execute = benchmark["run"]
    namespace = execute.__globals__
    grade = namespace["grade"]
    evidence = {}
    measured = set()

    def capture(samples, observations, changed):
        result, wrong, verified = grade(samples, observations, changed)
        if len(samples[0][1]) != SLOTS or result["eligible"] != SLOTS - len(changed):
            raise ValueError("Unexpected preview layout")
        evidence.update(
            changed=sorted(changed),
            enrolled_pairs=_pairs(verified[0].items()),
            initial_pairs=_pairs(
                (i, k) for i, k in verified[0].items() if i not in changed
            ),
            primary_pairs=_pairs(
                (i, k) for i, k in verified[5].items() if i not in changed
            ),
            persistent_pairs=result["pairs"],
        )
        # published() already checked these against current inventory records.
        for detection in observations[-1]["detections"]:
            if any(
                detection.get(k) is not None
                for k in ("observed_surface", "remembered_surface")
            ):
                measured.add(detection["id"])
        return result, wrong, verified

    namespace["grade"] = capture
    try:
        row = execute(*args, **kwargs)
    finally:
        namespace["grade"] = grade

    # Only the original grader determines whether a measurement is creditable.
    measured.difference_update(
        row["identity_error_ids"], row["unverified_measurement_ids"]
    )
    evidence["witness_pairs"] = [
        pair for pair in evidence["persistent_pairs"] if pair[1] in measured
    ]
    row.update(evidence)
    _checked(row)
    return row


def _checked(row):
    """Fail closed if any recovered set disagrees with the published totals."""
    changed = set(row["changed"])
    if (
        len(changed) != REPLACED
        or len(row["changed"]) != REPLACED
        or any(type(i) is not int or not 0 <= i < MOVING for i in changed)
    ):
        raise ValueError("Expected 12 distinct substitutions in the moving group")

    groups = {}
    for name in ("enrolled", "initial", "primary", "persistent", "witness"):
        pairs = row[name + "_pairs"]
        if (
            any(
                type(i) is not int or not 0 <= i < SLOTS or type(k) is not int or k <= 0
                for i, k in pairs
            )
            or len({i for i, _ in pairs}) != len(pairs)
            or len({k for _, k in pairs}) != len(pairs)
        ):
            raise ValueError(f"Invalid {name} pairs")
        groups[name] = set(map(tuple, pairs))

    persistent = groups["persistent"]
    groups["moved"] = {(i, k) for i, k in persistent if i < MOVING}
    groups["stationary"] = persistent - groups["moved"]
    errors = set(row["identity_error_ids"]) | set(row["unverified_measurement_ids"])
    if (
        groups["initial"] != {(i, k) for i, k in groups["enrolled"] if i not in changed}
        or any(i in changed for i, _ in groups["primary"])
        or not persistent <= groups["initial"] & groups["primary"]
        or not groups["witness"] <= persistent
        or any(k in errors for _, k in groups["witness"])
    ):
        raise ValueError("Inconsistent owner evidence")
    for name, pairs in groups.items():
        if name == "enrolled":
            continue
        count = row["measured_retained" if name == "witness" else name]
        if len(pairs) != count:
            raise ValueError(f"Evidence disagrees with {name} total")
    reuse = row["reuse_by_exposure"]
    if (
        len(reuse) != 1 + row["follow_ups"]
        or not 1 <= len(reuse) <= 4
        or any(type(n) is not int or n < 0 for n in reuse)
        or sum(reuse) != row["donor_reuse"]
    ):
        raise ValueError("Inconsistent replacement exposures")
    return groups


def compare(parent, guard):
    """Compare the same scene across versions without collapsing losses into gains."""
    for field in (
        "base_seed",
        "seed",
        "profile",
        "sensor_sha256",
        "catalog_sha256",
        "mesh_count",
        "changed",
    ):
        if parent[field] != guard[field]:
            raise ValueError(f"Unpaired {field}")
    before, after = _checked(parent), _checked(guard)
    sizes = {
        "enrolled": SLOTS,
        "moved": MOVING - REPLACED,
        "stationary": SLOTS - MOVING,
    }
    output = {}
    for name, a in before.items():
        b = after[name]
        eligible = sizes.get(name, SLOTS - REPLACED)
        output[name] = {
            "eligible": eligible,
            "parent": len(a),
            "guard": len(b),
            "parent_unmatched": eligible - len(a),
            "guard_unmatched": eligible - len(b),
            "retained": len(a & b),
            "lost": _pairs(a - b),
            "gained": _pairs(b - a),
        }
    # Separate vanished measurements from measurements lost with their identity.
    shared = before["persistent"] & after["persistent"]
    output["witness"].update(
        lost_on_retained=_pairs(shared & (before["witness"] - after["witness"])),
        gained_on_retained=_pairs(shared & (after["witness"] - before["witness"])),
    )
    for field in ("identity_error_ids", "unverified_measurement_ids"):
        old, new = set(parent[field]), set(guard[field])
        output[field] = {
            "parent": sorted(old),
            "guard": sorted(new),
            "removed": sorted(old - new),
            "added": sorted(new - old),
        }
    output["donor_reuse"] = {
        "parent": parent["reuse_by_exposure"],
        "guard": guard["reuse_by_exposure"],
    }
    return output
