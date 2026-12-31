"""Paired guard diagnostics use the strict inventory grader in simulation."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import test_inventory_replay as replay
from hypothesis import given
from hypothesis import strategies as st

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/qa-pr57-identity.py"))
compare = api["compare"]


def _row(positive, witnesses=()):
    def pairs(slots):
        return [[i, i + 1] for i in sorted(slots)]

    return {
        "seed": 9,
        "base_seed": 9,
        "profile": "synthetic",
        "mesh_count": 100,
        "sensor_sha256": "a" * 64,
        "catalog_sha256": "b" * 64,
        "changed": list(range(12)),
        "enrolled_pairs": pairs([0, *positive]),
        "initial_pairs": pairs(positive),
        "primary_pairs": pairs(positive),
        "persistent_pairs": pairs(positive),
        "witness_pairs": pairs(witnesses),
        "initial": len(positive),
        "primary": len(positive),
        "persistent": len(positive),
        "moved": sum(i < 80 for i in positive),
        "stationary": sum(i >= 80 for i in positive),
        "measured_retained": len(witnesses),
        "identity_error_ids": [],
        "unverified_measurement_ids": [],
        "follow_ups": 3,
        "donor_reuse": 0,
        "reuse_by_exposure": [0] * 4,
    }


def test_reuse_removed_positive_lost_and_witness_lost_are_distinct():
    parent = _row([78, 80, 81], [78, 80])
    guard = _row([79, 80, 81], [79, 81])
    parent.update(
        identity_error_ids=[40], donor_reuse=2, reuse_by_exposure=[0, 2, 0, 0]
    )
    guard.update(unverified_measurement_ids=[81])
    delta = compare(parent, guard)
    assert delta["enrolled"]["eligible"] == 320
    assert delta["initial"]["eligible"] == delta["primary"]["eligible"] == 308
    assert delta["persistent"]["guard_unmatched"] == 305
    assert delta["moved"]["eligible"] == 68
    assert delta["stationary"]["eligible"] == 240
    assert delta["persistent"]["lost"] == [[78, 79]]
    assert delta["persistent"]["gained"] == [[79, 80]]
    assert delta["witness"]["lost"] == [[78, 79], [80, 81]]
    assert delta["witness"]["lost_on_retained"] == [[80, 81]]
    assert delta["witness"]["gained_on_retained"] == [[81, 82]]
    assert delta["identity_error_ids"]["removed"] == [40]
    assert delta["unverified_measurement_ids"]["added"] == [81]
    assert delta["donor_reuse"]["parent"] == [0, 2, 0, 0]


def test_same_slot_with_a_new_id_is_a_loss_and_a_gain():
    parent, guard = _row([14]), _row([14])
    for name in ("enrolled", "initial", "primary", "persistent"):
        guard[name + "_pairs"][-1][1] = 99
    delta = compare(parent, guard)["persistent"]
    assert delta["lost"] == [[14, 15]] and delta["gained"] == [[14, 99]]


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 10),
        ("sensor_sha256", "x" * 64),
        ("changed", list(range(1, 13))),
        ("persistent", 0),
        ("measured_retained", 0),
        ("moved", 0),
        ("persistent_pairs", [[50, 21]]),
        ("witness_pairs", [[20, 99]]),
        ("initial_pairs", [[20, 21], [21, 21]]),
        ("identity_error_ids", [21]),
        ("donor_reuse", 1),
        ("reuse_by_exposure", [0]),
    ],
)
def test_invalid_pairing_or_inconsistent_counts_fail_closed(field, value):
    row = _row([20], [20])
    with pytest.raises(ValueError):
        compare(row, {**row, field: value})


@given(st.sets(st.integers(12, 319)), st.sets(st.integers(12, 319)))
def test_transitions_preserve_denominators(before, after):
    delta = compare(_row(before), _row(after))
    for name in ("persistent", "moved", "stationary", "witness"):
        group = delta[name]
        assert group["parent"] == group["retained"] + len(group["lost"])
        assert group["guard"] == group["retained"] + len(group["gained"])
        for side in ("parent", "guard"):
            assert group[side] + group[side + "_unmatched"] == group["eligible"]
    assert len(delta["persistent"]["lost"]) == len(before - after)


@pytest.mark.parametrize("conflict", [False, True])
def test_capture_keeps_the_benchmark_witness_gate(monkeypatch, tmp_path, conflict):
    env = replay.env
    grade = env["grade"]
    monkeypatch.setitem(
        env["bench"]["survey"]["sub"],
        "make_scene",
        lambda *_: ("before", "after", set(range(1, 13))),
    )
    monkeypatch.setitem(env["control"], "fixtures", lambda *_: (None, "donor"))

    class Preview(replay.api["PersistentPreview"]):
        def __call__(self, sequence, frame):
            report = super().__call__(sequence, frame)
            if conflict and frame["stamp"] == 6:
                # Anonymous competitor at the original measurement stamp.
                (region,) = report["regions"]
                report["regions"].append(
                    dict(region, preview_id=None, box=[0, 0, 2, 3])
                )
            return report

    monkeypatch.setitem(env, "PersistentPreview", Preview)
    monkeypatch.setitem(env["scene"], "render", replay._render)
    row = api["run"](
        replay.api, None, [], np.eye(3), 9, tmp_path, follow_requests=True, recall=True
    )
    assert env["grade"] is grade
    assert row["persistent_pairs"] == [[0, 1]]
    assert row["witness_pairs"] == ([] if conflict else [[0, 1]])
    assert row["unverified_measurement_ids"] == ([1] if conflict else [])
    assert row["passed"] is not conflict
