"""A previously lost object needs geometric evidence for a long move in clutter."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.room_memory import RoomMemory
from pipeline.training.room_supports import SupportMemory

ABSENT = ("missing", "occluded", "offscreen", "unconfirmed")
ORIGIN = (0.0, 0.0, 0.0)


def _records(count, status):
    records = {i: {"id": i, "status": "visible"} for i in range(1, count + 1)}
    records[7]["position"] = ORIGIN
    if status is None:
        del records[7]["status"]
    else:
        records[7]["status"] = status
    return records


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("proof", ["none", "shape", "registered"])
def test_distant_visible_copy_needs_new_evidence_after_restart(resumed, proof):
    row = {"position": (0.46, 0.0, 0.0)}
    memory = SupportMemory([row], relocate=True)
    if proof == "registered":
        memory.registered.add((0, 7))
    if proof == "shape":
        memory.relocation.links.add((0, 7))
    decisions = memory.disputed_assignments(
        {0: 7}, _records(320, "visible"), resumed=resumed
    )
    veto = resumed and proof == "none"
    assert decisions == ({0: 7} if veto else {})
    assert row.get("identity_disputed", False) is veto


@pytest.mark.parametrize("status", ABSENT)
@pytest.mark.parametrize(
    "count,position,dispute",
    [
        (95, (1.0, 0, 0), False),
        (96, (0.10, 0, 0), False),
        (96, (math.nextafter(0.10, math.inf), 0, 0), True),
        (300, (0.08, -0.08, 0), True),
        (300, (0, 0, -0.2), True),
    ],
)
def test_density_and_metric_boundaries(status, count, position, dispute):
    row = {"position": position}
    memory = SupportMemory([row], relocate=True)
    result = memory.disputed_assignments({0: 7}, _records(count, status))
    assert result == ({0: 7} if dispute else {})
    assert row.get("identity_disputed", False) is dispute


@settings(max_examples=60)
@given(
    count=st.integers(96, 512),
    status=st.sampled_from((*ABSENT, "visible", None)),
    relocate=st.booleans(),
    confirmed=st.booleans(),
    axis=st.integers(0, 2),
    distance=st.floats(0.101, 5.0),
)
def test_only_exact_corroborated_pair_exempts_dense_return(
    count, status, relocate, confirmed, axis, distance
):
    position = np.zeros(3)
    position[axis] = distance
    rows = [{"position": position}, {"position": -position}]
    memory = SupportMemory(rows, relocate=relocate)
    records = _records(count, status)
    records[8]["position"] = ORIGIN
    if relocate:
        memory.relocation.links.update({(1, 7), (0, 8)})
        if confirmed:
            memory.relocation.links.add((0, 7))
    result = memory.disputed_assignments({0: 7, 1: 8}, records)
    dispute = relocate and not confirmed and status in ABSENT
    assert result == ({0: 7} if dispute else {})
    assert rows[0].get("identity_disputed", False) is dispute
    assert not rows[1].get("identity_disputed")


@pytest.mark.parametrize("unknown", ["prior", "current", "both"])
def test_missing_registration_does_not_prove_displacement(unknown):
    row = {"position": (1, 0, 0) if unknown == "prior" else None}
    records = _records(100, "occluded")
    if unknown != "current":
        records[7]["position"] = None
    assert not SupportMemory([row], relocate=True).disputed_assignments({0: 7}, records)
    assert not row.get("identity_disputed")


@pytest.mark.parametrize("veto", ["gap", "scale", "height", "conflict"])
def test_corroboration_never_erases_existing_veto(veto):
    row = {"position": (0.2, 0, 0)}
    memory = SupportMemory([row], relocate=True, check_height=True)
    memory.relocation.links.add((0, 7))
    if veto == "gap":
        row["surface_gap"] = (0, -0.01, 0.05, 0.15, 0.21)
    elif veto == "scale":
        row["profile"] = np.array([0.05, 0.05, 0.05, 1.0])
        memory.relocation.prior[7] = np.array([0.04, 0.04, 0.04, 1.0])
    elif veto == "height":
        row["top_heights"] = (0.05, 0.06)
        memory.relocation.heights[7] = (0.04, 0.05)
    else:
        memory.conflicts[0] = 9
    result = memory.disputed_assignments({0: 7}, _records(96, "missing"))
    assert result == {0: 9 if veto == "conflict" else 7}
    assert row["identity_disputed"]


@pytest.mark.parametrize("count", [95, 96])
def test_perfect_visual_match_after_gap_cannot_move_or_duplicate_memory(count):
    initial = [
        {"feature": feature, "position": (i, 0, 0)}
        for i, feature in enumerate(np.eye(count, dtype=np.float32))
    ]
    with RoomMemory(":memory:", "dense") as db:
        key = db.update(initial, stamp=0)[0]
        db.update([], stamp=1, occluded_ids=[key])
        row = {**initial[0], "position": (0.2, 0, 0)}
        supports = SupportMemory([row], relocate=True)
        answer = db.update([row], stamp=2, supports=supports)
        snapshot = db.snapshot()
    assert len(snapshot) == count
    assert snapshot[0]["id"] == key
    if count == 96:
        assert answer == [None] and row["identity_disputed"]
        assert snapshot[0]["position"] == ORIGIN
        assert snapshot[0]["last_seen"] == 0
    else:
        assert answer == [key] and not row.get("identity_disputed")
        assert snapshot[0]["position"] == row["position"]
        assert snapshot[0]["last_seen"] == 2
