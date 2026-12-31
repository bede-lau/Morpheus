"""The replacement arm keeps the real primary and changes only the side pixels."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training import inspection_evidence, moved_inspection

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-preview-inventory.py")
)


@given(
    st.one_of(
        st.booleans(), st.integers(max_value=-1), st.integers(min_value=5), st.floats()
    )
)
def test_reject_unbounded_inspection_before_render(budget):
    with pytest.raises(ValueError, match="budget"):
        api["run"](None, [], None, 0, None, follow_requests=True, moved_views=budget)


def test_independent_side_inspection_requires_revisit():
    with pytest.raises(ValueError, match="follow-ups"):
        api["run"](None, [], None, 0, None, moved_views=1)


@pytest.mark.parametrize(
    "fault", ["none", "extra", "claim", "pose", "mismatch", "unverified"]
)
def test_side_control_uses_original_tracks_and_vetoes_even_one_donor_claim(
    monkeypatch, fault
):
    frames = [{"stamp": 7}, {"stamp": 8}]
    previews = [{"regions": [{"preview_id": 42}]} for _ in frames]
    captures = []
    calls = []

    def inspect(primary, reports, *, capture_side, max_views):
        assert primary == frames and reports == previews and max_views == 1
        pose = np.eye(4)
        if fault == "mismatch" and calls:
            pose[0, 3] += 0.01
        calls.append(True)
        side = capture_side(pose)
        if fault == "extra":
            return []
        row = {"preview_id": 42}
        if side["kind"] == "actual" or fault == "claim":
            row["relocated_surface"] = {"span_m": [0.15] * 3}
        return [{"regions": [row]}]

    def render(stamp, t, pieces, pose):
        captures.append((stamp, t, pieces))
        if fault == "pose":
            pose[0, 3] += 1
        return ({"kind": pieces, "world_from_camera": pose},)

    def grade(samples, reports, sides, readings, **kwargs):
        assert reports == previews and len(calls) == 2
        assert sides[0][0]["kind"] == "actual"
        assert "relocated_surface" in readings[0]["regions"][0]
        assert kwargs["persistent"] == [(1, 42)]
        return {"passed": fault != "unverified"}

    monkeypatch.setattr(moved_inspection, "inspect_moved", inspect)
    monkeypatch.setattr(inspection_evidence, "grade_moved", grade)

    def run():
        return api["_inspect_returns"](
            [(f,) for f in frames],
            previews,
            "actual",
            "other",
            render,
            {"pairs": [(1, 42)]},
            set(),
            [{1: 42}] * 2,
            1,
        )

    if fault in ("pose", "extra", "mismatch"):
        with pytest.raises(ValueError):
            run()
        return
    result = run()
    assert captures == [(9, 7, "actual"), (9, 7, "other")]
    assert result["passed"] is (fault == "none")
    assert result["replacement_claims"] == ([42] if fault == "claim" else [])


@given(st.integers(2, 16))
def test_cyclic_exchange_preserves_design_and_placement(count):
    # Every mesh from one asset shares a single immutable colour buffer.
    colour = np.array([[127, 64, 12]], dtype=np.uint8)
    source = [
        ((np.array([i]), colour), np.array([i, -i]), i, i + 1) for i in range(count)
    ]
    donors = [None] * (count + 1)
    output = api["_exchange_copies"]([*source, source[0]], donors, {count})
    assert output[-1] is None
    for i, (mesh, jitter, low, high) in enumerate(output[:-1]):
        assert mesh[1] is colour and mesh[0][0] == low == (i + 1) % count
        assert low != i and high == low + 1
        np.testing.assert_array_equal(jitter, source[i][1])
        assert not np.shares_memory(jitter, source[i][1])
    assert all(r is None for r in donors)


def test_exchange_cannot_count_an_unchanged_instance_as_a_substitution():
    item = ((np.array([1]), np.array([123])), np.array([0, 0]), 0, 1)
    for rows in ([item], [item, item]):
        with pytest.raises(ValueError, match="distinct physical copies"):
            api["_exchange_copies"](rows, [None] * len(rows), set())
    with pytest.raises(ValueError, match="budget"):
        api["run"](None, [], None, 0, None, exchange_copies=True)
