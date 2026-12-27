"""Disk-versus-box clearance for the scan route planner. All coordinates are metres."""
import math

import pytest
from hypothesis import given, strategies as st

from pipeline.training.scan_planner import clear_segment, plan_path

BOUNDS = [0., 0., 10., 10.]
RADIUS = .5


@given(st.integers(1,8), st.integers(0,16), st.integers(0,16))
def test_segment_clearance_is_symmetric_and_treats_the_disk_as_a_disk(r, dx, dy):
    # Exact binary fractions include tangency without decimal rounding ambiguity.
    radius, gap_x, gap_y = r/8, dx/8, dy/8
    rect = [5., 5., 6., 6.]
    a, b = (2., 5.-gap_y), (5.-gap_x, 5.-gap_y)
    expected = math.hypot(gap_x,gap_y)>radius
    assert clear_segment(a,b,BOUNDS,[rect],radius) is expected
    assert clear_segment(b,a,BOUNDS,[rect],radius) is expected


@given(st.tuples(st.integers(1,9),st.integers(1,9)), st.tuples(st.integers(1,9),st.integers(1,9)))
def test_indexed_checks_match_direct_checks(a,b):
    from pipeline.training.scan_planner import ClearanceMap
    rects=[(x,y,x+.25,y+.5) for x in range(2,10,2) for y in range(2,10,2)]
    index=ClearanceMap(BOUNDS,rects,RADIUS)
    index.build_index()
    assert index.clear(a,b)==clear_segment(b,a,BOUNDS,rects,RADIUS)


def test_wall_detour_goes_around_the_end_of_the_wall():
    path = plan_path((1., 5.), (9., 5.), BOUNDS, [[4., 3.5, 6., 10.]], RADIUS)
    assert path[0] == pytest.approx((1., 5.)) and path[-1] == pytest.approx((9., 5.))
    assert all(clear_segment(a, b, BOUNDS, [[4., 3.5, 6., 10.]], RADIUS) for a, b in zip(path, path[1:]))
    assert any(y < 3. for _, y in path)


def test_blocked_gate_raises_instead_of_cutting_the_corner():
    with pytest.raises(ValueError):
        plan_path((1., 5.), (9., 5.), BOUNDS, [[4., 0., 6., 4.], [4., 4. + 2 * RADIUS, 6., 10.]], RADIUS)
