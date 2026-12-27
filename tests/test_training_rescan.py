"""Route clearance must survive all translations allowed by the scan contract."""
import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.partial_scan import GRID, collision_checker
from pipeline.training.rescan import RegistrationConflict
from pipeline.training.rescan_uncertainty import add_view, experiment, shift


@given(st.lists(st.integers(0, 2), min_size=49, max_size=49),
       st.lists(st.tuples(st.integers(-1, 1), st.integers(-1, 1),
                          st.integers(0, 6)), min_size=1, max_size=5))
def test_partial_views_never_certify_wrong_labels(cells, views):
    truth = np.array(cells).reshape(7, 7)
    route = np.ones_like(truth, dtype=bool)
    free = blocked = ~route
    for dy, dx, hole in views:
        visible = route.copy()
        visible[:, hole] = False
        before = free | blocked
        free, blocked = add_view(free, blocked, route,
                                 shift(visible & (truth == 1), dy, dx),
                                 shift(visible & (truth == 2), dy, dx), 1)
        assert not (free & (truth != 1)).any()
        assert not (blocked & (truth != 2)).any()
        assert np.all(~before | free | blocked)


@pytest.mark.parametrize("direction", [-1, 1])
def test_one_cell_drift_hides_a_real_mujoco_contact(direction):
    xs = np.arange(-10, 11) * .05
    ys = np.arange(-25, 11) * .05
    x, y = np.meshgrid(xs, ys)
    obstacle = (x == direction * .25) & (y == 0)
    route = (abs(x) <= .276) & (y >= -1.186) & (y <= .276)
    assert collision_checker(obstacle, xs, ys)(0., 0.)
    shifted = shift(obstacle, 0, direction)
    seen_free = shift(~obstacle, 0, direction)
    empty = np.zeros_like(route)
    naive, _ = add_view(empty, empty, route, seen_free, shifted, 0)
    robust, _ = add_view(empty, empty, route, seen_free, shifted, 1)
    assert naive[route].all() and not robust[route].all()


def test_later_view_cannot_override_an_earlier_measurement():
    full = np.ones((5, 5), dtype=bool)
    with pytest.raises(RegistrationConflict):
        add_view(full, ~full, full, ~full, full, 1)
    with pytest.raises(ValueError):
        add_view(~full, ~full, full, full, full, 1)
    for invalid in [-1, .5, True, 5]:
        with pytest.raises(ValueError):
            add_view(~full, ~full, full, full, ~full, invalid)


@pytest.mark.skipif(not GRID.exists(), reason="Prepare the kitchen grid")
def test_incomplete_registered_scans_against_kitchen_contacts():
    rows = experiment(seed=44)
    totals = {mode: sum(r["accepted"] for r in rows if r["mode"] == mode)
              for mode in ("one_view", "repeated", "persistent_gap")}
    assert totals["persistent_gap"] == 34
    assert totals["persistent_gap"] <= totals["one_view"] < totals["repeated"]
    assert sum(r["collisions"] for r in rows if r["mode"] == "ignore_drift") > 0
    assert 34 < totals["repeated"] <= 100
    assert all(not r["collisions"] and not r["conflicts"]
               for r in rows if r["mode"] != "ignore_drift")
