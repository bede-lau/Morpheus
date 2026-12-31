"""The projection shortcut must preserve full-sort split and veto boundaries."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.room_inventory import _View
from pipeline.training.room_relocation import separate


def _scene(mask, focal):
    h, w = mask.shape
    k = np.diag([focal, focal, 1.0])
    view = _View(np.ones((h, w), np.float32), k, np.eye(4))
    patch = {"mask": mask, "box": (0, 0, w, h), "partial": False}
    return view, patch


@pytest.mark.parametrize("edge", ["left", "right"])
def test_unsampled_extreme_preserves_narrow_gap_veto(edge):
    # Every eighth sample sees only one lobe. Without the true extremes
    # that strided cloud would show no horizontal separation at all.
    mask = np.ones((72, 10), bool)
    mask[:, 5:7] = False
    if edge == "left":
        mask = mask[:, ::-1].copy()
        mask[0, :3] = False
    assert np.ptp(np.nonzero(mask)[1][::8]) == 0
    (row,) = separate(*_scene(mask, 200.0))
    assert "surface_gap" in row
    axis, _, left, right, _ = row["surface_gap"]
    assert axis == 0 and right - left == pytest.approx(0.015)


@pytest.mark.parametrize("vertical", [False, True])
def test_exact_four_pixel_break_still_splits(vertical):
    mask = np.ones((36, 43), bool)
    mask[:, 20:23] = False
    if vertical:
        mask = mask.T.copy()
    parts = separate(*_scene(mask, 256.0))
    assert len(parts) == 2
    assert [p["box"][int(vertical)] for p in parts] == [0, 23]
    assert all(np.all(p["mask"]) for p in parts)


@settings(max_examples=72, deadline=None)
@given(
    st.integers(21, 64),
    st.integers(16, 55),
    st.integers(0, 12),
    st.sampled_from([128, 160, 200, 256, 400, 640, 1000]),
    st.booleans(),
)
def test_axis_separation_matches_exact_sorted_gap(width, height, gap, focal, vertical):
    mask = np.ones((height, 2 * width + gap), bool)
    mask[:, width : width + gap] = False
    if vertical:
        mask = mask.T.copy()
    view, patch = _scene(mask, focal)
    y, x = np.nonzero(mask)
    axis = int(vertical)
    xyz = view.rays @ np.stack((x, y, np.ones_like(x)))
    exact = np.diff(np.sort(xyz[axis])).max()
    parts = separate(view, patch)
    if exact >= max(0.01, 4 / focal):
        assert len(parts) == 2
        assert sum(np.count_nonzero(p["mask"]) for p in parts) == mask.sum()
    elif exact >= max(0.012, 2 / focal):
        (row,) = parts
        assert row["surface_gap"][0] == axis
        assert row["surface_gap"][3] - row["surface_gap"][2] == exact
    else:
        assert len(parts) == 1 and parts[0] is patch
