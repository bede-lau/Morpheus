"""Check visibility guards and the precision of dense texture reductions."""

import numpy as np
import pytest
from test_geometry_fast import ramp

from pipeline.training.angle_survey import GeometryPreview, _Capture, _opposing_texture


@pytest.mark.parametrize("offset", [0.024999, 0.025, 0.025001, 0.35])
def test_short_baseline_can_identify_without_measuring(offset):
    preview = GeometryPreview()
    first = preview(0, ramp())["regions"][0]
    (second,) = preview(1, ramp(offset))["regions"]
    assert second["preview_id"] == first["preview_id"] == 1
    assert (second["observed_surface"] is not None) == (offset == 0.35)


def test_owned_cloud_is_private_even_without_overlaps():
    capture = _Capture(ramp())
    before = capture.world.copy()
    owned = capture.cloud(0)
    assert len(owned) and not np.shares_memory(owned, capture.world)
    owned[:] = 0
    np.testing.assert_array_equal(capture.world, before)
    capture.source[2] = -2
    np.testing.assert_array_equal(capture.cloud(0), before[capture.source == 0])


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("hidden", [False, True])
def test_texture_conflict_is_local_to_visible_owner(shuffle, hidden):
    original, current = ramp(), ramp()
    patches = []
    for i in range(4):
        x = 65 + 25 * i
        roi = np.s_[40:60, x : x + 18]
        mask = np.ones((20, 18), bool)
        patches.append({"box": (x, 40, x + 18, 60), "mask": mask, "partial": False})
        for frame in (original, current):
            frame["depth"][roi] = 1.0
            frame["rgb"][roi] = 110
        original["rgb"][roi][:10] = 190
        current["rgb"][roi][:10] = 190
        if i == 1:
            current["rgb"][roi] = original["rgb"][roi][::-1]
        if i == 2:
            current["rgb"][roi] = 230
            current["depth"][roi] = 0.9
        if hidden:
            current["depth"][roi] = np.nan
    base, view = (_Capture(f, patches=patches) for f in (original, current))
    if shuffle:
        p = np.random.default_rng(37).permutation(len(base.source))
        base.source, base.world, base.colors = (
            base.source[p],
            base.world[p],
            base.colors[p],
        )
    keys = {0: 71, 1: 99, 2: 143, 3: 101}
    rows = [{"box": r["box"], "id": keys[i]} for i, r in enumerate(view.rows)]
    assert _opposing_texture(base, view, keys, rows) == (set() if hidden else {99})
