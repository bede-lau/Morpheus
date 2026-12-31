"""Limits for four frozen archive views, independent of the proposal sampler.

Give an optimistic oracle every measured ray of the correct physical owner,
even without a witness. The oracle still cannot see a missing edge. It may
drop arbitrary non-core rays to improve the centre, independently per axis.
"""

import runpy
from pathlib import Path

import numpy as np
import pytest

from pipeline.training.angle_survey import _Capture
from pipeline.training.inspection_cloud import reconstruct

scenes = runpy.run_path(str(Path(__file__).parents[1] / "scripts/qa-pr55-scenes.py"))


def _extend(extent, owners, xyz):
    np.minimum.at(extent[0], owners, xyz)
    np.maximum.at(extent[1], owners, xyz)


def measured_limits(samples, bounds, points):
    """Return optimistic error floors in physical owner order, in millimetres."""
    lo, hi = np.asarray(bounds).transpose(1, 0, 2)
    _, gaps = scenes["_layout"]()
    observed, archived, core = [
        (np.full_like(lo, np.inf), np.full_like(hi, -np.inf)) for _ in range(3)
    ]
    ids = np.zeros(len(bounds), dtype=int)
    core_counts = np.zeros(len(bounds), dtype=int)
    assert set(points["view"]) == set(range(4))
    for view, (frame, _, owners) in enumerate(samples[3:]):
        depth = frame["depth"]
        valid = np.isfinite(depth) & (depth > 0)
        pose = frame["world_from_camera"]
        origin = pose[:3, 3]
        y, x = np.nonzero(owners >= 0)
        owner = owners[y, x]
        rays = (
            np.column_stack((x, y, np.ones(len(x))))
            @ np.linalg.inv(frame["intrinsics"]).T
        )
        rays = rays @ pose[:3, :3].T

        # Intersect even the missing pixels with their analytic plate plane.
        # A depth hole must not become an observed ray in any return view.
        plane_t = (lo[owner, 2] - origin[2]) / rays[:, 2]
        world_x = origin[0] + rays[:, 0] * plane_t
        gap = gaps[owner]
        missing = ((gap > 0) & (world_x < lo[owner, 0] + gap)) | (
            (gap < 0) & (world_x >= hi[owner, 0] + gap)
        )
        np.testing.assert_array_equal(valid[y, x], ~missing)
        np.testing.assert_array_equal(np.unique(owner[missing]), np.flatnonzero(gaps))

        # Back-project the actual depths. Use the same float32 storage
        # precision as the archive before taking minima or maxima.
        xyz = (origin + rays * depth[y, x, None]).astype(np.float32)
        _extend(observed, owner[~missing], xyz[~missing])
        lookup = np.full(depth.shape, -1, dtype=int)
        lookup[y, x] = np.arange(len(x))
        p = points[points["view"] == view]
        u, v = p["pixel"].T
        idx = lookup[v, u]
        assert np.all(idx >= 0) and valid[v, u].all()
        np.testing.assert_allclose(p["xyz"], xyz[idx], atol=1e-8, rtol=0)
        source = owner[idx]
        if view == 0:
            ids[source] = p["preview_id"]
            assert ids.min() > 0 and len(np.unique(ids)) == len(bounds)
        np.testing.assert_array_equal(ids[source], p["preview_id"])
        _extend(archived, source, p["xyz"])

        # In these disjoint plate scenes every proposal has a unique live ID.
        # An archived source in a uniform 3x3 proposal interior is therefore
        # a corroborated core ray. Use only those as mandatory extrema.
        labels = _Capture(frame, geometry_only=True).labels
        h, w = labels.shape
        assert np.all((u > 0) & (v > 0) & (u < w - 1) & (v < h - 1))
        assert (labels[v, u] >= 0).all()
        tiles = np.lib.stride_tricks.sliding_window_view(labels, (3, 3))
        inside = np.all(tiles[v - 1, u - 1] == labels[v, u, None, None], axis=(1, 2))
        core_counts += np.bincount(source[inside], minlength=len(bounds))
        _extend(core, source[inside], p["xyz"][inside])

    assert np.all(core_counts >= 24)
    assert np.all(observed[0] >= lo - 1e-7) and np.all(observed[1] <= hi + 1e-7)
    span = np.maximum(0, (hi - lo) - (observed[1] - observed[0])).max(axis=1)
    # A feasible lower corner is between observed_min and core_min.
    # Its upper corner is between core_max and observed_max. The midpoint
    # of the full observed cloud alone need not minimize centre error.
    lower = (observed[0] + core[1]) / 2
    upper = (core[0] + observed[1]) / 2
    target = (lo + hi) / 2
    center = np.linalg.norm(target - np.clip(target, lower, upper), axis=1)
    actual_span = np.abs((hi - lo) - (archived[1] - archived[0])).max(axis=1)
    actual_center = np.linalg.norm(target - (archived[0] + archived[1]) / 2, axis=1)
    assert np.all(actual_span >= span - 1e-7)
    assert np.all(actual_center >= center - 1e-7)
    return {"span_mm": span * 1000, "center_mm": center * 1000}


@pytest.mark.parametrize("profile", scenes["PROFILES"])
def test_four_view_measured_limits(profile):
    samples, reports, inventory, bounds = scenes["scene"](profile)
    frames = [s[0] for s in samples[3:]]
    cloud = reconstruct(frames, reports[3:], inventory)
    limits = measured_limits(samples, bounds, cloud.points)
    severe = scenes["gap_groups"]() == "severe"
    assert severe.sum() == 40
    assert np.all(limits["span_mm"][severe] > 17)
    assert np.median(limits["span_mm"]) > 5
    assert np.percentile(limits["span_mm"], 95) > 17
    assert np.percentile(limits["center_mm"], 95) > 7.25
