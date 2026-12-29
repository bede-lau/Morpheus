"""Independent replay grade and geometry vetoes for temporal reconstructions."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_inspection_cloud import SCOPE, sweep

from pipeline.training.inspection_cloud import (
    InspectionCloud,
    _connected_samples,
    reconstruct,
)
from pipeline.training.room_inventory import _View

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-mapper-inventory.py")
)


def test_numpy_stamp_reloads_as_integral_scope(tmp_path):
    cloud = reconstruct(*sweep())
    sample = InspectionCloud(**(SCOPE | {"stamp": np.int64(2)}), points=cloud.points)
    archive = tmp_path / "cloud.sqlite"
    sample.save(archive)
    assert type(sample.stamp) is int
    np.testing.assert_array_equal(
        InspectionCloud.load(archive, **SCOPE).points, cloud.points
    )


@given(st.integers(0, 1), st.integers(1, 64))
def test_neighbour_points_cannot_override_a_larger_patch(axis, count):
    p = reconstruct(*sweep()).points[:120].copy()
    p["xyz"] = np.array([0.0, 0.0, 1.0])
    view = _View(None, np.diag([600.0, 600.0, 1.0]), np.eye(4))
    assert len(_connected_samples(p, view)) == len(p)
    p["xyz"][:count, axis] = 0.02
    assert len(_connected_samples(p, view)) == 0


@pytest.mark.parametrize(
    "fault", ["none", "witness", "source", "geometry", "color", "substitution", "view"]
)
def test_archive_grade_rechecks_source_pixels_ownership_and_witness(monkeypatch, fault):
    frames, reports, inv = sweep()
    cloud = reconstruct(frames, reports, inv)
    p = cloud.points.copy()
    if fault == "geometry":
        p["xyz"][0, 2] += 0.01
    if fault == "color":
        p["rgb"][0, 0] ^= 1
    if fault == "view":
        p["witness"][0] = 6
    if fault == "witness":
        p = p[p["view"] == 0]
    copy = InspectionCloud(**SCOPE, points=p)
    owners = [np.zeros(f["depth"].shape, dtype=int) for f in frames]
    if fault == "source":
        x, y = p["pixel"][0]
        owners[p["view"][0]][y, x] = 1
    if fault == "witness":
        owners[1][:] = 1
    samples = [(f, [], o) for f, o in zip(frames, owners, strict=True)]
    monkeypatch.setitem(
        api["bench"], "_owner_evidence", lambda *args: ({0: 7}, {}, set())
    )
    args = (
        copy,
        [samples[0]] * 3 + samples,
        [reports[0]] * 3 + reports,
        [(np.zeros(3), np.ones(3))],
        [],
        {0} if fault == "substitution" else set(),
    )
    if fault in ("geometry", "color", "view"):
        with pytest.raises(ValueError):
            api["grade_cloud"](*args)
    else:
        result = api["grade_cloud"](*args)
        assert result["passed"] is (fault == "none")
        if fault == "witness":
            assert result["witness_conflicts"] == len(p)


def test_diagonal_gap_blocks_merge_even_with_overlapping_axis_tolerance():
    # Two patches, individually credible. Per-axis gaps of 11 mm both
    # clear the 12 mm split but the footprint is disconnected.
    p = reconstruct(*sweep()).points[:60].copy()
    p["xyz"][:] = [0.0, 0.0, 1.0]
    p["xyz"][30:, :2] = 0.011
    view = _View(None, np.diag([700.0, 700.0, 1.0]), np.eye(4))
    assert len(_connected_samples(p, view)) == 0
    p["xyz"][30:, :2] = 0.004
    assert len(_connected_samples(p, view)) == 60


@pytest.mark.parametrize(
    "bad",
    [
        "stamp",
        "room_id",
        "reference_digest",
        "points_sha256",
        "conflict",
        "count",
        "duplicate",
        "failed",
        None,
    ],
)
def test_viewer_requires_exact_archive_and_successful_report(tmp_path, bad):
    import json
    from hashlib import sha256

    viewer = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/export-inspection-viewer.py")
    )
    cloud = reconstruct(*sweep())
    report = dict(
        **SCOPE,
        points_sha256=sha256(cloud.points.tobytes()).hexdigest(),
        reconstruction={
            "passed": True,
            "wrong_ids": [],
            "mixed_or_invalid": [],
            "witness_conflicts": 0,
            "points": len(cloud.points),
            "unverified_ids": [],
            "verified": 1,
        },
    )
    if bad in ("stamp", "room_id", "reference_digest", "points_sha256"):
        report[bad] = "changed"
    elif bad == "conflict":
        report["reconstruction"]["mixed_or_invalid"] = [7]
    elif bad == "count":
        report["reconstruction"]["verified"] = 2
    elif bad == "failed":
        report["reconstruction"]["passed"] = False
    path = tmp_path / "report.jsonl"
    path.write_text((json.dumps(report) + "\n") * (2 if bad == "duplicate" else 1))
    assert (viewer["grade"](path, cloud, {7}) is not None) == (bad is None)
    html = viewer["export"](cloud, path)
    assert ("benchmark verified" in html) == (bad is None)
    assert (
        "https://" not in html and "__ROWS__" not in html and str(tmp_path) not in html
    )
