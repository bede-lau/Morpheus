"""Geometry expansion uses only eligible, independently measured boundary rays."""

from collections import Counter
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_inspection_cloud import SCOPE
from test_mapper_inventory_replay import api

from pipeline.training import angle_survey
from pipeline.training import inspection_cloud as geometry
from pipeline.training.room_inventory import _View


def plates(monkeypatch, bounds, *, offsets=(0.0, 0.002)):
    """Rasterize horizontal plates at a 5 mm pixel pitch in translated views."""
    samples, reports, captures = [], [], []
    y, x = np.indices((96, 96))
    for stamp, offset in enumerate(offsets, 1):
        pose = np.eye(4)
        pose[0, 3] = offset
        depth = np.full(x.shape, 1.1)
        rgb = np.zeros((*x.shape, 3), np.uint8)
        pixels = np.full(x.shape, -1, int)
        k = np.diag([200.0, 200.0, 1.0])
        frame = {
            "stamp": stamp,
            "rgb": rgb,
            "depth": depth,
            "intrinsics": k,
            "world_from_camera": pose,
        }
        patches, rows = [], []
        for slot, (lo, hi) in enumerate(bounds):
            z = lo[2]
            u, v = x * z / 200 + offset, y * z / 200
            mask = (lo[0] < u) & (u < hi[0]) & (lo[1] < v) & (v < hi[1])
            yy, xx = np.nonzero(mask)
            a, b, c, d = (
                int(n) for n in (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1)
            )
            box = (a, b, c, d)
            pixels[mask], depth[mask], rgb[mask] = slot, z, [110, 140, 90]
            patches.append({"box": box, "partial": False, "mask": mask[b:d, a:c]})
            pos = np.array([xx[len(xx) // 2], yy[len(yy) // 2], 200]) * z / 200
            rows.append(
                {
                    "box": box,
                    "partial": False,
                    "depth_proposal": True,
                    "preview_id": slot + 7,
                    "position": pos + pose[:3, 3],
                }
            )
        samples.append((frame, [r["box"] for r in rows], pixels))
        reports.append({"stamp": stamp, "reference_stamp": 0, "regions": rows})
        captures.append(patches)
    # _Capture copies RGB before proposing, so select the frozen masks by pose.
    by_offset = dict(zip(offsets, captures, strict=True))
    monkeypatch.setattr(
        angle_survey, "regions", lambda rgb, view, **kw: by_offset[view.origin[0]]
    )
    records = [
        {"preview_id": r["preview_id"], "current": True, "last_seen": stamp}
        for r in rows
    ]
    return samples, reports, dict(SCOPE, stamp=stamp, live=True, records=records)


BOUNDS = [(np.array([0.0026, 0.001, 1.0]), np.array([0.0401, 0.044, 1.0]))]


def grade(cloud, samples, reports, bounds, changed=()):
    return api["grade_cloud"](
        cloud,
        [samples[0]] * 3 + samples,
        [reports[0]] * 3 + reports,
        bounds,
        [],
        changed,
    )


def test_expanded_span_center_provenance_and_restart(monkeypatch, tmp_path):
    samples, reports, inventory = plates(monkeypatch, BOUNDS)
    frames = [f for f, _, _ in samples]
    owners, project = geometry._owners, geometry._project
    calls = Counter()

    def count(view, xyz):
        calls[float(view.origin[0]), len(xyz)] += 1
        return project(view, xyz)

    def interior_only(*args):
        labels, src, core = owners(*args)
        return labels, src[core], core[core]

    with monkeypatch.context() as m:
        m.setattr(geometry, "_owners", interior_only)
        base = geometry.reconstruct(frames, reports, inventory)
    with monkeypatch.context() as m:
        m.setattr(geometry, "_project", count)
        expanded = geometry.reconstruct(frames, reports, inventory)
    assert calls == {(0.002, 64): 1, (0.0, 56): 1}
    assert len(expanded.points) > len(base.points) >= 24
    assert {ray.tobytes() for ray in base.points} <= {
        ray.tobytes() for ray in expanded.points
    }
    before, after = [grade(c, samples, reports, BOUNDS) for c in (base, expanded)]
    assert before["passed"] and after["passed"]
    assert before["verified"] == after["verified"] == 1
    assert after["errors_mm"][0] < before["errors_mm"][0]
    assert after["center_errors_mm"][0] < before["center_errors_mm"][0]

    path = tmp_path / "cloud.sqlite"
    geometry.InspectionCloud(**(SCOPE | {"stamp": 1}), points=base.points).save(path)
    expanded.save(path)
    for original in (base, expanded):
        stamp = 1 if original is base else 2
        restored = geometry.InspectionCloud.load(path, **(SCOPE | {"stamp": stamp}))
        np.testing.assert_array_equal(restored.points, original.points)


def mask_capture(mask):
    return SimpleNamespace(
        labels=mask,
        pixels=np.argwhere(mask >= 0)[:, ::-1],
        rows=[{"box": (0, 0, 6, 6)}, {"box": (6, 0, 10, 6)}],
    )


def regions(capture):
    return [
        dict(row, partial=False, depth_proposal=True, preview_id=i)
        for i, row in enumerate(capture.rows, 7)
    ]


@pytest.mark.parametrize("rival,active", [(1, {7, 8}), (1, {7}), (-2, {7})])
def test_no_boundary_next_to_rival_or_overlap(rival, active):
    mask = np.full((10, 10), -1, np.int32)
    mask[2:8, 2:8] = 0
    cap = mask_capture(mask)
    _, src, core = geometry._owners(cap, regions(cap), active, False)
    assert (2, 3) in map(tuple, cap.pixels[src[~core]])
    mask[2, 1] = rival
    cap = mask_capture(mask)
    _, src, _ = geometry._owners(cap, regions(cap), active, False)
    assert (2, 3) not in map(tuple, cap.pixels[src])


def test_image_border_does_not_pad_owner_support():
    mask = np.full((6, 10), -1, np.int32)
    mask[0, :2] = mask[1, 0] = 0
    cap = mask_capture(mask)
    _, src, _ = geometry._owners(cap, regions(cap), {7}, False)
    assert len(src) == 0


@given(st.lists(st.sampled_from([-2, -1, 0, 1]), min_size=36, max_size=36))
def test_each_admitted_edge_has_support_and_no_rival(labels):
    cap = mask_capture(np.array(labels, dtype=np.int32).reshape(6, 6))
    _, src, core = geometry._owners(cap, regions(cap), {7}, False)
    expected = set()
    for x, y in cap.pixels:
        tile = cap.labels[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
        if (
            cap.labels[y, x] == 0
            and np.count_nonzero(tile == 0) >= 4
            and np.all((tile == 0) | (tile == -1))
        ):
            expected.add((x, y))
    assert set(map(tuple, cap.pixels[src[~core]])) == (
        expected - set(map(tuple, cap.pixels[src[core]]))
    )


@pytest.mark.parametrize("fault", [None, "depth", "rgb", "id", "free_space", "rival"])
def test_boundary_requires_same_witness_and_conflict_checks(monkeypatch, fault):
    samples, reports, _ = plates(monkeypatch, BOUNDS, offsets=(0.0, 0.002, -0.002))
    views = []
    for (f, _, _), report in zip(samples, reports, strict=True):
        cap = angle_survey._Capture(f, geometry_only=True)
        views.append((cap, *geometry._owners(cap, report["regions"], {7}, False)))
    a, _, src, core = views[0]
    target = (1, 4)
    i = next(i for i in src[~core] if tuple(a.pixels[i]) == target)
    for j in (1, 2):
        b, labels, *_ = views[j]
        _, u, v, z = geometry._project(b.view, a.world[[i]])
        if j == 2 or fault in {"free_space", "rival"}:
            assert labels[v, u] == 7
        if j == 2:
            if fault == "free_space":
                b.view.depth[v, u] = z + 0.004
            elif fault == "rival":
                labels[v, u] = 8
            else:
                b.view.depth[v, u] = z - 0.004
        elif fault == "depth":
            b.view.depth[v, u] = z - 0.0021
        elif fault == "rgb":
            b.rgb[v, u, 0] += 26
        elif fault == "id":
            labels[v, u] = 0
    p, core = geometry._points(views, 0)
    found = np.all(p["pixel"] == target, axis=1)
    assert bool(found.any()) is (fault is None)
    assert core.any() and not core[found].any()
    assert np.all(p["witness"][found] == 1)


@given(st.integers(24, 48), st.integers(0, 23), st.integers(1, 64), st.booleans())
def test_valid_core_is_never_lost_and_edges_cannot_enroll(
    valid, insufficient, edges, disconnected
):
    p = np.zeros(valid + insufficient + 2 * edges, dtype=geometry._POINT)
    core = np.zeros(len(p), bool)
    core[:valid] = core[valid + edges : valid + edges + insufficient] = True
    p["preview_id"] = np.repeat([7, 8], [valid + edges, insufficient + edges])
    p["xyz"][:, 2] = 1
    p["xyz"][~core, 0] = 0.02 if disconnected else 0.001
    view = _View(None, np.diag([600.0, 600.0, 1.0]), np.eye(4))
    expected = p[: valid if disconnected else valid + edges]
    np.testing.assert_array_equal(
        geometry._connected_samples(p, view, core=core), expected
    )
    p["xyz"][0, 0] = 0.04
    assert len(geometry._connected_samples(p, view, core=core)) == 0


def test_grades_use_verified_owners_and_independent_world_center(monkeypatch):
    samples, reports, inventory = plates(monkeypatch, BOUNDS)
    cloud = geometry.reconstruct([f for f, _, _ in samples], reports, inventory)
    (surface,) = cloud.surfaces()
    lo, hi = map(np.array, (surface["lower_m"], surface["upper_m"]))
    # Shift both corners, and change each span by a different amount.
    bounds = [(lo + [0.011, 0.014, -0.002], hi + [0.013, 0.018, 0.004])]
    score = grade(cloud, samples, reports, bounds)
    assert score["passed"] and score["verified"] == 1
    np.testing.assert_allclose(score["span_axis_errors_mm"], [[2, 4, 6]], atol=1e-5)
    np.testing.assert_allclose(score["errors_mm"], [6], atol=1e-5)
    np.testing.assert_allclose(score["center_errors_mm"], [np.sqrt(401)])
    (center,) = score["center_measurements"]
    assert center["owner_slot"] == 0 and center["preview_id"] == 7
    assert center["error_mm"] == score["center_errors_mm"][0]
    np.testing.assert_allclose(center["offset_mm"], [-12, -16, -1])
    empty = grade(cloud, samples, reports, bounds, changed={0})
    assert not empty["passed"] and empty["verified"] == 0
    assert (
        empty["errors_mm"]
        == empty["center_errors_mm"]
        == empty["center_measurements"]
        == empty["span_axis_errors_mm"]
        == []
    )


def test_regrade_identifies_one_sided_loss_and_preserves_baseline(
    monkeypatch, tmp_path
):
    samples, reports, inventory = plates(monkeypatch, BOUNDS)
    cloud = geometry.reconstruct([f for f, _, _ in samples], reports, inventory)
    path = tmp_path / "baseline.sqlite"
    cloud.save(path)
    original = path.read_bytes()
    # Dropping the left edge shifts the measured center, with all witnesses intact.
    cropped = cloud.points[cloud.points["xyz"][:, 0] > 0.015]
    candidate = geometry.InspectionCloud(**SCOPE, points=cropped)
    inputs = ([samples[0]] * 3 + samples, [reports[0]] * 3 + reports, BOUNDS, [], ())
    before, digest = api["grade_baseline"](path, candidate, inputs)
    assert digest == sha256(cloud.points.tobytes()).hexdigest()
    after = api["grade_cloud"](candidate, *inputs)
    comparison = api["compare_centers"](before, after)
    assert comparison["complete"] and comparison["paired"] == 1
    assert comparison["regressions"] == 1
    (outlier,) = comparison["regressions_over_3mm"]
    assert (outlier["owner_slot"], outlier["preview_id"]) == (0, 7)
    assert outlier["baseline_mm"] == pytest.approx(0.35, abs=1e-5)
    assert outlier["candidate_mm"] == pytest.approx(5.65, abs=1e-5)
    assert outlier["delta_mm"] == pytest.approx(5.30, abs=1e-5)
    assert outlier["baseline_offset_mm"][0] < 0 < outlier["candidate_offset_mm"][0]
    wrong = geometry.InspectionCloud(**(SCOPE | {"stamp": 3}), points=cropped)
    with pytest.raises(ValueError, match="matching baseline"):
        api["grade_baseline"](path, wrong, inputs)
    samples[0][0]["rgb"][:] = 0
    with pytest.raises(ValueError, match="Unobserved reconstructed colour"):
        api["grade_baseline"](path, candidate, inputs)
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "case,conflicts",
    [
        ("one_ray", 0),
        ("repeated", 0),
        ("short", 0),
        ("rgb", 56),
        ("depth", 14),
        ("missing_depth", 56),
        ("same_location", 56),
        ("too_close", 56),
        ("valid", 0),
    ],
)
def test_baseline_requires_distinct_measured_rays_and_independent_witnesses(
    monkeypatch, tmp_path, case, conflicts
):
    samples, reports, inventory = plates(monkeypatch, BOUNDS)
    cloud = geometry.reconstruct([f for f, _, _ in samples], reports, inventory)
    inputs = ([samples[0]] * 3 + samples, [reports[0]] * 3 + reports, BOUNDS, [], ())
    candidate = api["grade_cloud"](cloud, *inputs)
    # Isolate witness checks from the source checks. Only view 0 contributes
    # archived points, and all of them need the same owner in view 1.
    points = cloud.points[cloud.points["view"] == 0]
    assert len(points) == 56 and np.all(points["witness"] == 1)
    witness = samples[1][0]
    if case == "one_ray":
        points = points[:1]
    elif case == "repeated":
        points = np.repeat(points[:1], 24)
    elif case == "short":
        points = points[:23]
    elif case == "rgb":
        witness["rgb"][:] = 0
    elif case == "depth":
        witness["depth"][:3] += 0.010
    elif case == "missing_depth":
        witness["depth"][:] = np.nan
    elif case in ("same_location", "too_close"):
        witness["world_from_camera"][0, 3] = 0 if case == "same_location" else 0.00099
    elif case == "valid":
        points = points[:24]
        witness["world_from_camera"][0, 3] = 0.001
        witness["rgb"][1:9, 1:8, 0] -= 25
        # Vary the 24 witness rays without changing the owner anchor on row 5.
        witness["depth"][1:5] += 0.00199
    path = tmp_path / "baseline.sqlite"
    geometry.InspectionCloud(**SCOPE, points=points).save(path)
    score, _ = api["grade_baseline"](path, cloud, inputs)
    paired = api["compare_centers"](score, candidate)
    assert score["witness_conflicts"] == conflicts
    short = case in ("one_ray", "repeated", "short")
    assert score["insufficient_ray_ids"] == ([7] if short else [])
    assert score["verified"] == paired["paired"] == int(case == "valid")
    assert score["passed"] is paired["complete"] is (case == "valid")


def test_center_comparison_tracks_owner_and_preview_id_without_dropping_mismatches():
    def score(*entries):
        measurements = [
            {
                "owner_slot": slot,
                "preview_id": key,
                "error_mm": mm,
                "offset_mm": [mm, 0, 0],
            }
            for slot, key, mm in entries
        ]
        return {
            "center_measurements": measurements,
            "verified": len(entries),
            "passed": True,
        }

    baseline = score((0, 7, 2), (1, 8, 1), (2, 9, 3))
    candidate = score((2, 9, 0), (1, 8, 4), (0, 7, 6))
    paired = api["compare_centers"](baseline, candidate)
    assert paired["complete"] and paired["paired"] == 3
    assert paired["regressions"] == 2
    # Exactly 3 mm counts as a regression, but does not cross the outlier threshold.
    assert [row["preview_id"] for row in paired["regressions_over_3mm"]] == [7]
    mismatched = score((0, 10, 4), (3, 8, 7), (2, 9, 0))
    partial = api["compare_centers"](baseline, mismatched)
    assert not partial["complete"] and partial["paired"] == 1
    assert [r["preview_id"] for r in partial["baseline_only"]] == [7, 8]
    assert [r["preview_id"] for r in partial["candidate_only"]] == [10, 8]
    assert not api["compare_centers"](baseline, dict(candidate, passed=False))[
        "complete"
    ]
    assert not api["compare_centers"](score(), score())["complete"]
    for duplicate in (
        score((0, 7, 2), (0, 7, 3)),
        score((0, 7, 2), (0, 8, 3)),
        score((0, 7, 2), (1, 7, 3)),
        dict(score((0, 7, 2), (0, 7, 2)), verified=1),
    ):
        with pytest.raises(ValueError, match="duplicate"):
            api["compare_centers"](baseline, duplicate)


def test_read_only_baseline_cannot_alias_output(tmp_path):
    path = tmp_path / "baseline.sqlite"
    path.write_bytes(b"untouched")
    link = tmp_path / "link"
    link.symlink_to(path)
    hardlink = tmp_path / "hardlink"
    hardlink.hardlink_to(path)
    for alias in (path, link, hardlink):
        with pytest.raises(ValueError, match="separate"):
            api["check_archives"](alias, path)
    with pytest.raises(ValueError, match="existing"):
        api["check_archives"](tmp_path / "new", tmp_path / "missing")
    assert path.read_bytes() == b"untouched"


def _pr55_project(view, xyz):
    cam = (xyz - view.origin) @ view.rotation
    uv = cam @ view.k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = np.rint(uv[:, :2] / uv[:, 2:])
    h, w = view.depth.shape
    take = np.flatnonzero(
        (cam[:, 2] > 0)
        & (xy[:, 0] >= 0)
        & (xy[:, 0] < w)
        & (xy[:, 1] >= 0)
        & (xy[:, 1] < h)
    )
    x, y = xy[take].astype(np.intp).T
    return take, x, y, cam[take, 2]


@given(st.lists(st.lists(st.integers(-16, 16), min_size=3, max_size=3), max_size=128))
def test_project_matches_original_rounding_and_visibility(rays):
    # Include half-pixel ties, empty inputs, negative depth and the camera plane.
    k = np.array([[2, 0.5, 6], [0, 3, 4], [0, 0, 1]])
    view = _View(np.ones((9, 13)), k, np.eye(4))
    xyz = np.asarray(rays, dtype=float).reshape(-1, 3)
    actual, expected = geometry._project(view, xyz), _pr55_project(view, xyz)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference, strict=True)


def _pr55_points(views, index):
    a, labels, src, core = views[index]
    x, y = a.pixels[src].T
    ids, xyz, colors = labels[y, x], a.world[src], a.colors[src]
    confirmed = np.full(len(src), -1, np.int16)
    conflict = np.zeros(len(src), bool)
    for j, (b, other, _, _) in enumerate(views):
        if j == index or np.linalg.norm(a.view.origin - b.view.origin) < 0.001:
            continue
        take, u, v, z = _pr55_project(b.view, xyz)
        seen = b.view.depth[v, u]
        valid = np.isfinite(seen) & (seen > 0)
        delta = seen - z
        agrees = valid & (np.abs(delta) <= 0.002)
        match = other[v, u] == ids[take]
        similar = np.max(np.abs(b.rgb[v, u] - colors[take]), axis=1) <= 25
        conflict[take] |= (valid & (delta > 0.003)) | (
            agrees & ~match & (other[v, u] > 0)
        )
        confirmed[take[agrees & match & similar]] = j
    valid = (confirmed >= 0) & ~conflict
    p = np.empty(valid.sum(), dtype=geometry._POINT)
    p["preview_id"], p["xyz"], p["rgb"] = ids[valid], xyz[valid], colors[valid]
    p["view"], p["pixel"], p["witness"] = index, a.pixels[src[valid]], confirmed[valid]
    return p, core[valid]


def _pr55_connected_samples(points, view, *, core=None):
    order = np.argsort(points["preview_id"], kind="stable")
    _, first, counts = np.unique(
        points["preview_id"][order], return_index=True, return_counts=True
    )
    keep = np.zeros(len(points), bool)
    for start, count in zip(first, counts, strict=True):
        indices = order[start : start + count]
        interior = indices if core is None else indices[core[indices]]
        if len(interior) < 24 or not geometry._coherent(
            view, points["xyz"][interior].astype(float)
        ):
            continue
        if len(indices) > len(interior) and geometry._coherent(
            view, points["xyz"][indices].astype(float)
        ):
            keep[indices] = True
        else:
            keep[interior] = True
    return points[keep]


@pytest.mark.parametrize("active", [True, False])
def test_reconstruction_and_grade_exact_pr55_parity(monkeypatch, active):
    bounds = BOUNDS + [(np.array([0.062, 0.010, 1.0]), np.array([0.127, 0.054, 1.0]))]
    samples, reports, inv = plates(
        monkeypatch, bounds, offsets=(0.0, 0.002, -0.002, 0.0005)
    )
    f = samples[1][0]
    for channel in range(3):
        f["rgb"][3:5, 2 + channel, channel] += 25 + channel % 2
    samples[2][0]["depth"][5, 5:9] = [np.nan, 0.9981, 1.0021, 1.004]
    side = reports.pop()
    side["stamp"] = inv["stamp"] = 3
    for i, row in enumerate(side["regions"]):
        if i == 0:
            row.update(
                relocated_side_box=row["box"],
                relocated_surface={},
                relocated_side_stamp=4,
            )
    for row in inv["records"]:
        row.update(last_seen=3, current=active)

    frames = [f for f, _, _ in samples]
    with monkeypatch.context() as m:
        m.setattr(geometry, "_points", _pr55_points)
        m.setattr(geometry, "_connected_samples", _pr55_connected_samples)
        expected = geometry.reconstruct(frames, reports, inv, sides=[side])
    actual = geometry.reconstruct(frames, reports, inv, sides=[side])
    assert actual.points.dtype == expected.points.dtype
    assert actual.points.tobytes() == expected.points.tobytes()
    assert bool(len(actual.points)) is active
    if active:
        assert set(actual.points["preview_id"]) == {7, 8}
        assert 3 in actual.points["witness"]
    grade_args = (
        [samples[0]] * 3 + samples[:-1],
        [reports[0]] * 3 + reports,
        bounds,
        samples[-1:],
        (),
    )
    assert api["grade_cloud"](actual, *grade_args) == api["grade_cloud"](
        expected, *grade_args
    )


def dense_sweep():
    """Four translated 640×480 cameras looking down on 320 separate plates."""
    frames, reports = [], []
    for stamp, shift in enumerate((0, 1, -2, 3), 1):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = [shift / 500, 0, 1.1]
        k = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1]])
        depth = np.full((480, 640), 1.1, np.float32)
        rgb = np.zeros((480, 640, 3), np.uint8)
        for row in range(16):
            for col in range(20):
                x, y = col * 32 + 8 - shift, row * 30 + 7
                depth[y : y + 16, x : x + 16] = 1.0
                rgb[y : y + 16, x : x + 16] = [col + 80, row + 65, 125]
        frame = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": k,
            "world_from_camera": pose,
            "stamp": stamp,
        }
        frames.append(frame)
        rows = angle_survey._Capture(frame, geometry_only=True).rows
        assert len(rows) == 320
        regions = [
            dict(r, partial=False, depth_proposal=True, preview_id=i + 1)
            for i, r in enumerate(sorted(rows, key=lambda r: r["box"]))
        ]
        reports.append({"stamp": stamp, "reference_stamp": 0, "regions": regions})
    records = [
        {"current": True, "last_seen": 4, "preview_id": i + 1} for i in range(320)
    ]
    return frames, reports, dict(SCOPE, live=True, records=records, stamp=4)


def test_dense_archived_points_match_original_views_and_witnesses(
    monkeypatch, tmp_path
):
    sweep = dense_sweep()
    with monkeypatch.context() as m:
        m.setattr(geometry, "_points", _pr55_points)
        m.setattr(geometry, "_connected_samples", _pr55_connected_samples)
        expected = geometry.reconstruct(*sweep)
    archive = tmp_path / "plates.sqlite"
    geometry.reconstruct(*sweep).save(archive)
    actual = geometry.InspectionCloud.load(archive, **dict(SCOPE, stamp=4))
    assert len(actual.surfaces()) == 320
    assert len(actual.points) == 320 * 4 * 16 * 16
    assert actual.points.tobytes() == expected.points.tobytes()
