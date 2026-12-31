"""Supplemental registered landmarks must contain distinct observed pixels."""

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.registered_return import _originals
from pipeline.training.room_inventory import _View
from pipeline.training.room_reprojection import SIDE, N, Reprojection


def _sensor(mask):
    h, w = mask.shape
    y, x = np.indices((h + 9, w + 9))
    rgb = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    view = _View(np.ones(x.shape, np.float32), np.eye(3), np.eye(4))
    row = {
        "box": (3, 4, w + 3, h + 4),
        "mask": mask,
        "partial": False,
        "position": (3, 4, 1),
    }
    return Reprojection(rgb, view, [row])


def _sparse(count=N):
    mask = np.zeros((2 * SIDE, 2 * SIDE), bool)
    y, x = np.divmod(np.arange(count), SIDE)
    mask[2 * y, 2 * x] = True
    return mask


def _samples(blob):
    return np.frombuffer(blob, "<f4").reshape(N, 6)


def test_missing_centres_retain_real_pixels_and_leave_regular_capture_empty():
    sensor = _sensor(_sparse(87))
    assert sensor.capture(0) is None
    blob = sensor.capture_cells(0)
    assert blob == sensor.capture_cells(0)
    assert sensor.capture(0) is None
    data = _samples(blob)
    y, x = np.divmod(np.arange(87), SIDE)
    np.testing.assert_array_equal(data[:87, 0], 2 * x + 3)
    np.testing.assert_array_equal(data[:87, 1], 2 * y + 4)
    np.testing.assert_array_equal(data[87:, 3], -1)


@pytest.mark.parametrize("bad_depth", [0, -1, np.nan, np.inf])
def test_depth_hole_cannot_be_filled_by_extra_pixels_in_another_cell(bad_depth):
    mask = _sparse(87)
    mask[:2, :2] = True
    sensor = _sensor(mask)
    sensor.view.depth[4, 3] = bad_depth  # Another measured member of cell 0 remains.
    assert tuple(_samples(sensor.capture_cells(0))[0, :2]) == (4, 4)
    sensor.view.depth[4, 7] = bad_depth  # Cell 2 is now empty. Only 86 remain.
    assert sensor.capture_cells(0) is None


@pytest.mark.parametrize("fault", ["partial", "position", "mask", "small", "regular"])
def test_no_second_route_for_ineligible_or_already_sampled_patches(fault):
    mask = _sparse()
    if fault == "small":
        mask = mask[:11]
    elif fault == "regular":
        mask[:] = True
    sensor = _sensor(mask)
    if fault in ("partial", "position", "mask"):
        sensor.detections[0][fault] = True if fault == "partial" else None
    ordinary = sensor.capture(0)
    if fault == "regular":
        assert ordinary is not None
    assert sensor.capture_cells(0) is None
    assert sensor.capture(0) == ordinary


@settings(max_examples=40)
@given(st.integers(24, 48), st.integers(24, 48), st.integers(0, 2**32 - 1))
def test_closest_measured_pixel_in_each_cell_matches_scalar_oracle(w, h, seed):
    mask = np.random.default_rng(seed).random((h, w)) < 0.52
    # Leave the ordinary grid centres empty, including at noninteger scales.
    centres = np.arange(SIDE) + 0.5
    rows, cols = (centres * h / SIDE).astype(int), (centres * w / SIDE).astype(int)
    mask[np.ix_(rows, cols)] = False
    sensor = _sensor(mask)
    best = {}
    for y, x in zip(*np.nonzero(mask), strict=True):
        row, col = int((y + 0.5) * SIDE / h), int((x + 0.5) * SIDE / w)
        dy = (y + 0.5) * SIDE - (row + 0.5) * h
        dx = (x + 0.5) * SIDE - (col + 0.5) * w
        cell = row * SIDE + col
        candidate = (dx * dx + dy * dy, y + 4, x + 3)
        best[cell] = min(candidate, best.get(cell, candidate))
    blob = sensor.capture_cells(0)
    if len(best) < 87:
        assert blob is None
        return
    data = _samples(blob)
    assert set(np.flatnonzero(data[:, 3] >= 0)) == set(best)
    for cell, (_, y, x) in best.items():
        assert tuple(data[cell]) == (x, y, 1, *sensor.rgb[y, x])


def test_supplemental_pixels_must_still_agree_on_one_original_owner():
    sensor = _sensor(_sparse())
    row = sensor.detections[0]
    labels = np.full(sensor.view.depth.shape, -1, np.int32)
    labels[4:28, 3:27][row["mask"]] = 8
    base = SimpleNamespace(view=sensor.view, rgb=sensor.rgb, labels=labels)
    records = [{"id": 42, "position": row["position"]}]
    patches = {42: sensor.capture_cells(0)}
    assert _originals(base, records, patches, wanted={8}) == {8: 0}
    labels[6, 5] = 9
    assert not _originals(base, records, patches, wanted={8})


def _sorted_landmark(sensor):
    """Reference format and ordering from the original stable sort."""
    d = sensor.detections[0]
    x, y, u, v = d["box"]
    w, h = u - x, v - y
    depth = sensor.view.depth[y:v, x:u]
    dy, dx = np.nonzero(d["mask"] & np.isfinite(depth) & (depth > 0))
    sx, sy = (2 * dx + 1) * SIDE, (2 * dy + 1) * SIDE
    col, row = sx // (2 * w), sy // (2 * h)
    distances = (sx - (2 * col + 1) * w) ** 2 + (sy - (2 * row + 1) * h) ** 2
    order = np.argsort(distances, kind="stable")
    cells, first = np.unique((row * SIDE + col)[order], return_index=True)
    if len(cells) < 0.6 * N:
        return None
    px, py = dx[order[first]] + x, dy[order[first]] + y
    rays = np.column_stack((px, py, np.ones(len(cells)))) @ sensor.view.rays.T
    data = np.zeros((N, 6), dtype="<f4")
    data[:, 3] = -1
    data[cells, :3] = sensor.view.origin + rays * sensor.view.depth[py, px, None]
    data[cells, 3:] = sensor.rgb[py, px]
    return data.tobytes()


@settings(max_examples=60)
@given(
    st.one_of(st.integers(12, 80), st.sampled_from((1024, 1025))),
    st.integers(12, 48),
    st.integers(0, 2**32 - 1),
)
def test_after_miss_matches_sorted_bytes_including_ties_and_holes(w, h, seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((h, w)) < 0.6
    centres = np.arange(SIDE) + 0.5
    rows, cols = (centres * h / SIDE).astype(int), (centres * w / SIDE).astype(int)
    mask[np.ix_(rows, cols)] = False
    sensor = _sensor(mask)
    depth = rng.uniform(0.2, 3, sensor.rgb.shape[:2]).astype(np.float32)
    depth[rng.random(depth.shape) < 0.12] = np.nan
    pose = np.eye(4)
    pose[:3, 3] = [0.13, -0.2, 1.17]
    sensor.view = _View(depth, [[230, 0, 11], [0, 235, 9], [0, 0, 1]], pose)
    assert sensor.capture(0) is None
    expected = _sorted_landmark(sensor)
    assert sensor.capture_cells(0) == expected
    assert sensor.capture_cells_after_miss(0) == expected


def test_known_miss_avoids_second_regular_capture(monkeypatch):
    sensor = _sensor(_sparse())
    expected = sensor.capture_cells(0)
    assert expected is not None
    monkeypatch.setattr(sensor, "capture", lambda _: pytest.fail("repeated lookup"))
    assert sensor.capture_cells_after_miss(0) == expected
