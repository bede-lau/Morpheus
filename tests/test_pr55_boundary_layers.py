"""A corroborated silhouette can include a second, depth-separated surface."""

import numpy as np
import pytest

from pipeline.training import inspection_cloud as geometry
from pipeline.training.angle_survey import GeometryPreview
from pipeline.training.room_inventory import _View


def _sweep(left, column_depth):
    preview = GeometryPreview(geometry_only=True)
    frames, reports = [], []
    for shift in (0, 1):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = (shift / 500, 0, 1.1)
        depth = np.full((96, 96), 1.1, np.float32)
        rgb = np.zeros((96, 96, 3), np.uint8)
        x = 42 - shift
        depth[42:54, x : x + 12] = 1.0
        depth[42:54, x - 1 if left else x + 12] = column_depth
        rgb[depth < 1.1] = (110, 140, 90)
        frame = {
            "stamp": shift,
            "rgb": rgb,
            "depth": depth,
            "intrinsics": np.array([[500, 0, 48], [0, 500, 48], [0, 0, 1]]),
            "world_from_camera": pose,
        }
        report = preview(shift, frame)
        (row,) = report["regions"]
        assert row["preview_id"] == 1 and row["depth_proposal"]
        assert row["box"] == (x - int(left), 42, x + 13 - int(left), 54)
        frames.append(frame)
        reports.append(report)
    inventory = {
        "room_id": "plate",
        "reference_digest": "a" * 64,
        "stamp": 1,
        "live": True,
        "records": [{"preview_id": row["preview_id"], "last_seen": 1, "current": True}],
    }
    return geometry.reconstruct(frames, reports, inventory)


@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("column_depth", [0.95, 1.0, 1.05])
def test_witnessed_boundary_needs_connection_to_the_plate(left, column_depth):
    cloud = _sweep(left, column_depth)
    (surface,) = cloud.surfaces()
    assert surface["preview_id"] == 1
    p = cloud.points
    assert np.all(p["view"] + p["witness"] == 1)
    # Undo the one-pixel camera translation. The v9 interior of the merged
    # 13x12 proposal includes 11x10 genuine plate rays from each exposure.
    start = 41 if left else 42
    for view in (0, 1):
        rays = p[p["view"] == view]
        pixels = {(int(x) + view, int(y)) for x, y in rays["pixel"]}
        assert len(pixels) == len(rays)
        core = {(x, y) for x in range(start + 1, start + 12) for y in range(43, 53)}
        assert core <= pixels
        plate = {(x, y) for x in range(42, 54) for y in range(42, 54)}
        column = {(41 if left else 54, y) for y in range(42, 54)}
        if column_depth == 1.0:
            assert pixels == plate | column
        else:
            assert pixels == plate
    np.testing.assert_allclose(p["xyz"][:, 2], 0.1, atol=1e-7, rtol=0)
    assert surface["visible_span_m"][2] == 0


@pytest.mark.parametrize("detached", [1, 24])
def test_keep_core_layers_and_continuous_slope_without_tip_bridges(detached):
    view = _View(None, np.diag([500.0, 500.0, 1.0]), np.eye(4))
    # Both layers of the original core must survive. Only the extra band
    # between them and the isolated lower edge have no interior support.
    heights = [0, 80] * 12 + [10, 20, 30, 81] + [50] * detached + [-20]
    points = np.zeros(len(heights), dtype=geometry._POINT)
    points["preview_id"] = 1
    points["xyz"][:, 2] = 1 + np.array(heights) / 1000
    core = np.arange(len(points)) < 24
    tips = points[:3].copy()
    # Adding the 40 mm tip before filtering would bridge the 30–50 mm
    # gap. A separate tip on the supported upper layer remains eligible.
    tips["xyz"][:, 2] = [1.04, 1.051, 1.082]
    kept = geometry._connected_samples(points, view, core=core, supplements=[tips])
    np.testing.assert_array_equal(kept, np.concatenate((points[:28], tips[2:])))
    np.testing.assert_array_equal(geometry._connected_samples(points, view), points)


def test_pruning_a_bridge_cannot_leave_a_disconnected_horizontal_edge():
    view = _View(None, np.diag([500.0, 500.0, 1.0]), np.eye(4))
    points = np.zeros(26, dtype=geometry._POINT)
    points["preview_id"] = 1
    points["xyz"][:, 2] = 1
    points["xyz"][24:] = [[0.01, 0, 1.05], [0.02, 0, 1.0]]
    core = np.arange(len(points)) < 24
    kept = geometry._connected_samples(points, view, core=core)
    np.testing.assert_array_equal(kept, points[:24])
