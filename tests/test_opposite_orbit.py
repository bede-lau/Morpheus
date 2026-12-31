import runpy
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "render-track-orbits.py"
if not SCRIPT.exists():
    SCRIPT = HERE.parent / "scripts" / SCRIPT.name
api = runpy.run_path(str(SCRIPT))


@pytest.mark.parametrize("x", [5, 18, 34])
def test_mirrored_azimuth_has_same_measured_center_distance_and_optics(x):
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[:3, 3] = [1.0, 2.0, 3.0]
    depth = np.full((48, 64), 2.0)
    box = [x, 12, x + 16, 26]
    args = (box, depth, T, 60.0, 60.0, 31.5, 23.5)
    target = (
        T[:3, 3]
        + T[:3, :3] @ np.array([(x + 7.5 - 31.5) / 60, (18.5 - 23.5) / 60, 1]) * 2
    )
    left, focal, angle = api["orbit"](*args)
    right, alt_focal, alt_angle = api["orbit"](*args, opposite=True)
    distance = 0.65 * np.linalg.norm(T[:3, 3] - target)
    for pose in (left, right):
        np.testing.assert_allclose(
            pose[:3, 3] + distance * pose[:3, 2], target, atol=1e-10
        )
        assert np.linalg.det(pose[:3, :3]) == pytest.approx(1)
    assert alt_focal == pytest.approx(focal)
    assert alt_angle == pytest.approx(angle)
    assert left[:3, 2] @ right[:3, 2] == pytest.approx(np.sin(np.deg2rad(25)) ** 2)
    assert np.cross(left[:3, 2], right[:3, 2])[2] < 0


def test_opposite_cannot_rescue_missing_depth():
    with pytest.raises(ValueError, match="depth"):
        api["orbit"](
            [12, 10, 32, 32],
            np.zeros((48, 64)),
            np.eye(4),
            50.0,
            50.0,
            31.5,
            23.5,
            opposite=True,
        )
