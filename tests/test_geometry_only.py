"""Preview geometry may skip descriptors without losing raw colour evidence."""

import numpy as np
import pytest

from pipeline.training import room_supports
from pipeline.training.angle_survey import GeometryPreview, _Capture


def _frame(stamp, hole):
    depth = np.ones((96, 160), np.float32)
    depth[14:31, 16:40] = 0.95
    depth[45:74, 85:121] = 0.92
    depth[31, 32] = hole
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[0, 3], pose[2, 3] = stamp * 0.002, 2.0
    return {
        "stamp": stamp,
        "depth": depth,
        "world_from_camera": pose,
        "rgb": np.random.default_rng(48).integers(
            0, 256, (*depth.shape, 3), dtype=np.uint8
        ),
        "intrinsics": np.array([[150.0, 0, 80], [0, 152, 48], [0, 0, 1]]),
    }


@pytest.mark.parametrize("hole", [1.0, 0.0, np.nan, np.inf])
def test_geometry_only_retains_votes_and_preview(monkeypatch, hole):
    frames = [_frame(i, hole) for i in range(3)]
    normal = _Capture(frames[0])
    assert len(normal.rows) == 2 and all("feature" in r for r in normal.rows)

    def replay(preview):
        return [(preview(i, f), preview.cleared_ids()) for i, f in enumerate(frames)]

    baseline = replay(GeometryPreview())

    def reject(*args, **kwargs):
        pytest.fail("geometry preview unexpectedly built descriptors")

    monkeypatch.setattr(room_supports, "_describe_many", reject)
    lean = _Capture(frames[0], geometry_only=True)
    for key in (
        "rgb",
        "near",
        "labels",
        "colors",
        "world",
        "source",
        "offsets",
        "pixels",
    ):
        assert getattr(normal, key).tobytes() == getattr(lean, key).tobytes()
    for expected, actual in zip(normal.rows, lean.rows, strict=True):
        np.testing.assert_equal(
            {k: v for k, v in expected.items() if k != "feature"}, actual
        )
    assert replay(GeometryPreview(geometry_only=True)) == baseline


def test_external_patch_still_validated_and_described():
    frame = _frame(0, 1.0)
    patch = {"box": (16, 14, 40, 31), "partial": False, "mask": np.ones((17, 24), bool)}
    capture = _Capture(frame, patches=[patch], geometry_only=True)
    assert not capture.geometry_only and "feature" in capture.rows[0]
    broken = {**patch, "mask": np.ones((16, 24), bool)}
    with pytest.raises(ValueError, match="binary mask"):
        _Capture(frame, patches=[broken], geometry_only=True)
