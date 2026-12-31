"""Offline tests for the calibrated, label-blind two-gap replay."""

import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "scripts" / "render-track-orbits.py"
api = runpy.run_path(str(SCRIPT))
BOX = [22, 14, 42, 34]


def observation():
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[2, 3] = 2
    return np.full((48, 64), 2.0), transform, 60.0, 60.0, 31.5, 23.5


def test_measured_rays_set_target_range_and_optical_size():
    depth, *calibration = observation()
    depth[:17] = np.nan
    depth[20, 27] = 500.0
    pose, focal, angle = api["orbit"](BOX, depth, *calibration)
    rotation = pose[:3, :3]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    np.testing.assert_allclose(pose[:3, 3] + 1.3 * rotation[:, 2], 0, atol=1e-12)
    assert angle == pytest.approx(65.0)
    assert focal * (2 * 20 / 60) / 1.3 == pytest.approx(0.61 * 48)


@pytest.mark.parametrize("fill", [np.nan, np.inf, 0.0, -1.0])
def test_unmeasured_center_is_never_filled_from_background(fill):
    depth, *calibration = observation()
    depth[18:30, 26:38] = fill
    depth[18:20] = 1.0
    with pytest.raises(ValueError, match="depth"):
        api["orbit"](BOX, depth, *calibration)


def test_no_clipping_or_corrupt_calibration():
    depth, transform, _fx, fy, cx, cy = observation()
    with pytest.raises(ValueError, match="calibrated"):
        api["orbit"]([-1, 2, 20, 27], *observation())
    with pytest.raises(ValueError, match="calibrated"):
        api["orbit"](BOX, depth, transform, np.inf, fy, cx, cy)


def test_display_only_selection_ignores_advisories_and_truth():
    rows = [{"tracks": [{"id": i, "box": BOX} for i in (4, 2)]}]
    original = [api["select"](rows, i) for i in range(4)]
    assert [run["id"] for run, _ in original] == [2, 4, 4, 2]
    rows[0]["tracks"].reverse()
    for track in rows[0]["tracks"]:
        track.update(name=object(), owner=object(), mask=object(), matched=object())
    assert [api["select"](rows, i) for i in range(4)] == original
    with pytest.raises(ValueError, match="Missing"):
        api["select"]([{"tracks": []}], 0)


@pytest.mark.parametrize("needed", [1, 3, None])
def test_prefix_retry_never_accepts_one_changed_byte(tmp_path, monkeypatch, needed):
    native = np.zeros((48, 64, 3), dtype=np.uint8)
    calls = []
    observations = []

    def capture(pose, focal):
        observations.append((pose, focal))
        return native.copy()

    def sensor(settings):
        length = len(settings.motion)
        calls.append(length)
        assert settings.rgbd_frames == {length - 1}
        assert settings.camera_offsets[-1] == 2
        for _ in range(length - 1):
            yield native, object()
        rgb = native.copy()
        if length != needed:
            rgb[0, 0, 0] = 1
        yield rgb, settings.inspect_rgbd(rgb, *observation(), capture=capture)

    monkeypatch.setattr(runpy, "run_path", lambda path: {"robot": sensor})
    args = SimpleNamespace(
        scripts=tmp_path,
        route="default",
        objects=list("abcdef"),
        so101=None,
        panda=None,
        robosuite=None,
    )
    cfg = {"VIEWS": ["test"], "WRISTS": {}, "offsets": lambda *a, **kw: np.arange(5)}
    inputs = (args, cfg, "test", 0, {"frame": 2, "box": BOX}, native)
    if needed is None:
        with pytest.raises(ValueError, match="original pixels"):
            api["_capture"](*inputs)
        assert not observations
    else:
        image, info = api["_capture"](*inputs)
        assert info["replay_start"] == 3 - needed
        assert len(observations) == 1
        np.testing.assert_array_equal(image, native)
    assert calls == ([1] if needed == 1 else [1, 3])


def test_anonymous_image_export(tmp_path):
    rgb = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    name = api["_save"](rgb, tmp_path)
    with Image.open(tmp_path / name) as image:
        assert image.size == (224, 224) and image.mode == "RGB"
        assert not image.info
        assert name == hashlib.sha256(image.tobytes()).hexdigest() + ".png"


def test_profile_missing_or_substituted_stops_before_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(runpy, "run_path", lambda p: {"VIEWS": list("abcdefghij")})
    monkeypatch.setattr("sys.path", [])
    args = SimpleNamespace(
        scripts=tmp_path,
        objects=list("abcdef"),
        reports=tmp_path,
        output=tmp_path / "out",
    )
    for view in "abcdefghij":
        for n in range(2):
            (tmp_path / f"{view}-{n}.json").touch()
    (tmp_path / "a-0.json").rename(tmp_path / "unknown-0.json")
    with pytest.raises(ValueError, match="both trials"):
        api["stage"](args)
    assert not args.output.exists()


@pytest.mark.parametrize("attempts", [2, 4, None])
def test_kitchen_requires_registered_background(monkeypatch, tmp_path, attempts):
    native = np.zeros((48, 64, 3), dtype=np.uint8)
    zoom = []

    def capture(pose, focal):
        zoom.append(focal)
        return native if attempts == len(zoom) else None

    def sensor(settings):
        yield native, settings.inspect_rgbd(native, *observation(), capture=capture)

    monkeypatch.setattr(runpy, "run_path", lambda path: {"kitchen": sensor})
    args = SimpleNamespace(
        scripts=tmp_path,
        route="default",
        objects=list("abcdef"),
        so101=None,
        panda=None,
        robosuite=None,
    )
    cfg = {"VIEWS": ["pantry"], "WRISTS": {}, "offsets": lambda *a, **kw: np.arange(5)}
    inputs = (args, cfg, "pantry", 0, {"frame": 0, "box": BOX}, native)
    if attempts is None:
        with pytest.raises(ValueError, match="registered background"):
            api["_capture"](*inputs)
    else:
        _, info = api["_capture"](*inputs)
        assert info["optical_attempts"] == attempts
        assert info["focal_px"] == zoom[-1]
    np.testing.assert_allclose(
        np.array(zoom) / zoom[0], [1, 0.75, 0.5, 0.25][:attempts]
    )
