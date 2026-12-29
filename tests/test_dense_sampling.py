"""The optional dense CPU kernels preserve NumPy samples and colour statistics."""

from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import angle_survey, survey_votes


@pytest.fixture
def native():
    if survey_votes.kernel() is None:
        pytest.skip("Optional native compiler unavailable")
    return survey_votes


def test_native_masks_keep_tied_endpoints_and_shared_pixels(native):
    rng = np.random.default_rng(579)
    patches = []
    labels = np.full((520, 520), -1, np.int32)
    expected = []
    anchors = []
    sizes = [25, 26, 511, 512, 513, 514, 1023, 1024, 1025, 2047, 2048, 2049]
    for i, size in enumerate(sizes + list(rng.integers(25, 2400, 84))):
        mask = rng.permutation(np.arange(2500) < size).reshape(50, 50)
        x, y = (i % 10) * 47, (i // 10) * 47
        patches.append({"box": (x, y, x + 50, y + 50), "mask": mask, "partial": False})
        v, u = np.nonzero(mask)
        u += x
        v += y
        labels[v, u] = np.where(labels[v, u] == -1, i, -2)
        coords = np.column_stack((u, v))
        anchors.append(coords[:: (size + 1023) // 1024])
        expected.append(
            coords if size <= 512 else coords[np.linspace(0, size - 1, 512, dtype=int)]
        )
    index, xy, offsets, seen = native.sample_pixels(patches, labels.shape)
    assert np.any(index == -2)
    np.testing.assert_array_equal(index, labels)
    np.testing.assert_array_equal(xy, np.concatenate(expected))
    np.testing.assert_array_equal(offsets, np.cumsum([0, *map(len, expected)]))
    for a, b in zip(anchors, seen, strict=True):
        np.testing.assert_array_equal(a, b)
    patches[-1]["partial"] = True
    assert native.sample_pixels(patches, labels.shape) is None
    patches[-1]["partial"] = False
    patches[-1]["mask"] = np.ones((50, 49), bool)
    with pytest.raises(ValueError, match="mask"):
        native.sample_pixels(patches, labels.shape)


def test_rgb_moment_parity_on_edges_shadows_and_missing_depth(native):
    rng = np.random.default_rng(710)
    n, h, w = 100, 32, 48
    colors = rng.integers(0, 256, (512 * n, 3), dtype=np.int16)
    base = SimpleNamespace(rows=[{} for _ in range(n)], colors=colors)
    image = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    depth = np.ones((h, w), np.float32)
    depth[::8] = np.nan
    depth[:, ::7] = 0
    labels = rng.integers(-2, n, (h, w), dtype=np.int32)
    current = SimpleNamespace(
        labels=labels, rgb=image, view=SimpleNamespace(depth=depth)
    )
    samples = np.arange(len(colors), dtype=np.int64)
    ids = np.repeat(np.arange(n, dtype=np.int32), 512)
    target = np.tile(np.array([0, 0, w, h], np.int64), (n, 1))
    target[::3] = [3, 1, 35, 29]
    q = np.ones((len(samples), 3))
    q[:, 0] = rng.integers(-2, w + 3, len(samples)) + 0.5
    q[:, 1] = rng.integers(-2, h + 3, len(samples)) - 0.5
    q[::4, 2] = 0.997
    q[::5, 2] = 0.998
    q[::11, 2] = 0.01
    args = base, current, q, ids, samples, target
    expected = angle_survey._numpy_moments(*args)
    np.testing.assert_array_equal(native.moments(*args), expected)
    assert native.moments(base, current, q[:, :2], ids, samples, target) is None
    assert native.moments(base, current, q, ids[:, None], samples, target) is None
    assert native.moments(base, current, q, ids, samples, target[:, :3]) is None
    current.view.depth = depth.astype(float)
    assert native.moments(*args) is None
