from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import angle_survey as fast
from pipeline.training import survey_votes as v


def test_limits():
    if v.kernel() is None:
        pytest.skip("Native compiler unavailable")
    n, h, w = 96, 24, 320
    y = np.repeat(np.arange(4, 20), w - 2)
    x = np.tile(np.arange(1, w - 1), 16)
    count = 48 * n
    p = np.c_[x[:count], y[:count]]
    source = np.repeat(np.arange(n, dtype=np.int32), 48)
    rays = np.diag([1.0, 1.0, -1.0])
    d = np.ones((h, w), np.float32)
    rgb = np.full((h, w, 3), 100, np.uint8)
    levels = [{"support_z": 0.0} for _ in range(n)]
    levels[7] = {"support_z": None}
    levels[8] = {"support_z": np.nan}
    levels[9] = {"support_z": 0.001000000001}
    levels[10] = {"support_z": 0.001}
    a = SimpleNamespace(
        rows=levels, source=source, colors=np.full((len(p), 3), 100, np.int16)
    )
    labels = np.full((h, w), -1, np.int32)
    view = SimpleNamespace(origin=np.array([0.0, 0.0, 1.0]), rays=rays, depth=d)
    b = SimpleNamespace(view=view, near=d.copy(), rgb=rgb, labels=labels, rows=[{}] * n)
    for j, dx in enumerate((0.0, 0.5, -0.5, 1.0, -1.0, 2.5, -2.5)):
        q = np.ones((len(p), 3))
        q[:, 2] = 0.995
        q[: 4 * 48 : 48, 2] = 0.997
        q[4 * 48 : 7 * 48 : 48, 2] = 0.991
        q[:, :2] = (p + [dx, 0]) * q[:, 2:]
        q[0, 0] = 0.0
        q[48, 1] = (h - 1) * q[48, 2]
        q[96, 0] = w * q[96, 2]
        q[144, 1] = -q[144, 2]
        q[192, 2] = 0.01
        d[4, 241] = np.nan
        d[4, 289] = 0
        for k in [11, 12]:
            pos = 48 * k
            xx, yy = p[pos]
            labels[yy, xx] = k
            d[yy, xx] = 0.995
            b.rgb[yy, xx, 0] = 118 if k == 11 else 119
        assert v.projected(a, b, q.ravel()) is None
        wrong_source = SimpleNamespace(**{**vars(a), "source": source[:, None]})
        assert v.projected(wrong_source, b, q) is None
        native = v.projected(a, b, q)
        assert native is not None
        votes, totals, free, contradictions, clean = native
        a._bare_support = fast._Capture._bare_support.__get__(a)
        cleared = set()
        _pixels, v2, t2, f2, c2 = fast._Capture._counts(a, b, q, q[:, 2], cleared)
        assert cleared == set(
            np.flatnonzero((clean >= np.maximum(48, totals * 0.9)) & ~votes.any(axis=1))
        )
        if j == 0:
            assert 10 in cleared and 12 not in cleared
            assert not set(range(10)) & cleared and 11 not in cleared
        for x1, x2 in zip((votes, totals, free, contradictions), (v2, t2, f2, c2)):
            np.testing.assert_array_equal(x1, x2)


def test_reject_unsafe_dense_buffers():
    if v.kernel() is None:
        pytest.skip("Native compiler unavailable")
    view = SimpleNamespace(depth=np.ones((64, 64), np.float32), rays=np.eye(3))
    mask = np.ones((6, 6), bool)
    patches = [{"mask": mask, "box": (0, 0, 6, 6)} for _ in range(96)]
    for invalid in (
        {"box": (2, 3, 4)},
        {"box": (0, 0, 99, 6)},
        {"mask": mask.T[:5]},
        {"mask": mask.astype(int)},
    ):
        with pytest.raises(ValueError):
            v.connected(view, [{**patches[0], **invalid}, *patches[1:]])
    q = np.ones((5, 3))
    source = np.zeros(5, np.int32)
    winner = np.zeros(1, np.int64)
    boxes = np.array([[0, 0, 1, 1]])
    for args in (
        (q[:, 0], source, winner, boxes),
        (q, source[:, None], winner, boxes),
        (q, source, winner[:, None], boxes),
        (q, source, winner, boxes[:, :3]),
    ):
        with pytest.raises(ValueError):
            v.inside(*args)
    a = SimpleNamespace(rows=[{}], world=q, offsets=np.array([0, 5]), source=source)
    lo = np.full((1, 2), np.inf)
    hi = -lo
    valid = np.zeros(1, bool)
    lo.flags.writeable = False
    v.extents(a, lo, hi, valid)
    assert np.isinf(lo).all() and np.isinf(hi).all()
