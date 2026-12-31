"""Small scalar vote oracle for the batched RGB-D projection path."""

from collections import Counter

import numpy as np
import pytest

from pipeline.training import angle_survey as survey


def _frame(depth, offset=0.0):
    h, w = depth.shape
    pose = np.eye(4)
    pose[0, 3] = offset / 100
    return {
        "rgb": np.full((h, w, 3), 105, np.uint8),
        "depth": depth,
        "intrinsics": np.array([[100, 0, w / 2], [0, 100, h / 2], [0, 0, 1]]),
        "world_from_camera": pose,
    }


def _patch(x, y, mask):
    h, w = mask.shape
    return {"box": (x, y, x + w, y + h), "partial": False, "mask": mask}


@pytest.mark.parametrize("count", [511, 512, 513, 1024, 1025, 3073])
def test_anchor_sampling_agrees_with_individual_surfaces(monkeypatch, count):
    rng = np.random.default_rng(96)
    frame = _frame(rng.uniform(0.9, 1.1, (96, 160)).astype("f4"))
    c, s = np.cos(0.41), np.sin(0.41)
    frame["world_from_camera"][:2, :2] = [[c, -s], [s, c]]
    patches = [
        _patch(3, 5, np.ones((16, 16), bool)),
        _patch(32, 8, rng.permutation(4096).reshape(64, 64) < count),
        _patch(100, 3, np.ones((47, 39), bool)),
    ]
    monkeypatch.setattr(survey, "regions", lambda *a, **kw: patches)
    capture = survey._Capture(frame)
    for row in capture.rows:
        anchor, span = capture.view.surface(row["box"], row["mask"])
        assert np.array(row["position"]).tobytes() == np.array(anchor).tobytes()
        assert np.array(row["visible_span"]).tobytes() == np.array(span).tobytes()
    assert np.diff(capture.offsets).tolist() == [256, min(count, 512), 512]


def _reference(a, b):
    # Retain the exact two matrix products and unrounded projection. Count
    # each valid, owned ray independently of the optimized gather layout.
    q = (a.world - b.view.origin) @ b.view.rotation @ b.view.k.T
    z = q[:, 2]
    uv = q[:, :2] / np.maximum(z[:, None], 0.01)
    h, w = b.labels.shape
    hits, clear, clouds = {}, set(), {}
    for i in range(len(a.rows)):
        ids = np.flatnonzero(a.source == i)
        votes = Counter()
        free = contradictions = 0
        for j in ids:
            if not z[j] > 0.01 or not np.isfinite(uv[j]).all():
                continue
            x, y = map(int, np.rint(uv[j]))
            if not (0 <= x < w and 0 <= y < h):
                continue
            free += int(b.near[y, x] > z[j] + 0.008)
            contradictions += int(b.near[y, x] > z[j] + 0.004)
            k = b.labels[y, x]
            if (
                k >= 0
                and abs(b.view.depth[y, x] - z[j]) < 0.003
                and np.max(np.abs(b.rgb[y, x] - a.colors[j])) <= 18
            ):
                votes[int(k)] += 1
        if free >= max(24, 0.6 * len(ids)):
            clear.add(i)
        if not votes or contradictions > max(2, 0.02 * len(ids)):
            continue
        winner, best = votes.most_common(1)[0]
        if best < max(12, 0.18 * len(ids)) or sum(votes.values()) > best * 1.12:
            continue
        hits[i] = winner
        x, y, u, v = b.rows[winner]["box"]

        def inside(xy, x=x, y=y, u=u, v=v):
            return x - 2 <= xy[0] < u + 2 and y - 2 <= xy[1] < v + 2

        owned = [j for j in ids if z[j] > 0.01 and inside(uv[j])]
        anchor = (a.rows[i]["position"] - b.view.origin) @ b.view.rotation @ b.view.k.T
        if (
            100 * len(owned) >= 85 * len(ids)
            and anchor[2] > 0.01
            and inside(anchor[:2] / anchor[2])
        ):
            clouds[i] = a.world[owned]
    return hits, clear, clouds


@pytest.mark.parametrize("offset", [0, 0.5, -0.5, 3.5, -11.5])
@pytest.mark.parametrize("holes", [True, False])
def test_bidirectional_votes_preserve_ambiguity_clearance_and_ties(offset, holes):
    a = _frame(np.ones((48, 96), np.float32))
    b = _frame(a["depth"].copy(), offset)
    patches = [_patch(x, 10, np.ones((12, 12), bool)) for x in (2, 24, 48, 77)]
    b["depth"][7:26, 72:] = 1.01
    b["rgb"][10:15, 24:36] += 18
    b["rgb"][15:17, 24:36] += 19
    if holes:
        patches.append(_patch(52, 13, np.ones((12, 12), bool)))
        b["depth"][14:18, 26:30] = np.nan
        a["depth"][9:13, 6:14] = 0.0
    left, right = [survey._Capture(frame, patches=patches) for frame in (a, b)]
    for source, target in ((left, right), (right, left)):
        expected, vacant, clouds = _reference(source, target)
        cleared, overlaps = set(), {}
        actual = source.matches(target, cleared=cleared, overlaps=overlaps)
        assert actual == expected and cleared == vacant
        assert overlaps.keys() == clouds.keys()
        for key, cloud in overlaps.items():
            assert cloud.tobytes() == clouds[key].tobytes()
