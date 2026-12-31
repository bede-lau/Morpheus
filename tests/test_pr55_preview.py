"""Exercise the paired preview fixture and the production identity scorer."""

import json
import runpy
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training import preview_memory

api = runpy.run_path(str(Path(__file__).parents[1] / "scripts/qa-pr55-preview.py"))


@settings(max_examples=4, deadline=None)
@given(st.integers(0, 2**32 - 1), st.integers(335, 700))
def test_frozen_mixed_and_full_replacement_arms(seed, fx):
    samples, donors = api["build_preview"](fx=fx, fy=fx + 5, seed=seed)
    initial = samples[0][1]
    assert sum(box is None for box in samples[1][1]) == 80
    # Stamp 3 returns to the exact enrollment camera.
    changed = [i for i, box in enumerate(samples[3][1]) if box != initial[i]]
    assert changed == list(range(80))
    channels = {"rgb", "depth", "intrinsics", "world_from_camera"}
    for (frame, _, _, pixels), donor in zip(samples[7:], donors, strict=True):
        np.testing.assert_array_equal(np.unique(pixels), np.arange(-1, 320))
        assert set(frame) == set(donor) == channels | {"stamp"}
        assert frame["stamp"] == donor["stamp"]
        for name in ("world_from_camera", "intrinsics"):
            np.testing.assert_array_equal(frame[name], donor[name])
        for view in (frame, donor):
            assert all(not view[name].flags.writeable for name in channels)
        assert not np.array_equal(frame["rgb"], donor["rgb"])


def test_same_detection_counts_cannot_hide_id_swaps_or_replacement_reuse():
    fixture = api["build_preview"](fx=505, fy=510)
    good = api["run_preview"](fixture, preview_memory)
    json.dumps(good, allow_nan=False)
    assert good["passed"] and good["initial"] == good["total"] == 320
    assert good["survivors"] == 308 and good["movers"] == 68
    assert good["stationary"] == 240
    assert good["retained"] == len(good["pairs"]) == 240 + good["moved"]
    assert 0 < good["moved"] <= 68
    assert good["revisit_abstentions"] == 308 - good["revisit_verified"]
    assert good["unretained"] == 308 - good["retained"]
    assert good["reuse_by_exposure"] == [0, 0]
    assert len(good["all_camera_ms"]) == 11 and min(good["all_camera_ms"]) > 0

    # Change only the grading truth on the primary. Raw ID totals are identical.
    samples, _ = fixture
    frame, boxes, _, pixels = samples[5]
    boxes = boxes.copy()
    boxes[80], boxes[81] = boxes[81], boxes[80]
    owners = np.where(pixels == 80, 81, np.where(pixels == 81, 80, pixels))
    altered = list(samples)
    altered[5] = frame, boxes, None, owners
    # Deliberately replay the originals as donors to force positive claims.
    bad = api["run_preview"]((altered, [s[0] for s in samples[7:]]), preview_memory)
    assert not bad["passed"]
    assert bad["initial_pairs"] == good["initial_pairs"]
    assert bad["retained"] == good["retained"] - 2
    assert bad["unretained"] == good["unretained"] + 2
    assert bad["revisit_abstentions"] == good["revisit_abstentions"]
    enrolled = dict(good["initial_pairs"])
    assert set(bad["wrong_ids"]) == {enrolled[80], enrolled[81]}
    assert min(bad["reuse_by_exposure"]) >= 240
    assert bad["donor_reuse"] == sum(bad["reuse_by_exposure"])
