"""Matching caption text cannot establish that both crops show one object."""

import runpy
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pipeline.training.track_views import (
    extract_context_crop,
    is_occluded_or_low_quality,
    score_crop_quality,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
prepare = runpy.run_path(str(SCRIPTS / "inspect-track-views.py"))["prepare"]
agree = runpy.run_path(str(SCRIPTS / "name-camera-crops.py"))["agree_temporal_names"]


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("shift", "flask"),
        ("brighter", "flask"),
        ("gradual", "flask"),
        ("turn", "flask"),
        ("unrelated", "unknown"),
        ("occluded", "unknown"),
        ("temporary_swap", "unknown"),
        ("disputed", "unknown"),
        ("same_palette", "unknown"),
        ("temporary_same_palette", "unknown"),
    ],
)
def test_temporal_pair_requires_compatible_pixels(tmp_path, change, expected):
    output = tmp_path / "temporal"
    output.mkdir()
    rows, frames = [], []
    y, x = np.indices((48, 48))
    warm = np.array([[115, 24, 24], [240, 190, 55]])
    cool = np.array([[5, 22, 130], [40, 215, 230]])
    for t in range(5):
        left = 20 + 3 * t
        box = [left, 20, left + 48, 68]
        rows.append({"tracks": [{"id": 1, "box": box}]})
        frame = np.full((88, 104, 3), 100, np.uint8)
        patch = frame[20:68, left : left + 48]
        pattern = ((x + t // 2) // 8 + y // 8) % 2
        colors = warm + (cool - warm) * t / 4 if change == "gradual" else warm
        patch[:] = colors[pattern]
        if change == "turn":
            # A plain face comes gradually into view across a textured item.
            patch[12:36, 12 : min(36, 12 * t)] = warm.mean(axis=0)
        if t == 2:
            if change == "temporary_swap":
                patch[:] = cool[pattern]
            elif change == "disputed":
                rows[-1]["tracks"][0]["identity_disputed"] = True
            elif change == "temporary_same_palette":
                patch[:] = warm[y // 4 % 2]
        if t == 4:
            if change == "brighter":
                patch[:] = np.minimum(patch.astype(int) + 30, 255)
            elif change == "unrelated":
                patch[:] = cool[y // 4 % 2]
            elif change == "same_palette":
                patch[:] = warm[y // 4 % 2]
            elif change == "occluded":
                patch[:, 5:-5] = 37
        # Every frame independently passes the native quality gates.
        assert not is_occluded_or_low_quality(score_crop_quality(frame, box))
        frames.append(frame)
        Image.fromarray(frame).save(tmp_path / f"{t}.png")

    (baseline,) = prepare(tmp_path, rows, temporal_context=True)
    assert [v["frame"] for v in baseline["views"]] == [0, 4]
    (run,) = prepare(
        tmp_path, rows, output, temporal_context=True, consistent_pairs=True
    )
    assert (run["id"], run["start"], run["stop"]) == (1, 0, 5)

    # Script identical replies for every admitted exposure, even on unrelated views.
    assert agree(["flask"] * len(run["views"])) == expected
    if expected == "unknown":
        assert run["views"] == []
        assert not list(output.iterdir())
    else:
        assert run == baseline
        for view in run["views"]:
            crop = extract_context_crop(frames[view["frame"]], view["box"])
            assert view["crop"] == sha256(crop.tobytes()).hexdigest() + ".png"
            with Image.open(output / view["crop"]) as staged:
                assert staged.tobytes() == crop.tobytes()
