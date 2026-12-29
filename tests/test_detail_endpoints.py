"""Higher-resolution geometry must stay separate from native camera evidence."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from test_angle_survey import exposure, live_mapper

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-survey-translation.py")
)


def detail(frame):
    high = dict(frame)
    high["intrinsics"] = (
        np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]) @ frame["intrinsics"]
    )
    for key in ("depth", "rgb"):
        high[key] = frame[key].repeat(2, 0).repeat(2, 1)
    # Independent subpixel variation in the high-resolution capture.
    high["rgb"][::2, ::2, 0] += 1
    return high


@pytest.mark.parametrize("isolated", [True, False])
def test_preview_only_gets_detail_and_survives_return(isolated):
    with live_mapper(
        latest_keyframe=True, geometry_preview=True, isolated_preview=isolated
    ) as mapper:
        first = exposure()
        high = detail(first)
        job = mapper.submit(**first, preview_detail=high, boxes=[])
        high["depth"].fill(0)
        (row,) = job.preview.result(timeout=8)["regions"]
        assert row["preview_id"] and row["box"][2] > 160
        assert all(
            r["box"][2] <= 160 for r in job.mapped.result(timeout=8)["detections"]
        )
        bad = detail(exposure(1))
        with pytest.raises(ValueError):
            mapper.submit(**exposure(2), preview_detail=bad, boxes=[])
        back = mapper.submit(**exposure(3), boxes=[])
        (recovered,) = back.preview.result(timeout=8)["regions"]
        assert recovered["preview_id"] == row["preview_id"]
        assert recovered["box"][2] <= 160
        back.result(timeout=8)


def test_no_silent_drop_and_no_detail_without_sensor():
    with (
        live_mapper(latest_keyframe=True) as mapper,
        pytest.raises(ValueError, match="geometry_preview"),
    ):
        mapper.submit(**exposure(), boxes=[], preview_detail=detail(exposure()))
    with pytest.raises(ValueError, match="sensor"):
        api["trial"](None, [], 0, True, grade_geometry=True, detail_draw=lambda: None)


def test_detail_uses_real_time_and_keeps_native_route(monkeypatch):
    route = {s: (exposure(s), [], {}, None) for s in (0, 2, 9)}
    seen = []

    def render(draw, pieces, t, *, camera, sensor_k, owner_maps, robot_detail):
        assert robot_detail
        seen.append((pieces, t))
        high = detail(exposure(9 if t else 0))
        high["stamp"] = t
        owner_maps[t] = np.full((320, 320), t)
        return high, [t], {t: 1}

    monkeypatch.setitem(api["scene"], "render", render)
    result = api["_detail_endpoints"](route, None, "before", "after")
    assert seen == [("before", 0), ("after", 7)]
    assert result[2] is route[2]
    assert result[9][0]["stamp"] == 9
    assert result[9][0]["depth"].shape == (320, 320)
    assert result[9][3][0, 0] == 7
    assert route[9][0]["depth"].shape == (160, 160)
