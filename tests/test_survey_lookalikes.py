"""A shelf exchange must not turn viewpoint into evidence of identity."""

import numpy as np
import pytest
from test_surface_footprints import scene

from pipeline.training.angle_survey import AngleSurvey, _Capture


def _spool(frame, x, y, support, color):
    """Ray-cast an 80 mm cylinder with a wider foot, in the calibrated frame."""
    camera = frame["world_from_camera"][0, 3]
    # x, y locate the top centre in the *initial* camera. Subsequent views
    # of a returned object must keep its physical position fixed.
    top, foot = 0.92 - support, 0.99 - support
    center = np.array([(x - 320) / 490, (y - 230) / 490]) * top
    center[0] -= camera
    py, px = np.mgrid[y - 50 : y + 45, x - 55 : x + 60]
    rays = np.stack(((px - 320) / 490, (py - 230) / 490), axis=2)
    a = (rays**2).sum(2)
    b = rays @ center
    disc = b**2 - a * (center @ center - 0.017**2)
    root = np.sqrt(np.maximum(disc, 0))
    front = np.maximum((b - root) / a, top)
    body = (disc > 0) & ((b + root) / a >= top) & (front < foot)
    base = ((rays * foot - center) ** 2).sum(2) < 0.028**2
    mask = body | base
    ys, xs = py[mask], px[mask]
    frame["depth"][ys, xs] = np.where(body, front, foot)[mask]
    frame["rgb"][ys, xs] = color
    left, right = int(xs.min()), int(xs.max()) + 1
    upper, lower = int(ys.min()), int(ys.max()) + 1
    cropped = np.zeros((lower - upper, right - left), bool)
    cropped[ys - upper, xs - left] = True
    return {
        "box": (left, upper, right, lower),
        "mask": cropped,
        "partial": False,
        "support_z": support,
    }


def _exposure(stamp, layout, colors, upper_light, *, omit_upper=False, swap=True):
    # 100 other objects remain in place, activating dense competition.
    frame, patches = scene(stamp, camera=max(0, stamp - 2) * 4)
    frame["depth"][:220, 450:] = 0.78
    if stamp != 1:  # Empty shelves between the original and the return.
        for shelf, (start, end, y) in enumerate(layout):
            if omit_upper and shelf == 1:
                continue
            identity = shelf if stamp == 0 or not swap else 1 - shelf
            x = start if stamp == 0 else end
            # The illumination stays with the shelf while the spool moves.
            rgb = tuple(channel + shelf * upper_light for channel in colors[identity])
            patches.append(_spool(frame, x, y, shelf * 0.22, rgb))
    return frame, patches


def _replay(layout, colors, *, upper_light=0, lose_upper=False, swap=True):
    first, patches = _exposure(0, layout, colors, upper_light)
    detections = [
        {**row, "id": i + 1, "depth_proposal": True}
        for i, row in enumerate(_Capture(first, patches=patches).rows)
    ]
    survey = AngleSurvey(
        {"stamp": 0, "detections": detections},
        first,
        follow_moves=True,
        _patches=patches,
    )
    for stamp in range(1, 5):
        omit_upper = lose_upper and stamp >= 3
        frame, patches = _exposure(
            stamp, layout, colors, upper_light, omit_upper=omit_upper, swap=swap
        )
        rows = survey.observe(frame, _patches=patches)["detections"]
        if stamp > 1:
            assert len(rows) == (101 if omit_upper else 102)
            yield rows[100:]


@pytest.mark.parametrize("upper_light", [0, 12, 22, -22])
def test_identical_spools_on_different_shelves_do_not_trade_ids(upper_light):
    # The two complete silhouettes disagree by several mm due to perspective.
    # Following the shelf rather than the item would attach 101 to the wrong one.
    layout = ((486, 535, 260), (561, 509, 69))
    for lower, upper in _replay(layout, [(190, 140, 30)] * 2, upper_light=upper_light):
        assert lower["id"] is None and upper["id"] is None


def test_distinct_spool_can_be_recovered_on_the_other_shelf():
    layout = ((482, 557, 305), (482, 557, 100))
    returns = list(_replay(layout, [(190, 140, 30), (50, 200, 120)]))
    for lower, upper in returns:
        assert lower["id"] in (None, 102)
        assert upper["id"] in (None, 101)
    final = returns[-1][1]
    assert final["id"] == 101
    assert final["translation_m"][2] == pytest.approx(0.22)


@pytest.mark.parametrize("lose_upper", [True, False])
def test_losing_a_copy_or_reoccupying_its_slot_does_not_prove_identity(lose_upper):
    # Stamp 1 clears both slots. In the first case the upper spool disappears
    # after stamp 2, including its RGB, depth and proposal. In the second case
    # the twins occupy each other's original positions.
    layout = (
        ((486, 535, 260), (561, 509, 69))
        if lose_upper
        else ((486, 486, 260), (561, 561, 69))
    )
    for rows in _replay(layout, [(190, 140, 30)] * 2, lose_upper=lose_upper):
        assert all(row["id"] is None for row in rows)


def test_distinct_spools_returning_to_their_own_slots_keep_ids():
    layout = ((486, 486, 260), (561, 561, 69))
    colors = [(190, 140, 30), (50, 200, 120)]
    for rows in _replay(layout, colors, swap=False):
        assert [r["id"] for r in rows] == [101, 102]
