"""A newly vacated shelf can supply a twin to a previously empty slot."""

import pytest
from test_survey_lookalikes import _exposure

from pipeline.training.preview_memory import PersistentPreview


def _frame(stamp, staggered, distinct):
    layout = ((486, 486, 260), (561, 561, 69))
    colors = [(190, 140, 30), (50, 200, 120) if distinct else (190, 140, 30)]
    frame, _ = _exposure(
        stamp, layout, colors, 0, omit_upper=staggered and stamp >= 2, swap=not distinct
    )
    if staggered and stamp == 1:
        # The upper spool stays until the very frame that refills the lower
        # slot. The camera is unchanged between stamps zero and one.
        first, _ = _exposure(0, layout, colors, 0)
        for key in ("rgb", "depth"):
            frame[key][:220, 450:] = first[key][:220, 450:]
    elif not staggered:
        # Removing two unrelated patches puts the reference just below
        # the 96-region threshold for dense footprint comparisons.
        frame["rgb"][18:46, 25:112] = 100
        frame["depth"][18:46, 25:112] = 1
    return frame


def _spools(report):
    rows = [r for r in report["regions"] if r["box"][0] >= 450]
    return [r["preview_id"] for r in sorted(rows, key=lambda r: r["box"][1])]


@pytest.mark.parametrize("staggered", [False, True], ids=["sparse", "staggered"])
@pytest.mark.parametrize("distinct", [False, True], ids=["swap_twins", "originals"])
def test_cleared_shelf_identity_survives_reopen(tmp_path, staggered, distinct):
    def reopen():
        return PersistentPreview(tmp_path / "room.sqlite", "room", history=True)

    room = reopen()
    first = room(0, _frame(0, staggered, distinct))
    assert len(first["regions"]) == (97 if staggered else 95)
    upper, lower = _spools(first)
    assert upper is not None and lower is not None and upper != lower
    gap = room(1, _frame(1, staggered, distinct))
    assert _spools(gap) == ([upper] if staggered else [])

    def inventory():
        return {r["preview_id"]: r for r in room.inventory()["records"]}

    # Reopen immediately before a possible identity transfer, then again
    # after the newly observed vacancy should have been persisted.
    room = reopen()
    prior = inventory()
    assert prior[lower]["reference_cleared"]
    assert prior[upper]["reference_cleared"] is not staggered
    assert not prior[upper]["current"] and not prior[lower]["current"]
    for stamp in (2, 3, 4):
        report = room(stamp, _frame(stamp, staggered, distinct))
        visible = [lower] if staggered else [upper, lower]
        assert _spools(report) == (visible if distinct else [None] * len(visible))
        records = inventory()
        for key in (upper, lower):
            recovered = distinct and key in visible
            assert records[key]["current"] is recovered
            assert records[key]["reference_cleared"] is not recovered
            if recovered:
                assert records[key]["last_seen"] == stamp
            else:
                assert records[key]["last_seen"] == prior[key]["last_seen"]
                assert records[key]["position"] == prior[key]["position"]
        if stamp in (2, 4):
            room = reopen()
            restored = inventory()
            for key in (upper, lower):
                assert restored[key] == dict(records[key], current=False)
