"""Offline selection must see only geometry and local display IDs."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training.track_views import select_views

BOX = [0, 1, 10, 11]


def _row(*boxes):
    return {"tracks": [{"id": i, "box": box} for i, box in enumerate(boxes)]}


def test_gaps_end_runs_and_names_do_not():
    rows = [_row(BOX, BOX), _row(BOX), _row(BOX, BOX), _row(), _row(BOX)]
    expected = select_views(rows)
    assert [(r["id"], r["start"], r["stop"]) for r in expected] == [
        (0, 0, 3),
        (1, 0, 1),
        (1, 2, 3),
        (0, 4, 5),
    ]
    for t, row in enumerate(rows):
        row["matched"] = object()
        row["tracks"].reverse()
        for d in row["tracks"]:
            d.update(
                name="cup" if t == 1 else None,
                recognition=object(),
                confidence=object(),
                candidates=object(),
                truth=object(),
            )
    assert json.loads(json.dumps(select_views(rows), allow_nan=False)) == expected
    expected[0]["views"][0]["box"][0] = 5
    assert rows[0]["tracks"][1]["box"][0] == 0


def test_detail_time_and_motion_are_jointly_required():
    rows = [_row(BOX)] * 5 + [_row([60, 0, 80, 20]), _row([40, 0, 59, 19])]
    views = select_views(rows)[0]["views"]
    assert views == [{"frame": 5, "box": [60, 0, 80, 20]}, {"frame": 0, "box": BOX}]
    assert select_views(rows, limit=1)[0]["views"] == views[:1]
    assert select_views([_row(BOX)] * 10 + [_row([0, 1, 9.5, 11])])[0]["views"] == [
        {"frame": 0, "box": BOX}
    ]
    assert select_views([]) == []


def test_maximize_additional_detail_over_near_duplicates():
    rows = [_row([0, 0, 10, 10]), _row([1, 0, 11, 10]), _row([20, 0, 28, 8])]
    views = select_views(rows, min_gap=1)[0]["views"]
    assert [v["frame"] for v in views] == [0, 2]


@pytest.mark.parametrize(
    "values",
    [
        {"limit": 0},
        {"limit": True},
        {"min_gap": 0},
        {"min_gap": 1.2},
        {"max_iou": 1},
        {"max_iou": -1},
        {"max_iou": False},
        {"max_iou": float("nan")},
    ],
)
def test_invalid_selection_parameters(values):
    with pytest.raises(ValueError):
        select_views([], **values)


@pytest.mark.parametrize(
    "box",
    [
        None,
        [1, 2, 3],
        [0, 0, 0, 1],
        [2, 1, 0, 1],
        [True, 0, 2, 2],
        [-1, 0, 1, 1],
        [0, 0, 1, float("inf")],
        [0, 0, 1, float("nan")],
        [0, 0, 1e300, 1e300],
    ],
)
def test_invalid_boxes_fail_closed(box):
    with pytest.raises(ValueError):
        select_views([_row(box)])


def test_reject_ambiguous_or_incomplete_frames():
    with pytest.raises(ValueError, match="Duplicate"):
        select_views([{"tracks": _row(BOX)["tracks"] * 2}])
    with pytest.raises(ValueError):
        select_views([{"tracks": [{"id": True, "box": BOX}]}])
    with pytest.raises(TypeError):
        select_views([{}])


@given(
    stream=st.lists(st.one_of(st.none(), st.integers(0, 50)), max_size=80),
    limit=st.integers(1, 6),
    gap=st.integers(1, 10),
)
def test_every_observation_belongs_to_exactly_one_run(stream, limit, gap):
    rows = [_row() if x is None else _row([x, 1, x + 10, 11]) for x in stream]
    runs = select_views(iter(rows), limit=limit, min_gap=gap, max_iou=0.5)
    assert [i for r in runs for i in range(r["start"], r["stop"])] == [
        i for i, x in enumerate(stream) if x is not None
    ]
    for run in runs:
        assert run["start"] == 0 or stream[run["start"] - 1] is None
        assert run["stop"] == len(rows) or stream[run["stop"]] is None
        assert 1 <= len(run["views"]) <= limit
        for i, view in enumerate(run["views"]):
            t = view["frame"]
            assert run["start"] <= t < run["stop"]
            assert view["box"] == rows[t]["tracks"][0]["box"]
            for other in run["views"][:i]:
                assert abs(other["frame"] - t) >= gap
                overlap = max(0, 10 - abs(other["box"][0] - view["box"][0]))
                assert overlap / (20 - overlap) <= 0.5
