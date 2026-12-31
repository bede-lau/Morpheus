"""Each sensor must independently avoid new native names and ID errors."""

import json
import runpy
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/summarize-mapper-return.py"
api = runpy.run_path(str(SCRIPT))
summarize = api["summarize"]
EVENT = [5, [6, 9, 10, 14], "mug"]


def report(seed=7, count=1, *, linked=False):
    views = [
        {"wrong": [], "extra_ids": 2, "original_moved_owners": [1] if t >= 3 else []}
        for t in range(7)
    ]
    result = {
        "seed": seed,
        "native": views,
        "suggestions": [EVENT] * count,
        "history_roundtrip": True,
        "passed": True,
        "return_seconds": 7.5,
    }
    if linked:
        result["native_roundtrip"] = True
        for view in views:
            view["invalid_links"] = 0
    return result


def test_a_one_frame_recovery_does_not_imply_continuity_or_size():
    sample = report(linked=True)
    sample["native"][5]["original_moved_owners"] = [1, 3, 4]
    sample["native"][6]["original_moved_owners"] = [1, 5]
    sample["measured"] = [3, 6]
    totals = summarize([report()], [sample])["candidate"]
    assert totals["moved_originals"] == 4
    assert totals["primary_originals"] == 3
    assert totals["also_seen_from_side"] == 1
    assert totals["also_measured"] == 1
    assert totals["final_originals"] == 2


def test_no_pooling_or_deduplicating_names_across_runs():
    left = [report(7, 2), report(8, 1)]
    right = [report(7, 1, linked=True), report(8, 2, linked=True)]
    right[0]["native"][5]["original_moved_owners"] = [1, 3]
    out = json.loads(json.dumps(summarize(left, right)))
    assert not out["passed"] and out["runs"][0]["passed"]
    assert out["runs"][0]["missing_suggestions"] == [EVENT]
    assert out["runs"][1]["new_suggestions"] == [EVENT]
    assert out["new_suggestions"] == out["missing_suggestions"] == 1
    assert out["candidate"]["moved_originals"] == 3
    assert out["candidate"]["duplicate_id_exposures"] == 16
    assert out["candidate"]["return_seconds"] == 15


@pytest.mark.parametrize(
    "event", [[4, EVENT[1], "mug"], [5, [5, 9, 10, 14], "mug"], [5, EVENT[1], "cup"]]
)
def test_any_change_of_stamp_box_or_word_is_new(event):
    row = report(linked=True)
    row["suggestions"] = [event]
    result = summarize([report()], [row])
    assert not result["passed"]
    assert result["new_suggestions"] == result["missing_suggestions"] == 1


@pytest.mark.parametrize(
    "field", ["wrong", "link", "native_roundtrip", "passed", "history_roundtrip"]
)
def test_identity_and_restart_faults_fail_even_without_names(field):
    row = report(count=0, linked=True)
    if field == "wrong":
        row["native"][0]["wrong"] = [[33, 1, 6]]
    elif field == "link":
        row["native"][5]["invalid_links"] = 1
    else:
        row[field] = False
    assert not summarize([report(count=0)], [row])["passed"]


@pytest.mark.parametrize(
    "left,right",
    [([], []), ([7], []), ([7, 7], [7, 7]), ([7, 8], [8, 7]), ([7], [True])],
)
def test_ambiguous_pairing_is_rejected(left, right):
    with pytest.raises(ValueError):
        summarize([report(i) for i in left], [report(i, linked=True) for i in right])


@pytest.mark.parametrize(
    "events",
    [None, [[7, EVENT[1], "cup"]], [[0, [2, 1, 1, 3], "cup"]], [[0, EVENT[1], " "]]],
)
def test_missing_or_bad_advisories_are_not_abstentions(events):
    row = report(linked=True)
    row.pop("suggestions")
    if events is not None:
        row["suggestions"] = events
    with pytest.raises(ValueError):
        summarize([report()], [row])


def test_cli_preserves_abstentions_and_rejects_duplicate_keys(
    tmp_path, monkeypatch, capsys
):
    files = [tmp_path / f"{i}.jsonl" for i in range(2)]
    for i, path in enumerate(files):
        path.write_text(
            "".join(json.dumps(report(n, 0, linked=bool(i))) + "\n" for n in range(10))
        )
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *map(str, files), "--require-ten"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert done.value.code == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passed"] and out["candidate"]["suggestions"] == 0
    files[1].write_text('{"seed":1,"seed":1}\n')
    with pytest.raises(ValueError, match="Duplicate"):
        api["read"](files[1])


def test_require_the_same_sensor_and_vocabulary_in_the_same_order():
    a = dict(report(), sensor_sha256="1" * 64, vocabulary_sha256="2" * 64)
    b = dict(report(linked=True), sensor_sha256="1" * 64, vocabulary_sha256="2" * 64)
    assert summarize([a], [b])["distinct_sensor_files"] == 1
    for fault in (
        {"sensor_sha256": "0" * 64},
        {"vocabulary_sha256": "a" * 64},
        {"link_returns": False},
        {"revisit": {}},
    ):
        with pytest.raises(ValueError):
            summarize([a], [{**b, **fault}])
    with pytest.raises(ValueError):
        summarize([b], [b])
    with pytest.raises(ValueError):
        summarize(
            [dict(a, seed=i) for i in range(10)],
            [dict(b, seed=i) for i in range(10)],
            require_ten=True,
        )
