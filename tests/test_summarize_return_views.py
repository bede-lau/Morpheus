"""Paired positive and replacement controls share everything until restart."""

import json
import runpy
import sys
from copy import deepcopy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/summarize-return-views.py"
summarize = runpy.run_path(str(SCRIPT))["summarize"]


def pair(seed=1):
    views = [
        {
            "original_moved_owners": [],
            "wrong": [],
            "invalid_links": 0,
            "extra_ids": 0,
            "registered_ids": [],
            "registered_owners": [],
        }
        for _ in range(10)
    ]
    views[3]["original_moved_owners"] = [4]
    views[5].update(
        original_moved_owners=[1, 3], registered_ids=[42, 43], registered_owners=[1, 3]
    )
    views[6]["original_moved_owners"] = [3]
    views[7]["original_moved_owners"] = [1]  # Close primary, not a side.
    left = {
        "seed": seed,
        "sensor_sha256": f"{seed:064x}",
        "vocabulary_sha256": "a" * 64,
        "link_returns": True,
        "native": views,
        "passed": True,
        "return_seconds": 5,
        "native_roundtrip": True,
        "history_roundtrip": True,
        "close_exposures": 3,
        "preview_faults": {"wrong_owner": 0},
        "suggestions": [],
        "history_audit": dict.fromkeys(
            ("wrong", "wrong_measurements", "missing", "replacements"), 0
        ),
        "preview": {"errors": 0, "side_identity_errors": 0},
        "extra": [],
        "revisit": {
            "stamp": 10,
            "wrong": [],
            "passed": True,
            "false_reuse": 0,
            "false_reuse_ids": [],
            "suggestions": [],
            "primary_moved_owners": [1, 3],
            "original_moved_owners": [3, 4],
            "reacquired": 1,
            "reacquired_owners": [3],
        },
    }
    right = deepcopy(left)
    right["replace_on_revisit"] = True
    right["revisit"].update(
        original_moved_owners=[],
        reacquired=0,
        reacquired_owners=[],
        challenged=68,
        linked_visible=1,
        linked_visible_ids=[42],
        linked_visible_owners=[1],
        linked_reuse_ids=[],
        preview_reuse=0,
    )
    return left, right


def test_owner_denominators_and_side_excludes_close_primary():
    out = summarize(*zip(pair(), pair(2), strict=True))
    assert out["passed"] and out["distinct_sensor_files"] == 2
    assert out["moved_originals"] == 6 and out["primary_originals"] == 4
    assert out["linked"] == out["revisit_eligible"] == out["revisit_originals"] == 4
    assert (
        out["reacquired"]
        == out["linked_reacquired"]
        == out["linked_seen_from_side"]
        == 2
    )
    assert out["linked_visible"] == 2
    assert out["revisit_offset_mm"] == 0


def test_matching_offset_summary():
    a, b = pair()
    for row in (a, b):
        row["revisit_offset_mm"] = row["revisit"]["offset_mm"] = -12.5
    assert summarize([a], [b])["revisit_offset_mm"] == -12.5
    with pytest.raises(ValueError, match="offset"):
        summarize(*zip((a, b), pair(2), strict=True))


@pytest.mark.parametrize("offset", [None, False, float("nan"), float("inf"), 12.5])
def test_one_sided_or_invalid_offsets_rejected(offset):
    a, b = pair()
    b["revisit_offset_mm"] = b["revisit"]["offset_mm"] = offset
    with pytest.raises(ValueError, match="offset"):
        summarize([a], [b])
    b["revisit_offset_mm"] = 0
    with pytest.raises(ValueError, match="offset"):
        summarize([a], [b])


@pytest.mark.parametrize(
    "key",
    [
        "sensor_sha256",
        "vocabulary_sha256",
        "seed",
        "link_returns",
        "replace_on_revisit",
    ],
)
def test_reject_mismatched_pairs(key):
    a, b = pair()
    b[key] = (
        False
        if key.endswith(("returns", "revisit"))
        else (2 if key == "seed" else "f" * 64)
    )
    with pytest.raises(ValueError):
        summarize([a], [b])


@pytest.mark.parametrize(
    "fault", ["id", "exposed", "count", "primary", "duplicate", "order", "short"]
)
def test_bad_link_and_coverage_evidence(fault):
    a, b = pair()
    if fault == "id":
        b["native"][5]["registered_ids"].reverse()
    elif fault == "exposed":
        b["revisit"]["linked_visible_owners"] = [3]
    elif fault == "count":
        a["revisit"]["reacquired"] = 2
    elif fault == "primary":
        a["revisit"]["primary_moved_owners"] = [1]
    with pytest.raises(ValueError):
        if fault == "order":
            summarize([a, pair(2)[0]], [pair(2)[1], b])
        elif fault == "short":
            summarize([a], [])
        elif fault == "duplicate":
            summarize([a, a], [b, b])
        else:
            summarize([a], [b])


@pytest.mark.parametrize(
    "fault",
    ["linked", "preview", "wrong", "link", "history", "name", "exposure", "lost"],
)
def test_no_incorrect_or_empty_batch(fault):
    a, b = pair()
    if fault == "linked":
        b["revisit"].update(linked_reuse_ids=[42], false_reuse=1, false_reuse_ids=[42])
    elif fault == "preview":
        b["revisit"]["preview_reuse"] = 1
    elif fault == "wrong":
        a["native"][3]["wrong"] = [[1, 3, 4]]
    elif fault == "link":
        b["native"][5]["invalid_links"] = 1
    elif fault == "history":
        a["history_audit"]["replacements"] = 1
    elif fault == "name":
        b["revisit"]["suggestions"] = [[10, [1, 2, 3, 4], "mug"]]
    elif fault == "exposure":
        b["revisit"].update(
            linked_visible=0, linked_visible_ids=[], linked_visible_owners=[]
        )
    else:
        a["revisit"].update(reacquired=0, reacquired_owners=[])
    assert not summarize([a], [b])["passed"]


def test_full_cli(tmp_path, monkeypatch, capsys):
    paths = [tmp_path / name for name in ("control.jsonl", "swaps.jsonl")]
    for i, path in enumerate(paths):
        path.write_text("".join(json.dumps(pair(seed)[i]) + "\n" for seed in range(10)))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *map(str, paths), "--require-ten"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert done.value.code == 0 and json.loads(capsys.readouterr().out)["linked"] == 20


def test_disjoint_coverage_within_and_across_seeds():
    a, b = pair()
    # The recovered owner is 3, but only owner 1 is visible in the donor.
    c, d = pair(2)
    c["revisit"].update(reacquired=0, reacquired_owners=[], original_moved_owners=[])
    d["revisit"].update(linked_visible_ids=[43], linked_visible_owners=[3])
    e, f = pair(3)
    f["revisit"].update(
        linked_visible=0, linked_visible_ids=[], linked_visible_owners=[]
    )
    g, h = pair(4)
    for row in (g, h):
        row["native"][5].update(registered_ids=[], registered_owners=[])
    h["revisit"].update(
        linked_visible=0, linked_visible_ids=[], linked_visible_owners=[]
    )

    out = summarize([a, c, e, g], [b, d, f, h])
    assert out["passed"]  # Existing gate requires both totals, not overlap.
    assert out["runs_with_links"] == 3
    assert out["runs_with_exposure"] == out["runs_with_recovery"] == 2
    assert out["linked_reacquired_and_exposed"] == 0
    assert out["runs_with_reacquired_and_exposed"] == 0


def test_same_owners_are_counted_individually_but_only_once_per_run():
    a, b = pair()
    a["revisit"].update(
        original_moved_owners=[1, 3], reacquired=2, reacquired_owners=[1, 3]
    )
    b["revisit"].update(
        linked_visible=2, linked_visible_ids=[42, 43], linked_visible_owners=[1, 3]
    )
    c, d = pair(2)
    out = summarize([a, c], [b, d])
    assert out["passed"]
    assert [r["linked_reacquired_and_exposed"] for r in out["runs"]] == [2, 0]
    assert out["linked_reacquired_and_exposed"] == 2
    assert out["runs_with_reacquired_and_exposed"] == 1
