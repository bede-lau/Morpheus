"""A changed enrollment policy cannot reinterpret existing preview identities."""

import sqlite3
from contextlib import closing

import pytest
from test_angle_survey import touching

from pipeline.training import angle_survey
from pipeline.training.preview_memory import PersistentPreview


def _policy(monkeypatch, withheld):
    # Hold segmentation fixed while changing only the reference eligibility rule.
    monkeypatch.setattr(
        angle_survey, "_reference_gap", lambda capture, index: index in withheld
    )


def _rows(path):
    # Compare the original pixels and the entire state, including revision/digest.
    with closing(sqlite3.connect(path)) as db:
        return (
            db.execute("SELECT * FROM preview_reference_v1").fetchall(),
            db.execute("SELECT * FROM preview_state_v1").fetchall(),
        )


@pytest.mark.parametrize(
    "old,new",
    [
        ((), (0,)),  # stricter policy
        ((0,), ()),  # rollback
        ((0,), (1,)),  # same count, different surviving identity
        ((), (0, 1)),  # no surviving identity
    ],
)
def test_changed_reference_membership_rejects_reopen_without_writing(
    tmp_path, monkeypatch, old, new
):
    path = tmp_path / "room.sqlite"
    _policy(monkeypatch, old)
    original = PersistentPreview(path, "desk", history=True)
    original(0, touching(4))
    history = original.history()
    assert history
    before = _rows(path)

    _policy(monkeypatch, new)
    with pytest.raises(ValueError, match="Could not reproduce preview reference"):
        PersistentPreview(path, "desk", history=True)
    assert _rows(path) == before

    _policy(monkeypatch, old)
    assert PersistentPreview(path, "desk", history=True).history() == history


def test_unaffected_policy_change_keeps_sparse_ids_and_history(tmp_path, monkeypatch):
    path = tmp_path / "room.sqlite"
    _policy(monkeypatch, (0,))
    original = PersistentPreview(path, "desk", history=True)
    report = original(0, touching(4))
    assert [row["preview_id"] for row in report["regions"]] == [None, 2]
    snapshot = original.inventory()
    (record,) = snapshot["records"]
    assert record["preview_id"] == 2 and record["current"]

    # The new veto applies only to a third object absent from this reference.
    _policy(monkeypatch, (0, 2))
    reopened = PersistentPreview(path, "desk", history=True)
    saved = reopened.inventory()
    assert saved["reference_digest"] == snapshot["reference_digest"]
    assert not saved["live"]
    assert saved["records"] == [{**record, "current": False}]


def test_all_vetoed_waits_for_a_new_reference_after_restart(tmp_path, monkeypatch):
    path = tmp_path / "room.sqlite"
    _policy(monkeypatch, (0, 1))
    waiting = PersistentPreview(path, "desk", history=True)
    rejected = waiting(0, touching(4))
    assert rejected["reference_stamp"] is None
    assert [row["preview_id"] for row in rejected["regions"]] == [None, None]
    assert not _rows(path)[0] and not waiting.history()

    _policy(monkeypatch, (0,))
    resumed = PersistentPreview(path, "desk", history=True)
    assert resumed.inventory()["reference_digest"] is None
    with pytest.raises(ValueError, match="increasing"):
        resumed(0, touching(4))
    report = resumed(0, touching(5))
    assert report["reference_stamp"] == 5
    assert [row["preview_id"] for row in report["regions"]] == [None, 2]
    (record,) = PersistentPreview(path, "desk", history=True).history()
    assert record["preview_id"] == 2 and record["last_seen"] == 5
