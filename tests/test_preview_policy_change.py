"""A changed enrollment policy cannot reinterpret existing preview identities."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from test_angle_survey import touching
from test_geometry_fast import ramp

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


def _contrast_policy(monkeypatch):
    # Real two-patch capture. Only the stricter enrollment veto changes.
    monkeypatch.setattr(
        angle_survey,
        "_reference_gap",
        lambda capture, index: capture.check_contrast and index == 0,
    )


@pytest.mark.parametrize("recall", [False, True])
def test_quarantined_neighbor_cannot_leave_a_measurement_after_restart(
    tmp_path, monkeypatch, recall
):
    _contrast_policy(monkeypatch)

    def view(offset):
        # A second patch sits five pixels from the ramp in both poses.
        frame = ramp(offset)
        y, x = np.indices(frame["depth"].shape)
        world_x = offset + (x - 120) * 0.96 / 140
        frame["depth"][(abs(world_x + 0.19) < 0.04) & (abs(y - 65) < 20)] = 0.96
        return frame

    path = tmp_path / "room.sqlite"
    preview = PersistentPreview(path, "desk", history=True, recall=recall)
    preview(0, view(0))
    neighbor, slope = preview(1, view(0.35))["regions"]
    assert (neighbor["preview_id"] is None) is recall
    assert slope["preview_id"] == 2
    assert (slope["observed_surface"] is None) is recall

    # Turning off recall cannot restore a span vetoed before publication.
    resumed = PersistentPreview(path, "desk", history=True)
    _, current = resumed(0, dict(view(0), stamp=2))["regions"]
    assert current["preview_id"] == 2
    saved = resumed.inventory()["records"][-1]
    assert saved["preview_id"] == 2 and saved["current"]
    assert current.get("remembered_surface") == saved.get("measurement")
    if recall:
        assert saved.get("measurement") is None
    else:
        assert saved["measurement"] == dict(slope["observed_surface"], stamp=1)


def test_disabling_recall_preserves_strict_reference_across_writes(
    tmp_path, monkeypatch
):
    _contrast_policy(monkeypatch)
    path = tmp_path / "room.sqlite"
    original = PersistentPreview(path, "desk", history=True, recall=True)
    original(0, touching(4))
    before = _rows(path)
    digest = original.inventory()["reference_digest"]

    resumed = PersistentPreview(path, "desk", history=True)
    assert _rows(path) == before
    assert resumed._preview._survey.translation.recall is False
    assert resumed.inventory()["reference_digest"] == digest
    assert not resumed.inventory()["live"]
    assert resumed.history() == original.history()
    assert [r["preview_id"] for r in resumed.history()] == [2]
    with pytest.raises(ValueError, match="increasing"):
        resumed(0, touching(4))

    report = resumed(0, touching(5))
    assert [r["preview_id"] for r in report["regions"]] == [None, 2]
    for recall in (False, True):
        reopened = PersistentPreview(path, "desk", history=True, recall=recall)
        assert reopened._preview._survey.translation.recall is recall
        assert reopened.inventory()["reference_digest"] == digest
        assert reopened.history() == resumed.history()
        assert reopened.history()[0]["last_seen"] == 5


def test_enabling_recall_explains_incompatible_anchors_without_mutating(
    tmp_path, monkeypatch
):
    _contrast_policy(monkeypatch)
    path = tmp_path / "room.sqlite"
    original = PersistentPreview(path, "desk", history=True)
    original(0, touching(4))
    before = _rows(path)
    with pytest.raises(ValueError, match="recall=True.*recall=False.*room_id"):
        PersistentPreview(path, "desk", history=True, recall=True)
    assert _rows(path) == before
    assert original.inventory()["live"]
    alternate = PersistentPreview(path, "new-desk", history=True, recall=True)
    alternate(0, touching(5))
    assert [r["preview_id"] for r in alternate.history()] == [2]
    assert PersistentPreview(path, "desk", history=True).history() == original.history()


@pytest.mark.parametrize("recall", [False, True])
def test_toggle_with_unchanged_reference_keeps_history(tmp_path, recall):
    path = tmp_path / "room.sqlite"
    original = PersistentPreview(path, "desk", history=True, recall=recall)
    original(0, touching(4))
    before = _rows(path)
    resumed = PersistentPreview(path, "desk", history=True, recall=not recall)
    assert resumed.history() == original.history()
    assert resumed._preview._survey.translation.recall is not recall
    assert _rows(path) == before


@pytest.mark.parametrize("value", ["false", 1, None])
def test_recall_requires_explicit_boolean(tmp_path, value):
    path = tmp_path / "room.sqlite"
    with pytest.raises(ValueError, match="boolean.*recall"):
        PersistentPreview(path, "desk", recall=value)
    assert not path.exists()
