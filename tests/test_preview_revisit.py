"""An optional camera revisit must consume current evidence, never a stale ID."""

import numpy as np
import pytest
from test_angle_survey import exposure, shifted

from pipeline.training.preview_memory import PersistentPreview
from pipeline.training.preview_store import PreviewStore
from pipeline.training.survey_translation import TranslationSearch


def _pending(monkeypatch, candidates):
    """Control only the unresolved references, leaving RGB-D and storage real."""

    def recover(self, current, stationary, cleared):
        self.pending = {
            i: (np.array([0.31, 0.0, 0.0]), current.view.origin.copy())
            for i in candidates
        }
        self.confirming.clear()
        self.verified.clear()
        return {}

    monkeypatch.setattr(TranslationSearch, "recover", recover)


def _displaced(stamp, pose):
    # Render a displaced patch from the requested 3-D pose in object coordinates.
    relative = np.array(pose, copy=True)
    relative[0, 3] -= 0.31
    return {**exposure(stamp, relative), "world_from_camera": np.asarray(pose)}


def _return(path, monkeypatch, *, previous=None, revisit=True):
    first = PersistentPreview(path, "desk", revisit=revisit)
    first(0, exposure())
    if previous is not None:
        first(1, exposure(1, previous))
    _pending(monkeypatch, {0})
    reopened = PersistentPreview(path, "desk", revisit=revisit)
    frame = shifted(2)
    request = reopened(0, frame)["inspection_pose"]
    pose = np.asarray(request)
    original = frame["world_from_camera"]
    np.testing.assert_allclose(pose[:, :3], original[:, :3])
    np.testing.assert_allclose(pose[1:, 3], original[1:, 3])
    assert 0.005 <= abs(pose[0, 3]) <= 0.025
    return reopened, pose


def test_verified_displacement_stops_without_second_request(tmp_path):
    path = tmp_path / "verified.sqlite"
    preview = PersistentPreview(path, "desk", revisit=True)
    preview(0, exposure())
    preview(1, exposure(1, gap=True))
    resumed = PersistentPreview(path, "desk", revisit=True)
    result = resumed(0, shifted(2))
    assert result["regions"][0]["preview_id"] is None
    pose = np.asarray(result["inspection_pose"])
    fresh = shifted(3, camera=pose[0, 3])
    np.testing.assert_allclose(fresh["world_from_camera"], pose)
    confirmed = resumed(1, fresh)
    assert confirmed["regions"][0]["preview_id"] == 1
    assert "inspection_pose" not in confirmed


def test_revisit_uses_last_distinct_registered_pose_then_stops_at_three(
    tmp_path, monkeypatch
):
    path = tmp_path / "active.sqlite"
    previous = exposure()["world_from_camera"]
    previous[0, 3] = -0.017
    preview, first = _return(path, monkeypatch, previous=previous)
    second = np.asarray(preview(1, _displaced(3, first))["inspection_pose"])
    np.testing.assert_allclose(second, previous)
    third = np.asarray(preview(2, _displaced(4, second))["inspection_pose"])
    original = exposure()["world_from_camera"]
    np.testing.assert_allclose(third[:, :3], original[:, :3])
    np.testing.assert_allclose(third[[0, 2, 3], 3], original[[0, 2, 3], 3])
    assert 0.005 <= abs(third[1, 3]) <= 0.025
    for seq in (3, 4):
        assert "inspection_pose" not in preview(seq, _displaced(seq + 2, third))


def test_legacy_checkpoint_can_request_orthogonal_view(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite"
    PersistentPreview(path, "desk")(0, exposure())
    _pending(monkeypatch, {0})
    preview = PersistentPreview(path, "desk", revisit=True)
    first = np.asarray(preview(0, shifted(1))["inspection_pose"])
    second = np.asarray(preview(1, _displaced(2, first))["inspection_pose"])
    assert abs(second[1, 3]) * 140 / 0.92 == pytest.approx(3, abs=0.2)
    assert np.linalg.norm(second[:3, 3] - first[:3, 3]) >= 0.005


def test_last_usable_pose_survives_blanks_before_and_after_restart(
    tmp_path, monkeypatch
):
    path = tmp_path / "blank.sqlite"
    nearby = exposure()["world_from_camera"]
    nearby[0, 3] = -0.016
    original = PersistentPreview(path, "desk", revisit=True)
    original(0, exposure())
    original(1, exposure(1, nearby))
    original(2, exposure(2, gap=True))
    _, saved = PreviewStore(path, "desk").load()
    assert saved["stamp"] == 2
    np.testing.assert_allclose(saved["last_pose"], nearby)
    _pending(monkeypatch, {0})
    resumed = PersistentPreview(path, "desk", revisit=True)
    assert "inspection_pose" not in resumed(0, exposure(3, gap=True))
    _, saved = PreviewStore(path, "desk").load()
    np.testing.assert_allclose(saved["last_pose"], nearby)
    first = resumed(1, shifted(4))["inspection_pose"]
    second = resumed(2, _displaced(5, first))["inspection_pose"]
    np.testing.assert_allclose(second, nearby)


@pytest.mark.parametrize("offset,yaw", [(0, 0), (0.25, 0), (0.015, 0.55)])
def test_duplicate_or_distant_saved_pose_falls_back_to_local_offsets(
    tmp_path, monkeypatch, offset, yaw
):
    previous = exposure()["world_from_camera"]
    previous[0, 3] = offset
    a, b = np.cos(yaw), np.sin(yaw)
    previous[:2, :2] = [[a, b], [b, -a]]
    path = tmp_path / "distant.sqlite"
    preview, first = _return(path, monkeypatch, previous=previous)
    second = np.asarray(preview(1, _displaced(3, first))["inspection_pose"])
    third = np.asarray(preview(2, _displaced(4, second))["inspection_pose"])
    for request in (second, third):
        np.testing.assert_allclose(request[:, :3], first[:, :3])
        assert request[0, 3] == pytest.approx(0)
        assert abs(request[1, 3]) * 140 / 0.92 == pytest.approx(3, abs=0.2)
    assert second[1, 3] * third[1, 3] < 0
    assert "inspection_pose" not in preview(3, _displaced(5, third))


@pytest.mark.parametrize(
    "case", ["disabled", "gap", "wrong_pose", "wrong_sensor", "blank", "resolved"]
)
def test_unobserved_or_obsolete_request_ends_inspection(tmp_path, monkeypatch, case):
    preview, pose = _return(
        tmp_path / "stop.sqlite", monkeypatch, revisit=case != "disabled"
    )
    if case == "resolved":
        _pending(monkeypatch, set())
    seq = 2 if case == "gap" else 1
    frame = _displaced(3, pose)
    if case == "wrong_pose":
        frame = shifted(3, camera=-0.025)
    elif case == "wrong_sensor":
        frame["intrinsics"][0, 0] += 8
    elif case == "blank":
        frame = exposure(3, pose, gap=True)
    elif case == "resolved":
        frame = exposure(3, pose)
    assert "inspection_pose" not in preview(seq, frame)
    _pending(monkeypatch, {0})
    assert "inspection_pose" not in preview(seq + 1, _displaced(4, pose))


def test_lost_hypothesis_is_not_a_verified_identity(tmp_path, monkeypatch):
    preview, pose = _return(tmp_path / "unconfirmed.sqlite", monkeypatch)
    _pending(monkeypatch, set())
    result = preview(1, _displaced(3, pose))
    assert result["regions"] and all(
        row["preview_id"] is None for row in result["regions"]
    )
    assert "inspection_pose" in result


@pytest.mark.parametrize("case", ["shape", "scale", "reflection", "bottom", "infinite"])
def test_bad_saved_pose_cannot_drive_a_revisit(tmp_path, monkeypatch, case):
    path = tmp_path / "corrupt.sqlite"
    PersistentPreview(path, "desk", revisit=True)(0, exposure())
    store = PreviewStore(path, "desk")
    reference, state = store.load()
    pose = np.eye(4)
    if case == "shape":
        pose = pose[:3]
    elif case == "scale":
        pose[1, 1] = 2
    elif case == "reflection":
        pose[0, 0] = -1
    elif case == "bottom":
        pose[3, 2] = 1
    else:
        pose[1, 3] = np.inf
    state.update(stamp=1, last_pose=pose.tolist())
    if case == "infinite":
        # The JSON writer already rejects Infinity. Exercise the reader too.
        monkeypatch.setattr(PreviewStore, "load", lambda self: (reference, state))
    else:
        store.save(state)
    with pytest.raises(ValueError):
        PersistentPreview(path, "desk", revisit=True)
