"""A camera translation cannot by itself establish stationary ownership."""

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training.return_views import _sample
from pipeline.training.room_inventory import _View
from pipeline.training.room_reprojection import Reprojection
from pipeline.training.stationary_evidence import vote


def _case(size=8, shift=3):
    texture = np.random.default_rng(42).integers(0, 256, (size, size, 3), np.uint8)

    def sensor(offset):
        x, y = 18 - offset, 12
        rgb = np.zeros((48, 60, 3), np.uint8)
        depth = np.full(rgb.shape[:2], 1.2, np.float32)
        depth[y : y + size, x : x + size] = 1
        rgb[y : y + size, x : x + size] = texture
        pose = np.eye(4)
        pose[0, 3] = offset / 100
        view = _View(depth, np.diag([100, 100, 1]), pose)
        box = (x, y, x + size, y + size)
        mask = np.ones((size, size), bool)
        row = {
            "position": view.surface(box, mask)[0],
            "mask": mask,
            "box": box,
            "partial": False,
            "support_signature": np.ones(4),
        }
        return Reprojection(rgb, view, [row])

    old, camera = sensor(0), sensor(shift)
    record = {
        "id": 72,
        "position": old.detections[0]["position"],
        "name": None,
        "dimensions": None,
        "status": "unconfirmed",
        "misses": 0,
    }
    supports = SimpleNamespace(
        _similarities=np.array([[0.89]], np.float32),
        conflicts={},
        relocation=SimpleNamespace(blocked=set()),
    )
    return {
        "camera": camera,
        "supports": supports,
        "records": [record],
        "patches": {},
        "scores": np.array([[0.82]], np.float32),
        "sparse": {72: _sample(old, old.detections[0]).tobytes()},
    }, old


@settings(max_examples=32)
@given(st.integers(6, 23), st.integers(-7, 7))
def test_sparse_evidence_preserves_real_rays_through_camera_shift(size, shift):
    case, old = _case(size, shift)
    if size < 10:
        assert old.capture(0) is None
    assert vote(**case) == {(0, 72)}
    assert case["scores"][0, 0] == np.float32(0.97)


def test_disagreeing_sparse_view_cannot_fall_back_to_a_favorable_grid():
    case, old = _case(15)
    case["patches"][72] = old.capture(0)
    altered = np.frombuffer(case["sparse"].pop(72), "<f4").reshape(-1, 6).copy()
    altered[:, 3:] = 255 - altered[:, 3:]
    assert not vote(**{**case, "sparse": {72: altered.tobytes()}})
    assert vote(**case) == {(0, 72)}


@pytest.mark.parametrize(
    "fault",
    [
        "name",
        "dimensions",
        "misses",
        "missing",
        "excluded",
        "partial",
        "identity_disputed",
        "surface_reused",
        "position",
        "blocked",
        "conflict",
        "veto",
        "weak_embedding",
        "no_mask",
        "split",
        "flat",
        "depth_holes",
        "vacated",
        "repeated",
        "fragment",
    ],
)
def test_abstention_does_not_change_any_score(fault):
    case, _ = _case()
    camera, support = case["camera"], case["supports"]
    old, row = case["records"][0], camera.detections[0]
    x, y, u, v = row["box"]
    if fault in ("name", "dimensions", "misses"):
        old[fault] = 1
    elif fault == "missing":
        old["status"] = "missing"
    elif fault == "excluded":
        case["excluded"] = {72}
    elif fault in ("partial", "identity_disputed", "surface_reused"):
        row[fault] = True
    elif fault == "position":
        old["position"] = (2, 3, 4)
    elif fault == "blocked":
        support.relocation.blocked.add((0, 72))
    elif fault == "conflict":
        support.conflicts[0] = 72
    elif fault == "veto":
        case["scores"][0, 0] = 0.80
    elif fault == "weak_embedding":
        support._similarities[0, 0] = 0.85
    elif fault == "no_mask":
        row["mask"] = None
    elif fault == "split":
        camera.detections.append({**row, "partial": True})
    elif fault == "flat":
        camera.rgb[y:v, x:u] = 40
    elif fault == "depth_holes":
        camera.view.depth[y:v, x : x + 4] = np.nan
    elif fault == "vacated":
        camera.view.depth[y + 2 : y + 5, x + 2 : x + 5] = 1.2
    elif fault == "repeated":
        case["sparse"][72] = case["sparse"][72][:24] * 64
    elif fault == "fragment":
        row["mask"][:4, :] = False
    before = case["scores"].copy()
    assert not vote(**case)
    np.testing.assert_array_equal(case["scores"], before)


@pytest.mark.parametrize("which", ["parallel", "protected", "score_row", "score_col"])
def test_competing_records_and_strong_alternatives_block_a_vote(which):
    case, _ = _case()
    case["records"].append({**case["records"][0], "id": 25})
    if which in ("parallel", "protected"):
        case["sparse"][25] = case["sparse"][72]
        if which == "protected":
            case["records"][1]["name"] = "trusted"
    case["scores"] = np.array([[0.82, 0.55], [0.62, 0.53]], np.float32)
    if which == "score_row":
        case["scores"][0, 1] = 0.94
    if which == "score_col":
        case["scores"][1, 0] = 0.95
    assert not vote(**case)


@pytest.mark.parametrize("blob", [b"broken", bytes(23 * 24), bytes(193 * 24)])
def test_malformed_sparse_storage_cannot_authorize_an_id(blob):
    case, _ = _case()
    case["sparse"][72] = blob
    with pytest.raises(ValueError, match="stationary"):
        vote(**case)
