"""Inspection clouds need independent measured rays and an exact archived scope."""

import sqlite3
from contextlib import closing

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_angle_survey import live_mapper, shifted
from test_mapper_inventory import _options, _seed
from test_mapper_return import pair
from test_preview_revisit import _displaced

from pipeline.training.angle_survey import _Capture
from pipeline.training.inspection_cloud import _POINT, InspectionCloud, reconstruct

SCOPE = {"room_id": "desk", "reference_digest": "a" * 64, "stamp": 2}


def sweep(*, baseline=0.02, third=None):
    frames = [shifted(1, 0), shifted(2, 0, camera=baseline)]
    if third is not None:
        frames.append(shifted(3, 0, camera=-0.02, height=third))
    reports = []
    for frame in frames:
        (row,) = _Capture(frame, geometry_only=True).rows
        region = {
            "box": row["box"],
            "partial": False,
            "depth_proposal": True,
            "preview_id": 7,
        }
        reports.append(
            {"stamp": frame["stamp"], "reference_stamp": 0, "regions": [region]}
        )
    stamp = frames[-1]["stamp"]
    records = [{"preview_id": 7, "last_seen": stamp, "current": True}]
    inventory = {**SCOPE, "stamp": stamp, "live": True, "records": records}
    return frames, reports, inventory


def test_reconstruction_provenance_and_detached_immutable_archive(tmp_path):
    frames, reports, inventory = sweep()
    cloud = reconstruct(frames, reports, inventory)
    (surface,) = cloud.surfaces()
    assert surface["preview_id"] == 7 and surface["samples"] >= 24
    np.testing.assert_allclose(surface["visible_span_m"], [0.32, 0.28, 0], atol=0.04)
    points = cloud.points
    assert set(points["view"]) == {0, 1}
    assert np.all(points["witness"] != points["view"])
    for i, frame in enumerate(frames):
        subset = points[points["view"] == i]
        x, y = subset["pixel"].T
        np.testing.assert_array_equal(subset["rgb"], frame["rgb"][y, x])
        frame["rgb"].fill(0)
    assert np.all(points["rgb"] > 0)
    source = points.copy()
    copy = InspectionCloud(**SCOPE, points=source)
    source["rgb"] = 0
    path = tmp_path / "cloud #1.sqlite"
    copy.save(path)
    with pytest.raises(sqlite3.IntegrityError):
        cloud.save(path)
    saved = InspectionCloud.load(path, **SCOPE)
    for item in (saved, copy, cloud):
        np.testing.assert_array_equal(item.points, points)
        with pytest.raises(ValueError):
            item.points.setflags(write=True)
        with pytest.raises(ValueError):
            item.points["rgb"][0] = 0
    for wrong in ({"room_id": "other"}, {"reference_digest": "b" * 64}, {"stamp": 3}):
        with pytest.raises(KeyError):
            InspectionCloud.load(path, **(SCOPE | wrong))


@pytest.mark.parametrize(
    "change",
    ["n=n+1", "data=zeroblob(length(data))", "checksum=zeroblob(32)", "data=x'00'"],
)
def test_archive_rejects_corruption(tmp_path, change):
    path = tmp_path / "cloud.sqlite"
    reconstruct(*sweep()).save(path)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE inspection_cloud_v1 SET " + change)
    with pytest.raises(ValueError):
        InspectionCloud.load(path, **SCOPE)


@pytest.mark.parametrize(
    "fault", ["reference", "inventory", "report", "stale", "duplicate"]
)
def test_no_cross_revision_or_nonlive_reconstruction(fault):
    frames, reports, inventory = sweep()
    if fault == "reference":
        reports[1]["reference_stamp"] = 1
    elif fault == "inventory":
        inventory["stamp"] = 3
    elif fault == "report":
        reports[0]["stamp"] = 8
    elif fault == "duplicate":
        frames[0]["stamp"] = reports[0]["stamp"] = 2
    else:
        inventory["live"] = False
    with pytest.raises(ValueError):
        reconstruct(frames, reports, inventory)


@pytest.mark.parametrize(
    "fault",
    [
        "partial",
        "identity_disputed",
        "uncertain",
        "recently_moved",
        "duplicate",
        "old",
        "no_depth",
        "color",
    ],
)
def test_single_reliable_view_cannot_claim_a_surface(fault):
    frames, reports, inventory = sweep()
    regions = reports[1]["regions"]
    if fault == "old":
        inventory["records"][0]["last_seen"] = 1
    elif fault == "duplicate":
        regions.append(dict(regions[0]))
    elif fault == "no_depth":
        regions[0]["depth_proposal"] = False
    elif fault == "color":
        frames[1]["rgb"][..., 1] = 0
    else:
        regions[0][fault] = True
    assert reconstruct(frames, reports, inventory).surfaces() == []


@settings(max_examples=12, deadline=None)
@given(st.floats(-0.00099, 0.00099))
def test_insufficient_camera_baseline_never_witnesses_itself(baseline):
    assert not len(reconstruct(*sweep(baseline=baseline)).points)


def test_free_space_contradicts_but_nearer_occluder_does_not():
    assert not len(reconstruct(*sweep(third=0.06)).points)
    supported = reconstruct(*sweep(third=0.12))
    assert len(supported.points) >= 24
    np.testing.assert_allclose(supported.points["xyz"][:, 2], 0.08, atol=1e-6)
    assert set(supported.points["view"]) == {0, 1}


def test_side_confirmation_requires_exact_stamp_and_relocated_box():
    frames, reports, inventory = sweep()
    side = reports.pop()
    side["stamp"] = inventory["stamp"] = inventory["records"][0]["last_seen"] = 1
    row = side["regions"][0]
    row.update(
        relocated_side_stamp=2, relocated_surface={}, relocated_side_box=row.pop("box")
    )
    assert len(reconstruct(frames, reports, inventory, sides=[side]).points) >= 24
    row["relocated_side_stamp"] = 1
    with pytest.raises(ValueError):
        reconstruct(frames, reports, inventory, sides=[side])


@settings(max_examples=24, deadline=None)
@given(st.permutations([0, 1, 2, 3]), st.integers(2, 200))
def test_render_nearest_visible_ray_wins_in_any_order(order, far):
    p = np.zeros(4, dtype=_POINT)
    p["xyz"] = [[0, 0, 1], [0, 0, far], [0, 0, -1], [30, 0, 1]]
    p["preview_id"] = [1, 2, 3, 4]
    p["rgb"][:, 0] = [40, 50, 60, 70]
    p["witness"] = 1
    cloud = InspectionCloud(**SCOPE, points=p[list(order)])
    k = np.array([[5.0, 0.0, 2.0], [0.0, 5.0, 2.0], [0.0, 0.0, 1.0]])
    rgb, depth, labels = cloud.render(k, np.eye(4), (5, 5))
    assert labels[2, 2] == 1 and depth[2, 2] == 1
    assert rgb[2, 2].tolist() == [40, 0, 0]
    assert (
        np.count_nonzero(labels)
        == np.count_nonzero(depth)
        == np.count_nonzero(rgb)
        == 1
    )


def test_mapper_replay_does_not_backfill_unconfirmed_primary(tmp_path):
    options = _options(tmp_path)
    previous = _seed(options)
    with live_mapper(**options) as mapper:

        def capture(pose):
            return pair(_displaced(3, pose))

        with pytest.raises(ValueError, match="boolean"):
            mapper.inspect_inventory(
                *pair(shifted(2)), capture_pair=capture, reconstruct=1
            )
        result = mapper.inspect_inventory(
            *pair(shifted(2)), capture_pair=capture, reconstruct=True
        )
        first, last = result["previews"]
        assert first["regions"][0]["preview_id"] is None
        assert last["regions"][0]["preview_id"] == 1
        cloud = result["reconstruction"]
        assert cloud.reference_digest == previous["reference_digest"]
        assert cloud.room_id == "live" and cloud.stamp == 3
        assert cloud.surfaces() == []


@pytest.mark.parametrize(
    "wrong", [{"room_id": "other"}, {"reference_digest": "b" * 64}, {"stamp": 3.25}]
)
def test_checksum_rejects_rebinding_a_valid_payload_to_another_scope(tmp_path, wrong):
    path = tmp_path / "moved.sqlite"
    reconstruct(*sweep()).save(path)
    scope = SCOPE | wrong
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "UPDATE inspection_cloud_v1 SET room=:room_id,digest=:reference_digest,stamp=:stamp",
            scope,
        )
    with pytest.raises(ValueError, match="Damaged"):
        InspectionCloud.load(path, **scope)


@pytest.mark.parametrize(
    "bad",
    [
        {"room_id": ""},
        {"room_id": "  "},
        {"room_id": 42},
        {"reference_digest": "a" * 63},
        {"reference_digest": "a" * 65},
        {"reference_digest": "A" * 64},
        {"reference_digest": "x" * 64},
        {"reference_digest": None},
        {"stamp": float("nan")},
        {"stamp": float("inf")},
        {"stamp": True},
        {"stamp": "2"},
    ],
)
def test_malformed_scope_is_rejected_before_opening_archive(tmp_path, bad):
    scope = SCOPE | bad
    with pytest.raises(ValueError):
        InspectionCloud(**scope, points=np.empty(0, dtype=_POINT))
    with pytest.raises(ValueError):
        InspectionCloud.load(tmp_path / "absent.sqlite", **scope)


def test_integral_float_epoch_still_loads_as_integer(tmp_path):
    path = tmp_path / "empty.sqlite"
    scope = SCOPE | {"stamp": 2.0}
    InspectionCloud(**scope, points=np.empty(0, dtype=_POINT)).save(path)
    assert InspectionCloud.load(path, **SCOPE).surfaces() == []
