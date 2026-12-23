"""End-to-end geometry, task binding and physical negative controls."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pipeline.training.prepare import ASSETS

from .arm import EXAMPLE, PICK, make_table, plan, rot
from .desk import example
from .geometry import calibrate, reconstruct

native = pytest.mark.skipif(
    not (ASSETS / "so101/so101.xml").is_file(), reason="prepare --so101 required"
)


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "table.desk.ply"
    example(path)
    raw, _ = reconstruct(path, up="z-up", desk=True, recognize=False)
    cooked = calibrate(raw, 0.8, {})
    cooked["revision"] = "test"
    return cooked


@given(
    angle=st.floats(-math.pi, math.pi),
    offset=st.tuples(st.floats(-0.2, 0.2), st.floats(-0.2, 0.2)),
    separation=st.floats(0.11, 0.25),
)
def test_mount_preserves_both_scan_positions(angle, offset, separation):
    xy = np.array(offset)
    goal = xy + rot(angle) @ np.array([separation, 0])
    scan = {
        "source": {"reviewed": True, "scaleConfirmed": True, "desk": True},
        "revision": "test",
        "objects": [
            {"size": [1.4, 1.4, 0.02]},
            {"id": "thing", "position": [*xy, 0.016], "size": [0.032] * 3, "label": "Cube"},
            {
                "id": "container",
                "position": [*goal, 0.021],
                "size": [0.12, 0.12, 0.042],
                "label": "Bowl",
            },
        ],
    }
    cfg = plan(scan, "thing", "container", EXAMPLE, 35)
    np.testing.assert_allclose(rot(cfg["yaw"]) @ PICK + cfg["origin"], xy, atol=1e-8)
    np.testing.assert_allclose(rot(cfg["yaw"]) @ cfg["goal"] + cfg["origin"], goal, atol=1e-8)


def test_rejects_unsupported_tasks_and_unmeasured_scans(scene):
    for args in [
        ("desk2", "desk2", EXAMPLE, 35),
        ("desk2", "desk1", "Pick it up and throw it", 35),
        ("desk1", None, EXAMPLE, 35),
        ("desk2", "desk1", EXAMPLE, float("nan")),
    ]:
        with pytest.raises(ValueError):
            plan(scene, *args)
    scene["source"]["scaleConfirmed"] = False
    with pytest.raises(ValueError, match="Measure"):
        plan(scene, "desk2", "desk1", EXAMPLE, 35)


@native
def test_different_scanned_target_drives_model(scene):
    cfg = plan(scene, "desk3", None, EXAMPLE, 52)
    assert cfg["bowl"] is None
    table = make_table(cfg)
    assert table.m.body_mass[table.m.geom_bodyid[table.cube]] == pytest.approx(0.052)
    np.testing.assert_allclose(2 * table.m.geom_size[table.cube], scene["objects"][3]["size"])
    assert table.m.geom("desk_desk2").id in table.obstacles


@native
def test_pickup_and_release_require_contacts(scene):
    cfg = plan(scene, "desk2", "desk1", "Pick it up and put it into the bowl", 35)
    table = make_table(cfg)
    assert table.m.neq == 0
    assert table.m.geom_size[table.bottom, 0] == pytest.approx(0.060, abs=0.001)
    for grip in (1.0, -0.68):
        table.reset(100000, True)
        for phase, value in enumerate((0, grip, 0.29)):
            table.step(phase, value)
        result = table.result()
        assert result["placed"] == (grip < 0)
        if grip < 0:
            assert result["lifted"] and result["settledMs"] >= 300
            assert len(table.frames) > 100 and len(table.frames[-1]) == 14
            table.collision = True
            assert not table.success
