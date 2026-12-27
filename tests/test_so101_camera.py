"""Camera observations, physics verification and reproducible sensor failures."""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pipeline.training import so101, so101_ppo
from pipeline.training.prepare import ASSETS
from pipeline.training.so101_camera import GRID_X, PerceptionError, camera_table, localize

native = pytest.mark.skipif(
    not (ASSETS / "so101/so101.xml").is_file(), reason="prepare --so101 required"
)


def test_invalid_range_or_missing_color_fails_closed():
    colors = np.zeros((*GRID_X.shape, 3), dtype=np.uint8)
    depth = np.ones(GRID_X.shape)
    with pytest.raises(PerceptionError, match="calibration"):
        localize(colors, depth[:-1], .042, .018)
    with pytest.raises(PerceptionError, match="Missing"):
        localize(colors, depth, .042, .018)
    colors[:, :20] = [230, 100, 12]
    colors[:, 20:] = [12, 100, 230]
    with pytest.raises(PerceptionError, match="Missing"):
        localize(colors, depth * np.nan, .042, .018)


@native
def test_randomized_readings_reproduce_without_privileged_observation(monkeypatch):
    table = so101.Table()
    # Corrupt the stock simulator observation. The policy must still see a
    # valid, slightly noisy object pose measured entirely from pixels.
    monkeypatch.setattr(table, "observe", lambda phase: np.full(9, np.nan))
    camera = camera_table(table)

    @given(seed=st.integers(min_value=0, max_value=2**32 - 1))
    @settings(max_examples=24, deadline=None)
    def check(seed):
        state = camera.reset(seed)
        reading = camera.readings[0]
        assert np.isfinite(state).all() and state.shape == (9,)
        assert reading["pickupPixels"] > 10 and reading["rimPixels"] > 10
        np.testing.assert_allclose(reading["pickup"], table.d.qpos[6:9], atol=.0035)
        np.testing.assert_allclose(reading["bowl"], table.d.mocap_pos[0, :2], atol=.0035)
        assert not np.array_equal(reading["pickup"], table.d.qpos[6:9])
        grip = table.m.geom_friction.copy()
        camera.reset(seed + 1)
        assert not np.array_equal(grip, table.m.geom_friction)
        np.testing.assert_array_equal(camera.reset(seed), state)
        np.testing.assert_array_equal(grip, table.m.geom_friction)

    check()


@native
@pytest.mark.parametrize("blocked", ["cube", "rim"])
def test_occlusion_prevents_further_motion(monkeypatch, blocked):
    table = camera_table(so101.Table())
    table.reset(17)
    read = table.camera.read

    def occluded(phase):
        colors, depth = read(phase)
        depth[colors[:, :, 0 if blocked == "cube" else 2] > 155] = 0
        return colors, depth

    monkeypatch.setattr(table.camera, "read", occluded)
    obs, reward = table.step(0, 0)
    assert not np.any(obs) and reward < 0
    stopped = table.d.time
    table.step(1, -.7)
    table.step(2, 0)
    assert stopped == table.d.time
    assert table.result()["camera"]["failure"] and not table.result()["placed"]


@native
def test_desk_camera_preserves_contact_and_collision_verifier():
    from extensions.capture.arm import EXAMPLE, make_table, plan

    scene = dict(
        source=dict(reviewed=True, scaleConfirmed=True, desk=True),
        revision="test",
        objects=[
            dict(size=[.8, .6, .02]),
            dict(id="cube", label="Cube", position=[.013, .018, .018], size=[.036] * 3),
            dict(id="bowl", label="Bowl", position=[-.1, .115, .021], size=[.122, .122, .042]),
        ],
    )
    cfg = plan(scene, "cube", "bowl", EXAMPLE, 35)
    table = camera_table(make_table(cfg))
    for grip in (1., -.7):
        obs = table.reset(100000, True)
        assert abs(obs[5]) < .25
        for phase, action in enumerate((0., grip, .29)):
            table.step(phase, action)
        result = table.result()
        assert not result["camera"]["failure"]
        assert len(result["camera"]["readings"]) == 3
        assert result["placed"] == (grip < 0)
        table.table.collision = True
        assert not table.success and not table.result()["placed"]


@native
def test_camera_ppo_improves_and_evaluates_unseen_starts():
    _, best, history, rows = so101_ppo.train(
        lambda *_: None, lambda: None, table=camera_table(so101.Table()), updates=8
    )
    assert history[best]["placed"] > history[0]["placed"]
    assert [r["seed"] for r in rows] == list(so101_ppo.HOLDOUT)
    assert sum(r["placed"] for r in rows) >= 12
    assert all(not r["camera"]["failure"] for r in rows if r["placed"])


@native
def test_only_captured_probes_emit_sensor_images():
    import base64
    import zlib
    env = camera_table(so101.Table())
    env.reset(100000)
    assert not env.result()["camera"]["snapshots"]
    env.reset(100000, capture=True)
    pixels = zlib.decompress(base64.b64decode(env.result()["camera"]["snapshots"][0]))
    assert len(pixels) == 130 * 92 and 254 in pixels and 255 in pixels
