"""Texturing changes appearance only. Face identifiers stay inside the renderer."""

import runpy
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training import vision_camera as camera


def texture():
    y, x = np.indices((8, 8), dtype=np.uint8)
    return np.stack((x * 30, y * 30, 255 - x * 30), axis=-1)


def draw(z, uv, image=None):
    n = len(z)
    z = np.array(z, dtype=float)
    xy = np.array([[1, 1], [9, 1], [1, 9]])
    tri = np.concatenate((xy * z[..., None], z[..., None]), axis=2)
    depth = np.full((11, 11), 1 / camera.FAR, np.float32)
    rgb = np.zeros((11, 11, 3), np.uint8)
    grid = np.arange(11)
    projection = (1, 1, 0, 0, grid[None], grid[:, None])
    camera._draw(
        tri,
        np.full((n, 3), 128, np.uint8),
        depth,
        rgb,
        projection,
        surface=(uv, image) if image is not None else None,
    )
    return rgb, depth


@pytest.mark.parametrize("repeat", [-2, 0, 1])
def test_perspective_projection_and_top_down_uv_repeat(repeat):
    uv = np.array([[[0, 0], [1, 0], [0, 1]]], dtype=float) + repeat
    image = texture()
    rgb, depth = draw([[1, 2, 1]], uv, image)
    # Screen weights (1/4, 1/2, 1/4) become thirds after dividing by Z.
    assert depth[3, 5] == pytest.approx(0.75)
    np.testing.assert_array_equal(rgb[3, 5], image[2, 2])
    np.testing.assert_array_equal(rgb[1, 2], image[0, 0])
    np.testing.assert_array_equal(rgb[6, 1], image[5, 0])


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 2, 0], [2, 0, 1]])
def test_near_clipping_preserves_uv_face_order_and_occlusion(order):
    z = np.array([[0.05, 0.2, 0.2], [0.3, 0.3, 0.3], [0.02, 0.02, 0.02]])[order]
    uv = np.array([[[0.2, 0.2]] * 3, [[0.8, 0.8]] * 3, [[0.5, 0.5]] * 3])[order]
    image = texture()
    rgb, depth = draw(z, uv, image)
    plain, expected = draw(z, uv)
    np.testing.assert_array_equal(depth, expected)
    np.testing.assert_array_equal(rgb[1, 1], image[6, 6])
    np.testing.assert_array_equal(rgb[2, 7], image[1, 1])
    np.testing.assert_array_equal(plain[2, 7], [128, 128, 128])
    assert not rgb[-1, -1].any()


@settings(max_examples=40, deadline=None)
@given(st.integers(25, 99), st.integers(125, 1500), st.integers(125, 1500))
def test_clipped_uvs_agree_with_original_triangle_at_visible_rays(near, left, right):
    z = np.asarray([near, left, right]) / 1000
    uv = np.array([[[0.17, 0.16], [0.75, 0.22], [0.24, 0.87]]])
    image = texture()
    rgb, depth = draw([z], uv, image)
    _, expected = draw([z], uv)
    np.testing.assert_array_equal(depth, expected)
    y, x = np.nonzero(depth > 1 / camera.FAR)
    # Use the unclipped projected triangle as an independent reference.
    beta, gamma = (x - 1) / 8, (y - 1) / 8
    weights = np.column_stack((1 - beta - gamma, beta, gamma)) / z
    texels = 8 * ((weights @ uv[0]) / weights.sum(axis=1, keepdims=True))
    away = (np.abs(texels - np.rint(texels)) > 1e-7).all(1)
    assert away.any()
    tx, ty = texels[away].astype(int).T
    np.testing.assert_array_equal(rgb[y[away], x[away]], image[ty, tx])


def setup_view():
    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="pelvis"/><body name="prop_0"/></worldbody></mujoco>'
    )
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    face = np.array([[[-0.2, -0.2, 1], [0.2, -0.2, 1], [0, 0.2, 1]]])
    world = face @ camera._MOUNT[:3, :3].T + camera._MOUNT[:3, 3]
    visuals = ((model.body("prop_0").id, world, np.array([[33, 42, 78]], np.uint8)),)
    return model, data, visuals


def test_capture_uses_original_surface_and_grading_override():
    model, data, visuals = setup_view()
    uv = np.array([[[0, 0], [1, 0], [0.5, 1]]])
    image = texture()
    plain = camera.HeadCamera(model, visuals=visuals)
    sensor = camera.HeadCamera(
        model, visuals=visuals, surface_maps={"prop_0": (uv, image)}
    )
    uv.fill(0)
    image.fill(0)
    grade = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/grade-camera-selection.py")
    )
    for shift in (0, 0.015):
        eye = sensor.offset_eye(shift)
        frame = eye.capture(data, step=0, phase="search")
        baseline = plain.offset_eye(shift).capture(data, step=0, phase="search")
        np.testing.assert_array_equal(frame.depth, baseline.depth)
        foreground = frame.depth > 0
        assert len(np.unique(frame.rgb[foreground], axis=0)) > 20
        assert (baseline.rgb[foreground] == [33, 42, 78]).all()
        mask = grade["render_target_mask"](eye, data, frame, model, visuals[0][0])
        np.testing.assert_array_equal(mask, foreground)
        np.testing.assert_array_equal(
            frame.rgb, eye.capture(data, step=1, phase="search").rgb
        )


@pytest.mark.parametrize("invalid", ["count", "nan", "name", "dtype", "shape", "empty"])
def test_invalid_surface_map_is_not_silently_applied(invalid):
    model, _, visuals = setup_view()
    uv, image, name = np.zeros((1, 3, 2)), texture(), "prop_0"
    if invalid == "count":
        uv = np.zeros((2, 3, 2))
    elif invalid == "nan":
        uv[0, 0, 0] = np.nan
    elif invalid == "name":
        name = "prop_1"
    elif invalid == "dtype":
        image = image.astype(float)
    elif invalid == "shape":
        image = image[..., 0]
    else:
        image = image[:0]
    with pytest.raises(ValueError):
        camera.HeadCamera(model, visuals=visuals, surface_maps={name: (uv, image)})
