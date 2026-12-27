"""The registered kitchen backdrop behind the policy camera's work area.

Synthetic splats check the camera geometry exactly; the real scan checks that rendered
pixels lie on the scan, outside the work area, with the cache bounded.

  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" -m pytest tests/test_discovery_backdrop.py
"""
import math

import numpy as np
import pytest

from pipeline.training import discovery_backdrop as backdrop

W, H, FX, FY, CX, CY = 160, 120, 85.7, 85.7, 79.5, 59.5


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def camera(eye, forward, up=(0, 0, 1)):
    """Right, down and forward of the usual image frame for a view direction."""
    forward = unit(forward)
    right = unit(np.cross(forward, up))
    return dict(eye=np.asarray(eye, float), right=right, down=np.cross(forward, right), forward=forward)


def render(view, manipulating=False, **extra):
    settings = dict(width=W, height=H, fx=FX, fy=FY, cx=CX, cy=CY, manipulating=manipulating, **view)
    settings.update(extra)
    return backdrop.kitchen_background(**settings)


def splats(*points, scales=1e-4, opacities=None):
    points = np.array(points, float)
    colours = np.arange(1., len(points) + 1.)[:, None] * np.array([[.2, .5, .8]])
    return points, np.full(len(points), scales), colours, np.ones(len(points)) if opacities is None else np.array(opacities, float)


def raster(view, *points, **options):
    return backdrop.raster(*splats(*points, **options), width=W, height=H, fx=FX, fy=FY, cx=CX, cy=CY, **view)


VIEW = camera((1.95, -.20, 1.40), (-1, 0, -.28))
CENTRE = (59, 79)  # the pixel the optical axis passes through: floor of (cy, cx)


def test_a_splat_lands_on_the_pixel_its_intrinsics_say():
    eye, right, down, forward = (VIEW[k] for k in ("eye", "right", "down", "forward"))
    centre, aside, below = eye + forward, eye + 2 * forward + .1 * right, eye + forward + .05 * down
    colour, depth = raster(VIEW, centre, aside, below)
    assert colour.shape == (H, W, 3) and depth.shape == (H, W)
    seen = {tuple(p) for p in np.argwhere(np.isfinite(depth))}
    assert seen == {CENTRE, (59, 79 + math.floor(FX * .1 / 2)), (59 + math.floor(FY * .05), 79)}, seen
    # Depth is measured along the optical axis: the splat off to the side is two metres away, not sqrt(4.01).
    assert depth[CENTRE] == pytest.approx(1., abs=1e-6)
    assert depth[59, 79 + math.floor(FX * .1 / 2)] == pytest.approx(2., abs=1e-6)
    assert np.allclose(colour[CENTRE], [.2, .5, .8])
    assert np.isinf(depth[0, 0]) and not colour[0, 0].any()


def test_the_nearest_splat_wins_and_a_faint_one_does_not_hide_a_solid_one():
    far, near = VIEW["eye"] + 2 * VIEW["forward"], VIEW["eye"] + VIEW["forward"]
    colour, depth = raster(VIEW, far, near)
    assert depth[CENTRE] == pytest.approx(1., abs=1e-6) and np.allclose(colour[CENTRE], [.4, 1., 1.6])
    # The nearer splat is now faint haze: the solid surface behind it is what is seen.
    colour, depth = raster(VIEW, far, near, opacities=[.99, .4])
    assert depth[CENTRE] == pytest.approx(2., abs=1e-6) and np.allclose(colour[CENTRE], [.2, .5, .8])
    # A faint splat still shows where there is nothing behind it.
    colour, depth = raster(VIEW, near, opacities=[.4])
    assert depth[CENTRE] == pytest.approx(1., abs=1e-6)


def test_a_splat_covers_a_disc_of_its_scale_in_pixels():
    eye, forward = VIEW["eye"], VIEW["forward"]
    rows, cols = np.nonzero(np.isfinite(raster(VIEW, eye + forward, scales=2. / FX)[1]))
    assert rows.min() == 57 and rows.max() == 61 and cols.min() == 77 and cols.max() == 81
    # Never more than the cap, whatever the scale; and one pixel when narrower than half a pixel.
    capped = raster(VIEW, eye + forward, scales=100.)[1]
    rows, cols = np.nonzero(np.isfinite(capped))
    assert rows.max() - rows.min() == 2 * backdrop.MAX_RADIUS_PX and cols.max() - cols.min() == 2 * backdrop.MAX_RADIUS_PX
    assert np.isfinite(capped).sum() == pytest.approx(math.pi * backdrop.MAX_RADIUS_PX**2, rel=.15)
    assert np.isfinite(raster(VIEW, eye + forward, scales=1e-9)[1]).sum() == 1


def test_camera_axes_must_form_the_usual_image_frame():
    for broken in ({"right": -VIEW["right"]}, {"down": VIEW["forward"]}, {"forward": 2 * VIEW["forward"]},
                   {"eye": [1, 2, math.nan]}, {"eye": [1, 2]}, {"forward": [0, 0, 0]}):
        with pytest.raises(ValueError):
            render({**VIEW, **broken})
    for bad in ({"width": 0}, {"height": -3}, {"fx": -FX}, {"fy": 0}, {"cx": math.inf}, {"width": 2.5}):
        with pytest.raises(ValueError):
            render(VIEW, **bad)


def test_work_area_masks_are_the_boxes_the_viewer_clears():
    low = lambda box: box[0].tolist()
    high = lambda box: box[1].tolist()
    assert [(low(b), high(b)) for b in backdrop.work_area_masks(True)] == [
        ([.89, .69, .68], [1.43, 1.03, 1.24]), ([.846, .70, .82], [.90, 1.02, 1.22]), ([1.43, .75, .80], [1.61, .97, 1.47])]
    south, east, north = (-.578, 1.418, .222)
    assert [(low(b), high(b)) for b in backdrop.work_area_masks(False)] == [
        ([.89, round(south + .025, 9), .722], [round(east - .025, 9), round(north - .025, 9), .82]), ([.89, -.18, .790], [1.15, .13, 1.36])]


def back_project(view, depth):
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    safe = np.where(np.isfinite(depth), depth, 0.)
    return (view["eye"] + safe[..., None] * view["forward"] + ((u - CX) / FX * safe)[..., None] * view["right"]
            + ((v - CY) / FY * safe)[..., None] * view["down"])


@pytest.fixture(scope="module")
def scene():
    rgb, depth = render(VIEW)
    if rgb is None:
        pytest.fail("The kitchen splat is missing, so the backdrop cannot be tested against the scan")
    return rgb, depth, back_project(VIEW, depth)


def test_output_types_and_missing_pixels(scene):
    rgb, depth, _ = scene
    assert rgb.dtype == np.uint8 and rgb.shape == (H, W, 3) and depth.dtype == np.float32 and depth.shape == (H, W)
    seen = np.isfinite(depth)
    assert seen.mean() > .8 and np.isinf(depth[~seen]).all() and not rgb[~seen].any()
    assert (depth[seen] > 0).all() and (depth[seen] < 20).all()
    assert rgb[seen].std() > 10, "the image is flat"


def test_only_a_missing_splat_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(backdrop, "SPLAT", tmp_path / "no-scan.spz")
    backdrop.cache_clear()  # a viewpoint rendered while the file existed may still be cached
    assert render(VIEW) is None
    assert backdrop.load_splat(tmp_path / "no-scan.spz") is None


def test_rendered_pixels_lie_on_the_scan_and_outside_the_work_area(scene):
    _, depth, points = scene
    seen = np.isfinite(depth)
    positions, _, _, _ = backdrop.load_splat()
    cloud = positions[~backdrop._inside(positions, backdrop.work_area_masks(False))]
    sample = np.random.default_rng(7).choice(np.flatnonzero(seen.reshape(-1)), 500, replace=False)
    query = points.reshape(-1, 3)[sample].astype(np.float32)
    # Nearest splat for each sampled pixel, twenty pixels at a time to stay small.
    distance = np.concatenate([(np.sum((cloud[None] - block[:, None]) ** 2, -1)).min(1) for block in np.split(query, 25)])
    distance = np.sqrt(distance)
    # A disc is at most four pixels wide, about five centimetres at this range.
    assert np.percentile(distance, 95) < .06 and distance.max() < .2, (np.percentile(distance, 95), distance.max())
    # Discs centred just outside the work area reach a few pixels into it; nothing deeper does.
    masks = backdrop.work_area_masks(False)
    leaked = points[seen][backdrop._inside(points[seen], masks)]
    assert len(leaked) < .08 * seen.sum(), len(leaked)
    assert min((np.minimum(leaked - low, high - leaked)).min() for low, high in masks) < .08


def test_rows_go_down_the_world_and_columns_along_right(scene):
    _, depth, points = scene
    seen = np.isfinite(depth)
    height = lambda rows: np.median(points[..., 2][rows][seen[rows]])
    assert height(slice(0, 40)) > height(slice(40, 80)) > height(slice(80, 120))
    assert np.median(points[..., 1][:, 120:][seen[:, 120:]]) > np.median(points[..., 1][:, :40][seen[:, :40]])


def test_backing_off_along_the_optical_axis_adds_that_distance():
    # A wall of splats one metre ahead: every covered pixel is exactly one metre away, 1.5 from half a metre back.
    eye, right, down, forward = (VIEW[k] for k in ("eye", "right", "down", "forward"))
    steps = np.linspace(-.12, .12, 41)  # half a pixel apart at one metre, so the wall has no gaps
    wall = np.array([eye + forward + a * right + b * down for a in steps for b in steps])
    first = raster(VIEW, *wall, scales=.003)[1]
    second = raster({**VIEW, "eye": eye - .5 * forward}, *wall, scales=.003)[1]
    seen = np.isfinite(first)
    both = seen & np.isfinite(second)  # the wall covers fewer pixels from further back
    assert seen.sum() > 400 and np.allclose(first[seen], 1.)
    assert both.sum() > 200 and np.allclose(second[both], 1.5)


def test_backing_off_from_the_scan_depthens_the_view(scene):
    first = scene[1]
    second = render({**VIEW, "eye": VIEW["eye"] - .5 * VIEW["forward"]})[1]
    both = np.isfinite(first) & np.isfinite(second)
    assert both.sum() > .5 * W * H
    assert .35 < np.median(second[both] - first[both]) < .65


def test_clearing_a_different_work_area_changes_only_pixels_there(scene):
    push = scene[1]
    manip = render(VIEW, manipulating=True)[1]
    changed = (np.isfinite(push) != np.isfinite(manip)) | (np.abs(np.where(np.isfinite(push), push, 0) - np.where(np.isfinite(manip), manip, 0)) > 1e-6)
    assert changed.any(), "clearing a different area changed nothing"
    # Boxes only one of the two work areas clears: where the images may legitimately differ.
    push_boxes, manip_boxes = (backdrop.work_area_masks(m) for m in (False, True))
    only = [box for box in push_boxes if not any(np.allclose(box[0], b[0]) for b in manip_boxes)]
    only += [box for box in manip_boxes if not any(np.allclose(box[0], b[0]) for b in push_boxes)]
    explained = np.zeros(changed.sum(), bool)
    for depth in (push, manip):
        finite = np.isfinite(depth[changed])
        points = back_project(VIEW, depth)[changed][finite]
        # Distance from each changed pixel's point to the nearest of those boxes, zero inside it.
        gap = np.min([np.sqrt((np.clip(points - high, 0, None) ** 2 + np.clip(low - points, 0, None) ** 2).sum(-1))
                      for low, high in only], axis=0)
        explained[finite] |= gap < .08
    assert explained.mean() > .99, explained.mean()


def test_fixed_viewpoints_are_cached_within_a_bound_and_read_only(scene):
    backdrop.cache_clear()
    rgb, depth = render(VIEW)
    again = render(VIEW)
    assert again[0] is rgb and again[1] is depth
    assert not rgb.flags.writeable and not depth.flags.writeable
    with pytest.raises(ValueError):
        rgb[0, 0] = 0
    rgb.copy()[:] = 0
    assert render(VIEW)[0].any(), "editing a copy changed the cached image"
    backdrop.cache_clear()
    for i in range(backdrop.CACHE_ENTRIES + 8):
        render({**VIEW, "eye": VIEW["eye"] + np.array([0, .01 * i, 0])}, width=16, height=12, fx=8.57, fy=8.57, cx=7.5, cy=5.5)
    assert len(backdrop._CACHE) == backdrop.CACHE_ENTRIES
