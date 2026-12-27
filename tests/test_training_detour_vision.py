from types import SimpleNamespace
import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training import detour_vision
from pipeline.training.detour_vision import CELL, assess_floor, assess_increment, assess_volume, choose_survey_views, registered_views, support_tiles, swept_cells
from pipeline.training.vision import DEPTH_SIZE, MAX_AGE, SIDE_OFFSETS, camera_rays


POSE = dict(eye=(0., 0., .38), look=(0., 1., 0.), right=(1., 0., 0.), fov=70.)
PLANE = (0., 0., 0.)


def ranges(pose, wall=2., slope=.18, floor_height=0.):
    i, j = np.indices((DEPTH_SIZE, DEPTH_SIZE)).reshape(2, -1)
    eye, ray = camera_rays(pose, i, j)
    walls = (wall+slope*eye[0]-eye[1])/(ray[:, 1]-slope*ray[:, 0])
    floor = np.full(len(walls), np.inf)
    downward = ray[:, 2] < 0
    floor[downward] = (floor_height-eye[2])/ray[downward, 2]
    return np.rint(1000*np.minimum(walls, floor)).astype(np.uint16).reshape(DEPTH_SIZE, DEPTH_SIZE)


def bundle(wall=2., slope=.18, floor_height=0.):
    side = [ranges(dict(POSE, eye=(offset, 0., .38)), wall, slope, floor_height) for offset in SIDE_OFFSETS]
    return registered_views(POSE, ranges(POSE, wall, slope, floor_height), side)


@given(st.integers(-4, 3), st.integers(17, 25), st.integers(4, 8))
def test_swept_cells_require_actual_space_between_eye_and_first_return(x, y, h):
    cells = np.array([[x, y, h], [x, -4, h]])
    assessment = assess_volume(cells, PLANE, bundle(), age=.08)
    assert assessment.free.tolist() == [True, False]
    assert assessment.state == "unverified" and not assessment.occupied.any()


def test_returns_veto_free_votes_but_do_not_mark_hidden_volume_occupied():
    poses = bundle()
    obstruction_pose = poses[0][0]
    scene = [(obstruction_pose, ranges(obstruction_pose, wall=1.025, slope=0.)), *poses[1:]]
    cells = np.array([[0, 20, 7], [0, 24, 7]])
    blocked = assess_volume(cells, PLANE, scene, age=.05)
    assert blocked.state == "blocked"
    assert blocked.occupied.tolist() == [True, False]
    assert blocked.free.tolist() == [False, True]
    hidden_scene = [(pose, ranges(pose, wall=1.025, slope=.03)) for pose, _ in poses]
    hidden = assess_volume(cells, PLANE, hidden_scene, age=.05)
    assert hidden.state == "blocked" and not hidden.free.any()
    assert not hidden.occupied[1]


def test_one_usable_lens_does_not_establish_a_clear_lane():
    views = list(bundle())
    cell = np.array([[0, 20, 7]])
    assert assess_volume(cell, PLANE, views, age=.1).state == "clear"
    views[1] = (views[1][0], np.zeros_like(views[1][1]))
    assert assess_volume(cell, PLANE, views, age=.1).state == "clear"
    views[2] = (views[2][0], np.full_like(views[2][1], 65535))
    assert assess_volume(cell, PLANE, views, age=.1).state == "unverified"


def test_a_missing_ray_inside_the_cell_projection_cannot_be_treated_as_free():
    views = list(bundle())
    cell = np.array([[0, 20, 7]])
    for index in (0, 2):
        pose, depth = views[index]
        depth = depth.copy()
        point = (cell[0]+.5)*CELL-np.asarray(pose["eye"])
        scale = DEPTH_SIZE/(2*np.tan(np.deg2rad(pose["fov"]/2))*point[1])
        center = DEPTH_SIZE/2
        depth[int(center-point[2]*scale), int(center+point[0]*scale)] = 0
        views[index] = (pose, depth)
    assessment = assess_volume(cell, PLANE, views, age=.1)
    assert assessment.state == "unverified" and not assessment.occupied.any()


def test_invalid_neighbor_only_counts_when_its_pixel_footprint_can_reach_the_cell():
    cell = np.array([[5, 20, 7]])
    views = list(bundle())
    for index in (1, 2):
        pose, depth = views[index]
        width_scale = DEPTH_SIZE/(2*math.tan(math.radians(pose["fov"])/2))
        left = DEPTH_SIZE/2+(cell[0,0]*CELL-pose["eye"][0])*width_scale/((cell[0,1]+1)*CELL)
        outside, grazing = depth.copy(), depth.copy()
        outside[:, math.floor(left)-1] = 0
        grazing[:, math.floor(left)] = 0
        views[index] = (pose, outside, grazing)
    outside = [(v[0],v[1]) for v in views]
    grazing = [(v[0],v[-1]) for v in views]
    assert assess_volume(cell, PLANE, outside, age=.05).state == "clear"
    assert assess_volume(cell, PLANE, grazing, age=.05).state == "unverified"


def test_near_side_ray_only_needs_range_beyond_where_it_leaves_the_cell():
    cell = np.array([[5, 20, 7]])
    views = list(bundle())
    for index in (0, 1):
        pose, image = views[index]
        x1, y0 = (cell[0,0]+1)*CELL, cell[0,1]*CELL
        scale = DEPTH_SIZE/(2*math.tan(math.radians(pose["fov"])/2))
        edge = math.floor(DEPTH_SIZE/2+(x1-pose["eye"][0])*scale/y0)
        depth = image.copy()
        depth[DEPTH_SIZE//2, edge] = 1070
        views[index] = (pose, depth)
    assessment = assess_volume(cell, PLANE, views, age=.05)
    assert assessment.state == "clear" and not assessment.occupied.any()


@given(st.lists(st.integers(-12,12), min_size=3, max_size=3),
       st.lists(st.integers(-2,2), min_size=3, max_size=3), st.integers(10, 499))
def test_a_point_inside_a_pixel_tile_cannot_lie_beyond_its_exit_bound(ray, offset, cm):
    direction = np.asarray(ray)/10
    distance = cm/100
    point = (direction+np.asarray(offset)*.005)*distance
    hits, far = detour_vision._pixel_exit((point-.01)[None], (point+.01)[None],
                                         (direction-.01)[None], (direction+.01)[None])
    assert hits[0] and far[0] >= distance


@pytest.mark.parametrize("age,replayed,state", [(MAX_AGE+.001, False, "stale"), (-.01, False, "stale"),
                                                (float("nan"), False, "stale"), (.1, True, "replayed")])
def test_expired_and_replayed_images_approve_no_cells(age, replayed, state):
    assessment = assess_volume(np.array([[0, 20, 7]]), PLANE, bundle(), age=age, replayed=replayed)
    assert assessment.counts() == dict(state=state, free=0, occupied=0, unseen=1, total=1)


def test_certificate_expires_even_if_analysis_started_in_time(monkeypatch):
    readings = iter((1., 1.01, 1.02, 1.03, 1.91))
    monkeypatch.setattr(detour_vision, "time", SimpleNamespace(perf_counter=lambda: next(readings)))
    assessment = assess_volume(np.array([[0, 20, 7]]), PLANE, bundle(), age=.1)
    assert assessment.counts() == dict(state="stale", free=0, occupied=0, unseen=1, total=1)


def test_copied_pixels_and_coincident_centers_are_not_independent():
    views = bundle()
    cell = np.array([[0, 20, 7]])
    copies = [(pose, views[0][1]) for pose, _ in views]
    assert assess_volume(cell, PLANE, copies, age=.1).state == "unverified"
    same_center = [(POSE, depth) for _, depth in views]
    assert assess_volume(cell, PLANE, same_center, age=.1).state == "unverified"


@given(st.integers(4, 20), st.integers(2, 6), st.floats(-.12, .12))
def test_voxelization_includes_intermediate_side_motion_but_excludes_the_support_floor(end, layer, slope):
    height = layer*CELL + .015
    x = end*CELL + .015
    body = np.array([[[[.015, .015, .015], [.035, .035, height]]],
                     [[[x, .015, x*slope+.015], [x+.02, .035, x*slope+height]]]])
    cells = set(map(tuple, swept_cells(body, (slope, 0., 0.))))
    assert all((j, 0, 1) in cells for j in range(end+1))
    assert all(layer >= 1 for _, _, layer in cells)


@given(st.integers(-3,2), st.integers(17,24))
def test_floor_support_needs_two_complete_views_of_the_current_surface(x, y):
    tiles = np.array([[x,y], [x,-4]])
    report = assess_floor(tiles, PLANE, bundle(), age=.02)
    assert report.free.tolist() == [True, False] and not report.occupied.any()
    assert assess_floor(tiles[:1], PLANE, bundle(wall=.64), age=.02).state == "unverified"


@pytest.mark.parametrize("surface", [.037, -.085])
def test_a_measured_low_step_or_drop_vetoes_floor_support(surface):
    tiles = np.array([[0,20]])
    views = bundle()
    obstructed = [(POSE, ranges(POSE, floor_height=surface)), *views[1:]]
    report = assess_floor(tiles, PLANE, obstructed, age=.02)
    assert report.state == "blocked" and report.occupied.tolist() == [True] and not report.free.any()


def test_floor_support_cannot_use_expired_images_or_missing_pixels():
    tiles = np.array([[0,20]])
    views = list(bundle())
    assert assess_floor(tiles, PLANE, views, age=MAX_AGE+.01).state == "stale"
    for index in (0,2):
        pose, image = views[index]
        depth = image.copy()
        point = np.array([.025,1.025,0.])-np.asarray(pose["eye"])
        scale = DEPTH_SIZE/(2*math.tan(math.radians(pose["fov"])/2)*point[1])
        center = DEPTH_SIZE/2
        depth[int(center-point[2]*scale),int(center+point[0]*scale)] = 0
        views[index] = (pose, depth)
    assert assess_floor(tiles, PLANE, views, age=.02).state == "unverified"


def test_support_tiles_cover_intermediate_foot_placements_and_exclude_high_parts():
    shapes = np.array([[[[.01,.01,.02],[.04,.04,.06]], [[.6,.7,.5],[.8,.9,.8]]],
                       [[[.21,.01,.04],[.24,.04,.07]], [[.6,.7,.5],[.8,.9,.8]]]])
    assert support_tiles(shapes, PLANE).tolist() == [[i,0] for i in range(5)]


def test_a_clear_3d_sweep_does_not_substitute_for_floor_support():
    cells, tiles = np.array([[0,20,7]]), np.array([[0,20]])
    views = bundle()
    assert assess_increment(cells, tiles, PLANE, views, age=.03).state == "clear"
    report = assess_increment(cells, tiles, PLANE, [(POSE,ranges(POSE,floor_height=-.085)), *views[1:]], age=.03)
    assert (report.state, report.volume.state, report.floor.state) == ("blocked", "clear", "blocked")


def test_floor_validation_uses_the_time_left_after_volume_validation(monkeypatch):
    ticks = [1.]
    clear = detour_vision.Coverage("clear", np.array([True]), np.array([False]))
    def finish_volume(*_, **_kw):
        ticks[0] += MAX_AGE
        return clear
    monkeypatch.setattr(detour_vision, "time", SimpleNamespace(perf_counter=lambda: ticks[0]))
    monkeypatch.setattr(detour_vision, "assess_volume", finish_volume)
    report = assess_increment(np.array([[0,20,7]]), np.array([[0,20]]), PLANE, bundle(), age=.03)
    assert (report.state, report.volume.state, report.floor.state) == ("stale", "stale", "stale")
    assert not report.volume.free.any() and not report.floor.free.any()


@given(
    st.lists(st.lists(st.booleans(),min_size=8,max_size=8),min_size=6,max_size=6),
    st.lists(st.integers(1,8),min_size=8,max_size=8),
    st.integers(2,6),
)
def test_mount_ranking_counts_only_independently_observed_cells(support,weights,limit):
    eyes = np.array([[0.,0.,0.],[0.,0.,0.],[.04,0.,0.],[.14,0.,0.],[-.18,0.,0.],[0.,.2,0.]])
    masks = np.asarray(support,dtype=bool)
    selected,covered = choose_survey_views(eyes,masks,np.asarray(weights),limit)
    assert len(selected)==len(set(selected))<=limit
    expected = np.zeros(8,dtype=bool)
    for i in selected:
        for j in selected:
            if j<i and np.linalg.norm(eyes[i]-eyes[j])>=.10:
                expected |= masks[i]&masks[j]
    assert np.array_equal(covered,expected)
    _,ceiling = choose_survey_views(eyes,masks,np.asarray(weights),len(eyes))
    for i in range(len(eyes)):
        for j in range(i):
            if np.linalg.norm(eyes[i]-eyes[j])>=.10:
                expected |= masks[i]&masks[j]
    assert np.array_equal(ceiling,expected)
