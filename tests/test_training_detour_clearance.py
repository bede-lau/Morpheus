import math

import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.detour_clearance import SWEEP_DIRECTIONS, directional_cells, swept_clearance


@given(st.integers(1, 20), st.integers(1, 10), st.integers(-15, 15))
def test_sparse_pose_samples_include_hazard_between_them(gap, half_width, shift):
    width = half_width / 10
    middle = shift / 10
    excursion = width + gap / 10
    trajectory = np.array([[[[-excursion-width+middle, -.2, 0.], [-excursion+width+middle, .2, .4]]],
                           [[[excursion-width+middle, -.2, 0.], [excursion+width+middle, .2, .4]]]])
    obstacle = np.array([[[middle-.025, -.025, 0.], [middle+.025, .025, .4]]])
    assert swept_clearance(trajectory[:1], obstacle) == pytest.approx(gap/10-.025)
    assert swept_clearance(trajectory[1:], obstacle) == pytest.approx(gap/10-.025)
    assert swept_clearance(trajectory, obstacle) == 0.


@given(st.integers(1, 30), st.integers(0, 30), st.permutations([0, 1, 2]))
def test_clearance_respects_height_padding_and_coordinate_order(height, pad, order):
    height, pad = height/100, pad/100
    body = np.array([[[[-.2, -.2, height], [.2, .2, height+.10]]],
                     [[[-.2, .0, height], [.2, .4, height+.10]]]])
    obstacle = np.array([[[-.3, -.1, -.10], [.3, .2, 0.]]])
    order = list(order)
    assert swept_clearance(body, obstacle) == pytest.approx(height)
    assert swept_clearance(body[..., order], obstacle[..., order], pad) == pytest.approx(max(0., height-pad))


@given(st.integers(1, 30), st.integers(1, 30), st.integers(2, 15))
def test_upright_cylinder_does_not_inherit_the_corners_of_a_box(x, y, radius):
    x, y, radius = x/100, y/100, radius/100
    body = np.array([[[[x, y, .1], [x+.08, y+.05, .3]]]])
    fixed = np.empty((0, 2, 3))
    assert swept_clearance(body, fixed, upright_cylinders=[(0., 0., radius, 0., .36)]) == pytest.approx(
        max(0., math.hypot(x, y)-radius))


@pytest.mark.parametrize("padding", [float("nan"), float("inf"), -.01])
def test_invalid_clearance_inputs_cannot_approve_a_route(padding):
    box = np.array([[[-.2, -.2, 0.], [.2, .2, .4]]])
    with pytest.raises(ValueError):
        swept_clearance(box[None], box, padding)


@given(st.floats(.02,.6), st.floats(-1.,1.), st.integers(0,2))
def test_directional_sweep_removes_a_sphere_bounding_box_corner(radius, shift, axis):
    origin = np.array([shift,0.,.2])
    corner = np.roll([.9,.9,0.],axis)*radius+origin
    support = (origin@SWEEP_DIRECTIONS.T+radius).reshape(1,1,-1)
    kept = directional_cells([origin,corner],.1*radius,support,.05*radius)
    assert kept.tolist()==[True,False]


@given(st.floats(-math.pi,math.pi), st.floats(0.,1.), st.floats(.1,2.))
def test_directional_sweep_keeps_surface_between_translated_rotated_boxes(yaw,alpha,distance):
    c,s = math.cos(yaw),math.sin(yaw)
    rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    widths = np.array([.2,.15,.1])
    shifts = np.array([[0.,0.,0.],[distance,-.2,.1]])
    endpoints = shifts@SWEEP_DIRECTIONS.T+np.abs(SWEEP_DIRECTIONS@rotation)@widths
    corners = (np.indices((2,2,2)).reshape(3,-1).T*2.-1.)*widths
    points = corners@rotation.T+alpha*shifts[1]
    assert directional_cells(points,.01,endpoints[:,None],0.).all()
