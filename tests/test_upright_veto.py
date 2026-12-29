"""A grazing view can hide one lateral extent of a displaced upright copy."""

import numpy as np
import pytest

from pipeline.training.survey_translation import _shelf_rivals

IDS = np.array([0, 1])


@pytest.fixture
def profiles():
    # The final center coordinate is height above the local support.
    centers = np.array([[0, 0, 0.086], [1, 1, 0.0864]])
    spans = np.array([[0.045, 0.030, 0.081], [0.029, 0.027, 0.0815]])
    levels = np.array([0.84, 0.62])
    colors = np.array([[155, 140, 135], [171, 154, 148]])
    return centers, spans, levels, colors


@pytest.mark.parametrize("axis", [0, 1])
def test_hidden_side_veto_is_symmetric_and_only_for_mobile_rivals(profiles, axis):
    spans = profiles[1]
    if axis:
        spans[:, :2] = spans[:, [1, 0]]
    assert _shelf_rivals(profiles, IDS).all()
    assert not _shelf_rivals(profiles, IDS[:1], stationary=[1]).any()
    assert not _shelf_rivals(profiles, IDS, vacancies={0, 1}).any()


@pytest.mark.parametrize(
    ("field", "index", "value"),
    [
        (0, (1, 2), 0.090),  # unequal top heights
        (1, (1, 2), 0.072),  # unequal visible vertical extents
        (1, (0, 1), 0.040),  # both lateral extents disagree
        (1, (0, 0), 0.065),  # too much hidden width
        (2, 1, 0.84),  # same support
        (3, (1, 0), 125),  # color disagreement, not a uniform shift
    ],
)
def test_similar_height_alone_cannot_veto(profiles, field, index, value):
    profiles[field][index] = value
    assert not _shelf_rivals(profiles, IDS).any()


def test_wide_objects_keep_the_original_two_axis_rule(profiles):
    profiles[1][:, 0] = [0.099, 0.083]
    assert not _shelf_rivals(profiles, IDS).any()
    profiles[1][1, 0] = 0.096
    assert _shelf_rivals(profiles, IDS, vacancies={0, 1}).all()
