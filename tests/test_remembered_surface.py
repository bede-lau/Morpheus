"""Previously measured extents are advisory history, never new observations."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from test_geometry_fast import ramp

from pipeline.training.angle_survey import (
    GeometryPreview,
    _clipped_span,
    _fragmented_sizes,
    _unassigned_border,
    _unresolved_extent,
)


@given(st.integers(0, 2), st.floats(min_value=0.0061, max_value=0.08))
def test_measured_overlap_must_cover_prior_and_current_spans(axis, excess):
    surface = {"span_m": [0.06, 0.04, 0.02]}
    visible = surface["span_m"].copy()
    visible[axis] += excess
    wide = {"visible_span": visible}
    other = {"visible_span": (0.055, 0.038, 0.025)}
    assert _clipped_span(surface, wide, other)
    assert _clipped_span(surface, other, wide)
    assert not _clipped_span(surface, other, other)


@given(st.floats(min_value=0.0031, max_value=0.00999))
def test_thin_surface_can_lose_a_whole_end_to_the_support_mask(height):
    capture = SimpleNamespace(rows=[{"support_z": 0.62}])
    cloud = np.array([[0, 0, 0.6231], [0.03, 0.02, 0.62 + height]])
    assert _unresolved_extent(capture, 0, cloud)


@pytest.mark.parametrize("case", ["loose", "owned", "plane", "split", "inside"])
def test_border_requires_an_unassigned_connected_foreground(case):
    z = np.ones((32, 32))
    labels = np.full_like(z, -1, dtype=int)
    patch = np.s_[12:15, 14:18] if case == "inside" else np.s_[5:8, 14:18]
    if case != "plane":
        z[patch] = 1.04
    if case == "owned":
        labels[patch] = 7
    if case == "split":
        z[6, 14:18] = 1
        z[22, 14:18] = 1.04
    capture = SimpleNamespace(
        view=SimpleNamespace(depth=z, rays=np.eye(3), origin=np.zeros(3)),
        rows=[{"box": (10, 8, 20, 20), "support_z": 1.0}],
        labels=labels,
    )
    assert _unassigned_border(capture, 0) is (case == "loose")


@given(st.integers(1, 20), st.integers(0, 10), st.booleans())
def test_anonymous_fragments_withhold_only_nearby_surface(scale, gap, reverse):
    def region(key, box):
        return {"id": key, "box": tuple(v * scale for v in box)}

    first = region(7, (0, 0, 24, 30))
    other = region(8, (72, 0, 96, 30))
    part = region(None, (24 + gap, 5, 31 + gap, 14))
    rows = [first, other, part]
    if reverse:
        rows.reverse()
    surface = {"span_m": [0.02, 0.03, 0.01]}
    for row in first, other:
        row["observed_surface"] = surface
    _fragmented_sizes(rows)
    assert first["id"] == 7 and first["observed_surface"] is None
    assert other["observed_surface"] == surface
    assert "observed_surface" not in part
    first["observed_surface"] = surface
    part["id"] = 9
    _fragmented_sizes(rows)
    assert first["observed_surface"] == surface


def test_earlier_estimate_survives_hidden_frame_without_becoming_a_new_measurement():
    survey = GeometryPreview()
    survey(0, ramp())
    (side,) = survey(1, ramp(0.35))["regions"]
    measured = deepcopy(side["observed_surface"])
    assert measured["height_above_support_m"] == pytest.approx(0.045, abs=0.002)
    side["observed_surface"]["span_m"][0] = 50
    covered = dict(ramp(), stamp=2)
    covered["depth"].fill(1.0)
    assert not survey(2, covered)["regions"]
    for t in [3, 7]:
        (row,) = survey(t, dict(ramp(), stamp=t))["regions"]
        assert row["preview_id"] == side["preview_id"]
        assert not row["observed_surface"]
        assert row["remembered_surface"] == dict(measured, stamp=1)
        row["remembered_surface"]["span_m"][1] = 99
        assert "dimensions" not in row and "name" not in row


@given(st.integers(2, 512), st.floats(min_value=0.109, max_value=1))
def test_no_transfer_on_motion_partial_observations_or_incompatible_extent(
    other, value
):
    survey = GeometryPreview()
    saved = {"span_m": [0.1, 0.1, 0.1]}
    survey._remember([{"id": 1, "observed_surface": saved}], 1)
    stable = {"id": 1, "observed_surface": None, "visible_span": (0.1, 0.1, 0.1)}
    cases = [
        dict(stable, id=None),
        dict(stable, id=other),
        dict(stable, partial=True),
        dict(stable, visible_span=(0.1, value, 0.1)),
        dict(stable, translation_m=[0.2, 0, 0]),
        stable,
    ]
    for row in cases:
        survey._remember([row], 2)
        assert "remembered_surface" not in row
    assert not survey._measurements
