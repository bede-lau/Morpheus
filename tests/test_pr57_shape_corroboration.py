"""A pending shape may corroborate a fresh footprint only with independent proof."""

import pytest
from test_surface_footprints import capture, scene

from pipeline.training import surface_footprints
from pipeline.training.angle_survey import _Capture
from pipeline.training.survey_translation import TranslationSearch


@pytest.mark.parametrize(
    "case",
    [
        "match",
        "disabled",
        "same_pose",
        "gap",
        "disagreement",
        "replacement",
        "copy",
        "late_vacancy",
        "no_vacancy",
        "weak_shape",
        "fragment",
        "prior_copy",
        "revoked",
        "conflict",
        "short_shape",
        "short_footprint",
    ],
)
def test_shape_then_footprint_requires_independent_proof(monkeypatch, case):
    search = TranslationSearch(capture(0), {0}, recall=case != "disabled")
    # Isolate the two nomination paths without manufacturing alignment scores.
    # A four-pixel gap passes the shape shortlist but fails 12 mm isolation.
    # The next view separates the pieces within the 8 mm motion tolerance.
    # At 2 mm/px, a 13 vs 16 pixel shift straddles the 30 mm motion floor.
    first_shift, second_shift = {
        "fragment": (424, 427),
        "short_shape": (-13, -16),
        "short_footprint": (-16, -13),
        "disagreement": (500, 511),
    }.get(case, (500, 500))
    image, patches = scene(1, shift=first_shift)
    if case == "weak_shape":
        # About 82% overlap passes ordinary shape search but fails surface fit.
        patches[0]["mask"][7:17, 7:17] = False
    if case == "prior_copy":
        # Outside the shape colour gate, still a rival in footprint space.
        x, y, u, v = patches[1]["box"]
        image["rgb"][y:v, x:u] = (200, 20, 18)
    first = _Capture(image, patches=patches)
    with monkeypatch.context() as patch:
        patch.setattr(search, "_recall", lambda *args, **kwargs: ())
        patch.setattr(surface_footprints, "distinctive_pairs", lambda *args: [])
        vacancy = set() if case == "late_vacancy" else {0}
        assert 0 not in search.recover(first, {}, vacancy)
        assert (0 in search.pending) == bool(vacancy)

    if case == "gap":
        search.interrupt()
    if case == "no_vacancy":
        search.cleared.clear()
    if case == "revoked":
        search.pending.pop(0)

    def exhausted(current, stationary, prior, *args):
        if case == "conflict":
            shift, pose = prior[0]
            search.pending[0] = (shift + [0.1, 0, 0], pose)
        return {}

    monkeypatch.setattr(search, "_search", exhausted)
    second = capture(
        2,
        shift=second_shift,
        camera=0 if case == "same_pose" else 3,
        mode=case if case in ("replacement", "copy") else "original",
    )
    result = search.recover(second, {}, {0} if case == "late_vacancy" else set())
    assert (0 in result) == (case == "match")
    if case == "match":
        assert result[0][0] == 0
        assert result[0][1] == pytest.approx([1, 0, 0], abs=1e-4)
        # Mixed evidence cannot authorize an extra one-frame recheck.
        monkeypatch.setattr(surface_footprints, "distinctive_pairs", lambda *args: [])
        assert 0 not in search.recover(capture(3, shift=500, camera=6), {}, set())
        assert 0 not in search.rechecked
