"""A pending strong shape cannot take a rival's refined footprint."""

import numpy as np
import pytest
from test_surface_footprints import capture, scene

from pipeline.training import surface_footprints
from pipeline.training import survey_translation as motion
from pipeline.training.angle_survey import _Capture


@pytest.mark.parametrize("blue_columns", [14, 10])
def test_cropped_wings_cannot_hide_a_shape_rival_from_recall(blue_columns):
    def view(t):
        image, patches = scene(
            t,
            mode="original" if t else "copy",
            shift=500 if t else 0,
            camera=3 if t == 2 else 0,
            tall_neighbours=True,
        )
        if not t:
            x, y, _, v = patches[0]["box"]
            image["rgb"][y:v, x : x + blue_columns] = (18, 20, 240)
        # Only the reference mask includes the wings. They remain visible
        # in both new frames but fall outside the detected rectangle.
        patch = patches[0 if t else 1]
        x, y, u, v = patch["box"]
        if not t:
            mask = np.pad(patch["mask"], ((0, 0), (4, 4)))
            mask[7:17, :] = True
            patch.update(box=(x - 4, y, u + 4, v), mask=mask)
        image["depth"][y + 7 : y + 17, x - 4 : u + 4] = 0.98
        image["rgb"][y + 7 : y + 17, x - 4 : u + 4] = (240, 20, 18)
        return _Capture(image, patches=patches)

    search = motion.TranslationSearch(view(0), {0, 1}, recall=True)
    if blue_columns == 10:
        # Enough red pixels for a frozen recheck of an earlier displacement.
        search.verified[0] = np.array([1.0, 0.0, 0.0])
    assert not search.recover(view(1), {}, {0, 1})
    assert search._nominations[0] == {0}
    assert not search.rechecked
    assert not search.recover(view(2), {}, set())
    assert not search.confirming
    assert not search.verified


def test_refined_footprint_stays_in_recall_competition(monkeypatch):
    image, patches = scene(0, mode="copy", tall_neighbours=True)
    x, y, u, v = patches[1]["box"]
    patches[1]["box"] = (x, y, u - 3, v)
    patches[1]["mask"] = patches[1]["mask"][:, :-3]
    image["depth"][y:v, x : u - 3] = 0.977
    search = motion.TranslationSearch(
        _Capture(image, patches=patches), {0, 1}, recall=True
    )
    with monkeypatch.context() as first:
        first.setattr(surface_footprints, "distinctive_pairs", lambda *args: [])
        first.setattr(search, "_recall", lambda *args, **kwargs: ())
        assert not search.recover(
            capture(1, shift=500, tall_neighbours=True), {}, {0, 1}
        )
        assert 0 in search._strong_pending

    def align(a, i, b, j, shift, scale, *, fit=None):
        return shift, 0.70 if i == 0 else 0.40, np.ones(6), np.zeros(6)

    def refine(a, i, b, j, scale, fit):
        return fit[0], 0.85, fit[2], fit[3]

    monkeypatch.setattr(search, "_search", lambda *args: {})
    monkeypatch.setattr(motion, "_align_surface", align)
    monkeypatch.setattr(motion, "_refine_motion", refine)
    monkeypatch.setattr(surface_footprints, "distinctive_pairs", lambda *args: [(1, 0)])
    current = capture(2, shift=500, camera=3, tall_neighbours=True)
    recall = search._recall
    competition = {}

    def check(frame, profiles, refs, used, vectors, fits, **kwargs):
        competition.update(used=used, fits=fits)
        yield from recall(frame, profiles, refs, used, vectors, fits, **kwargs)

    monkeypatch.setattr(search, "_recall", check)
    assert not search.recover(current, {}, set())
    assert 1 in search.confirming
    assert 0 in competition["used"]
    assert competition["fits"][1, 0][1] == 0.85


@pytest.mark.parametrize(
    "shape_first, retry", [(True, False), (False, False), (True, True)]
)
def test_two_references_nominating_one_target_cannot_corroborate(
    monkeypatch, shape_first, retry
):
    def view(t, patterns):
        image, patches = scene(t, shift=500 if t else 0, camera=max(0, (t - 1) * 3))
        for patch, pattern in zip(patches, patterns, strict=False):
            x, y, u, v = patch["box"]
            tile = image["rgb"][y:v, x:u]
            tile[:] = 70
            if pattern == "spots":
                tile[:, ::5] = 255
                if t == 1:
                    tile[:, :6] = (0, 245, 52)
                    tile[:, -6:] = (245, 0, 52)
            if pattern == "stripes":
                tile[:, :6] = (245, 0, 20)
                tile[:, -6:] = (0, 245, 20)
                if t == 2:
                    tile[:, ::2, 2] += 70
        return _Capture(image, patches=patches)

    search = motion.TranslationSearch(
        view(0, ["stripes", "spots"]), {0, 1}, recall=True
    )
    # Gray has the mean colour of one reference and the spatial footprint
    # of the other. The shared destination is contested in one of the views.
    if shape_first:
        assert not search.recover(view(1, ["spots"]), {}, {0, 1})
        assert 1 in search._strong_pending
        second = view(2, ["gray"])
    else:
        assert not search.recover(view(1, ["gray"]), {}, {0, 1})
        assert search._nominations[0] == {0, 1}
        assert 0 not in search._strong_pending
        second = view(2, ["stripes"])
    with monkeypatch.context() as patch:
        if retry:
            # Only the upper-surface fit sees the rival. Its evidence must
            # still invalidate the other owner's pending shape on view three.
            align = motion._align_surface

            def exhausted(a, i, b, j, shift, scale, *, fit):
                if (i, j) == (1, 0):
                    return shift + [0.005, 0, 0], 0.4, np.ones(6), np.zeros(6)
                return align(a, i, b, j, shift, scale, fit=fit)

            patch.setattr(motion, "_align_surface", exhausted)
            patch.setattr(motion, "_refine_motion", lambda *args: args[-1])
        assert not search.recover(second, {}, set())
    if shape_first:
        assert search._nominations[0] == {0, 1}
        # The disputed shape must not authorize a frozen recheck or count
        # as the first of two consecutive shape observations.
        assert not search.recover(view(3, ["gray"]), {}, set())
        assert not search.verified
