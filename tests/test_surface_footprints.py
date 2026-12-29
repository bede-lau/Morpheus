"""Dense object returns need separated foregrounds and two distinct poses."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pipeline.training import survey_translation, survey_votes
from pipeline.training.angle_survey import AngleSurvey, _Capture
from pipeline.training.preview_memory import PersistentPreview
from pipeline.training.surface_footprints import distinctive_pairs, footprints
from pipeline.training.survey_translation import _profiles, _votes


def scene(stamp, *, shift=0, camera=0, mode="original", tall_neighbours=False):
    rgb = np.full((460, 640, 3), 100, np.uint8)
    depth = np.ones(rgb.shape[:2], np.float32)
    patches = []
    for i in range(100):
        left = 30 + 44 * (i % 10) - camera
        top = 20 + 44 * (i // 10)
        if i == 0:
            left += shift
            if mode == "absent":
                continue
        right, bottom = left + 24, top + 24
        tall = tall_neighbours and i and not (i == 1 and mode == "copy")
        depth[top:bottom, left:right] = 0.96 if tall else 0.98
        target = rgb[top:bottom, left:right]
        target[:] = (18, 20, 240)
        if mode == "striped":
            # All candidates have the same dimensions and mean colour.
            target[:, :12] = (240, 20, 18)
            if i == 0:
                target[:] = target[:, ::-1].copy()
        elif (i == 0 and mode != "replacement") or (i == 1 and mode == "copy"):
            target[:] = (240, 20, 18)
        patches.append(
            {
                "box": (left, top, right, bottom),
                "partial": False,
                "support_z": 0.0,
                "mask": np.ones((24, 24), bool),
            }
        )
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0
    pose[0, 3] = camera / 500
    intrinsics = np.array([[490.0, 0.0, 320.0], [0.0, 490.0, 230.0], [0.0, 0.0, 1.0]])
    return {
        "rgb": rgb,
        "depth": depth,
        "world_from_camera": pose,
        "intrinsics": intrinsics,
        "stamp": stamp,
    }, patches


def capture(*args, **kwargs):
    frame, patches = scene(*args, **kwargs)
    return _Capture(frame, patches=patches)


@settings(max_examples=18, deadline=None)
@given(seed=st.integers(0, 1000000), stride=st.sampled_from([1, 5]))
def test_accelerated_votes_match_numpy_including_occlusions_and_edges(seed, stride):
    kernel = survey_votes.kernel()
    if kernel is None:
        pytest.skip("Optional C compiler unavailable")
    rng = np.random.default_rng(seed)
    a, b = capture(0), capture(1, camera=2)
    a.source[:512:7] = -2
    b.near[::3] += 0.005
    b.view.depth[::7] = np.nan
    b.rgb[::5] = (0, 255, 0)
    shifts = rng.normal(size=(25, 3)) * [0.019, 0.017, 0.002]
    shifts[:5] = [[0, 0, 0], [-2, 0, 0], [0, 2, 0], [0, 0, 1], [0.001, -0.001, 0]]
    expected = _votes(a, 0, b, 0, shifts, stride)
    b.vote_kernel = kernel
    np.testing.assert_array_equal(_votes(a, 0, b, 0, shifts, stride), expected)


def test_vote_buffer_mismatch_rejected_before_native_call():
    frame = capture(0)
    with pytest.raises(ValueError, match="Inconsistent survey buffers"):
        survey_votes.reduce_votes(
            None,
            np.zeros((5, 3)),
            np.zeros((1, 3)),
            frame.source,
            0,
            frame.colors,
            frame,
            0,
        )


def test_dense_fallback_without_compiler(monkeypatch):
    monkeypatch.setattr(survey_votes, "kernel", lambda: None)
    survey = start()
    read(survey, 1, mode="absent")
    assert read(survey, 2, shift=500)[0]["id"] is None
    assert read(survey, 3, shift=500, camera=2)[0]["id"] == 1


@pytest.mark.parametrize("focal", [75, 320, 1600])
@pytest.mark.parametrize("first_ok", [True, False])
def test_retry_starts_at_measured_center_and_is_bounded(monkeypatch, focal, first_ok):
    frame = capture(0)
    frame.view.k[0, 0] = frame.view.k[1, 1] = focal
    offsets = []
    shift = np.array([0.06, 0.0, 0.0])

    def align(a, i, b, j, measured, scale, steps, *, prefer_center):
        assert prefer_center and np.array_equal(measured, shift)
        offsets.append(scale * steps[0])
        return measured + 0.001, 0.8 if first_ok else 0.4, np.ones(6), np.zeros(6)

    monkeypatch.setattr(survey_translation, "_align", align)
    survey_translation._align_surface(frame, 0, frame, 0, shift, 0.05)
    assert len(offsets) == (1 if first_ok or focal == 1600 else 2)
    if len(offsets) == 2:
        depth = frame.view.origin[2] - frame.rows[0]["position"][2]
        assert offsets[-1] == pytest.approx(min(0.004, depth / (2 * focal)))
        assert 2 * offsets[-1] <= 0.008


def test_batched_profiles_match_independent_clouds():
    frame = capture(0)
    rng = np.random.default_rng(302)
    frame.source[rng.random(len(frame.source)) < 0.15] = -2
    frame.source[:500] = -1
    frame.rows[1]["support_z"] = None
    before = frame.world.copy()
    centers, spans, levels, colors = _profiles(frame)
    for i, row in enumerate(frame.rows):
        cloud = frame.cloud(i)
        sl = slice(frame.offsets[i], frame.offsets[i + 1])
        np.testing.assert_array_equal(colors[i], frame.colors[sl].mean(0))
        if len(cloud) < 48 or row["support_z"] is None:
            assert np.isnan(levels[i]) and np.isnan(centers[i]).all()
            continue
        low, high = np.percentile(cloud, [1, 99], axis=0)
        np.testing.assert_array_equal(spans[i], high - low)
        np.testing.assert_array_equal(
            centers[i], [*(low[:2] + high[:2]) * 0.5, high[2] - levels[i]]
        )
    np.testing.assert_array_equal(frame.world, before)


def start(mode="original", *, use_footprints=True):
    frame, patches = scene(0, mode=mode)
    rows = _Capture(frame, patches=patches).rows
    detections = [
        {
            "id": i + 1,
            "box": r["box"],
            "depth_proposal": True,
            "position": r["position"],
            "partial": False,
        }
        for i, r in enumerate(rows)
    ]
    return AngleSurvey(
        {"stamp": 0, "detections": detections},
        frame,
        follow_moves=True,
        use_footprints=use_footprints,
        _patches=patches,
    )


def read(survey, *args, **kwargs):
    image, patches = scene(*args, **kwargs)
    return survey.observe(image, _patches=patches)["detections"]


@settings(max_examples=10, deadline=None)
@given(shift=st.integers(450, 560), camera=st.integers(-12, 12))
def test_signature_is_translation_invariant_and_rejects_all_ties(shift, camera):
    a = capture(0)
    b = capture(1, shift=shift, camera=camera)
    p, q = _profiles(a), _profiles(b)
    left, right = footprints(a, p), footprints(b, q)
    assert np.isfinite(left).all()
    assert distinctive_pairs(left, right, p, q) == [(0, 0)]
    assert np.allclose(left, right, atol=1e-5)


def test_dense_return_keeps_id_only_after_pose_change():
    survey = start()
    read(survey, 1, mode="absent")
    assert read(survey, 2, shift=500)[0]["id"] is None
    assert 0 in survey.translation.confirming
    assert read(survey, 3, shift=500)[0]["id"] is None
    survey.interrupt()
    assert read(survey, 4, shift=500, camera=1)[0]["id"] is None
    row = read(survey, 5, shift=500, camera=3)[0]
    assert row["id"] == 1
    assert row["translation_m"] == pytest.approx([1, 0, 0], abs=1e-4)


def test_side_visibility_cannot_make_two_copies_distinct():
    a = capture(0, mode="copy")
    b = capture(1, shift=500)
    p, q = _profiles(a), _profiles(b)
    before = footprints(a, p)
    # Same top height above the table, but one view measures far more side.
    p[1][0, 2] = 0.1
    after = footprints(a, p)
    assert np.array_equal(before, after)
    assert not distinctive_pairs(after, footprints(b, q), p, q)


def test_coarse_proposal_does_not_promote_a_copy_or_conflict():
    # Moving energy one cell simulates sampling the same edge after a
    # subpixel camera shift. Neither reference texture has a fine match.
    a = np.zeros((2, 16, 16, 5), np.float32)
    a[0, 4, 4, 0] = a[1, 8, 8, 0] = 1
    b = np.roll(a, 1, axis=1)
    a, b = a.reshape(2, -1), b.reshape(2, -1)
    profiles = (np.ones((2, 3)), np.ones((2, 3)), None, None)
    assert distinctive_pairs(a, b, profiles, profiles) == [(0, 0), (1, 1)]
    b[1] = b[0]
    assert not distinctive_pairs(a, b, profiles, profiles)


def test_adding_small_regions_does_not_steer_away_from_existing_anchors():
    frame, patches = scene(0)
    patches[-1]["small_region"] = True
    rows = _Capture(frame, patches=patches).rows
    detections = [
        {**row, "id": i, "depth_proposal": True} for i, row in enumerate(rows)
    ]

    def arc(segments, tracks):
        report = {"stamp": 0, "detections": tracks}
        return AngleSurvey(report, frame, _patches=segments).poses()

    np.testing.assert_array_equal(
        arc(patches, detections), arc(patches[:-1], detections[:-1])
    )
    assert len(arc(patches[-1:], detections[-1:])) == 3


def test_fine_sampling_changes_cannot_make_a_copy_unique():
    a = capture(0, mode="copy")
    b = capture(1, shift=500)
    p, q = _profiles(a), _profiles(b)
    left, right = footprints(a, p), footprints(b, q)
    # Identical colour and relief in each quadrant, different sampling
    # inside it. Raw cosine alone would confidently pick the first copy.
    tile = left[1].reshape(16, 16, 5)
    tile[::2] *= 1.5
    tile[1::2] *= 0.5
    left[1] /= np.linalg.norm(left[1])
    assert left[1] @ left[0] < 0.94
    assert not distinctive_pairs(left, right, p, q)


def test_lookalike_veto_keeps_rivals_that_disappear():
    a = capture(0, mode="copy")
    b = capture(1, shift=500)
    p, q = _profiles(a), _profiles(b)
    left, right = footprints(a, p), footprints(b, q)
    # A 5% appearance change beats the usual cross-view margin. A second
    # reference at the same physical scale still makes the source uncertain.
    left[1] = left[0] * 0.95 + left[2] * 0.01
    left[1, 0] += 0.31
    left[1] /= np.linalg.norm(left[1])
    assert 0.94 < left[1] @ left[0] < 0.955
    assert not distinctive_pairs(left, right, p, q)


@pytest.mark.parametrize("enabled", [True, False])
def test_equal_mean_colour_requires_spatial_pattern(enabled):
    survey = start("striped", use_footprints=enabled)
    read(survey, 1, mode="absent")
    assert read(survey, 2, shift=500, mode="striped")[0]["id"] is None
    assert not survey.translation.pending
    row = read(survey, 3, shift=500, camera=2, mode="striped")[0]
    if not enabled:
        assert row["id"] is None
        assert survey.translation.footprints is None
        return
    assert row["id"] == 1
    assert row["translation_m"] == pytest.approx([1, 0, 0], abs=1e-4)


@pytest.mark.parametrize(
    "case",
    ["match", "same_pose", "disagreement", "gap", "replacement", "copy", "no_vacancy"],
)
def test_consecutive_footprint_then_shape_requires_independent_proof(monkeypatch, case):
    survey = start()
    search = survey.translation
    read(survey, 1, mode="absent")
    # Simulate an exhausted shape-search budget on the first return.
    with monkeypatch.context() as first:
        first.setattr(search, "_search", lambda *args: {})
        assert read(survey, 2, shift=500)[0]["id"] is None
        assert 0 in search.confirming and 0 not in search.pending
    # Only the ordinary shape search can contribute evidence now.
    monkeypatch.setattr(
        "pipeline.training.surface_footprints.distinctive_pairs", lambda *args: []
    )
    if case == "gap":
        survey.interrupt()
    current = capture(
        3,
        shift=511 if case == "disagreement" else 500,
        camera=0 if case == "same_pose" else 3,
        mode=case if case in ("replacement", "copy") else "original",
    )
    if case == "no_vacancy":
        search.cleared.clear()
    result = search.recover(current, {}, set())
    assert (0 in result) == (case == "match")
    assert 0 not in search.verified and not search.confirming


@pytest.mark.parametrize("case", ["replacement", "copy", "disagreement", "ineligible"])
def test_displaced_lookalikes_and_unknowns_are_not_accepted(case):
    survey = start("copy" if case == "copy" else "original")
    if case == "ineligible":
        survey.translation.allowed.remove(0)
    read(survey, 1, mode="absent")
    mode = "replacement" if case == "replacement" else "original"
    assert read(survey, 2, shift=500, mode=mode)[0]["id"] is None
    other = 530 if case == "disagreement" else 500
    assert read(survey, 3, shift=other, camera=3, mode=mode)[0]["id"] is None


@pytest.mark.parametrize("side", ["reference", "return"])
def test_clone_veto_covers_previous_search_and_recheck(monkeypatch, side):
    survey = start("copy" if side == "reference" else "original")
    search = survey.translation
    shift = np.array([1.0, 0.0, 0.0])
    monkeypatch.setattr(search, "_search", lambda *args: {0: (0, shift, 0.99)})
    current = capture(2, shift=500, mode="copy" if side == "return" else "original")
    assert 0 not in search.recover(current, {}, {0})
    assert 0 not in search.verified
    monkeypatch.setattr(search, "_search", lambda *args: {})
    search.verified[0] = shift
    assert 0 not in search.recover(current, {}, {0})
    assert 0 not in search.rechecked


@pytest.mark.parametrize("case", ["same", "new", "moved", "skipped", "empty"])
def test_frozen_recheck_expires_and_cannot_seed_another(case):
    survey = start()
    read(survey, 1, mode="absent")
    read(survey, 2, shift=500, camera=1)
    assert read(survey, 3, shift=500, camera=3)[0]["id"] == 1
    search = survey.translation
    assert 0 in search.verified
    # Isolate the previously confirmed pose from fresh two-view evidence.
    search.pending.clear()
    search.confirming.clear()
    if case == "skipped":
        survey.interrupt()
    if case == "empty":
        frame, _ = scene(4)
        survey.observe(frame, _patches=[])
    mode = "replacement" if case == "new" else "original"
    row = read(survey, 5, shift=520 if case == "moved" else 500, camera=5, mode=mode)[0]
    if case == "same":
        assert row["id"] == 1 and row["rechecked_translation"]
        assert not search.verified
        assert read(survey, 6, shift=500, camera=5)[0]["id"] is None
    else:
        assert row["id"] is None


def recall_only(monkeypatch):
    monkeypatch.setattr(
        "pipeline.training.surface_footprints.distinctive_pairs", lambda *args: []
    )
    monkeypatch.setattr(
        survey_translation.TranslationSearch, "_search", lambda *args: {}
    )


@pytest.mark.parametrize(
    "case", ["match", "same_pose", "replacement", "copy", "no_vacancy", "gap"]
)
def test_missed_nomination_needs_the_same_two_view_evidence(monkeypatch, case):
    recall_only(monkeypatch)
    mode = case if case in ("replacement", "copy") else "original"
    frame, patches = scene(0, tall_neighbours=True)
    detections = [
        {**row, "id": i + 1, "depth_proposal": True}
        for i, row in enumerate(_Capture(frame, patches=patches).rows)
    ]
    survey = AngleSurvey(
        {"stamp": 0, "detections": detections},
        frame,
        follow_moves=True,
        recall=True,
        _patches=patches,
    )
    search = survey.translation

    def view(stamp, camera):
        return capture(stamp, shift=500, camera=camera, mode=mode, tall_neighbours=True)

    cleared = set() if case == "no_vacancy" else {0}
    assert 0 not in search.recover(view(1, 0), {}, cleared)
    if case == "gap":
        search.interrupt()
    result = search.recover(view(2, 0 if case == "same_pose" else 3), {}, set())
    assert (0 in result) == (case == "match")
    if case == "match":
        assert result[0][0] == 0
        assert result[0][1] == pytest.approx([1, 0, 0], abs=2e-3)


@settings(max_examples=40, deadline=None)
@given(
    rival=st.floats(0, 1),
    side=st.sampled_from(["destination", "reference"]),
    passes=st.booleans(),
)
def test_recall_lets_every_geometric_rival_compete(rival, side, passes):
    survey = start()
    search = survey.translation
    search.cleared = {0}
    current = capture(1, shift=500)
    profiles = _profiles(current)
    other = (0, 1) if side == "destination" else (1, 0)

    def align(a, i, b, j, shift, scale, *, fit=None):
        low, high = np.ones(6), np.zeros(6)
        if (i, j) == (0, 0):
            return shift, 0.8, low, high
        if (i, j) == other:
            if not passes:
                low = np.zeros(6)
            return shift, rival, low, high
        return shift, 0.0, np.zeros(6), high

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(survey_translation, "_align_surface", align)
        patch.setattr(survey_translation, "_RECALL", 1000)
        patch.setattr(
            "pipeline.training.surface_footprints.unambiguous",
            lambda v, p, ids: np.ones(len(ids), bool),
        )
        search.footprints = footprints(search.base, search.profiles)
        found = list(
            search._recall(
                current, profiles, [0], set(), footprints(current, profiles), {}
            )
        )
    assert [(i, j) for i, j, _ in found] == ([] if rival >= 0.49 else [(0, 0)])


def test_recall_abstains_rather_than_truncating_rivals(monkeypatch):
    survey = start()
    search = survey.translation
    search.footprints = footprints(search.base, search.profiles)
    current = capture(1, shift=500)
    profiles = _profiles(current)
    monkeypatch.setattr(
        survey_translation,
        "_align_surface",
        lambda *args, **kwargs: pytest.fail("Rival set exceeds the budget"),
    )
    assert survey_translation._RECALL < len(current.rows)
    vectors = footprints(current, profiles)
    assert not list(search._recall(current, profiles, [0], set(), vectors, {}))


@pytest.mark.parametrize("options", [{}, {"recall": False}, {"recall": True}])
def test_recall_is_opt_in(monkeypatch, options):
    recall_only(monkeypatch)
    frame, patches = scene(0, tall_neighbours=True)
    detections = [
        {**row, "id": i + 1, "depth_proposal": True}
        for i, row in enumerate(_Capture(frame, patches=patches).rows)
    ]
    survey = AngleSurvey(
        {"stamp": 0, "detections": detections},
        frame,
        follow_moves=True,
        _patches=patches,
        **options,
    )
    if not options.get("recall"):
        monkeypatch.setattr(
            survey.translation,
            "_recall",
            lambda *args: pytest.fail("Recall ran without opting in"),
        )
    read(survey, 1, mode="absent", tall_neighbours=True)
    read(survey, 2, shift=500, tall_neighbours=True)
    row = read(survey, 3, shift=500, camera=3, tall_neighbours=True)[0]
    assert row["id"] == (1 if options.get("recall") else None)


@pytest.mark.parametrize("options", [{}, {"recall": True}])
def test_recall_switch_survives_a_preview_restart(tmp_path, options):
    path = tmp_path / "preview.sqlite"
    preview = PersistentPreview(path, "room", **options)
    preview(0, scene(0)[0])
    assert preview._preview._survey.translation.recall is bool(options)
    restored = PersistentPreview(path, "room", **options)
    assert restored._preview._survey.translation.recall is bool(options)
