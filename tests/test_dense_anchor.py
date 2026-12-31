"""A lookalike in a completely replaced room cannot claim the original ID."""

import pytest
from test_surface_footprints import read, scene, start


@pytest.mark.parametrize("keep_anchor", [False, True])
def test_dense_displacement_needs_scene_continuity(keep_anchor):
    survey = start()
    read(survey, 1, mode="absent")
    for t, camera in ((2, 0), (3, 2)):
        frame, patches = scene(t, shift=500, camera=camera)
        # Keep the same target colour and shape, but replace all surroundings.
        for patch in patches[1 + int(keep_anchor) :]:
            x, y, u, v = patch["box"]
            frame["rgb"][y:v, x:u] = (25, 225, 32)
        rows = survey.observe(frame, _patches=patches)["detections"]
        if t == 2:
            assert rows[0]["id"] is None
    assert rows[0]["id"] == (1 if keep_anchor else None)


@pytest.mark.parametrize("preserved", [1, 2])
def test_dense_stationary_lookalike_cannot_validate_itself(preserved):
    survey = start()
    for stamp in (1, 2):
        frame, patches = scene(stamp, camera=stamp)
        for patch in patches[preserved:]:
            x, y, u, v = patch["box"]
            frame["rgb"][y:v, x:u] = (25, 225, 32)
        result = survey.observe(frame, _patches=patches)
        expected = set() if preserved == 1 else {1, 2}
        assert {
            r["id"] for r in result["detections"] if r["id"] is not None
        } == expected
        assert {obj["id"] for obj in result["objects"]} == expected
    # A wider view with independent support should restore the original ID.
    frame, patches = scene(3)
    assert survey.observe(frame, _patches=patches)["detections"][0]["id"] == 1


@pytest.mark.parametrize("depth, keep", [(0.993, False), (0.96, True)])
def test_new_foregrounds_do_not_count_as_vacant_sites(depth, keep):
    survey = start()
    frame, patches = scene(1)
    for patch in patches[2:]:
        x, y, u, v = patch["box"]
        frame["rgb"][y:v, x:u] = (25, 225, 32)
        frame["depth"][y:v, x:u] = depth
    result = survey.observe(frame, _patches=patches)
    assert {obj["id"] for obj in result["objects"]} == ({1, 2} if keep else set())
