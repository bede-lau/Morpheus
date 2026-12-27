"""A moved camera destination needs independent depth through the last probe."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")
pytest.importorskip("hypothesis")
from hypothesis import given, settings, strategies as st

from pipeline.training.vision import (CameraRun, Observation, SIDE_OFFSETS, DEPTH_SIZE, camera_rays,
                                      floor_view, foreground, inspect_views, locate_box)
from pipeline.training.partial_scan import GRID


def render(pose, plane, offset, y):
    """Raycast a 20 cm sphere against the actual kitchen floor. None simulates a blind eye."""
    grid = np.indices((DEPTH_SIZE, DEPTH_SIZE))
    eye, rays = camera_rays(pose, *grid.reshape(2, -1))
    eye = eye + offset * np.array(pose["right"])
    slope = rays[:, 2] - rays[:, :2] @ plane[:2]
    distance = np.full(len(rays), 5.)
    np.divide(plane[2] + eye[:2] @ plane[:2] - eye[2], slope, out=distance, where=slope<-.001)
    if y is not None:
        center = np.array([2.02, y, np.array([2.02, y]) @ plane[:2] + plane[2] + .10])
        delta = center-eye
        k = (rays*rays).sum(axis=1)
        b = rays @ delta
        det = b*b-k*(delta@delta-.10**2)
        hits = (det>0) & (b>0)
        distance[hits] = (b[hits]-np.sqrt(det[hits]))/k[hits]
    return np.rint(np.clip(distance, .1, 5.)*1000).astype(np.uint16).reshape(grid.shape[1:])


def frame(run, age, missing=None):
    pose, plane = run.pose, run.floor.plane
    depth = render(pose, plane, 0., 1.5)
    sides = [render(pose, plane, d, None if d==missing else 1.5) for d in SIDE_OFFSETS]
    issue, views = inspect_views(pose, plane, depth, sides, acquiring=False)
    assert issue is None  # Valid clearance measurements even with one missing object.
    color = np.full((512,512,3), 130, np.uint8)
    views[1].color = color
    part, = foreground(pose, plane, depth).components()
    box = part.bounds()
    obs = Observation(locate_box(box, part), box, .42, np.array([1.,0.]), "avocado",
                      surface=part.xy, pixels=(part.rows, part.cols))
    run.advance([obs], age, depth, color=color, side_views=views)


def parked(robot, wide):
    torch.set_num_threads(1)
    run = CameraRun(robot, "avocado")
    # Approach the original position until both the floor and target fit in view.
    position = .31 if robot=="g1" else .15
    target = Observation(np.array([2.02,1.8]), [.4,.3,.1,.2], .42, np.array([1.,0.]), "avocado")
    for _ in range(100):
        run.advance([target], .08)
        if run.pose["eye"][1] >= position:
            break
    assert run.pose["eye"][1] >= position
    if wide:
        run.pose = floor_view(run.pose, robot)
        run.tracker.veto()
    floor = run.floor
    color = np.full((512,512,3), 130, np.uint8)
    floor.reference = floor.sample(run.pose, color, render(run.pose, floor.plane, 0., None))
    if wide:
        floor.required = floor.reference.visible & (floor.y[:,None]>.48) & (floor.y[:,None]<.74)
        assert floor.required.any()
    return run


@pytest.mark.skipif(not GRID.exists(), reason="Prepare kitchen assets")
@pytest.mark.parametrize("robot", ["g1", "go2"])
@pytest.mark.parametrize("wide", [False, True])
@settings(max_examples=3, deadline=None)
@given(order=st.permutations([(n, eye) for n in range(3) for eye in SIDE_OFFSETS]),
       age=st.floats(.08, .16))
def test_moved_target_requires_side_agreement_before_every_confirmation(robot, wide, order, age):
    run = parked(robot, wide)
    trial, body = run.trial, run.trial.w.d
    before = run.target, trial.elapsed, run.replans, len(trial.replans)
    q, v = body.qpos.copy(), body.qvel.copy()
    estimate, goal = run.tracker.estimate.copy(), trial.goal.copy()
    confirmations = 2 if wide else 1
    for valid_count, missing in order:
        if valid_count > confirmations:
            continue
        for _ in range(valid_count):
            frame(run, age)
            assert run.state == "confirming"
        frame(run, age, missing)
        assert run.state == "unverified"
        assert not run.tracker.locked and run.tracker.pending is None
        assert run.floor.pending == wide
        assert (run.target, trial.elapsed, run.replans, len(trial.replans)) == before
        assert run.credit == 0 and not trial.hold
        assert np.array_equal(estimate, run.tracker.estimate) and np.array_equal(goal, trial.goal)
        assert np.array_equal(body.qpos, q) and np.array_equal(body.qvel, v)

    for _ in range(confirmations):
        frame(run, age)
        assert run.state == "confirming" and trial.elapsed == before[1]
    frame(run, age)
    assert run.state == "tracking" and not run.floor.pending
    assert run.replans == 1 and trial.elapsed > before[1]
    assert run.result()["goalY"] == pytest.approx(1.5-run.standoff, abs=.06)
