"""Property and counterfactual tests against the actual RGB-D policy boundary."""

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pipeline.training import discovery, kitchen_manipulation as manip, vision_hooks as hooks
from pipeline.training.discovery_requests import EXAMPLES, parse_request
from pipeline.training.kitchen_manipulation_physics import ManipulationBench
from pipeline.training.vision_camera import Frame, HeadCamera, calibration, mj
from pipeline.training.vision_perception import Tracker, WORK_VOLUMES


CASES = ("kitchen", "workshop", "studio", *manip.TASKS)


def learn(case, **kwargs):
    if case in EXAMPLES:
        return discovery.discover(case, parse_request(case, EXAMPLES[case][0]), **kwargs)
    return manip.discover(case, **kwargs)


def evaluate(case, skill, hook=None, *, replan=False):
    if case in EXAMPLES:
        return discovery.replay(case, skill, frame_hook=hook, start_seed=0 if replan else None, record=True)
    return manip.evaluate(skill, frame_hook=hook, allow_replan=replan, record=True)


@pytest.fixture(scope="module")
def learned():
    skills = {case: learn(case) for case in CASES}
    for case, skill in skills.items():
        assert skill["status"]=="passed", (case, skill.get("reason"))
    return skills.__getitem__


def frame(t=0., seed=0):
    rng = np.random.default_rng(seed)
    return Frame(rng.integers(1,256,(120,160,3),dtype=np.uint8),
                 rng.uniform(.2,3.5,(120,160)).astype(np.float32), t, 0, "search")


@settings(max_examples=40, deadline=None)
@given(start=st.floats(0,60), t=st.floats(0,60))
def test_blackout_hook_threshold(start, t):
    source = frame(t)
    assert hooks.blackout(after_s=start)(source) is (source if t<start else None)


@settings(max_examples=40, deadline=None)
@given(rect=st.tuples(*(st.integers(-30,190) for _ in range(4))), seed=st.integers(0,99))
def test_occlude_hook_changes_only_the_clipped_rectangle(rect, seed):
    source = frame(seed=seed)
    out = hooks.occlude(rect)(source)
    x0,y0,x1,y1 = rect
    inside = np.zeros((120,160),bool)
    inside[np.clip(y0,0,120):np.clip(y1,0,120), np.clip(x0,0,160):np.clip(x1,0,160)] = True
    for original, changed in ((source.rgb,out.rgb),(source.depth,out.depth)):
        assert not changed[inside].any()
        np.testing.assert_array_equal(changed[~inside],original[~inside])
        assert original.all()


@settings(max_examples=40, deadline=None)
@given(dx=st.integers(-200,200), dy=st.integers(-200,200), seed=st.integers(0,99))
def test_shift_hook_moves_rgb_and_depth_by_the_same_offset(dx, dy, seed):
    source = frame(seed=seed)
    out = hooks.shift(dx,dy)(source)
    for original, changed in ((source.rgb,out.rgb),(source.depth,out.depth)):
        moved = np.zeros_like(original)
        x0,x1 = max(0,-dx),min(160,160-dx)
        y0,y1 = max(0,-dy),min(120,120-dy)
        if x0<x1 and y0<y1:
            moved[y0+dy:y1+dy,x0+dx:x1+dx] = original[y0:y1,x0:x1]
        np.testing.assert_array_equal(changed,moved)


def assert_blind(result):
    assert not result.get("success",result.get("status")=="passed")
    assert result["perception"]["blind"]
    assert "lost for" in result["perception"]["blind_reason"]
    assert result["perception"]["max_coast_frames"]==6
    assert result["camera"]["frames"]


@settings(max_examples=8, deadline=None)
@given(case=st.sampled_from(CASES))
def test_cold_blackout_cannot_learn(case):
    result = learn(case,frame_hook=hooks.blackout())
    assert_blind(result)
    assert all(e["state"]!="tracked" for row in result["camera"]["frames"] for e in row["estimates"])


@settings(max_examples=12, deadline=None)
@given(case=st.sampled_from(CASES), cutoff=st.sampled_from((0.,.1,.25)), replan=st.booleans())
def test_reuse_and_midrun_blackout_fail_closed(learned,case,cutoff,replan):
    result = evaluate(case,learned(case),hooks.blackout(after_s=cutoff),replan=replan)
    assert_blind(result)
    if cutoff:
        assert result["camera"]["frames"][0]["blind"] is False
        assert any(e["state"]=="tracked" for e in result["camera"]["frames"][0]["estimates"])


@settings(max_examples=3, deadline=None)
@given(cutoff=st.sampled_from((0.,.05,.1)))
def test_blackout_during_an_actual_replan_fails_closed(learned,cutoff):
    case = manip.TASKS[1]
    offset = hooks.shift(15,0)
    # The replay and replan share a phase. Reset time identifies a new rollout.
    previous = [-1.]
    replanning = [False]
    def during_replan(f):
        if f.t<previous[0]:
            replanning[0] = True
        previous[0] = f.t
        if replanning[0]:
            return hooks.blackout(after_s=cutoff)(f)
        return offset(f) if f.t>=.15 else f
    result = evaluate(case,learned(case),during_replan,replan=True)
    assert result["mode"]=="replanned"
    assert_blind(result)


def test_closed_door_hard_occludes_target_until_opened():
    goals,_ = manip.parse_task(manip.TASKS[2])
    bench = ManipulationBench(goals,manip.scene_variation(goals,0))
    data,_ = bench.reset()
    camera = HeadCamera(bench.model)
    tracker = Tracker(("unfamiliar",),dict(calibration(),work_volume=WORK_VOLUMES["manipulation"]))
    closed = camera.capture(data,step=0,phase="search")
    unseen, = tracker.update(closed.rgb,closed.depth,0.)
    assert unseen.state=="unseen" and unseen.visible_px==0
    data.qpos[bench.hinge] = 1.6
    mj.mj_forward(bench.model,data)
    opened = camera.capture(data,step=1,phase="search")
    seen, = tracker.update(opened.rgb,opened.depth,.05)
    assert seen.state=="tracked" and seen.visible_px>0


def test_deliberate_pixel_shift_changes_real_estimate(learned):
    case = manip.TASKS[1]
    nominal = evaluate(case,learned(case))
    shifted = evaluate(case,learned(case),hooks.shift(5,0))
    assert nominal["success"]
    before,after = (r["camera"]["frames"][0]["estimates"][0]["pos_base"] for r in (nominal,shifted))
    assert abs(before[1]-after[1])>.02
    assert nominal["camera_images"][0]["rgb"]!=shifted["camera_images"][0]["rgb"]
