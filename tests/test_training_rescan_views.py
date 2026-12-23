"""A predicted camera view is a request, never clearance evidence."""
import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.partial_scan import GRID
from pipeline.training.rescan_views import DepthRoom, View, candidates, experiment, survey


def test_wall_casts_a_depth_shadow_and_missing_floor_stays_unknown():
    xs, ys = np.arange(-15, 16)*.05, np.arange(-20, 41)*.05
    x, y = np.meshgrid(xs, ys)
    floor = ~((abs(x) < .12) & (abs(y+.25) < .06))
    wall = (abs(x) < .3) & (abs(y) < .08)
    view = View((0., -1., 1.25), (0., .35, 0.))
    clear, occupied = DepthRoom(xs, ys, floor, wall).observe(view)
    before, _ = DepthRoom(xs, ys, floor, np.zeros_like(wall)).observe(view)
    shadow = (abs(x)<.1) & (abs(y-.35)<.11)
    assert before[shadow].all() and not (clear|occupied)[shadow].any()
    assert occupied.any() and not (occupied & ~wall).any()
    assert clear.any() and not (clear & (wall | ~floor)).any()
    assert not any(m.any() for m in DepthRoom(xs, ys, floor, wall).observe(view, .2))


def test_do_not_suggest_standing_across_unknown_space():
    xs, ys = np.arange(-15, 16)*.05, np.arange(-30, 31)*.05
    _, y = np.meshgrid(xs, ys)
    gap = abs(y)<.2
    views = candidates(xs, ys, ~gap, gap, (0., -.91))
    assert views and all(v.eye[1] < -.4 for v in views)
    assert not candidates(xs, ys, ~gap, gap, (0., 0.))


@given(st.lists(st.integers(0, 2), min_size=16, max_size=16), st.integers(0, 3))
def test_predictions_cannot_fill_missing_returns(cells, budget):
    labels = np.array(cells).reshape(4,4)
    route = np.ones_like(labels, bool)
    predictions = {View((i,0.,1.25),(0.,0.,0.)):route for i in range(3)}
    status, steps = survey(route, ~route, ~route, predictions,
                           lambda _: (labels==1, labels==2), budget)
    assert len(steps)<=budget
    assert (status=='clear') == bool(budget and (labels==1).all())
    assert (status=='blocked') == bool(budget and (labels==2).any())


@pytest.mark.skipif(not GRID.exists(), reason="Requires the local kitchen grid")
def test_paired_rooms_choose_same_first_view_and_measure_different_outcomes():
    rows = experiment()
    for missing in (.25,.5):
        empty, obstacle = [r['central'] for r in rows if r['missing']==missing and r['budget']==3]
        for key in ('eye','aim','expected'):
            assert empty['steps'][0][key]==obstacle['steps'][0][key]
        assert empty['status']=='clear' and obstacle['status']=='blocked'
    assert all(r['collisions']==0 and r['clear']+r['blocked']+r['unknown']==56 for r in rows)
    totals = [sum(r['clear'] for r in rows if r['budget']==limit) for limit in (0,1,3)]
    assert totals[0]==34 and totals[0] < totals[1] <= totals[2]==100
    assert sum(r['viewsUsed'] for r in rows if r['budget']==3)==128


def test_wider_rescan_contradicting_previous_floor_vetoes_clearance():
    route=np.ones((4,5),bool)
    old=route.copy()
    old[:,4]=False
    wall=np.zeros_like(route)
    wall[0,0]=True
    view=View((0.,0.,1.),(0.,1.,0.))
    status,steps=survey(route,old,~route,{view:~old},lambda _: (~wall,wall))
    assert status=="conflict" and steps[-1]["conflict"]
    assert old[0,0] and not old[:,4].any()


@pytest.mark.skipif(not GRID.exists(),reason="Requires the local kitchen grid")
def test_drift_and_dropouts_do_not_certify_contact():
    from pipeline.training.rescan_registered import experiment as registered_experiment
    rows=registered_experiment([42])
    assert len(rows)==16
    for row in rows:
        assert row["contactsAccepted"]==row["conflict"]==0
        assert row["clear"]+row["blocked"]+row["unknown"]==56
        assert row["viewsUsed"]<=row["budget"]*56
    def clear(mode):
        return sum(r["clear"] for r in rows if r["mode"]==mode)
    assert 34<=clear("blind_strip")<clear("more_views")<=100
    assert clear("bounded")<=clear("more_views")


@given(st.integers(0,199),st.integers(0,5),st.integers(0,5))
def test_tentative_floor_needs_a_different_position_and_full_coverage(mm,i,j):
    route=np.ones((6,6),bool)
    empty=~route
    a=View((0.,0.,1.25),(0.,1.,0.))
    b=View((mm*.001,0.,1.25),(1.,1.,0.))
    c=View((.25,0.,1.25),(1.,1.,0.))
    predictions={a:route,b:route,c:route}
    partial=route.copy()
    partial[i,j]=False
    for floor,wall,expected in [(route,empty,"clear"),(partial,empty,"unknown"),(partial,~partial,"conflict")]:
        seen=[]
        def measure(view):
            seen.append(view)
            return (route,empty) if view==a else (floor,wall)
        records=[]
        result,_=survey(route,empty,empty,predictions,measure,corroborate=True,
                        record=lambda free,*_: records.append(free.copy()))
        assert seen==[a,c] and result==expected
        assert not records[0].any() and not empty.any() and route.all()


@pytest.mark.skipif(not GRID.exists(),reason="Requires the local kitchen grid")
def test_one_stale_render_is_detected_but_a_persistently_wrong_room_is_not():
    from pipeline.training.rescan_faults import experiment as faults
    rows=faults()
    assert len(rows)==24
    for row in rows:
        assert sum(row[k] for k in ("clear","blocked","unknown","conflict"))==56
        assert row["viewsUsed"]<=row["budget"]*56
        assert row["clearRejected"]==0
    def total(mode,corroborate,field):
        return sum(r[field] for r in rows if r["mode"]==mode and r["corroborate"]==corroborate)
    assert total("fresh",True,"clear")==total("first_stale",True,"clear")==100
    assert total("first_stale",False,"contactsAccepted")>0
    assert total("first_stale",True,"contactsAccepted")==0
    assert total("first_stale",True,"conflict")==24
    # Matching stale maps from every pose are observationally equivalent
    # to the empty room. Record that limit rather than asserting safety.
    assert total("always_stale",True,"contactsAccepted")==24
