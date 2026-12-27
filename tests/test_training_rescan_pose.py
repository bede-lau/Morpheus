"""Independent registration and contact checks for synthetic kitchen rescans."""
import numpy as np
import pytest
from hypothesis import given, strategies as st

from pipeline.training.partial_scan import GRID, collision_checker
from pipeline.training.rescan_pose import PoseBounds, consensus, current_survey, experiment, moved_obstacle, sensor


@given(st.integers(0,2**32-1),st.floats(-6,6),st.floats(.96,1.04),
       st.floats(-1,1),st.floats(-1,1))
def test_conservative_poses_never_promote_unknown_or_wrong_labels(seed,angle,scale,dy,dx):
    rng=np.random.default_rng(seed)
    grid=rng.choice(3,size=(37,22),p=(.02,.94,.04))
    view=sensor(grid,angle,scale,dy,dx)
    radii=PoseBounds(6,.04,1).radii(grid.shape)
    for label in (1,2):
        certified=consensus(view==label,radii)
        assert np.all(grid[certified]==label)


def test_edges_ties_and_unobserved_cells():
    mask=np.ones((9,7),bool)
    exact=PoseBounds(0,0,0).radii(mask.shape)
    mask[4,3]=False
    assert np.array_equal(consensus(mask,exact),mask)
    held=consensus(mask,PoseBounds(0,0,.5).radii(mask.shape))
    assert not held[:,0].any() and not held[-1].any()
    assert not held[3:6,2:5].any() and held[1,1]
    for bad in (PoseBounds(-1),PoseBounds(0,1),PoseBounds(0,0,float("nan"))):
        with pytest.raises(ValueError):
            bad.radii(mask.shape)


@pytest.mark.parametrize("sign",[-1,1])
@pytest.mark.parametrize("scale",[1.,.98])
def test_rotated_scan_can_hide_a_mujoco_contact(sign,scale):
    xs=np.arange(-20,21)*.05
    ys=np.arange(-30,51)*.05
    x,y=np.meshgrid(xs,ys)
    collision=(x==sign*.25)&(y==-.90)
    assert collision_checker(collision,xs,ys)(0.,0.)
    route=(abs(x)<=.276)&(y>=-1.186)&(y<=.276)
    observed=sensor(np.where(collision,2,1),sign*2,scale,0.,sign*1.)
    assert consensus(observed==1,PoseBounds(0,0,1).radii(x.shape))[route].all()
    assert not consensus(observed==1,PoseBounds().radii(x.shape))[route].all()


@pytest.mark.skipif(not GRID.exists(),reason="Prepare the kitchen grid")
def test_alternate_view_restores_more_routes_without_certifying_collisions():
    rows=experiment(44)
    for row in rows:
        if row["mode"] in ("bounded","fixed_gap","new_view"):
            assert not row["collisions"] and not row["conflicts"]
    def accepted(mode):
        return sum(r["accepted"] for r in rows if r["mode"]==mode)
    assert 34<=accepted("fixed_gap")<accepted("new_view")<=accepted("bounded")<=100


def test_new_survey_uses_only_current_views_and_rejects_contradictions():
    from pipeline.training.rescan import RegistrationConflict
    free=np.ones((15,19),int)
    assert not current_survey(free.shape,[])[0].any()
    with pytest.raises(RegistrationConflict):
        current_survey(free.shape,[free,2*free])
    with pytest.raises(ValueError):
        current_survey(free.shape,[3*free])


@pytest.mark.skipif(not GRID.exists(),reason="Prepare the kitchen grid")
def test_hidden_moved_obstacle_invalidates_old_free_space():
    rows=moved_obstacle()
    assert len(rows)==36
    for i in range(0,len(rows),3):
        prior,blind,alternate=rows[i:i+3]
        assert prior["collisions"]>0
        assert blind["collisions"]==alternate["collisions"]==0
        assert alternate["accepted"]>0
