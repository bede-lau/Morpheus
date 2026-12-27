import math

import numpy as np
import pytest

from pipeline.training import grasp_model
from pipeline.training.policy_interface import Target
from pipeline.training.policy_rig import G1
from pipeline.training.semantic_grasp import antipodal_sites, beside_palm, rests_on_palm

SUPPORT = -.178


def upright(half, *, yaw=.4, center=(.32,.02), clutter=()):
    """The top of an ellipsoid that stands on the counter, as a camera above it sees it."""
    a,b = np.meshgrid(np.linspace(0,2*math.pi,120),np.linspace(.12,math.pi/2,30))
    x,y,z = half[0]*np.cos(a)*np.cos(b),half[1]*np.sin(a)*np.cos(b),half[2]*(1+np.sin(b))
    c,s = math.cos(yaw),math.sin(yaw)
    points = np.stack((center[0]+c*x-s*y,center[1]+s*x+c*y,SUPPORT+z),-1).reshape(-1,3)
    return Target(points,SUPPORT,(*center,SUPPORT+half[2]),np.asarray(clutter,float).reshape(-1,3),np.empty((0,3)))


@pytest.mark.parametrize("scorer",[True,False])
@pytest.mark.parametrize("yaw",[0.,.4,1.3,2.6])
def test_a_long_thin_thing_is_gripped_across_its_thin_side_beside_the_palm(monkeypatch,yaw,scorer):
    if not scorer:
        monkeypatch.setattr(grasp_model,"load",lambda *_:(_ for _ in ()).throw(grasp_model.ModelMissing("none")))
    elif not grasp_model.path().is_file():
        pytest.skip("The grasp scorer is not installed.")
    fish = upright((.076,.017,.034),yaw=yaw)
    before = antipodal_sites(fish.points,fish.support)
    assert rests_on_palm(before,fish,G1).any()          # what the search used to try
    grips = beside_palm(fish,G1)
    assert 1<=len(grips)<=2
    assert not rests_on_palm(grips,fish,G1).any() and (grasp_model.lands(np.array(grips),fish,G1)<=.02).all()
    for x,y,z,turn in grips:
        assert abs(math.sin(turn-yaw))<=math.sin(math.pi/6)+1e-6
        held = grasp_model.frame(fish.points,(x,y,z,turn))
        assert (np.abs(held[:,0]+.011)<.043).mean()>.25         # the pads hold a good part of it, not its tip


def test_no_grip_is_invented_where_the_hand_does_not_fit():
    ball = upright((.055,.055,.05))
    assert beside_palm(ball,G1)==()
    assert beside_palm(upright((.076,.017,.005)),G1)==()        # too flat to hold
    wall = [(x,y,z) for x in np.arange(.1,.55,.01) for y in np.arange(-.2,.25,.01) for z in (SUPPORT+.05,)]
    assert beside_palm(upright((.076,.017,.034),clutter=wall),G1)==()
