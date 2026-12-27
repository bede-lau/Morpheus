"""A shadow may count as clear only when nothing of the catalogue could stand in it unseen."""
import math
import os
from unittest import mock

import numpy as np
import pytest

from pipeline.training import semantic_scene, task_hiding

CAMERA = dict(fx=460.,fy=460.,cx=320.,cy=240.,T_mount_camera=None)


def camera():
    """Above the robot's side of the counter, looking forward and down, as the head camera does."""
    ahead = np.array((.76,0.,-.65))/np.linalg.norm((.76,0.,-.65))
    right = np.array((0.,-1.,0.))
    t = np.eye(4)
    t[:3,:3] = np.column_stack((right,np.cross(ahead,right),ahead))
    t[:3,3] = .10,0.,.46
    return dict(CAMERA,T_mount_camera=t.ravel().tolist())


def picture(low, high):
    """Depth of an empty counter at height 0 with one box on it, and the points of the box that show."""
    c = camera()
    t = np.asarray(c["T_mount_camera"]).reshape(4,4)
    v,u = np.mgrid[:480,:640]
    rays = np.stack(((u-c["cx"])/c["fx"],(v-c["cy"])/c["fy"],np.ones(u.shape)),axis=-1)@t[:3,:3].T
    eye = t[:3,3]
    with np.errstate(divide="ignore",invalid="ignore"):
        table = np.where(rays[...,2]<0,-eye[2]/rays[...,2],0.)
        a,b = (np.asarray(low)-eye)/rays,(np.asarray(high)-eye)/rays
    near,far = np.minimum(a,b).max(axis=-1),np.maximum(a,b).min(axis=-1)
    box = (near<far)&(near>0)
    return np.where(box,near,table),(eye+rays*near[...,None])[box],c


def shadow(low, high):
    depth,points,c = picture(low,high)
    x = np.arange(high[0]+.006,high[0]+.2,.006)
    spots = np.stack(np.meshgrid(x,np.arange(-.09,.09,.006)),axis=-1).reshape(-1,2)
    eye = np.asarray(c["T_mount_camera"]).reshape(4,4)[:3,3]
    length = (high[0]-eye[0])*high[2]/(eye[2]-high[2])
    dark = (spots[:,0]<high[0]+length-.012)&(np.abs(spots[:,1])<high[1]-.004)
    return spots[dark],task_hiding.nothing_hides(spots,points,0.,depth,c)[dark],(depth,points,c)


def test_the_shadow_of_something_small_hides_nothing():
    spots,clear,_ = shadow((.45,-.025,0.),(.50,.025,.04))
    assert len(spots)>10 and clear.all()


def test_the_shadow_of_something_big_stays_unseen():
    spots,clear,_ = shadow((.45,-.09,0.),(.50,.09,.16))
    assert len(spots)>100 and np.mean(clear)<.05


@pytest.fixture(scope="module")
def small_things(tmp_path_factory):
    """Objects that somebody added themselves count too, however small."""
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).parents[1]/"scripts"))
    import recognition_props
    folder = recognition_props.export(tmp_path_factory.mktemp("props"),("dice","screwdriver","carrot"))
    with mock.patch.dict(os.environ,{"MORPHEUS_LOCAL_PROPS":str(folder)}):
        assert len(semantic_scene.catalogue())==len(BUILT_IN)+3
        yield


def test_smaller_objects_make_the_rule_stricter():
    box = (.45,-.025,0.),(.50,.025,.04)
    assert shadow(*box)[1].all()
    task_hiding._catalogue.cache_clear()
    try:
        with mock.patch.object(task_hiding,"SCALE",.3):
            assert not shadow(*box)[1].all()
    finally:
        task_hiding._catalogue.cache_clear()


# Developer-installed GLBs must not change the benchmark or its parametrization.
with mock.patch.object(semantic_scene.local_props, "listing", return_value={}):
    BUILT_IN = semantic_scene.catalogue()


@pytest.fixture(scope="module", autouse=True)
def isolated_catalogue(tmp_path_factory):
    with mock.patch.dict(os.environ, {"MORPHEUS_LOCAL_PROPS": str(tmp_path_factory.mktemp("empty-props"))}):
        yield


@pytest.mark.parametrize("name",("local-dice","local-screwdriver","local-carrot"))
def test_added_objects_are_covered_as_well(small_things, name):
    never_on_a_clear_spot(name)


@pytest.mark.parametrize("name",BUILT_IN)
def test_a_hidden_object_never_stands_on_a_clear_spot(name):
    never_on_a_clear_spot(name)


def never_on_a_clear_spot(name):
    """Many places and turns in many shadows, checked against the picture itself, not against the module's own cells."""
    from pipeline.training.policy_perception import _against
    rng = np.random.default_rng(sum(map(ord,name)))
    points = task_hiding._surface(name,rng)*task_hiding.SCALE
    found = 0
    for width,height in ((.05,.06),(.07,.10),(.09,.13),(.18,.16)):
        spots,clear,(depth,_,c) = shadow((.45,-width/2,0.),(.50,width/2,height))
        for _ in range(150):
            q = np.linalg.qr(rng.normal(size=(3,3)))[0]
            if rng.random()<.5:
                a = rng.uniform(0,math.tau)
                q = np.array(((math.cos(a),-math.sin(a),0),(math.sin(a),math.cos(a),0),(0,0,1.)))
            p = points@q.T
            p[:,2] -= p[:,2].min()
            p[:,:2] -= (p[:,:2].max(axis=0)+p[:,:2].min(axis=0))/2
            p[:,0] += .50-p[:,0].min()+rng.uniform(.001,.08)
            p[:,1] += rng.uniform(-.04,.04)
            _,_,covered,_ = _against(p,depth,c,.001)
            if not covered.all():
                continue
            found += 1
            under = np.min(np.linalg.norm(spots[:,None]-p[None,:,:2],axis=2),axis=1)<.003
            assert not np.any(clear&under), (name,width,height)
    print(name,"hidden",found)
