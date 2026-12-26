from dataclasses import replace
import math

from hypothesis import given, settings, strategies as st
import pytest
import torch

from pipeline.training.learning import Program
from pipeline.training.physics import ASSETS, World
from pipeline.training.preflight import preflight


PROGRAM = Program(1.55,.6,.05,32,6,.0003,{})
native = pytest.mark.skipif(not (ASSETS/"go2/policy.onnx").exists(),reason="Prepare robot models")


@given(distance=st.floats(allow_infinity=True,allow_nan=True).filter(lambda x:not 1.4<=x<=1.7))
def test_invalid_distance_before_reset(distance):
    class Probe:
        robot="go2"
        def reset(self,*args):
            pytest.fail("Invalid task reached physics")
    with pytest.raises(ValueError,match="distance"):
        preflight(Probe(),replace(PROGRAM,distance=distance),["approach"])


@native
@pytest.mark.parametrize("robot",["g1","go2","stretch"])
def test_actual_start_positions(robot):
    torch.set_num_threads(1)
    arm=robot=="stretch"
    world=World(robot,"bowl")
    for distance in ((.55,.56,.58) if arm else (1.4,1.55,1.7)):
        evidence=preflight(world,replace(PROGRAM,distance=distance),["push6" if arm else "approach"])
        assert evidence["supported"] and evidence["seconds"]==.2
        assert evidence["maxDriftM"]<.05 and evidence["maxPenetrationM"]<.02


@native
@pytest.mark.parametrize("case",["nan","drift","contact","clock","unsupported"])
def test_bad_settle_never_starts_training(case,monkeypatch):
    world=World("go2","bowl")
    step=world.step
    def fail():
        step()
        if case=="nan":
            world.d.qvel[2]=math.nan
        elif case=="drift":
            world.d.qpos[0]+=.2
        elif case=="contact":
            world.room_geoms.add(world.m.geom("floor").id)
        elif case=="clock":
            world.d.time=0
        elif case=="unsupported":
            world.touched=True
    monkeypatch.setattr(world,"step",fail)
    with pytest.raises(ValueError):
        preflight(world,PROGRAM,["approach"])
