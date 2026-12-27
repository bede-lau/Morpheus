import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_grasp_transfer as transfer, semantic_lift as lift
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Command, Observation


ANCHOR = np.array((.55,.01,-.13))
PLAN = [
    ("move",lift.LABEL,.012,-.009,.08,0.,.6,112),
    ("retreat","",.01,.012,-.08,0.,.6,100),
    ("grip","",0.,0.,0.,.053,.6,112),
    ("retreat","",.015,.02,.135,.053,.6,120),
    ("hold","",0.,0.,0.,.053,.6,120),
]


def cloud(shape="directed"):
    x = np.linspace(-.05,.05,25)
    if shape=="directed":
        x = -.05+.13*np.linspace(0.,1.,25)**2
    y = np.linspace(-.05,.05,25) if shape=="isotropic" else np.linspace(-.02,.02,15)
    points = np.column_stack([v.ravel() for v in np.meshgrid(x,y,[-.02,.02])])+ANCHOR
    return points,-.177


def moved(shape="directed", angle=1.2):
    c,s = math.cos(angle),math.sin(angle)
    rotation = np.array(((c,-s),(s,c)))
    points,support = cloud(shape)
    center = ANCHOR+(.04,-.03,.012)
    points[:,:2] = center[:2]+(points[:,:2]-ANCHOR[:2])@rotation.T
    points[:,2] += .012
    return (points,support+.012),center,rotation


@pytest.mark.parametrize("angle",[.45,1.2,-2.8,math.pi])
def test_grasp_site_and_deltas_follow_rotated_and_translated_cloud(angle):
    saved = transfer.encode(PLAN,cloud(),ANCHOR)
    fresh,center,rotation = moved(angle=angle)
    live = center+(.015,-.01,.007)
    adapted,diagnostic = transfer.adapt(PLAN,json.loads(json.dumps(saved)),fresh,live)
    assert diagnostic["skip_reason"] is None
    assert math.remainder(diagnostic["yaw_delta_rad"]-angle,2*math.pi)==pytest.approx(0.)
    assert math.remainder(adapted[2][6]-PLAN[2][6]-angle,2*math.pi)==pytest.approx(0.)
    old_site = np.sum([row[2:5] for row in PLAN[:3]],axis=0)
    new_site = live+np.sum([row[2:5] for row in adapted[:3]],axis=0)
    np.testing.assert_allclose(new_site,center+np.array([*(rotation@old_site[:2]),old_site[2]]))
    np.testing.assert_allclose(adapted[3][2:4],rotation@PLAN[3][2:4])
    assert [(r[:2],r[5],r[-1]) for r in adapted]==[(r[:2],r[5],r[-1]) for r in PLAN]


@pytest.mark.parametrize("shape,reason",[("isotropic","isotropic_cloud"),("symmetric","ambiguous_axis_sign"),
                                         ("missing","missing_cloud"),("small","small_cloud"),
                                         ("different_size","inconsistent_cloud_spread")])
def test_uncertain_cloud_cannot_propose_motion(shape,reason):
    saved = transfer.encode(PLAN,cloud(),ANCHOR)
    observed,center,_ = moved(shape if shape in ("isotropic","symmetric") else "directed")
    if shape=="missing":
        observed = None
    elif shape=="small":
        observed = observed[0][:10],observed[1]
    elif shape=="different_size":
        observed = observed[0]*2.,observed[1]
    plan,diagnostic = transfer.adapt(PLAN,saved,observed,center)
    assert plan is None and diagnostic["skip_reason"]==reason
    assert not diagnostic["executed"]


@pytest.mark.parametrize("gate,expected",[
    ("adapt","grasp_transfer"),("rejected","generic"),("blind_retry","grasp_transfer"),
    ("legacy","no_saved_frame"),("passed","frozen_passed"),("no_replan","replan_disabled"),
    ("not_lift","not_failed_lift"),("blackout","fresh_depth_unavailable"),
    ("no_lock","no_live_lock"),("ambiguous","ambiguous_axis_sign"),
    ("steps","search_budget"),("time","search_budget"),("visits","search_budget"),
    ("cancel","cancelled"),
])
def test_replay_transfer_gates_budget_and_diagnostics(monkeypatch,gate,expected):
    model = SimpleNamespace(score=None,embed=None)
    for module in (lift.semantic_model,lift.semantic_owl):
        monkeypatch.setattr(module,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k: [{"category":"fixture"}])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k: SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k: None)
    monkeypatch.setattr(lift,"_vertical_recovery",lambda *_: None)
    monkeypatch.setattr(lift,"_yaw_recoveries",lambda *_: ())
    monkeypatch.setattr(lift,"_depth_pinch_recovery",lambda *_: None)
    monkeypatch.setattr(lift,"MAX_STEPS",120 if gate=="steps" else 600)
    monkeypatch.setattr(lift,"BUDGET",0 if gate=="visits" else 1)
    fresh,center,_ = moved("symmetric" if gate=="ambiguous" else "directed")
    calls = []
    generic = [("move",lift.LABEL,0.,0.,0.,0.,80)]
    def learn(initial,run,**kwargs):
        return (generic,[initial.score]) if run(generic) is not None else ([],[initial.score])
    def trial(bench,plan,*,capture_cloud,record,**kwargs):
        calls.append((plan,record))
        if not plan:
            capture_cloud(fresh)
        adapted = bool(plan and plan!=PLAN and plan!=generic)
        commands = () if gate=="not_lift" else (Command((.55,.01,-.13),.053),Command((.55,.01,0.),.053))
        dark = (not plan and gate=="blackout") or (adapted and gate=="blind_retry")
        lock = () if not plan and gate=="no_lock" else (Estimate(lift.LABEL,tuple(center),state="tracked"),)
        view = Observation(None,np.full((2,2),not dark),{},commands,lock)
        success = (plan==PLAN and gate=="passed") or (adapted and gate=="adapt")
        return dict(success=success,score=0.,failure_code="wrong_identity",reason=None,
                    perception={"blind":dark},evidence={"selected_object":"prop_0"}),view,()
    monkeypatch.setattr(lift,"learn",learn)
    monkeypatch.setattr(lift,"_trial",trial)
    def check():
        if gate=="cancel" and len(calls)>=2:
            raise lift.Cancelled()
    clock = iter((0.,lift.SEARCH_SECONDS,lift.SEARCH_SECONDS)).__next__ if gate=="time" else lambda:0.
    args = dict(program=PLAN,reference=[1.],grasp_frame=None if gate=="legacy" else transfer.encode(PLAN,cloud(),ANCHOR),
                allow_replan=gate!="no_replan",record=True,check=check,clock=clock)
    if gate=="cancel":
        with pytest.raises(lift.Cancelled):
            lift._run("fixture",0,**args)
        assert [plan for plan,_ in calls]==[PLAN,[]]
        return
    plan,result,_ = lift._run("fixture",0,**args)
    diagnostic = result["grasp_transfer"]
    assert calls[0]==(PLAN,True)
    attempts = [(p,r) for p,r in calls if p and p!=PLAN and p!=generic]
    assert len(attempts)==int(gate in ("adapt","blind_retry","rejected"))
    assert diagnostic["executed"]==bool(attempts)
    if attempts:
        assert attempts[0][1] and calls[2]==attempts[0] and diagnostic["axis_ratio"]>1.5
        assert diagnostic["skip_reason"] is None
        assert result["success"] is (gate=="adapt")
        if gate!="rejected":
            assert calls[-1]==(plan,True)
            assert result["mode"]=="replanned"
    else:
        assert diagnostic["skip_reason"]==expected
    if gate in ("passed","no_replan"):
        assert result["mode"]=="frozen" and len(calls)==1


@pytest.mark.parametrize("with_frame",[True,False])
def test_skill_save_load_and_evaluate_keep_optional_frame(monkeypatch,tmp_path,with_frame):
    serialized = transfer.encode(PLAN,cloud(),ANCHOR)
    skill = dict(task="Pick up the mug",segments=PLAN,seed=0,provenance=lift.PROVENANCE,
                 layout="tabletop",categories=None,
                 visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1))
    if with_frame:
        skill["grasp_frame"] = serialized
    calls = []
    def run(*args,**kwargs):
        calls.append(kwargs)
        return PLAN,dict(success=True),0
    monkeypatch.setattr(lift,"_run",run)
    path = tmp_path/"skills.json"
    lift.save_skill(path,skill)
    stored = lift.load_skill(path,skill["task"])
    assert stored.get("grasp_frame")==skill.get("grasp_frame")
    assert lift.evaluate(stored)["success"]
    assert calls[0]["allow_replan"] is False
    assert all(("grasp_frame" in call)==with_frame for call in calls)


def test_discovery_encodes_only_verified_wrist_grasp_from_observed_cloud(monkeypatch):
    model = SimpleNamespace(score=None,embed=lambda views:np.ones((1,1)))
    for module in (lift.semantic_model,lift.semantic_owl):
        monkeypatch.setattr(module,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k: [{"category":"fixture"}])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k: SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k: None)
    view = Observation(None,np.ones((2,2)),{},(),(Estimate(
        lift.LABEL,tuple(ANCHOR),extent=(.1,.04,.04),state="tracked"),))
    monkeypatch.setattr(lift,"_yaw_recoveries",lambda *_: (PLAN,))
    monkeypatch.setattr(lift,"learn",lambda *a,**k: ([],[0.]))
    fixture = "prop_0"
    def trial(bench,plan,*,capture_cloud,**kwargs):
        if not plan:
            capture_cloud(cloud())
        return dict(success=bool(plan),score=float(bool(plan)),reason=None,perception={"blind":False},
                    evidence={"selected_object":fixture}),view,[None]
    monkeypatch.setattr(lift,"_trial",trial)
    result = lift.discover("Pick up the fixture",record=False)
    assert result["success"] and result["grasp_frame"]==transfer.encode(PLAN,cloud(),ANCHOR)
    fixture = "prop_1"
    result = lift.discover("Pick up the fixture",record=False)
    assert not result["success"] and "grasp_frame" not in result
