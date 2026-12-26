import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_grasp_transfer as transfer, semantic_lift as lift
from pipeline.training.discovery_service import DiscoveryJobs
from pipeline.training.vision_perception import Estimate
from pipeline.training.vision_policy import Command, Observation
from test_semantic_grasp_transfer import ANCHOR, PLAN, cloud, moved


SCENE = dict(seed=0,layout="tabletop",categories=None)
TASK = "Pick up the mug"


def saved_skill():
    return dict(task=TASK,segments=PLAN,provenance=lift.PROVENANCE,**SCENE,
                visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1),
                grasp_frame=transfer.encode(PLAN,cloud(),ANCHOR))


@pytest.mark.parametrize("gate",["pass","miss","legacy","strict","frozen_blind","fresh_refused",
                                 "retry_blind","steps","visits","time"])
def test_nominal_chain_is_single_and_shares_search_limits(monkeypatch,gate):
    model = SimpleNamespace(score=None,embed=lambda _:np.ones((1,1)))
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[{"category":"mug"}])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k:SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k:None)
    monkeypatch.setattr(lift,"_vertical_recovery",lambda *_:None)
    monkeypatch.setattr(lift,"_yaw_recoveries",lambda *_:())
    monkeypatch.setattr(lift,"BUDGET",1 if gate=="visits" else 48)
    monkeypatch.setattr(lift,"MAX_STEPS",sum(row[-1] for row in PLAN)+20 if gate=="steps" else 3000)
    fresh,center,_ = moved()
    calls = []
    generic = [("move",lift.LABEL,0.,0.,0.,0.,80)]
    def learn(initial,run,**kwargs):
        return (generic,[0.]) if run(generic) is not None else ([],[0.])
    def trial(bench,plan,*,capture_cloud,record,phase,**kwargs):
        calls.append((plan,phase,record))
        fresh_probe = not plan and phase=="reuse"
        if not plan:
            capture_cloud(fresh)
        adapted = bool(plan and plan!=PLAN and plan!=generic)
        blind = (plan==PLAN and gate=="frozen_blind") or (adapted and gate=="retry_blind")
        refused = fresh_probe and gate=="fresh_refused"
        view = Observation(None,np.full((2,2),not blind),{},
                           (Command((.55,.01,-.13),.053),Command((.55,.01,0.),.053)),
                           () if refused else (Estimate(lift.LABEL,tuple(center),state="tracked"),))
        return dict(success=adapted and gate=="pass",score=0.,frames=[],perception={"blind":blind},
                    reason="Recognition refused." if refused else None,
                    evidence={"selected_object":"prop_0"},failure_code="distractor_contact"),view,[None]
    monkeypatch.setattr(lift,"learn",learn)
    monkeypatch.setattr(lift,"_trial",trial)
    skill = saved_skill()
    if gate=="legacy":
        del skill["grasp_frame"]
    if gate=="strict":
        assert not lift.evaluate_current(skill,**SCENE,allow_replan=False)["grasp_transfer"]["executed"]
        assert calls==[(PLAN,"reuse",True)]
        return
    def clock():
        if gate=="time" and any(p and p!=PLAN for p,_,_ in calls):
            return lift.SEARCH_SECONDS
        return 0.
    used,result,source = lift.nominal_lift(TASK,SCENE,skill,control_counter=lift.ControlCounter(),clock=clock)
    assert calls.count((PLAN,"reuse",True))==1
    adaptations = [(p,phase,record) for p,phase,record in calls if p and p not in (generic,PLAN)]
    assert len(adaptations)==int(gate in ("pass","miss","retry_blind","steps","visits","time"))
    assert all(phase=="reuse" and record for _,phase,record in adaptations)
    assert result["grasp_transfer"]["executed"]==bool(adaptations)
    if gate in ("pass","retry_blind"):
        assert source=="visual_transfer" and result["mode"]=="replanned" and used is skill
        assert len(calls)==3 and result["success"]==(gate=="pass")
    elif gate in ("frozen_blind","fresh_refused"):
        assert source=="frozen_replay" and all(phase=="reuse" for _,phase,_ in calls)
    else:
        assert source=="rediscovery" and result["mode"]=="search" and used is result
        assert any(p==generic for p,_,_ in calls)==(gate in ("miss","legacy"))
        if gate=="legacy":
            assert not any(not p and phase=="reuse" for p,phase,_ in calls)


@pytest.mark.parametrize("source,mode",[("frozen_replay","frozen"),("visual_transfer","replanned"),
                                       ("rediscovery","search")])
def test_http_and_qualification_emit_actual_source_and_diagnostics(monkeypatch,tmp_path,capsys,source,mode):
    path = Path(__file__).resolve().parents[1]/"scripts/qualify-semantic-lift.py"
    spec = importlib.util.spec_from_file_location("qualify",path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    skill = saved_skill()
    diagnostics = dict(executed=source!="frozen_replay",success=source=="visual_transfer")
    nominal = dict(success=True,frames=[],mode=mode,grasp_transfer=diagnostics,segments=PLAN,
                   camera_backdrop=dict(status="registered_scan",registered_kitchen=True))
    monkeypatch.setattr(lift,"load_skill",lambda *_:skill)
    monkeypatch.setattr(lift,"nominal_lift",lambda *a,**k:(nominal if mode=="search" else skill,nominal,source))
    validated = []
    def revalidate(candidate,**kwargs):
        validated.append(candidate)
        return dict(passed=3,total=3,registered_kitchen_passed=3)
    monkeypatch.setattr(lift,"revalidate",revalidate)
    saved = []
    monkeypatch.setattr(lift,"save_skill",lambda _,candidate,**kwargs:saved.append(candidate))
    job = DiscoveryJobs(tmp_path)
    result = {}
    job._semantic(dict(task=TASK,seed=0,layout="tabletop",progress={}),result,
                  check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None,
                  control_counter=lift.ControlCounter())
    assert result["status"]=="passed"
    assert cli.main(["--query",TASK,"--skill-library",str(tmp_path/"skills.json")])==0
    case = json.loads(capsys.readouterr().out)["cases"][0]
    for report in (result,case):
        assert (report["source"],report["mode"],report["grasp_transfer"])==(source,mode,diagnostics)
    assert validated==[nominal if mode=="search" else skill]*2
    assert saved==([nominal]*2 if mode=="search" else [])
