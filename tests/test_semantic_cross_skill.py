import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline.training import semantic_lift as lift, semantic_perception as perception
from pipeline.training.discovery_service import DiscoveryJobs


TASK = "Pick up the tiger"
PLAN = [["hold","",0.,0.,0.,0.,40]]


def vector(cosine):
    return [cosine,float(np.sqrt(1.-cosine**2))]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-2)


class Model:
    torch = torch

    def text(self,phrases):
        return torch.stack([torch.tensor([float(p==label) for label in phrases])
                            for p in phrases for _ in lift.semantic_model.TEMPLATES])

    def embed(self,crops):
        return [np.asarray(vector(1.))*3 for _ in crops]

    def score(self,crops,query):
        pytest.fail("The integration test supplies a fixed selection.")


@pytest.mark.parametrize("query,cosines,veto",[
    ("tiger",{"bear":.934,"bottle":.856},True),
    ("bear",{"teddy bear":.934,"bottle":.856},False),
    ("teddy bear",{"bear":.934,"bottle":.856},False),
    ("tiger",{"bear":.799,"bottle":.75},False),
    ("tiger",{"bear":.934,"bottle":.913},False),
    ("tiger",{"bear":.934,"striped tiger":.923},False),
    ("tiger",{"bear":.934,"striped tiger":.85,"bottle":.92},True),
    ("tiger",{"bear":.934},False),
])
def test_veto_uses_memory_and_unique_margin(query,cosines,veto):
    model = Model()
    result = perception._contradictory_skill(None,query,{label:vector(c) for label,c in cosines.items()},
                                             model.embed,model)
    assert (result is not None)==veto
    if veto:
        assert result["label"]=="bear"
        assert result["similarity"]==pytest.approx(.934)


@pytest.mark.parametrize("query,label", [("drinking vessel","ceramic cup"),("ceramic cup","drinking vessel")])
def test_alias_from_near_paraphrase_in_either_direction(query,label):
    model = Model()
    def text(phrases):
        return torch.tensor([[1.,0.] if p in ("drinking vessel","cup") else [0.,1.]
                             for p in phrases for _ in lift.semantic_model.TEMPLATES])
    assert perception._contradictory_skill(None,query,{label:vector(.934),"bottle":vector(.856)},model.embed,
                                          SimpleNamespace(text=text,torch=torch)) is None


def skill(task,cosine):
    return dict(task=task,visual_reference=vector(cosine),segments=PLAN,provenance=lift.PROVENANCE,
                seed=0,layout="tabletop",categories=None)


@pytest.fixture
def selected_scene(monkeypatch,tmp_path):
    model = Model()
    monkeypatch.setattr(lift.semantic_model,"Siglip",Model)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    seen = []
    def select(candidates,query,score,cache,**kwargs):
        assert candidates
        seen.append(candidates[0])
        return candidates[0].estimate,dict(status="selected",query=query,proposal=0)
    monkeypatch.setattr(perception,"select_visible",select)
    library = tmp_path/lift.LIBRARY_NAME
    library.write_text(json.dumps(dict(winner=dict(skill("Pick up the bear",.934),
                                                  categories=["local-bear"],prop_revisions={"local-bear":"5"*64}),
                                       next=skill("Pick up the bottle",.856),
                                       bad=dict(skill(TASK,1.),provenance=None))))
    return library,seen


def test_cold_nominal_and_unseen_starts_refuse_before_commands(selected_scene):
    library,seen = selected_scene
    counter = lift.ControlCounter()
    scene = dict(seed=0,layout="tabletop",categories=None,skill_library=library)
    saved = skill(TASK,.95)
    cold = lift.discover(TASK,**scene,control_counter=counter,record=False)
    _,nominal,source = lift.nominal_lift(TASK,scene,saved,control_counter=counter,record=False)
    held = lift.revalidate(saved,scene=scene,starts=1,control_counter=counter)
    assert counter.steps==0 and len(seen)==3 and source=="frozen_replay"
    for report in (cold,nominal,held["cases"][0]):
        assert report["failure_code"]=="ambiguous"
        assert report["recognition"]["cross_skill_memory"]["label"]=="bear"
    assert held["cases"][0]["no_motion"]


def test_no_veto_keeps_the_exact_selected_proposal(tmp_path,selected_scene):
    library,seen = selected_scene
    model = lift.semantic_model.load()
    tracker = perception.SemanticTracker({}, "teddy bear", model.score,{},model.score,model.embed,None,
                                         skill_references=lift._skill_references(library))
    lift.discover(TASK,skill_library=library,record=False)
    candidate = seen[0]
    perception_candidates = pytest.MonkeyPatch()
    with perception_candidates.context() as patch:
        patch.setattr(perception,"discover_candidates",lambda *_:[candidate])
        tracker.recognize(np.zeros((2,2,3),dtype=np.uint8),np.ones((2,2)),0.,dict(width=2,height=2))
    assert tracker.error is None
    assert tracker.estimates[perception.LABEL] is candidate.estimate
    assert tracker.selected_views[0] is candidate.crop


def test_service_cold_refusal(selected_scene,tmp_path):
    result = {}
    counter = lift.ControlCounter()
    DiscoveryJobs(tmp_path)._semantic(dict(task=TASK,seed=0,layout="tabletop",progress={}),result,
        check=lambda:True,active_clock=lambda:0.,set_progress=lambda _:None,control_counter=counter)
    assert result["failure_code"]=="ambiguous" and counter.steps==0


@pytest.mark.parametrize("flags,exit_code", [([],1),(["--grayscale"],1),(["--reject"],0),(["--absent"],1)])
def test_qualifier_cross_skill_in_all_execution_modes(selected_scene,capsys,flags,exit_code):
    library,_ = selected_scene
    path = Path(__file__).resolve().parents[1]/"scripts/qualify-semantic-lift.py"
    spec = importlib.util.spec_from_file_location("qualify_cross_skill",path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    assert cli.main(["--query",TASK,"--skill-library",str(library),*flags])==exit_code
    case = json.loads(capsys.readouterr().out)["cases"][0]
    assert case["failure_code"]=="ambiguous" and case["commanded_control_steps"]==0


def test_empty_dict_is_cold(monkeypatch):
    monkeypatch.setattr(lift,"evaluate_current",lambda *_a,**_k:pytest.fail("Tried empty saved skill"))
    monkeypatch.setattr(lift,"discover",lambda *_a,**_k:{"success":False})
    assert lift.nominal_lift(TASK,{}, {},control_counter=lift.ControlCounter())[2]=="search"
