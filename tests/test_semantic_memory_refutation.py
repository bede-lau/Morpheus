import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline.training import semantic_lift as lift, semantic_perception as perception
from pipeline.training import semantic_model, semantic_owl
from pipeline.training.vision_policy import Observation


@pytest.mark.parametrize("query,rival", [("lion","bear"),("rabbit","deer")])
@pytest.mark.parametrize("case", [
    "decisive","one_weak","weak_owl","conflicting_owl","nan_primary","nan_owl","unknown",
    "near_duplicate","blind","missing","duplicate_view","alias","relief_veto","relief_weak",
    "reported_views","decisive_masked_rival","rival_net",
])
def test_refutation_only_on_the_originally_selected_proposal(monkeypatch,query,rival,case):
    if case=="alias":
        rival = query
    selected = perception.Candidate(perception.Estimate(perception.LABEL,pos_base=(.5,0.,0.)),
                                    np.full((2,2,3),0,dtype=np.uint8),
                                    tuple(np.full((2,2,3),i,dtype=np.uint8) for i in (2,3)),
                                    np.full((2,2,3),1,dtype=np.uint8))
    other = perception.Candidate(perception.Estimate(perception.LABEL,pos_base=(.7,0.,0.)),
                                 np.full_like(selected.crop,9))
    if case=="missing":
        selected = perception.replace(selected,foreground=None)
    if case=="duplicate_view":
        selected = perception.replace(selected,foreground=selected.crop)
    if case=="relief_weak":
        selected = perception.replace(selected,grasp_cloud=(np.ones((10,3)),0.))
        monkeypatch.setattr(perception.semantic_relief,"shade",
                            lambda *_:(np.full_like(selected.crop,4),10,1.))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(other,selected))
    monkeypatch.setattr(perception,"select_visible",lambda *a,**k:(
        selected.estimate,dict(status="selected",competition={"relief_rivals":("bottle",)})))

    calls = []

    class Model:
        def __init__(self):
            self.torch = torch
            self.model = SimpleNamespace(logit_scale=torch.tensor(0.),logit_bias=0.)

        def score(self,*args):
            pytest.fail("Selection was already supplied by the test.")

        def embed(self,crops):
            assert crops[0] is selected.crop
            return [[1.,0.,0.]]

        def text(self,phrases):
            vocabulary = (query,rival,"bottle")
            return torch.tensor([[float(vocabulary.index(p)==i) for i in range(3)]
                                 for p in phrases for _ in lift.semantic_model.TEMPLATES])

        def images(self,batch):
            indices = [rgb[0] for _,rgb in batch]
            calls.append(indices)
            assert indices in ([0,1,2,3],[0,1,2,3,4])
            leads = [4.8,5.4,7.6,6.,3.49]
            if case=="reported_views":
                leads = [4.86,5.4,6.,7.62]
            if case=="one_weak":
                leads[1] = 3.49
            if case=="nan_primary":
                leads[1] = float("nan")
            return torch.tensor([[leads[i],0.,0.] for i in indices])

    class Owl:
        def score(self,*args):
            pytest.fail("Refutation requires paired scores.")

        def scores_for_queries(self,crop,phrases):
            assert phrases==(query,rival)
            i = crop[0,0,0]
            if case=="unknown" and i==1:
                return [0.,0.]
            if case=="conflicting_owl" and i==1:
                return [.03,.17]
            if case=="nan_owl" and i==1:
                return [float("nan"),.068]
            if case in ("reported_views","decisive_masked_rival"):
                if case=="decisive_masked_rival" and i==1:
                    return [.020,.30]
                return ([.025,.029],[.020,.027],[.035,.015],[.195,.068])[i]
            if case=="rival_net" and i!=3:
                return [.012,.019]
            return [.195,.068] if i==3 and case!="weak_owl" else [.01,.008]

    model,owl = Model(),Owl()
    monkeypatch.setattr(lift.semantic_model,"Siglip",Model)
    def vector(cos):
        return [cos,np.sqrt(1.-cos**2),0.]
    def relief(*args):
        assert args[0] is selected
        return {"reason":"contradiction" if case=="relief_veto" else "not_corroborated"}
    monkeypatch.setattr(perception.semantic_relief,"corroborate",relief)
    tracker = perception.SemanticTracker({},query,model.score,{},owl.score,model.embed,None,
        skill_references={rival:vector(.98 if case=="near_duplicate" else .864),"bottle":vector(.791)})
    depth = np.zeros((2,2)) if case=="blind" else np.ones((2,2))
    tracker.recognize(np.zeros((2,2,3),dtype=np.uint8),depth,0.,dict(width=2,height=2))
    if case in ("alias","decisive","reported_views"):
        assert tracker.error is None
        assert tracker.estimates[perception.LABEL] is selected.estimate
        assert tracker.selected_views[0] is selected.crop
        assert ("cross_skill_refuted" in tracker.selection)==(case!="alias")
        assert bool(calls)==(case!="alias")
        evidence = tracker.selection
    else:
        assert tracker.error.evidence["status"]=="ambiguous"
        assert tracker.selection is None and not tracker.selected_views
        evidence = tracker.error.evidence
    if case=="alias":
        assert "cross_skill_memory" not in evidence
        return
    memory = evidence["cross_skill_memory"]
    reasons = dict(decisive="multiview_dominance",reported_views="multiview_dominance",
                   one_weak="insufficient_siglip_lead",relief_weak="insufficient_siglip_lead",
                   weak_owl="no_strong_owl_support",conflicting_owl="decisive_owl_rival",
                   decisive_masked_rival="decisive_owl_rival",rival_net="owl_net_not_positive",
                   nan_primary="missing_siglip_scores",nan_owl="missing_owl_scores",
                   unknown="missing_owl_scores",near_duplicate="near_duplicate_memory",blind="no_depth",
                   missing="missing_views",duplicate_view="duplicate_views",relief_veto="multiview_dominance")
    assert memory["reason"]==reasons[case]
    assert memory["refuted"]==(memory["reason"]=="multiview_dominance")
    assert isinstance(memory["per_view"],list)
    json.dumps(memory,allow_nan=False)
    if case=="reported_views":
        rows = memory["per_view"]
        assert [row["view"] for row in rows]==["tight","masked","mid","wide"]
        assert [row["siglip_lead"] for row in rows]==pytest.approx([4.86,5.4,6.,7.62])
        assert [(row["owl_target"],row["owl_rival"]) for row in rows]==[
            (.025,.029),(.020,.027),(.035,.015),(.195,.068)]
        assert [row["owl_verdict"] for row in rows]==["contrary","contrary","support","support"]
        assert memory["owl_net_log_ratio"]==pytest.approx(
            sum(np.log(row["owl_target"]/row["owl_rival"]) for row in rows))
        assert memory["owl_net_log_ratio"]>0
    if case=="rival_net":
        assert memory["owl_net_log_ratio"]<0


def test_camera_refusal_still_issues_zero_commands(monkeypatch):
    model = SimpleNamespace(score=None,embed=None)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(perception,"_contradictory_skill",
                        lambda *a,**k:dict(similarity=.864,label="bear"))
    monkeypatch.setattr(perception,"select_visible",lambda candidates,*a,**k:(
        candidates[0].estimate,dict(status="selected")))
    counter = lift.ControlCounter()
    result = lift.discover("Pick up the lion",seed=0,record=False,control_counter=counter)
    assert result["recognition"]["cross_skill_memory"]["label"]=="bear"
    assert lift.qualification_evidence(result,seed=0)["recognition"]["cross_skill_memory"]=={
        "label":"bear","similarity":.864,"reason":"model_scores_unavailable","per_view":[],
        "owl_net_log_ratio":None,"refuted":False}
    assert result["failure_code"]=="ambiguous" and counter.steps==0


@pytest.mark.parametrize("rgb,relief,owl_case,expected,reason,relief_verdict", [
    ((5.65,5.42,4.98,3.60),2.47,"reported",True,"multiview_dominance","corroborated_weak_positive"),
    *((rgb,-4.5,"reported",False,"insufficient_siglip_lead","nonpositive") for rgb in (
        (2.4,2.1,1.8,.7),(.9,2.4,1.1,.0),(1.2,1.8,2.4,.5),(1.1,1.7,.6,2.4))),
    ((5.65,5.42,4.98,3.60),2.47,"one_win",False,"insufficient_siglip_lead","weak_positive"),
    ((5.65,5.42,4.98,3.40),2.47,"reported",False,"insufficient_siglip_lead","weak_positive"),
    ((5.65,5.42,4.98,3.60),0.,"reported",False,"nonpositive_relief","nonpositive"),
    ((5.65,5.42,4.98,3.60),-.01,"reported",False,"nonpositive_relief","nonpositive"),
    ((5.65,5.42,4.98,3.60),float("nan"),"reported",False,"missing_siglip_scores","missing"),
    ((5.65,5.42,4.98,3.60),2.47,"contrary",False,"decisive_owl_rival","weak_positive"),
    ((5.65,5.42,4.98,3.60),3.6,"one_win",True,"multiview_dominance","strong"),
    ((5.65,5.42,4.98,3.60),2.47,"relief_owl_only",False,"insufficient_siglip_lead","weak_positive"),
])
def test_relief_is_a_separate_gate(monkeypatch,rgb,relief,owl_case,expected,reason,relief_verdict):
    def crop(i):
        return np.full((2,2,3),i,dtype=np.uint8)

    candidate = perception.Candidate(None,crop(0),(crop(2),crop(3)),crop(1),(np.ones((10,3)),0.))
    monkeypatch.setattr(perception.semantic_relief,"shade",lambda *_:(crop(4),10,1.))
    templates = len(lift.semantic_model.TEMPLATES)
    scores = [*rgb,relief]
    model = SimpleNamespace(
        torch=torch,model=SimpleNamespace(logit_scale=torch.tensor(0.),logit_bias=0.),
        text=lambda _:torch.eye(2).repeat_interleave(templates,dim=0),
        images=lambda batch:torch.tensor([[scores[raw[0]],0.] for _,raw in batch]),
    )

    class Owl:
        def score(self,*args):
            pytest.fail("Refutation requires paired scores.")

        def scores_for_queries(self,image,queries):
            assert queries==("target","rival")
            i = image[0,0,0]
            if owl_case=="one_win" and i!=3:
                return (.01,.01)
            if owl_case=="relief_owl_only":
                return (.195,.068) if i==4 else (.01,.01)
            if owl_case=="contrary" and i==1:
                return (.020,.30)
            return ((.025,.029),(.020,.027),(.035,.015),(.195,.068),(.02,.02))[i]

    report = perception._refutes_skill(candidate,np.ones((2,2)),{},"target",
                                        dict(label="rival",similarity=.864),model,Owl().score)
    assert report["refuted"] is expected and report["reason"]==reason
    assert report["relief_verdict"]==relief_verdict
    assert report["per_view"][-1]["view"]=="relief"
    assert report["per_view"][-1]["siglip_lead"]==(
        pytest.approx(relief) if np.isfinite(relief) else None)
    json.dumps(report,allow_nan=False)


@pytest.mark.parametrize("case",["recorded","rival_match","weak_owl","negative_relief",
                                  "missing_anchor","near_duplicate","duplicate_relief"])
def test_cross_skill_refutation_needs_independent_memory_views(monkeypatch,case):
    def crop(i):
        return np.full((2,2,3),i,dtype=np.uint8)
    candidate = perception.Candidate(perception.Estimate(perception.LABEL),crop(0),
                                     (crop(2),crop(3)),crop(1),(np.ones((10,3)),0.))
    monkeypatch.setattr(perception.semantic_relief,"shade",
                        lambda *_:(crop(3 if case=="duplicate_relief" else 4),10,1.))
    leads = [2.664922,3.273478,1.684929,2.312091,2.677070]
    cosines = [.834843,.825833,.837463,.779509,.721805]
    if case=="rival_match":
        cosines[3:] = [.852,.850]
    if case=="negative_relief":
        leads[4] = -.01
    class Model:
        torch = torch
        model = SimpleNamespace(logit_scale=torch.tensor(0.),logit_bias=0.)
        def images(self,batch):
            ids = [raw[0] for _,raw in batch]
            values = torch.tensor(cosines)[ids]
            return torch.column_stack((.5*torch.eye(5)[ids],values,torch.sqrt(.75-values**2)))
        def text(self,phrases):
            values = torch.stack((2*torch.tensor(leads+[0.,0.]),torch.zeros(7)))
            return values.repeat_interleave(len(semantic_model.TEMPLATES),dim=0)
    class Owl:
        def scores_for_queries(self,view,queries):
            i = view[0,0,0]
            if case=="weak_owl" and i==4:
                return .012,.010
            return ((.080525,.010184),(.091427,.010701),(.017931,.006287),
                    (.012928,.004048),(.112466,.002701))[i]
    report = perception._refutes_skill(
        candidate,np.ones((2,2)),{},"pitcher",
        dict(label="mug",similarity=.98 if case=="near_duplicate" else cosines[0]),
        Model(),Owl().scores_for_queries,
        rival_reference=None if case=="missing_anchor" else [0.,0.,0.,0.,0.,1.,0.])
    assert report["refuted"] is (case=="recorded")
    if case=="recorded":
        assert report["reason"]=="independent_memory_views"
        assert report["independent_memory_views"]["relief_similarity"]==pytest.approx(.721805)


@pytest.mark.parametrize("query,rival",[("lion","bear"),("rabbit","deer")])
@pytest.mark.parametrize("similarity,rival_cos,runner,verified,case,allowed",[
    (.916,.869,.66,True,"fresh",True),
    (.964,.854,.66,True,"fresh",True),
    (.975,.868,.66,True,"fresh",True),
    (.916,.869,.66,False,"fresh",False),
    (.890,.869,.66,True,"fresh",False),
    (.799,.869,.66,True,"fresh",False),
    (.916,.869,.900,True,"fresh",False),
    (.916,.869,.66,True,"owl_contrary",False),
    (.916,.869,.66,True,"siglip_contrary",False),
    (.916,.869,.66,True,"missing",False),
    (.916,.869,.66,True,"alias",True),
    (.916,.869,.66,True,"held_neutral",True),
    (.964,.854,.66,True,"held_weak",True),
    (.975,.868,.66,True,"held_mixed",True),
    (.916,.869,.66,False,"held_neutral",False),
    (.964,.854,.66,False,"held_weak",False),
    (.975,.868,.66,False,"held_mixed",False),
    (.916,.869,.900,True,"held_neutral",False),
    (.916,.869,.66,True,"held_zero",False),
    (.916,.869,.66,True,"held_negative",False),
    (.916,.869,.66,True,"held_nan",False),
    (.916,.869,.66,True,"held_rival",False),
    (.916,.869,.66,True,"held_net_rival",False),
    (.916,.869,.66,True,"held_missing_relief",False),
    (.916,.869,.66,True,"held_missing_relief_owl_support",False),
])
def test_verified_direct_baseline(monkeypatch,query,rival,similarity,rival_cos,runner,verified,case,allowed):
    if case=="alias":
        rival = query

    def crop(i):
        return np.full((2,2,3),i,dtype=np.uint8)

    selected = perception.Candidate(perception.Estimate(perception.LABEL,pos_base=(.5,0.,0.)),
                                    crop(0),(crop(2),crop(3)),crop(1))
    held = case.startswith("held_")
    has_relief = not case.startswith("held_missing_relief")
    if has_relief:
        selected = perception.replace(selected,grasp_cloud=(np.ones((10,3)),0.))
        monkeypatch.setattr(perception.semantic_relief,"shade",lambda *_:(crop(4),10,1.))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(selected,))
    monkeypatch.setattr(perception,"select_visible",lambda *a,**k:(
        selected.estimate,dict(status="selected",branch="memory-wide",
                               memory=dict(similarity=similarity,margin=similarity-runner))))

    class Model:
        torch = torch
        model = SimpleNamespace(logit_scale=torch.tensor(0.),logit_bias=0.)

        def score(self,*args):
            pytest.fail("Selection was supplied by the test.")

        def embed(self,crops):
            return [[1.,0.,0.]]

        def text(self,phrases):
            vocab = (query,rival,"bottle")
            return torch.eye(3)[[vocab.index(q) for q in phrases]].repeat_interleave(
                len(lift.semantic_model.TEMPLATES),dim=0)

        def images(self,batch):
            assert [raw[0] for _,raw in batch]==list(range(5 if has_relief else 4))
            if held:
                leads = [0. if case=="held_zero" else -.01 if case=="held_negative" else 1.,
                         .8,2.,1.5]
                if has_relief:
                    leads.append(float("nan") if case=="held_nan" else 1.2)
                return torch.tensor([[lead,0.,0.] for lead in leads])
            lead = float("nan") if case=="missing" else -3. if case=="siglip_contrary" else 1.
            return torch.tensor([[lead,0.,0.]]+[[1.,0.,0.]]*(len(batch)-1))

    class Owl:
        def score(self,*args):
            pytest.fail("Direct corroboration requires paired scores.")

        def scores_for_queries(self,image,queries):
            if held:
                i = image[0,0,0]
                if case=="held_weak":
                    return (.008,.016)
                if case=="held_mixed":
                    return {1:(.032,.039),3:(.062,.031)}.get(i,(.01,.01))
                if case=="held_rival" and i==1:
                    return (.020,.30)
                if case=="held_net_rival":
                    return ((.062,.031),(.032,.039),(.001,.019),(.001,.019),(.01,.01))[i]
                if case=="held_missing_relief_owl_support":
                    return (.1,.03)
                return (.01,.01)
            return (.02,.30) if case=="owl_contrary" and image[0,0,0]==1 else (.1,.03)

    def vector(cos):
        return [cos,np.sqrt(1.-cos*cos),0.]

    monkeypatch.setattr(lift.semantic_model,"Siglip",Model)
    model = Model()
    tracker = perception.SemanticTracker({},query,model.score,{},Owl().score,model.embed,vector(similarity),
        skill_references={rival:vector(rival_cos),"bottle":vector(.79)},verified_reference=verified)
    tracker.recognize(crop(0),np.ones((2,2)),0.,dict(width=2,height=2))
    if allowed:
        assert tracker.error is None and tracker.estimates[perception.LABEL] is selected.estimate
        assert "cross_skill_memory" not in tracker.selection
        if case!="alias":
            assert tracker.selection["direct_memory_corroboration"]["refuted"]
            assert tracker.selection["relief_rival"]["reason"]!="verified_memory"
    else:
        assert tracker.error.evidence["cross_skill_memory"]["label"]==rival
        assert not tracker.selected_views


def test_verified_reference_flows_from_physical_result_to_held_replay(monkeypatch,tmp_path):
    skill = dict(task="Pick up the lion",provenance=lift.PROVENANCE,seed=0,layout="tabletop",
                 categories=None,segments=[["hold","",0.,0.,0.,0.,40]],
                 visual_reference=[1.]+[0.]*(lift.semantic_model.EMBEDDING_SIZE-1))
    seen = []

    def run(*args,verified_reference,**kwargs):
        seen.append(verified_reference)
        return [],dict(success=True,mode="frozen",evidence={"identity_verified":True}),0

    monkeypatch.setattr(lift,"_run",run)
    lift.revalidate(skill,starts=1)
    lift.revalidate(dict(skill,visual_reference_verified=True),starts=1)
    lift.revalidate(dict(skill,success=True,evidence={"identity_verified":True}),starts=1)
    query = lift.parse(skill["task"])
    proof = lift._capture_reference_evidence(query,skill["visual_reference"],np.ones((2,2,3),dtype=np.uint8),
                                             accepted_reference_result(query))
    assert proof
    verified = dict(skill,visual_reference_evidence=proof)
    lift.revalidate(verified,starts=3)
    lift.revalidate(dict(verified,visual_reference_evidence=dict(proof,sha256="0"*64)),starts=1)
    lift.revalidate(dict(verified,visual_reference=skill["visual_reference"][::-1]),starts=1)
    no_lock = accepted_reference_result(query)
    no_lock["recognition"]["confirmer"]["confidence"] = .001
    assert lift._capture_reference_evidence(query,skill["visual_reference"],np.ones((2,2,3)),no_lock) is None
    path = tmp_path/lift.LIBRARY_NAME
    lift.save_skill(path,verified)
    lift.revalidate(lift.load_skill(path,skill["task"]),starts=1)
    assert seen==[False,False,False,True,True,True,False,False,True,True]


def accepted_reference_result(query):
    return dict(success=True,score=0.,reason=None,perception={"blind":False},frames=[],
                recognition=dict(query=query,status="selected",confidence=.9,runner_up=.01,
                                 confirmer=dict(status="selected",confidence=.12,margin=.08)),
                evidence=dict(lift_height_max=.11,lift_terminal_hold_s=.65,bilateral_contact_s=.8,
                              unsupported_s=.65,finger_force={side:dict(min=1.5) for side in ("left","right")}))


def test_identity_mutations_leave_nominal_chain_and_reference_evidence_unchanged(monkeypatch):
    reference = np.eye(1,lift.semantic_model.EMBEDDING_SIZE)
    model = SimpleNamespace(score=None,embed=lambda crops:reference)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[{"category":"bear"}])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k:SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k:None)
    query = "lion"
    frozen = [("hold","",0.,0.,0.,0.,40)]
    fresh = [("move",lift.LABEL,0.,0.,.06,0.,40)]
    skill = dict(task="Pick up the "+query,segments=frozen,visual_reference=reference[0].tolist(),
                 seed=0,layout="tabletop",categories=None,provenance=lift.PROVENANCE)
    view = Observation(None,np.ones((2,2)),{},(),())
    crop = np.ones((2,2,3),dtype=np.uint8)
    trajectories,verdicts = [],[]
    for mutation in ("true","false","raises","random"):
        attempts,commands,scored = [],[],[]

        def trial(bench,plan,*,on_control_step,**kwargs):
            assert not scored
            attempts.append(plan)
            for row in plan:
                commands.append(row)
                on_control_step()
            result = accepted_reference_result(query)
            if plan!=fresh:
                result["success"] = False
            return result,view,[crop]

        def learn(initial,run,**kwargs):
            assert run(fresh).accepted
            return fresh,[0.]

        def verify(result,*args,**kwargs):
            scored.append(result["visual_reference_evidence"])
            if mutation=="raises":
                raise RuntimeError("mutated scorer")
            return dict(result,success=mutation=="true" or mutation=="random"
                        and bool(np.random.default_rng(7).integers(2)))

        monkeypatch.setattr(lift,"_trial",trial)
        monkeypatch.setattr(lift,"learn",learn)
        monkeypatch.setattr(lift,"verify_lift_identity",verify)
        counter = lift.ControlCounter()
        _,result,source = lift.nominal_lift(skill["task"],dict(seed=0,layout="tabletop",categories=None),
                                            skill,control_counter=counter,record=False,clock=lambda:0.)
        assert len(scored)==1
        proof = result["visual_reference_evidence"]
        assert proof==scored[0] and lift._valid_reference_evidence(query,result["visual_reference"],proof)
        trajectories.append((attempts,commands,counter.steps,source,proof,result["recognition"]))
        verdicts.append((result["success"],result.get("failure_code")))
    assert trajectories==[trajectories[0]]*4
    assert trajectories[0][:4]==([frozen,[],fresh],[*frozen,*fresh],2,"rediscovery")
    assert verdicts==[(True,None),(False,None),(False,"identity_scoring_error"),(True,None)]


@pytest.mark.parametrize("views",[None,(),(None,),(np.empty((0,2,3),dtype=np.uint8),),
                                  (np.full((2,2,3),np.nan),)])
def test_physical_acceptance_without_valid_crop_does_not_capture_or_retry(monkeypatch,tmp_path,views):
    def embed(crops):
        pytest.fail("Invalid crop must not be embedded.")

    model = SimpleNamespace(score=None,embed=embed)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[{"category":"lion"}])
    monkeypatch.setattr(lift,"ManipulationBench",lambda *a,**k:SimpleNamespace(
        model=None,visuals=(),control_steps=lambda ticks:ticks))
    monkeypatch.setattr(lift,"HeadCamera",lambda *a,**k:None)
    plan = [("move",lift.LABEL,0.,0.,.06,0.,40)]
    observation = Observation(None,np.ones((2,2)),{},(),())
    attempts,scored = [],[]

    def trial(bench,commands,*,on_control_step,**kwargs):
        attempts.append(commands)
        for command in commands:
            on_control_step()
        return dict(accepted_reference_result("lion"),success=bool(commands)),observation,views

    def learn(initial,run,**kwargs):
        assert run(plan).accepted
        return plan,[0.]

    def verify(result,*args,**kwargs):
        assert result["success"]
        scored.append(result)
        return dict(result,success=False,reason="Identity rejected.")

    monkeypatch.setattr(lift,"_trial",trial)
    monkeypatch.setattr(lift,"learn",learn)
    monkeypatch.setattr(lift,"verify_lift_identity",verify)
    result = lift.discover("Pick up the lion",record=False,clock=lambda:0.)
    assert not result["success"] and result["reason"]=="Identity rejected."
    assert len(scored)==1 and "visual_reference" not in scored[0]
    assert "visual_reference_evidence" not in result
    path = tmp_path/lift.LIBRARY_NAME
    with pytest.raises(ValueError,match="Invalid language-selection skill"):
        lift.save_skill(path,result)
    assert not path.exists()
    assert attempts==[[],plan] and result["commanded_control_steps"]==1


def test_exact_model_inputs_and_output_isolation():
    model = object.__new__(semantic_model.Siglip)
    model._cache = semantic_model._InferenceCache()
    image_calls,text_calls = [],[]

    def images(batch):
        image_calls.append(batch)
        return torch.tensor([[float(raw[0]),2.] for _,raw in batch])

    def text(labels):
        text_calls.append(labels)
        return torch.tensor([[float(len(label))] for label in labels])

    model._images,model._text = images,text
    crop = np.zeros((3,4,3),dtype=np.uint8)
    expected = model.embed([crop])
    assert not expected.flags.writeable
    expected.setflags(write=True)
    expected[0,0] = 100
    assert model.embed([crop.copy()]).tobytes()==np.array([[0.,2.]]).tobytes()
    crop[0,0,0] = 1
    assert model.embed([crop])[0,0]==1 and len(image_calls)==2
    mutated = model.text(("lion","bear"))
    mutated[0,0] = 100
    assert model.text(("lion","bear"))[0,0]==4
    model.text(("bear","lion"))
    assert text_calls==[("lion","bear"),("bear","lion")]
    model.clear()
    model.embed([crop])
    assert len(image_calls)==3


def test_cache_bounds_lru_and_reload():
    cache = semantic_model._InferenceCache(max_entries=3,max_bytes=16)
    for size in (1,8):
        for i in range(40):
            cache.get(i,lambda:np.zeros(size,dtype=np.uint8))
            assert len(cache.entries)<=3 and cache.bytes<=16
        assert list(cache.entries)==list(range(40-(3 if size==1 else 2),40))
        cache.clear()
    cache.get(1,lambda:np.zeros(8,dtype=np.uint8))
    cache.get(2,lambda:np.zeros(8,dtype=np.uint8))
    cache.get(1,lambda:pytest.fail("Expected an LRU hit."))
    cache.get(3,lambda:np.zeros(8,dtype=np.uint8))
    cache.get(4,lambda:np.zeros(17,dtype=np.uint8))
    assert list(cache.entries)==[1,3]

    @semantic_model._cached_model
    def load(key):
        return semantic_model._InferenceCache()

    old = load("first")
    old.get(1,lambda:np.zeros(2))
    assert load("first") is old
    new = load("second")
    assert new is not old and old.bytes==new.bytes==0
    new.get(1,lambda:np.zeros(2))
    load.cache_clear()
    assert new.bytes==0 and load("second") is not new


def test_owl_paired_cache_keeps_nominal_held_and_save_decisions(monkeypatch,tmp_path):
    calls = []

    def owl_model(entries):
        owl = object.__new__(semantic_owl.Owlv2)
        owl._cache = semantic_model._InferenceCache(max_entries=entries)

        def logits(batch,queries):
            calls.append((batch,queries))
            return np.array([len(q)/10.+batch[0][1][0]/255. for q in queries])

        owl._paired_logits = logits
        return owl

    crop = np.zeros((3,4,3),dtype=np.uint8)
    queries = ("lion","bear")
    skill = dict(task="Pick up the lion",provenance=lift.PROVENANCE,seed=0,layout="tabletop",
                 categories=None,segments=[["hold","",0.,0.,0.,0.,40]],
                 visual_reference=[1.]+[0.]*(semantic_model.EMBEDDING_SIZE-1))
    scene = dict(seed=0,layout="tabletop",categories=None)
    scores = []

    def run(query,seed,*,program,**kwargs):
        pair = owl.scores_for_queries(crop.copy(),queries)
        assert not pair.flags.writeable
        scores.append(pair.tobytes())
        return program,dict(success=bool(pair[0]>=pair[1]),reason=None,mode="frozen",frames=[]),0

    monkeypatch.setattr(lift,"_run",run)
    runs = []
    for entries in (0,256):
        owl = owl_model(entries)
        calls.clear()
        scores.clear()
        _,nominal,source = lift.nominal_lift(skill["task"],scene,skill,control_counter=lift.ControlCounter())
        held = lift.revalidate(skill,scene=scene,starts=3)
        path = tmp_path/str(entries)
        lift.save_skill(path,skill)
        runs.append((nominal,source,held,path.read_bytes(),tuple(scores),len(calls)))
    assert runs[0][:-1]==runs[1][:-1]
    assert runs[1][0]["success"] and runs[1][2]["passed"]==3
    assert [run[-1] for run in runs]==[5,1]

    altered = crop.copy()
    altered[0,0,0] = 1
    owl.scores_for_queries(altered,queries)
    owl.scores_for_queries(crop,queries[::-1])
    owl.scores_for_queries(crop,("lion","deer"))
    owl_model(256).scores_for_queries(crop,queries)
    assert len(calls)==5
