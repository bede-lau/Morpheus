from dataclasses import replace
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_competition as competition, semantic_lift as lift
from pipeline.training import semantic_perception as perception, semantic_relief as relief
from pipeline.training.vision_perception import Estimate

from test_semantic_competitor_calibration import models
from test_semantic_cross_skill import vector


def setup(monkeypatch, query="tiger", rival="bear", lead=7., request=.385, rival_owl=.807):
    model,_ = models(monkeypatch,query,.04,{rival:(-.2,-.2,.01)})
    model.score = MethodType(lambda self,crops,q:[.1]*len(crops),model)
    raw_text,raw_images = model.text,model.images
    calls = []

    def images(batch):
        if len(batch)==1:
            calls.append("siglip")
            return model.torch.eye(4)[2:3]
        return raw_images(batch)

    def phrases(labels):
        text = raw_text(labels)
        if calls and calls[-1]=="siglip" and labels==(query,rival):
            text = text.clone()
            text[:,2] = model.torch.tensor([-15.,-15.+lead]).repeat_interleave(
                len(competition.semantic_model.TEMPLATES))
        return text

    model.images,model.text = images,phrases
    image = np.zeros((7,7,3),dtype=np.uint8)
    depth = np.full((7,7),.5,dtype=np.float32)
    camera = dict(width=7,height=7,fx=100.,fy=100.,cx=3.,cy=3.,T_mount_camera=np.eye(4).ravel())
    cloud = perception.point_image(depth,camera)[1:6,1:6].reshape(-1,3)
    candidate = perception.Candidate(Estimate(perception.LABEL,pos_base=(.5,0.,.2)),
                                     image,(image,),image,(cloud,.0))

    class Owl:
        def score(self,crops,phrase):
            return [.04 if phrase==query else .01]*len(crops)

        def scores_for_queries(self,crop,labels):
            calls.append("owl")
            assert labels==(query,rival)
            return [request,rival_owl]

    owl = Owl()
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(candidate,))
    return model,owl,candidate,image,depth,camera,calls


@pytest.mark.parametrize("lead,request_owl,owl,veto",[
    (7.,.385,.807,True),
    (7.,.207,.807,True),
    (1.8,.385,.807,False),
    (3.44,.385,.807,False),
    (3.499,.385,.807,False),
    (3.5,.385,.807,True),
    (3.501,.385,.807,True),
    (4.46,.385,.807,True),
    (7.,.02,.0229,False),
    (7.,.02,.023,True),
    (7.,.01,.0199,False),
    (7.,.01,.02,True),
])
def test_relief_requires_both_models(monkeypatch,lead,request_owl,owl,veto):
    model,detector,_,rgb,depth,camera,calls = setup(monkeypatch,lead=lead,request=request_owl,rival_owl=owl)
    tracker = perception.SemanticTracker(camera,"tiger",model.score,{},detector.score,model.embed,None)
    for _ in range(2):
        tracker.recognize(rgb,depth,0.,camera)
    result = tracker.error.evidence if tracker.error else tracker.selection
    assert result["status"]==("ambiguous" if veto else "selected")
    assert result["relief_rival"]["prompt"]=="bear"
    assert calls==["siglip","owl"]


@pytest.mark.parametrize("scores",["siglip_nan","siglip_missing","owl_nan","owl_missing"])
def test_uncertain_relief_scores_keep_the_rgb_selection(monkeypatch,scores):
    model,owl,candidate,rgb,depth,camera,calls = setup(
        monkeypatch,lead=np.nan if scores=="siglip_nan" else 7.,
        rival_owl=np.nan if scores=="owl_nan" else .807)
    if scores=="siglip_missing":
        text = model.text

        def missing(labels):
            result = text(labels)
            return result[:0] if calls and calls[-1]=="siglip" else result

        model.text = missing
    if scores=="owl_missing":
        owl.scores_for_queries = lambda *_: []
    tracker = perception.SemanticTracker(camera,"tiger",model.score,{},owl.score,model.embed,None)
    tracker.recognize(rgb,depth,0.,camera)
    assert tracker.error is None
    assert tracker.estimates[perception.LABEL] is candidate.estimate
    assert tracker.selection["relief_rival"]["reason"]=="invalid_scores"


@pytest.mark.parametrize("mode",["alias","normals","memory"])
def test_skips_relief_without_valid_nonalias_evidence(monkeypatch,mode):
    query,rival = ("bear","teddy bear") if mode=="alias" else ("tiger","bear")
    model,owl,_,rgb,depth,camera,calls = setup(monkeypatch,query,rival)
    if mode=="normals":
        depth[:,::2] = 0.
    refs = {query:vector(.934),rival:vector(.856)} if mode=="memory" else None
    tracker = perception.SemanticTracker(camera,query,model.score,{},owl.score,model.embed,None,
                                         skill_references=refs)
    tracker.recognize(rgb,depth,0.,camera)
    result = tracker.selection["relief_rival"]
    assert not result["ran"]
    assert result["reason"]==dict(alias="no_rivals",normals="insufficient_normals",memory="verified_memory")[mode]
    assert calls==[]


def test_relief_can_refuse_before_motion_cold_warm_and_held(monkeypatch):
    model,owl,_,_,_,_,_ = setup(monkeypatch)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:owl)
    monkeypatch.setattr(relief,"shade",lambda *_:(np.full((7,7,3),180,dtype=np.uint8),25,1.))
    task = "Pick up the tiger"
    skill = dict(task=task,provenance=lift.PROVENANCE,segments=[["hold","",0.,0.,0.,0.,40]],
                 visual_reference=vector(1.))
    scene = dict(seed=4128,layout="tabletop",categories=None)
    counter = lift.ControlCounter()
    cold = lift.discover(task,**scene,control_counter=counter)
    monkeypatch.setattr(lift,"_skill_references",lambda _:{"bear":vector(1.)})
    scene["skill_library"] = "unused"
    _,warm,_ = lift.nominal_lift(task,scene,skill,control_counter=counter)
    held = lift.revalidate(skill,scene=scene,starts=1,control_counter=counter)
    assert counter.steps==0
    for result in (cold,warm,held["cases"][0]):
        assert result["failure_code"]=="ambiguous"
        assert result["recognition"]["relief_rival"]["prompt"]=="bear"


@pytest.mark.parametrize("path,similarity,runner",[
    ("warm",.831,.105),("held",.858,.068),("unseen",.831,.105),
])
def test_accepted_direct_reference_skips_relief_in_replay(monkeypatch,path,similarity,runner):
    model,owl,candidate,_,_,_,calls = setup(monkeypatch,"avocado","rock")
    other_crop = np.full_like(candidate.crop,255)
    other = replace(candidate,crop=other_crop,context=(other_crop,),foreground=other_crop,
                    estimate=Estimate(perception.LABEL,pos_base=(.6,0.,.2)))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(candidate,other))
    reference = vector(1.)
    model.embed = lambda crops: np.array([vector(runner if crop is other_crop else similarity) for crop in crops])
    model.score = MethodType(lambda self,crops,q:[.0001 if c is other_crop else .1 for c in crops],model)
    owl.score = MethodType(lambda self,crops,q:[.001 if c is other_crop else .04 for c in crops],owl)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:owl)
    task = "Pick up the avocado"
    reached_control = []

    def stop_at_first_command(self, plan, *, camera, **kwargs):
        data,_ = self.reset()
        camera.capture(data,(),0)
        if camera.tracker.error is not None:
            raise camera.tracker.error
        assert camera.tracker.selection is not None
        reached_control.append(True)
        raise lift.Blind("Stopped before physical replay.")

    monkeypatch.setattr(lift.ManipulationBench,"execute",stop_at_first_command)
    scene = dict(seed=4128,layout="tabletop",categories=None)
    skill = dict(task=task,provenance=lift.PROVENANCE,segments=[["hold","",0.,0.,0.,0.,40]],
                 visual_reference=reference,**scene)
    counter = lift.ControlCounter()
    if path=="warm":
        _,result,_ = lift.nominal_lift(task,scene,skill,control_counter=counter)
    else:
        result, = lift.revalidate(skill,scene=scene if path=="held" else None,starts=1,
                                  control_counter=counter,allow_replan=False)["cases"]
    assert reached_control==[True]
    recognition = result["recognition"]
    assert recognition["memory"]["similarity"]==pytest.approx(similarity)
    assert recognition["memory"]["runner_up"]==pytest.approx(runner)
    assert recognition["relief_rival"]["reason"]=="verified_memory"
    assert calls==[]


@pytest.mark.parametrize("mode,expected",[
    ("weak","absent"),("tied","ambiguous"),("rgb","absent"),
    ("library_tie","ambiguous"),("cross_skill","ambiguous"),("library_clear","selected"),
])
def test_direct_memory_does_not_bypass_existing_guards(monkeypatch,mode,expected):
    model,owl,candidate,rgb,depth,camera,calls = setup(monkeypatch,"avocado","rock")
    reference = vector(.799 if mode=="weak" else .831)
    references = {
        "library_tie":{"rock":vector(.825)},
        "cross_skill":{"avocado":reference,"rock":vector(.9)},
        "library_clear":{"rock":vector(.79)},
    }.get(mode)
    if mode=="tied":
        other_crop = np.full_like(candidate.crop,255)
        other = replace(candidate,crop=other_crop,context=(other_crop,),foreground=other_crop,
                        estimate=Estimate(perception.LABEL,pos_base=(.6,0.,.2)))
        monkeypatch.setattr(perception,"discover_candidates",lambda *_:(candidate,other))
        model.score = MethodType(lambda self,crops,q:[.001 if c is other_crop else .1 for c in crops],model)
    if mode=="rgb":
        model.score = MethodType(lambda self,crops,q:[0.]*len(crops),model)
    tracker = perception.SemanticTracker(camera,"avocado",model.score,{},owl.score,model.embed,reference,
                                         skill_references=references)
    tracker.recognize(rgb,depth,0.,camera)
    result = tracker.error.evidence if tracker.error else tracker.selection
    assert result["status"]==expected
    if mode=="library_tie":
        assert result["relief_rival"]["reason"]=="contradiction"
        assert calls==["siglip","owl"]
    else:
        assert calls==[]
        if mode=="cross_skill":
            assert result["cross_skill_memory"]["label"]=="rock"
        if mode=="library_clear":
            assert result["relief_rival"]["reason"]=="verified_memory"
