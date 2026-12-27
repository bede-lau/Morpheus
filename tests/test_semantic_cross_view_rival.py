from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from pipeline.training import semantic_competition as competition, semantic_lift as lift
from pipeline.training import semantic_perception as perception
from pipeline.training.vision_perception import Estimate

from test_semantic_competitor_calibration import models


@pytest.mark.parametrize("masked,wide,tight,veto",[
    (.13,.16,2.42,True),
    (.019,.16,2.42,False),
    (.13,.019,2.42,False),
    (.13,.022,2.42,False),
    (.13,.16,0.,False),
    (.13,.16,1.749,False),
    (.13,.16,1.75,True),
])
def test_independent_views_and_tight_model_must_all_win(monkeypatch,masked,wide,tight,veto):
    image,foreground,context = [np.full((n,n,3),n,dtype=np.uint8) for n in (4,5,6)]
    model,_ = models(monkeypatch,"bowl",.02,{"mug":(tight,-.1,masked)})
    text = model.text

    def exact_text(phrases):
        vectors = text(phrases)
        vectors[:,0] = model.torch.tensor([tight if p=="mug" else 0. for p in phrases]).repeat_interleave(
            len(competition.semantic_model.TEMPLATES))
        return vectors

    model.text = exact_text
    model.images = lambda _: model.torch.eye(4)[:2]
    candidate = perception.Candidate(Estimate(perception.LABEL),image,(context,),foreground)

    def confirm(crops,q):
        return [.02 if q=="bowl" else wide if crop is context else masked for crop in crops]

    args = ((candidate,),"bowl",lambda crops,q:[.1]*len(crops),{})
    if veto:
        with pytest.raises(perception.SelectionError) as rejected:
            perception.select_visible(*args,confirm=confirm,competition=model)
        assert rejected.value.evidence["status"]=="ambiguous"
        assert rejected.value.evidence["cross_view_rival"]["prompt"]=="mug"
    else:
        selected,_ = perception.select_visible(*args,confirm=confirm,competition=model)
        assert selected is candidate.estimate


@pytest.mark.parametrize("tight",[.25,1.27])
def test_bear_selected_despite_strong_tiger_owl_in_both_views(monkeypatch,tight):
    model,confirm = models(monkeypatch,"bear",.02,{"tiger":(tight,-.1,.18)})
    image,foreground,context = [np.full((n,n,3),n,dtype=np.uint8) for n in (4,5,6)]
    candidate = perception.Candidate(Estimate(perception.LABEL),image,(context,),foreground)

    selected,_ = perception.select_visible((candidate,),"bear",lambda crops,q:[.1]*len(crops),{},
                                           confirm=confirm,competition=model)

    assert selected is candidate.estimate


@pytest.mark.parametrize("query,rival,aliases",[
    ("cup","mug",("mug",)),("bear","teddy bear",()),("teddy bear","bear",()),
])
def test_new_rule_excludes_compatible_and_shared_head_aliases(monkeypatch,query,rival,aliases):
    target = perception.parts(query)[0]
    model,confirm = models(monkeypatch,query,.02,{rival:(2.42,-.1,.5)},target,aliases)
    image = np.zeros((4,4,3),dtype=np.uint8)
    report = competition.compare(image,image,query,target,model,confirm,cross_view=True)
    assert report["cross_view_rivals"]==[]
    assert report["veto"] is None


def test_batch_limit_and_reuse():
    class Detector:
        def score(self,*args):
            pytest.fail("Used scalar scoring")

        def scores_for_queries(self,crop,phrases):
            calls.append((crop,phrases))
            return [.15]*len(phrases)

    calls = []
    rivals = [(str(i),.5) for i in range(10)]
    result = competition.corroborate_views("wide","masked",rivals,Detector().score,
        wide_request=.02,masked_request=.02,masked_scores={"0":.16})
    assert result["prompt"]=="0"
    assert calls==[("masked",("1","2","3","4","5")),("wide",("0","1","2","3","4","5"))]


def test_cold_saved_and_held_stop_before_commands(monkeypatch):
    model,confirm = models(monkeypatch,"bowl",.02,{"mug":(2.42,-.1,.18)})
    model.score = MethodType(lambda self,crops,q:[.1]*len(crops),model)
    image = np.zeros((3,3,3),dtype=np.uint8)
    candidate = perception.Candidate(Estimate(perception.LABEL,pos_base=(.5,0.,.2)),image,(image,),image)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:SimpleNamespace(score=confirm))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(candidate,))
    task = "Pick up the bowl"
    skill = dict(task=task,provenance=lift.PROVENANCE,segments=[["hold","",0.,0.,0.,0.,40]],
                 visual_reference=model.embed([image])[0].tolist())
    scene = dict(seed=18,layout="tabletop",categories=None)
    counter=lift.ControlCounter()
    cold=lift.discover(task,**scene,control_counter=counter)
    _,warm,_=lift.nominal_lift(task,scene,skill,control_counter=counter)
    held=lift.revalidate(skill,scene=scene,starts=1,control_counter=counter)
    assert counter.steps==0
    for row in (cold,warm,held["cases"][0]):
        assert row["failure_code"]=="ambiguous"
        assert row["recognition"]["cross_view_rival"]["prompt"]=="mug"


def cumulative_fixture(monkeypatch, query, rival, tight, masked, masked_owl=.430, wide_owl=.381,
                       *, masked_request=.019):
    model,_ = models(monkeypatch,query,masked_request,{rival:(tight,masked,masked_owl)})
    text = model.text

    def exact_text(phrases):
        vectors = text(phrases)
        vectors[:,:2] = model.torch.tensor([
            (tight,masked) if phrase==rival else (0.,0.) for phrase in phrases
        ]).repeat_interleave(len(competition.semantic_model.TEMPLATES),dim=0)
        return vectors

    model.text = exact_text
    model.images = lambda _: model.torch.eye(4)[:2]
    model.score = MethodType(lambda self,crops,q:[.1]*len(crops),model)
    image,foreground,context = [np.full((n,n,3),n,dtype=np.uint8) for n in (4,5,6)]
    candidate = perception.Candidate(Estimate(perception.LABEL,pos_base=(.5,0.,.2)),
                                     image,(context,),foreground)

    def confirm(crops, phrase):
        return [(wide_owl if crop is context else masked_owl) if phrase==rival
                else (.051 if crop is context else masked_request) for crop in crops]

    return candidate,model,confirm


@pytest.mark.parametrize("query,rival,tight,masked,masked_owl,wide_owl,veto",[
    ("bowl","mug",1.,.749,.430,.381,False),
    ("bowl","mug",1.,.75,.430,.381,True),
    ("bowl","mug",-.25,2.25,.430,.381,False),
    ("bowl","mug",0.,2.25,.430,.381,False),
    ("bowl","mug",1.374,-1.261,.430,.381,False),
    ("bowl","mug",1.374,1.261,.021,.381,False),
    ("bowl","mug",1.374,1.261,.430,.053,False),
    ("bear","tiger",.25,.30,.430,.381,False),
    ("bear","tiger",1.27,.30,.430,.381,False),
])
def test_cumulative_margin_requires_both_positive_and_both_owl_views(
        monkeypatch,query,rival,tight,masked,masked_owl,wide_owl,veto):
    candidate,model,confirm = cumulative_fixture(
        monkeypatch,query,rival,tight,masked,masked_owl,wide_owl)

    def select():
        return perception.select_visible((candidate,),query,model.score,{},confirm=confirm,competition=model)

    if veto:
        with pytest.raises(perception.SelectionError) as rejected:
            select()
        assert rejected.value.evidence["status"]=="ambiguous"
        assert rejected.value.evidence["cross_view_rival"]["prompt"]==rival
    else:
        selected,_ = select()
        assert selected is candidate.estimate


def test_grayscale_bowl_mug_scores_stop_before_commands(monkeypatch):
    candidate,model,confirm = cumulative_fixture(monkeypatch,"bowl","mug",1.374,1.261,
                                                 masked_request=.01859)
    monkeypatch.setattr(lift.semantic_model,"load",lambda:model)
    monkeypatch.setattr(lift.semantic_owl,"load",lambda:SimpleNamespace(score=confirm))
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(candidate,))

    run = lift.discover("Pick up the bowl",seed=18)

    assert run["commanded_control_steps"]==0
    assert run["failure_code"]=="ambiguous"
    rival = run["recognition"]["cross_view_rival"]
    assert rival["prompt"]=="mug"
    assert rival["tight_siglip_margin"]==pytest.approx(1.374)
    assert rival["masked_owl"]==.430 and rival["masked_request"]==.01859
    assert rival["wide_owl"]==.381 and rival["wide_request"]==.051


@pytest.mark.parametrize("query,rival,tight,masked,masked_request,veto",[
    ("bowl","mug",1.374,1.261,np.nextafter(competition.semantic_owl.STRONG_SCORE,0.),True),
    ("bowl","mug",1.374,1.261,competition.semantic_owl.STRONG_SCORE,False),
    ("bear","tiger",1.27,1.0,.128,False),
    ("bowl","mug",2.42,-.1,.128,True),
])
def test_only_cumulative_veto_requires_weak_masked_request(
        monkeypatch,query,rival,tight,masked,masked_request,veto):
    candidate,model,confirm = cumulative_fixture(
        monkeypatch,query,rival,tight,masked,masked_request=masked_request)

    def select():
        return perception.select_visible((candidate,),query,model.score,{},confirm=confirm,competition=model)

    if veto:
        with pytest.raises(perception.SelectionError) as rejected:
            select()
        assert rejected.value.evidence["status"]=="ambiguous"
        assert rejected.value.evidence["cross_view_rival"]["prompt"]==rival
    else:
        selected,_ = select()
        assert selected is candidate.estimate
