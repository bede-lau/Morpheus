from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_lift, semantic_model, semantic_owl, semantic_perception as perception
from pipeline.training.vision_perception import Estimate
from test_semantic_competitor_calibration import models


PRIMARY = 1./(1.+np.exp(8.5))
WIDE = semantic_owl.STRONG_SCORE


@pytest.mark.parametrize("primary,wide,margin,bear,refuse",[
    (PRIMARY*.9,np.nextafter(WIDE,0.),-.70,.038,True),
    (PRIMARY,.01444,-.70,.038,False),
    (PRIMARY*.9,WIDE,-.70,.038,False),
    (PRIMARY*.9,np.nextafter(WIDE,1.),-.70,.038,False),
    (PRIMARY*.9,.01444,np.nextafter(0.,-1.),.038,True),
    (PRIMARY*.9,.01444,0.,.038,False),
    (PRIMARY*.9,.01444,np.nextafter(0.,1.),.038,False),
    (9.433776205124072e-5,.01444,.61,.038,False),
    (PRIMARY*.9,.01444,-.70,.01999,False),
    (PRIMARY*.9,.019,-.70,.021,False),
])
def test_joint_gate_uses_strict_boundaries(monkeypatch,primary,wide,margin,bear,refuse):
    image = np.zeros((4,4,3),dtype=np.uint8)
    intermediate = np.zeros((6,6,3),dtype=np.uint8)
    wide_crop = np.zeros((8,8,3),dtype=np.uint8)
    candidate = perception.Candidate(Estimate(perception.LABEL),image,(intermediate,wide_crop),image)
    model,_ = models(monkeypatch,"target",.02,{"bear":(-.34,-.33,.02)})
    score = lambda crops,query: [primary]*len(crops)
    rival_calls = []
    def confirm(crops,query):
        if query=="bear":
            assert len(crops)==1 and crops[0] is wide_crop
            rival_calls.append(query)
            return [bear]
        return [wide]*len(crops)
    def evidence(crops,query):
        assert len(crops)==1 and crops[0] is intermediate
        assert primary<PRIMARY and wide<WIDE
        return [np.log(2.48e-4/(1.-2.48e-4))],[margin]

    assert perception.JOINT_WEAK_PRIMARY==pytest.approx(PRIMARY,rel=1e-15)
    def select():
        return perception.select_visible((candidate,),"target",score,{},confirm=confirm,
                                         primary_evidence=evidence,competition=model)

    if refuse:
        with pytest.raises(perception.SelectionError,match="rival corroborates") as exc:
            select()
        report = exc.value.evidence
    else:
        _,report = select()
    assert report["wide_owl_confidence"]==wide
    assert bool(rival_calls)==(primary<PRIMARY and wide<WIDE and margin<0.)


def test_wide_shortlist_uses_both_views_and_excludes_compatible_rivals(monkeypatch):
    competition = perception.semantic_competition
    rivals = {f"object {i}":(-i*.07,-i*.07,0.) for i in range(1,5)}
    rivals.update(bear=(-.33,-.34,0.), cup=(-.39,-.40,0.),
                  dog=(.5,-.5,0.), lioness=(0.,0.,0.))
    model,confirm = models(monkeypatch,"lion",.01444,rivals,aliases=("lioness",))
    crop = np.zeros((4,4,3),dtype=np.uint8)
    shortlist = competition.compare(crop,crop,"lion","lion",model,confirm,shortlist=True)["wide_rivals"]
    assert shortlist==[*rivals][:6]
    assert shortlist[4]=="bear"

    class Detector:
        def score(self,*args):
            pytest.fail("Expected a single OWL query batch")

        def scores_for_queries(self,image,queries):
            assert image is crop and queries==("lion",*shortlist)
            return [.038 if q==self.winner else .01444 for q in queries]

    detector = Detector()
    detector.winner = "dog"
    assert competition.corroborate_wide(crop,"lion",(*shortlist,"dog"),detector.score,
                                        masked_request=.01444) is None
    detector.winner = "bear"
    assert competition.corroborate_wide(crop,"lion",shortlist,detector.score,
                                        masked_request=.01444)["prompt"]=="bear"


@pytest.mark.parametrize("wide,masked,rival,refuse",[
    (.00349,.04996,.026,False),
    (.01444,.02323,.2256,True),
    (.00349,.04996,np.nextafter(.04996+semantic_owl.STRONG_MARGIN,0.),False),
    (.00349,.04996,.04996+semantic_owl.STRONG_MARGIN,True),
    (.019,.00349,.021,False),
])
def test_wide_rival_must_beat_strongest_request_view(monkeypatch,wide,masked,rival,refuse):
    tight,foreground,intermediate,wide_crop = (
        np.full((4,4,3),i,dtype=np.uint8) for i in range(4))
    candidate = perception.Candidate(Estimate(perception.LABEL),tight,(intermediate,wide_crop),foreground)
    model,_ = models(monkeypatch,"target",masked,{"rival":(-.34,-.33,0.)})
    masked_calls = []

    def confirm(crops,query):
        crop, = crops
        if crop is foreground:
            assert query=="target"
            masked_calls.append(query)
            return [masked]
        assert crop is wide_crop
        return [wide if query=="target" else rival]

    def select():
        return perception.select_visible(
            (candidate,),"target",lambda crops,q:[PRIMARY*.9]*len(crops),{},confirm=confirm,
            primary_evidence=lambda crops,q: ([-9.],[-.70]),competition=model)

    if refuse:
        with pytest.raises(perception.SelectionError,match="rival corroborates") as exc:
            select()
        assert exc.value.evidence["wide_rival"]["requested"]==max(wide,masked)
    else:
        _,report = select()
        assert "wide_rival" not in report
    assert masked_calls==["target"]


@pytest.mark.parametrize("warm",[False,True])
def test_archived_weak_match_cannot_move_cold_or_on_revalidation(monkeypatch,warm):
    tight,wide,masked = (np.full((4,4,3),i,dtype=np.uint8) for i in range(3))
    intermediate = np.full((6,6,3),4,dtype=np.uint8)
    rival = np.full_like(tight,3)
    first = perception.Candidate(Estimate(perception.LABEL,pos_base=(.5,0.,.2)),
                                 tight,(intermediate,wide),masked)
    second = perception.Candidate(Estimate(perception.LABEL,pos_base=(.7,0.,.2)),rival)
    monkeypatch.setattr(perception,"discover_candidates",lambda *_:(first,second))
    monkeypatch.setattr(physics.mj,"mj_step",lambda *_:pytest.fail("A jointly weak match moved"))
    model,_ = models(monkeypatch,"lion",.0232,{"bear":(-.34,-.33,.02)})
    model.score = MethodType(
        lambda self,crops,query: [
            5.04e-5 if c is intermediate else 1.e-7 if c is rival else 7.872e-5 for c in crops],model)
    ref = np.eye(2,semantic_model.EMBEDDING_SIZE)
    model.embed = lambda crops: np.asarray([ref[int(c is rival)] for c in crops])
    def evidence(crops,query):
        assert len(crops)==1 and crops[0] is intermediate
        return [np.log(5.04e-5/(1.-5.04e-5))+.70],[-.70]

    model.evidence = evidence
    monkeypatch.setattr(semantic_model,"load",lambda:model)
    def confirm(crops,query):
        if query=="bear":
            assert len(crops)==1 and crops[0] is wide
            return [.038]
        return [.0232 if c is masked else .00254 if c is rival else .01444 for c in crops]
    monkeypatch.setattr(semantic_owl,"load",lambda:SimpleNamespace(score=confirm))
    task = "Pick up the lion"
    if warm:
        skill = dict(provenance=semantic_lift.PROVENANCE,task=task,layout="tabletop",seed=0,
                     segments=[("move","unfamiliar",0.,0.,.1,0.,40)],
                     visual_reference=ref[0].tolist())
        replay = semantic_lift.revalidate(skill,starts=1)
        assert replay["no_motion"]
        result, = replay["cases"]
    else:
        result = semantic_lift.discover(task)
        assert not result["frames"] and not result["segments"]
    assert result["commanded_control_steps"]==0
    assert result["failure_code"]=="absent"
    recognition = result["recognition"]
    assert recognition["branch"]=="joint-weak-veto-after-"+("memory-wide" if warm else "wide")
    assert recognition["confidence"]==pytest.approx(7.872e-5)
    assert recognition["wide_owl_confidence"]==.01444
    assert recognition["confirmer"]["margin"]==pytest.approx(.0119)
    assert recognition["competition"]["target"]["owl"]==.0232
    assert recognition["intermediate_margin"]==-.70
    assert recognition["wide_rival"]["prompt"]=="bear"
    assert recognition["wide_rival"]["margin"]==pytest.approx(.038-.0232)
