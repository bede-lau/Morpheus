"""Weak class conflicts on replays need affirmative current camera evidence."""
import numpy as np
import pytest

from pipeline.training import semantic_perception as p
from pipeline.training.vision_perception import Estimate


@pytest.mark.parametrize("change", [
    "none", "unverified", "ordinary", "wide", "masked", "tie", "invalid",
    "missing_depth", "depth_siglip", "depth_owl", "strong_rgb", "weak_request",
])
def test_verified_conflict_requires_two_rgb_and_two_depth_votes(monkeypatch, change):
    tight,masked,middle,wide = [np.full((n,n,3),n,np.uint8) for n in (4,5,6,7)]
    candidate = p.Candidate(Estimate(p.LABEL),tight,(middle,wide),masked)
    name = "memory-wide" if change=="ordinary" else "memory-evidence-consensus"
    initial = dict(branch=name,status="selected",confidence=.004,wide_owl_confidence=.05)
    monkeypatch.setattr(p,"choose",lambda *a,**kw:(candidate.estimate,initial))
    conflict = dict(prompt="vessel",siglip_margin=[1.,1.,1.])
    if change=="strong_rgb":
        conflict["siglip_margin"][0] = p.semantic_competition.agreement_gap()
    result = dict(target={"owl":.018 if change=="weak_request" else .04},
                  rgb_conflict=conflict,cross_view_rivals=[],veto=None)
    monkeypatch.setattr(p.semantic_competition,"compare",lambda *a,**kw:result)
    depth_report = dict(reason="not_corroborated",request_siglip=-8.,siglip=-8.5,
                        request_owl=.002,owl=.0005)
    if change=="missing_depth":
        depth_report = dict(reason="insufficient_normals")
    if change=="depth_owl":
        depth_report["owl"] = .001
    if change=="depth_siglip":
        depth_report["siglip"] = -7.
    monkeypatch.setattr(p.semantic_relief,"corroborate",lambda *args:depth_report)

    def confirm(crops,phrase):
        assert crops[0] is masked and crops[1] is wide and phrase=="vessel"
        return {"masked":[.03,.002],"wide":[.002,.03],"invalid":[np.nan,.002],
                "tie":[.02,.025]}.get(change,[.002,.001])

    def select():
        return p.select_visible((candidate,),"pitcher",None,{},confirm=confirm,competition=object(),
                                reference=[1.],verified_reference=change!="unverified",
                                depth_context=(np.ones((8,8)),{}))

    if change=="none":
        chosen,evidence = select()
        assert chosen is candidate.estimate
        assert evidence["replay_rival_check"]["rival"]==[.002,.001]
    else:
        with pytest.raises(p.SelectionError) as rejected:
            select()
        assert rejected.value.evidence["status"]=="ambiguous"
