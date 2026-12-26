from types import SimpleNamespace

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_lift as lift, semantic_perception as perception


@pytest.mark.parametrize("saved",[False,True])
@pytest.mark.parametrize("case",["duplicate","conflict","absent","unique"])
@settings(max_examples=8,deadline=None)
@given(order=st.permutations((0,1,2)),labels=st.permutations(("alpha","beta","gamma")),
       duplicate_primary_rival=st.sampled_from((.002,.79,.80)))
def test_initial_camera_target_uniqueness(saved,case,order,labels,duplicate_primary_rival):
    primary = (0.,0.,0.) if case=="absent" else (
        .80,duplicate_primary_rival if case=="duplicate" else .002,1e-9)
    wide = dict(duplicate=(.204,.159,0.),conflict=(.134,.291,0.),
                absent=(0.,0.,0.),unique=(.204,.001,0.))[case]
    nominal = tuple(perception.Candidate(
        perception.Estimate(perception.LABEL,pos_base=(.48+.10*i,0.,-.12),state="tracked"),
        np.full((6,6,3),i,np.uint8),(np.full((9,9,3),i,np.uint8),)) for i in range(3))
    proposals = tuple(nominal[i] for i in order)
    siglip = SimpleNamespace(score=lambda crops,q:[primary[c[0,0,0]] for c in crops],
                             embed=lambda crops:np.eye(3)[[c[0,0,0] for c in crops]])
    owl = SimpleNamespace(score=lambda crops,q:[wide[c[0,0,0]] for c in crops])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lift.semantic_model,"load",lambda:siglip)
        patch.setattr(lift.semantic_owl,"load",lambda:owl)
        scene = lift.semantic_scene.scene
        patch.setattr(lift.semantic_scene,"scene",lambda *a,**k:[
            dict(item,category=label) for item,label in zip(scene(*a,**k),labels)])
        patch.setattr(perception,"discover_candidates",lambda *args:proposals)
        if case!="unique":
            def no_step(*args):
                pytest.fail("Physics stepped before the ambiguity or absence refusal")
            patch.setattr(physics.mj,"mj_step",no_step)
        counter = lift.ControlCounter()
        program = [("move",perception.LABEL,0.,0.,.06,0.,40)] if saved else None
        plan,result,_ = lift._run("object",0,program=program,allow_replan=False,record=False,
                                  reference=[1.,0.,0.] if saved else None,
                                  recognition_only=case=="unique",on_control_step=counter.issued)
        if case=="unique":
            assert result["recognition"]["status"]=="selected"
            assert proposals[result["recognition"]["proposal"]] is nominal[0]
            assert result["recognition"]["branch"]==("memory-wide" if saved else "wide")
        else:
            expected = "absent" if case=="absent" else "ambiguous"
            assert result["failure_code"]==expected
            assert result["recognition"]["status"]==expected
            if case in ("duplicate","conflict"):
                assert result["recognition"]["ambiguity"]==(
                    "model_conflict" if case=="conflict" else "duplicate_targets")
        assert counter.steps==0
