import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pipeline.training import semantic_perception as p


@pytest.mark.parametrize("variant", ["duplicate", "decisive", "different", "unsupported", "missing"])
@settings(max_examples=8)
@given(order=st.permutations((0,1,2)), query=st.sampled_from(("alpha","beta")))
def test_unique_target_requires_distinct_grounded_evidence(variant,order,query):
    def crop(i,view):
        return np.full((5+view,5+view,3),i,np.uint8)

    props = tuple(p.Candidate(p.Estimate(p.LABEL,pos_base=(i,0.,0.)),crop(i,0),(crop(i,1),),
                              None if variant=="missing" and i==1 else crop(i,2)) for i in order)

    def score(crops,_query):
        rival_tight = .00001 if variant=="decisive" else .002
        return [{0:(.005,.90,.90),1:(rival_tight,.002,.00001),2:(0.,0.,0.)}
                [int(c[0,0,0])][len(c)-5] for c in crops]

    def confirm(crops,_query):
        return [{0:(.1,.1,.1),1:(.006,.006,0. if variant=="unsupported" else .006),2:(0.,0.,0.)}
                [int(c[0,0,0])][len(c)-5] for c in crops]

    def embed(crops):
        return [np.eye(3)[int(c[0,0,0]) if variant=="different" else max(0,int(c[0,0,0])-1)]
                for c in crops]

    if variant=="duplicate":
        with pytest.raises(p.SelectionError) as exc:
            p.choose(props,query,score,{},confirm=confirm,embed=embed)
        assert exc.value.evidence["status"]=="ambiguous"
        assert exc.value.evidence["ambiguity"]=="duplicate_targets"
    else:
        estimate,_ = p.choose(props,query,score,{},confirm=confirm,embed=embed)
        assert estimate.pos_base==(0,0.,0.)
