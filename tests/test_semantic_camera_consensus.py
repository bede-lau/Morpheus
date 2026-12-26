"""Camera-only arbitration must preserve fail-closed decisions and proposal order."""
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from pipeline.training import semantic_perception as perception


def candidate(i):
    # Encode candidate and view IDs only for the test scorers.
    def view(index):
        return np.full((6,6,3),10*i+index,np.uint8)

    points = np.array([[x,y,x+y] for x in range(3) for y in range(3)],float)
    return perception.Candidate(
        perception.Estimate(perception.LABEL,pos_base=(i,0.,0.)),
        view(0),(view(1),view(2)),view(3),(points,0.),
        relief=view(4),surface_rgb=np.full((len(points),3),i+1,np.uint8))


def scorer(rows):
    def score(images,text):
        return [rows[int(image[0,0,0])%10][int(image[0,0,0])//10] for image in images]
    return score


@settings(max_examples=2,deadline=None)
@given(st.permutations((0,1)))
def test_shape_corroboration_is_order_invariant(order):
    items = [candidate(i) for i in order]
    # A depth mask erased the surface texture. Both raw crops and relief agree.
    score = scorer([(.02,1e-10),(.0001,1e-10),(.03,1e-10),(1e-12,1e-12),(.02,1e-10)])
    confirm = scorer([(.0015,.001)]*4+[(.05,.001)])
    estimate,report = perception.choose(items,"object",score,{},confirm=confirm)
    assert estimate.pos_base[0]==0
    assert report["branch"]=="depth-consensus"
    assert report["proposal"]==order.index(0)
    assert report["confirmer"]["confidence"]==pytest.approx(.05)
    # A saved reference or missing depth cannot borrow this fresh-view check.
    with pytest.raises(perception.SelectionError):
        perception.choose(items,"object",score,{},confirm=confirm,reference=(1.,0.))
    with pytest.raises(perception.SelectionError):
        perception.choose([replace(c,relief=None) for c in items],"object",score,{},confirm=confirm)


@pytest.mark.parametrize("order",[(0,1),(1,0)])
@pytest.mark.parametrize("mask",[(.001,.8),(.8,.8),(1.,1.)])
def test_duplicate_with_conflicting_or_tied_foreground_is_not_rescued(order,mask):
    score = scorer([(.8,.001)]*3+[mask,(.001,.8)])
    confirm = scorer([(.2,.001),(.2,.16),(.2,.16),(.001,.6),(.001,.6)])
    with pytest.raises(perception.SelectionError) as refused:
        perception.choose([candidate(i) for i in order],"object",score,{},confirm=confirm)
    assert refused.value.evidence["status"]=="ambiguous"


def test_invalid_confirmation_is_terminal_even_if_next_read_would_succeed():
    calls = []
    def confirm(images,text):
        calls.append(text)
        return [np.nan,0.] if len(calls)==1 else [.99,0.]

    with pytest.raises(perception.SelectionError,match="invalid"):
        perception.choose([candidate(0),candidate(1)],"object",
                          scorer([(.9,.0001)]*5),{},confirm=confirm)
    assert calls==["object"]


def test_weak_depth_detector_cannot_replace_missing_local_support():
    with pytest.raises(perception.SelectionError):
        perception.choose([candidate(0),candidate(1)],"object",
                          scorer([(.02,1e-10)]*4+[(1e-10,1e-10)]),{},
                          confirm=scorer([(.0005,.0001)]*4+[(.012,.001)]))


def test_oblique_views_only_use_observed_colors_and_fail_on_degenerate_cloud():
    item = candidate(0)
    views = tuple(perception._oblique_views(item))
    assert len(views)==2
    assert all(set(np.unique(view))=={1,128} for view in views)
    invalid = replace(item,grasp_cloud=(np.zeros((9,3)),0.))
    with pytest.raises(perception.SelectionError):
        tuple(perception._oblique_views(invalid))


@pytest.mark.parametrize("fault",[None,"modifier","noun","tie","nonfinite","local_rival"])
def test_oblique_projection_requires_both_prompts_and_confirming_camera(fault):
    # An occluded target has weak appearance on both front-facing proposals.
    # The two reprojections are generated from different observed point colors.
    class Model:
        def score(self,images,text):
            local = (1e-9,.005) if fault=="local_rival" else (1e-8,1e-10)
            return scorer([local]+[(1e-8,1e-10)]*4)(images,text)

        def evidence(self,images,text):
            assert text in ("portable device","device")
            contrary = fault==("modifier" if text=="portable device" else "noun")
            logits = np.array([-7.,-9.,-8.,-12.])
            if contrary:
                logits = logits[[1,0,3,2]]
            return logits,np.ones_like(logits)

    def confirm(images,text):
        assert text=="portable device"
        if images[0].shape[0]==6:
            return [1e-6]*len(images)
        if fault=="tie":
            return [.01]*len(images)
        if fault=="nonfinite":
            return [float("nan")]*len(images)
        return [.01 if np.min(image)==1 else .0001 for image in images]

    args = ([candidate(0),candidate(1)],"portable device",Model().score,{})
    if fault:
        with pytest.raises(perception.SelectionError):
            perception.choose(*args,confirm=confirm)
    else:
        selected,report = perception.choose(*args,confirm=confirm)
        assert report["branch"]=="oblique-consensus"
        assert selected.pos_base[0]==0


@pytest.mark.parametrize("masked,peak",[((.8,.8),.6),((.8,.7),.6),((.8,.8),.05)])
def test_dominant_rival_or_masked_tie_blocks_duplicate_recovery(masked,peak):
    score = scorer([(.8,.001)]*3+[masked,(.001,.8)])
    confirm = scorer([(.2,.001),(.5,.01),(.2,.16),(.01,peak),(.001,.6)])
    with pytest.raises(perception.SelectionError) as refused:
        perception.choose([candidate(0),candidate(1)],"object",score,{},confirm=confirm)
    assert refused.value.evidence["ambiguity"]=="duplicate_targets"
