"""Regressions for conflicting context, masked RGB and depth-only evidence."""
import numpy as np
import pytest

from pipeline.training import semantic_competition as competition, semantic_perception as perception
from pipeline.training.vision_perception import Estimate
from test_semantic_competitor_calibration import models


@pytest.mark.parametrize("target,lead,other,keep", [
    (.8, -5., .002, False),  # Both local views and OWL contradict this label.
    (.8, -2., .002, True),   # Weak primary separation.
    (.8, -5., .03, True),    # The detector supports the competing label.
    (.2, -5., .002, True),   # Weak primary detection.
])
def test_keep_depth_check_unless_rgb_strongly_excludes_rival(monkeypatch,target,lead,other,keep):
    model,confirm = models(monkeypatch,"mug",target,{"pitcher":(lead,lead,other)})
    tight,masked = [np.full((n,n,3),n,np.uint8) for n in (6,7)]
    result = competition.compare(tight,masked,"mug","mug",model,confirm,cross_view=True)
    assert ("pitcher" in result["relief_rivals"]) == keep


@pytest.mark.parametrize("middle_score,masked_owl,shared,refuse", [
    (.20, .04, False, True),
    (.05, .04, False, False),
    (.20, .01, False, False),
    (.20, .04, True, False),
    (np.nan, .04, False, "invalid"),
    (1.01, .04, False, "invalid"),
    (.20, np.inf, False, "invalid"),
    (.20, -.1, False, "invalid"),
])
def test_detected_rival_requires_third_distinct_scale(monkeypatch,middle_score,masked_owl,shared,refuse):
    model,confirm = models(monkeypatch,"goblet",.15,{"bowl":(1.,1.2,masked_owl)})
    images = model.images
    model.images = lambda batch: images(batch) if len(batch)>1 else model.torch.eye(4)[2:3]
    tight,masked,middle,wide = [np.full((n,n,3),n,np.uint8) for n in (4,5,6,7)]
    if shared:
        middle = tight.copy()
    candidate = perception.Candidate(Estimate(perception.LABEL),tight,(middle,wide),masked)

    def score(crops,query):
        return [middle_score if query=="bowl" and c is middle else .1 for c in crops]

    def select():
        return perception.select_visible((candidate,),"goblet",score,{},confirm=confirm,competition=model)

    if refuse=="invalid":
        with pytest.raises(perception.SelectionError,match="Invalid") as rejected:
            select()
        assert rejected.value.evidence["status"]=="ambiguous"
    elif refuse:
        with pytest.raises(perception.SelectionError) as rejected:
            select()
        assert rejected.value.evidence["status"]=="absent"
        assert rejected.value.evidence["competition"]["pooled_rival"]["prompt"]=="bowl"
    else:
        assert select()[0] is candidate.estimate
