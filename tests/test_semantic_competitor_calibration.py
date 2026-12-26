from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pipeline.training import kitchen_manipulation_physics as physics
from pipeline.training import semantic_competition, semantic_lift, semantic_model, semantic_owl, semantic_perception
from pipeline.training.vision_perception import Estimate


CASES = [
    ("lion", .1105, {"bear": (1.866, 1.853, .3221), "tiger": (.387, .093, .797)}, {"bear": "agreement"}),
    ("bear", .0427, {"dog": (4.54, 4.24, .067), "lion": (2.63, 3.62, .034)}, {"dog": "agreement", "lion": "conflict"}),
    ("tiger", .1, {"lion": (2.14, 2.50, .08)}, {"lion": "conflict"}),
    ("tiger", .1, {"lion": (2.32, 2.13, .08)}, {"lion": "conflict"}),
    ("bear", .04, {"tiger": (1.41, .89, .744), "lion": (.25, .47, .085)}, {}),
    ("lion", .04, {"dog": (1.91, .62, .067)}, {}),
    ("water bottle", .00233, {"hat": (1.50, 1.41, .00562)}, {}),
    ("tape roll", .00020, {"lid": (.56, .13, .00114)}, {}),
    ("mug", .04179, {"cup": (.23, .29, .1822)}, {}),
    ("tiger", .1, {"lion": (3., -1., .4), "bear": (-1., 3., .2)}, {}),
]


def models(monkeypatch, query, owl, rivals, target=None, aliases=()):
    values = {query: (0., 0., owl), **rivals}
    if target:
        values[target] = values[query]
    monkeypatch.setattr(semantic_competition, "ALTERNATIVES", tuple(rivals))
    model = object.__new__(semantic_model.Siglip)
    model.torch = torch
    model.model = SimpleNamespace(logit_scale=torch.tensor(0.), logit_bias=torch.tensor(0.))
    model.images = lambda _: 20. * torch.eye(4)[:2]

    def text(words):
        vectors = torch.tensor(
            [(values[word][0] / 20., values[word][1] / 20.,
              float(word in (query, target, *aliases)), float(word not in (query, target, *aliases)))
             for word in words for _ in semantic_model.TEMPLATES])
        return torch.nn.functional.normalize(vectors, dim=-1)

    model.text = text
    model.score = semantic_model.Siglip.score.__get__(model)
    model.evidence = lambda crops, _: (np.full(len(crops), -9.), np.zeros(len(crops)))
    model.fits_phrase = lambda _: True
    model.embed = lambda crops: np.repeat(np.eye(semantic_model.EMBEDDING_SIZE)[:1], len(crops), axis=0)
    return model, lambda crops, q: [values[q][2]] * len(crops)


@pytest.mark.parametrize("query,owl,rivals,expected", CASES)
def test_two_view_veto_and_retention(monkeypatch, query, owl, rivals, expected):
    target = semantic_perception.parts(query)[0]
    model, confirm = models(monkeypatch, query, owl, rivals, target)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    report = semantic_competition.compare(image, image, query, target, model, confirm, diagnostics=True)
    assert {c["prompt"]: c["reason"] for c in report["matches"]} == expected
    assert bool(report["veto"]) == bool(expected)


@pytest.mark.parametrize("query,target,alternative", [
    ("cup", "cup", "mug"),
    ("water bottle", "bottle", "bottle"),
    ("bottle", "bottle", "water bottle"),
])
def test_compatible_labels_do_not_veto(monkeypatch, query, target, alternative):
    model, confirm = models(monkeypatch, query, .02, {alternative: (3., 3., .3)},
                            target if target != alternative else None, aliases=(alternative,))
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    report = semantic_competition.compare(image, image, query, target, model, confirm, diagnostics=True)
    assert report["veto"] is None
    if target != alternative:
        assert report["alternatives"][0]["compatible"]


@pytest.mark.parametrize("query,owl,rivals,expected", CASES[:4])
@pytest.mark.parametrize("warm", [False, True])
def test_ambiguity_stops_actuation(monkeypatch, warm, query, owl, rivals, expected):
    model, confirm = models(monkeypatch, query, owl, rivals)
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    candidate = semantic_perception.Candidate(Estimate(semantic_perception.LABEL, pos_base=(.5, 0., .2)),
                                               image, (image,), image)
    monkeypatch.setattr(semantic_model, "load", lambda: model)
    monkeypatch.setattr(semantic_owl, "load", lambda: SimpleNamespace(score=confirm, fits_phrase=lambda _: True))
    monkeypatch.setattr(semantic_perception, "discover_candidates", lambda *_: (candidate,))
    monkeypatch.setattr(physics.mj, "mj_step", lambda *_: pytest.fail("Ambiguous target moved"))
    task = "Pick up the " + query
    skill = dict(provenance=semantic_lift.PROVENANCE, task=task, layout="tabletop", seed=0,
                 categories=None, segments=[("move", "unfamiliar", 0., 0., .1, 0., 40)],
                 visual_reference=model.embed([image])[0].tolist())
    result = semantic_lift.evaluate(skill) if warm else semantic_lift.discover(task)
    assert result["commanded_control_steps"] == 0
    assert result["failure_code"] == "ambiguous"
    assert result["recognition"]["branch"].startswith("competitor-veto-after-")
