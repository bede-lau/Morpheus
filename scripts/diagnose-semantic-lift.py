"""Inspect initial camera recognition without executing a lift."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.training import semantic_competition, semantic_lift, semantic_model, semantic_owl
from pipeline.training import semantic_perception
from pipeline.training.semantic_request import head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--pose-seed", type=int, help="Held-start seed; keep --seed as the nominal scene seed")
    parser.add_argument("--layout", choices=semantic_lift.LAYOUTS)
    parser.add_argument("--props", nargs="+")
    parser.add_argument("--skill", type=Path, help="Saved skill object for a warm recognition check")
    args = parser.parse_args()
    skill = json.loads(args.skill.read_text()) if args.skill else None
    task = skill["task"] if skill else args.task
    if task is None or (args.task is not None and skill is not None):
        parser.error("Provide a task or --skill, not both")
    query = semantic_lift.parse(task)
    if query is None:
        parser.error("Expected a supported lift request")
    discover = semantic_perception.discover_candidates
    initial = []

    def capture(*params):
        candidates = discover(*params)
        if not initial:
            initial.append(candidates)
        return candidates

    scene = dict(seed=args.seed if args.seed is not None else (skill or {}).get("seed", 0),
                 layout=args.layout or (skill or {}).get("layout", "tabletop"),
                 categories=args.props if args.props is not None else (skill or {}).get("categories"))
    with patch.object(semantic_perception, "discover_candidates", capture):
        if skill is None:
            result = semantic_lift.discover(task, **scene, pose_seed=args.pose_seed, recognition_only=True)
        else:
            result = semantic_lift.evaluate_current(
                skill, **scene, pose_seed=args.pose_seed, recognition_only=True)
    model, owl = semantic_model.load(), semantic_owl.load()
    rows = []
    for index, candidate in enumerate(initial[0] if initial else ()):
        views = {"tight": candidate.crop}
        if candidate.context:
            views["wide"] = candidate.context[-1]
        if len(candidate.context) > 1:
            views["intermediate"] = candidate.context[-2]
        if candidate.foreground is not None:
            views["masked"] = candidate.foreground
        crops = list(views.values())
        logits, margins = model.evidence(crops, query)
        row = dict(index=index, scores={name: dict(siglip=float(score), owl=float(other),
                                                  siglip_logit=float(logit), siglip_margin=float(margin))
                   for name, score, other, logit, margin in zip(
                       views, model.score(crops, query), owl.score(crops, query), logits, margins)})
        if candidate.foreground is not None:
            row["competition"] = semantic_competition.compare(candidate.crop, candidate.foreground,
                query, head(query), model, owl.score, diagnostics=True)
        if skill is not None:
            vector = model.embed([candidate.crop])[0]
            row["memory"] = float(vector @ np.asarray(skill["visual_reference"]) / np.linalg.norm(vector))
        rows.append(row)
    if result["commanded_control_steps"] != 0:
        raise RuntimeError("Recognition diagnostic unexpectedly issued controls")
    recognition = result.get("recognition") or {}
    selected = recognition.get("status") == "selected"
    if skill is not None and rows:
        memory = sorted((r["memory"] for r in rows), reverse=True)
        memory_rank = dict(similarity=memory[0], runner_up=memory[1] if len(memory) > 1 else 0.)
    else:
        memory_rank = None
    print(json.dumps(dict(task=task, **scene, pose_seed=args.pose_seed, recognition=recognition,
                          memory=memory_rank, reason=None if selected else result.get("reason"),
                          failure_code=None if selected else result.get("failure_code"), commanded_control_steps=0,
                          proposals=rows), indent=2))


if __name__ == "__main__":
    main()
