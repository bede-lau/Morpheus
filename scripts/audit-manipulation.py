"""Read-only CPU audit of the saved kitchen manipulation skills.

For every requested task, loads the saved skill and runs its exact program in
MuJoCo with no replanning: on the nominal scene, then on independent fresh
object and scene seeds. Any run that does not pass is evaluated again with
replanning allowed, to tell whether adaptation would rescue it. The engine's
own success flag is never trusted on its own: every run's evidence and frames
must also satisfy the independent checks shared with the browser harness.
Nothing is written.

  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" scripts/audit-manipulation.py --starts 5 --seed 412
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.training import kitchen_manipulation as manipulation  # noqa: E402

# The checks live with the browser harness so both audit one way.
_spec = importlib.util.spec_from_file_location("manipulation_browser", Path(__file__).with_name("manipulation-browser.py"))
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)
check, mode_of = harness.check, harness.mode_of

TASKS = (*manipulation.TASKS, "Pick up unfamiliar object 314", "Open the cupboard to 55 degrees")


def audit_run(goals, mode, result):
    """Independent verdict on one finished evaluation."""
    problems = None
    try:
        summary = check(goals, result.get("evidence"), result.get("frames"), mode)
    except AssertionError as exc:
        summary, problems = None, str(exc)[:300]
    engine = result.get("success") is True
    # The two verdicts must agree; a disagreement is a finding about the engine or this audit.
    consistent = engine == (problems is None)
    return dict(engineSuccess=engine, checksPassed=problems is None, consistent=consistent, problems=problems,
                mode=result.get("mode"), physics=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", nargs="+", default=list(TASKS), help="Tasks to audit; each is looked up by its text")
    parser.add_argument("--library", type=Path, default=ROOT / "output/skill-discovery" / manipulation.LIBRARY_NAME)
    parser.add_argument("--starts", type=int, default=5, help="Independent fresh seeds per skill")
    parser.add_argument("--seed", type=int, default=412, help="Seed for drawing the fresh scene and object seeds")
    parser.add_argument("--replan", action="store_true", default=True,
                        help="Evaluate a missed run again with replanning allowed (default on)")
    parser.add_argument("--no-replan", dest="replan", action="store_false", help="Do not run the adaptation step")
    args = parser.parse_args()
    manipulation._seed(args.seed)
    if not 1 <= args.starts <= 64:
        parser.error("--starts must be from 1 to 64")
    started = monotonic()
    counts = dict(requested=len(args.task), present=0, absent=0, stale=0, nominal=0, nominal_passed=0,
                  frozen_runs=0, frozen_passed=0, rescued=0, failed=0, inconsistent=0, sound=0)
    report = dict(library=str(args.library), starts=args.starts, seed=args.seed, simulator=str(manipulation.mj.__version__),
                  counts=counts, absent=[], stale=[], skills=[])

    if not args.library.exists():
        report.update(verdict="incomplete", error="manipulation skill library not found")
        print(json.dumps(report, indent=1, default=str))
        raise SystemExit(2)

    for task in args.task:
        try:
            skill = manipulation.load_skill(args.library, task)
        except ValueError as exc:
            # Present but unusable against the current engine; never skipped silently.
            counts["stale"] += 1
            report["stale"].append(dict(task=task, reason=str(exc)))
            continue
        if skill is None:
            counts["absent"] += 1
            report["absent"].append(task)
            continue
        counts["present"] += 1
        goals = skill["goals"]
        mode = mode_of(task, "auto")
        entry = dict(task=task, mode=mode, goals=goals, nominal=None, frozen=[])

        def run(seed, object_seed, allow_replan=False):
            kwargs = dict(record=True, allow_replan=allow_replan)
            if seed is not None:
                kwargs.update(seed=seed, object_seed=object_seed)
            result = manipulation.evaluate(skill, **kwargs)
            verdict = audit_run(goals, mode, result)
            physics = verdict.pop("physics")
            return dict(seed=seed, objectSeed=object_seed, **verdict,
                        evidence=result.get("evidence"), frames=len(result.get("frames") or []), physics=physics)

        # Nominal: the saved program on the scene it was learned in. It must pass frozen.
        nominal = run(None, None)
        nominal_ok = nominal["engineSuccess"] and nominal["checksPassed"]
        entry["nominal"] = nominal
        counts["nominal"] += 1
        counts["nominal_passed"] += nominal_ok
        counts["inconsistent"] += not nominal["consistent"]

        # Independent fresh seeds, both for the scene and for the unfamiliar object.
        pairs = np.random.default_rng(args.seed).integers(0, 2**32, size=(args.starts, 2))
        for seed, object_seed in pairs.tolist():
            frozen = run(int(seed), int(object_seed))
            if frozen["engineSuccess"] and frozen["checksPassed"]:
                frozen["outcome"] = "frozen_passed"
                counts["frozen_passed"] += 1
            elif args.replan:
                # Adaptation: the engine may replan on this start. Did that rescue it?
                again = run(int(seed), int(object_seed), allow_replan=True)
                frozen["adaptation"] = {k: again[k] for k in ("engineSuccess", "checksPassed", "consistent", "problems", "mode", "evidence", "frames")}
                rescued = again["engineSuccess"] and again["checksPassed"]
                frozen["outcome"] = "rescued" if rescued else "failed"
                counts["rescued" if rescued else "failed"] += 1
                counts["inconsistent"] += not again["consistent"]
            else:
                frozen["outcome"] = "failed"
                counts["failed"] += 1
            counts["frozen_runs"] += 1
            counts["inconsistent"] += not frozen["consistent"]
            entry["frozen"].append(frozen)

        # Sound: the saved program passes its own nominal scene, and no fresh start fails even with adaptation.
        entry["outcome"] = "sound" if nominal_ok and not any(f["outcome"] == "failed" for f in entry["frozen"]) else "unsound"
        counts["sound"] += entry["outcome"] == "sound"
        report["skills"].append(entry)

    if counts["present"] == 0:
        report["verdict"] = "incomplete"
    elif counts["sound"] < counts["present"] or counts["inconsistent"]:
        report["verdict"] = "failed"
    elif counts["absent"] or counts["stale"]:
        report["verdict"] = "incomplete"
    else:
        report["verdict"] = "passed"
    report["seconds"] = round(monotonic() - started, 1)
    report["summary"] = {k: counts[k] for k in ("present", "absent", "stale", "nominal_passed", "nominal",
                                                "frozen_runs", "frozen_passed", "rescued", "failed", "inconsistent", "sound")}
    print(json.dumps(report, indent=1, default=str))
    raise SystemExit({"passed": 0, "failed": 1}.get(report["verdict"], 2))


if __name__ == "__main__":
    main()
