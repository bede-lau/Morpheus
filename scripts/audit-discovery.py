"""Read-only CPU audit of the saved discovery skill library.

For every skill that still matches its room, the exact saved control segments
are run in MuJoCo on the nominal start and on independent jittered starts with
no replanning. Any run that does not pass is repeated through discovery.replay
to tell whether the engine's adaptation would rescue it. Nothing is written.

  "$HOME/Library/Application Support/Morpheus/mujoco-4.1.0/bin/python" scripts/audit-discovery.py --starts 5 --seed 412
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.training import discovery  # noqa: E402
from pipeline.training.discovery_goals import inside, violations  # noqa: E402
from pipeline.training.discovery_physics import Bench  # noqa: E402
from pipeline.training.discovery_rooms import get_room  # noqa: E402

# Audit thresholds, chosen here rather than taken from the engine's verdict.
MOVED = .018          # metres a goal object must travel to count as pushed
UNTOUCHED = .002      # metres an object outside the goals may drift
SETTLED = .15         # seconds all objects must rest on the support at the end


def audit_run(room, goals, active, metrics):
    """Independent verdict on one finished run, from its own measurements."""
    problems = []
    if metrics.get("reason") == "invalid_physics":
        return ["invalid_physics"]
    if metrics.get("contact_steps", 0) <= 0:
        problems.append("no_tool_contact")
    if metrics.get("tool_fixture_steps", 0):
        problems.append("tool_hit_fixture")
    if not metrics.get("avoided", False):
        problems.append("avoid_region_entered")
    if metrics.get("settled_seconds", 0.) < SETTLED:
        problems.append("not_settled")
    moved = metrics.get("displacement") or {}
    if set(moved) != {o.name for o in room.objects}:
        problems.append("object_set_changed")
    # A relation names both objects, but only one of them has to be pushed; the other only has to stay put.
    if not any(moved.get(name, 0.) >= MOVED for name in active):
        problems.append("no_goal_object_pushed")
    disturbed = [name for name, travel in moved.items() if name not in active and travel > UNTOUCHED]
    if disturbed:
        problems.append("objects_outside_goals_disturbed:" + ",".join(sorted(disturbed)))
    final = {name: tuple(p) for name, p in (metrics.get("final") or {}).items()}
    if not final or set(final) != {o.name for o in room.objects}:
        problems.append("no_final_positions")
    else:
        met, error = violations(room, goals, final)
        if not met:
            problems.append("goals_not_met")
        if any(not inside(p, room.surface, o.footprint) for o in room.objects for p in [final[o.name]]):
            problems.append("object_off_surface")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=ROOT / "output/skill-discovery/skills.json")
    parser.add_argument("--starts", type=int, default=5, help="Independent jittered starts per skill")
    parser.add_argument("--seed", type=int, default=412, help="Seed for drawing the start seeds")
    args = parser.parse_args()
    if not 1 <= args.starts <= 8:
        parser.error("--starts must be from 1 to 8, the range the engine revalidates with")
    discovery._seed(args.seed)
    started = monotonic()
    report = dict(library=str(args.library), starts=args.starts, seed=args.seed, schema=None, entries=0,
                  compatible=0, skipped_stale=[], skills=[], empty_controls=dict(total=0, refused=0),
                  totals=dict(nominal=0, nominal_passed=0, nominal_misses=0, start_runs=0, frozen_passed=0, rescued=0, failed=0))

    if not args.library.exists():
        report.update(verdict="failed", error="skill library not found")
        print(json.dumps(report, indent=1))
        raise SystemExit(1)
    library = json.loads(args.library.read_text())
    report["schema"] = library.get("schema") if isinstance(library, dict) else None
    skills = library.get("skills") if isinstance(library, dict) else None
    if report["schema"] != discovery._SCHEMA or not isinstance(skills, dict):
        report["skipped_stale"].append(dict(key=None, reason="library schema is not the current one"))
        skills = {}
    report["entries"] = len(skills)

    for key, skill in skills.items():
        tag = str(key)[:10]
        try:
            room_name = skill["room"] if isinstance(skill, dict) else None
            room = get_room(room_name)
            # Same gates the engine applies before reuse: status, room, provenance, goals, segments.
            normalized, active, excluded, segments = discovery._verify(room, skill)
            if discovery.skill_key(room_name, skill["goals"]) != key:
                raise ValueError("library key does not match the saved goals")
        except (ValueError, KeyError, TypeError) as exc:
            report["skipped_stale"].append(dict(key=tag, room=skill.get("room") if isinstance(skill, dict) else None,
                                                reason=str(exc)))
            continue
        report["compatible"] += 1
        entry = dict(key=tag, room=room_name, goals=[g["kind"] for g in normalized], segments=len(segments),
                     nominal=None, frozen=[], outcome=None)
        bench = Bench(room, normalized, active, excluded)
        report["totals"]["nominal"] += 1

        def frozen_run(seed):
            """The saved segments exactly, on one start, with no replanning."""
            result = bench.execute(segments, start_seed=seed)
            metrics = result["metrics"]
            return dict(success=bool(result["success"]), reason=metrics.get("reason"), checks=audit_run(room, normalized, active, metrics),
                        contact_steps=metrics.get("contact_steps"), settled_seconds=metrics.get("settled_seconds"),
                        # Displacement magnitude per object, in metres.
                        displacement={name: round(float(value), 4) for name, value in (metrics.get("displacement") or {}).items()})

        def outcome_of(frozen):
            """Classify one frozen run; a miss is replayed to see whether adaptation rescues it."""
            if frozen["success"] and not frozen["checks"]:
                return "frozen_passed", None
            replayed = discovery.replay(room_name, skill, start_seed=frozen["start_seed"])
            metrics = replayed["metrics"]
            adaptation = dict(success=bool(replayed["success"]), reason=metrics.get("reason"), replanned=bool(metrics.get("replanned")),
                              checks=audit_run(room, normalized, active, metrics),
                              displacement={name: round(float(value), 4) for name, value in (metrics.get("displacement") or {}).items()})
            rescued = adaptation["success"] and not adaptation["checks"]
            return ("rescued" if rescued else "failed"), adaptation

        def record(frozen):
            """Classify one run once: frozen pass, rescued by adaptation, or failed."""
            kind, adaptation = outcome_of(frozen)
            frozen.update(outcome=kind, adaptation=adaptation)
            return kind

        # Nominal start: the saved program with no jitter. It must pass frozen.
        nominal = dict(frozen_run(None), start_seed=None)
        entry["nominal"] = nominal
        nominal_ok = record(nominal) == "frozen_passed"
        # Nominal is tallied on its own; it is not one of the jittered start runs.
        report["totals"]["nominal_passed" if nominal_ok else "nominal_misses"] += 1

        # Independent jittered starts: the same open-loop segments, no replanning.
        # Misses here are expected and are reported, not treated as defects by themselves.
        rng = np.random.default_rng(args.seed)
        seeds, used = [], set()
        while len(seeds) < args.starts:
            seed = int(rng.integers(0, 2**32))
            if seed not in used:
                used.add(seed)
                seeds.append(seed)
        for seed in seeds:
            frozen = dict(frozen_run(seed), start_seed=seed)
            record(frozen)
            entry["frozen"].append(frozen)
            report["totals"]["start_runs"] += 1
            report["totals"]["frozen_passed" if frozen["outcome"] == "frozen_passed" else frozen["outcome"]] += 1

        # Negative control: no control at all must never pass this room's goals.
        empty = bench.execute([])
        report["empty_controls"]["total"] += 1
        # Refused means it failed, and failed for lack of any tool contact.
        empty_problems = audit_run(room, normalized, active, empty["metrics"])
        refused = bool(not empty["success"] and "no_tool_contact" in empty_problems)
        report["empty_controls"]["refused"] += refused
        entry["empty_control"] = dict(success=bool(empty["success"]), reason=empty["metrics"].get("reason"), checks=empty_problems, refused=refused)
        # A skill is sound when its saved program passes the nominal start, no start fails even
        # with adaptation, and the empty control is refused. Frozen misses on jittered starts
        # are expected and reported separately.
        entry["outcome"] = "sound" if nominal_ok and not any(f["outcome"] == "failed" for f in entry["frozen"]) and refused else "unsound"
        report["skills"].append(entry)

    totals = report["totals"]
    totals["frozen_misses"] = totals["rescued"] + totals["failed"]
    sound = all(skill["outcome"] == "sound" for skill in report["skills"])
    # Stale entries cannot be audited against the current engine, so they keep the verdict from passing.
    report["verdict"] = "passed" if (sound and report["compatible"] > 0 and not report["skipped_stale"]) else "failed"
    counts = dict(entries=report["entries"], compatible=report["compatible"], stale=len(report["skipped_stale"]),
                  nominal=totals["nominal_passed"], nominal_misses=totals["nominal_misses"],
                  frozen_runs=totals["start_runs"], frozen_passed=totals["frozen_passed"], frozen_misses=totals["frozen_misses"],
                  rescued=totals["rescued"], failed=totals["failed"],
                  empty_controls_refused=report["empty_controls"]["refused"], empty_controls=report["empty_controls"]["total"],
                  sound=sum(skill["outcome"] == "sound" for skill in report["skills"]))
    report["counts"] = counts
    report["seconds"] = round(monotonic() - started, 1)
    report["engine"] = dict(simulator=str(discovery.mj.__version__), g1_sha256=hashlib.sha256(discovery._ASSET.read_bytes()).hexdigest()[:12],
                            schema=discovery._SCHEMA)
    print(json.dumps(report, indent=1, default=lambda v: list(v) if isinstance(v, (set, frozenset, tuple)) else asdict(v)))
    raise SystemExit(0 if report["verdict"] == "passed" else 1)


if __name__ == "__main__":
    main()
