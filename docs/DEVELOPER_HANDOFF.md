# G1 camera skills · developer handoff

**Picking up the first release? Read [where it stands](FIRST_RELEASE_HANDOFF.md) first.**

**Start with [the dependency tree and acceptance criteria](GENERAL_PURPOSE_ROADMAP.md).** Mattlo0546 owns the 12 issues tracked in [#38](https://github.com/bede-lau/Morpheus/issues/38). Verify #27 and #28 on PR #26 first, then prove safe transport in #33. Calibrated room integration in #34 can proceed in parallel. Use the issues for live status. The instructions below cover the manipulation milestone.

**Mattlo0546 owns general-purpose manipulation end to end in [issue #25](https://github.com/bede-lau/Morpheus/issues/25).** Drive design, implementation, training, Discover Skills integration, simulation, replay and review fixes through a merge-ready PR. The issue’s full acceptance checklist governs completion. Keep it open beyond the first milestone.

The policy takes over when perception has selected a target. Learn how to approach, grasp, lift, hold and recover from slips using current RGB-D evidence. Mattlo0546 owns target selection and abstention for manipulation in #29 and coordinates the integrated demo. The perception team owns small-object detection, latency and cross-environment identity memory. Report upstream blockers with reproduction steps.

Branch from `codex/g1-camera-skills-handoff` and target it with a draft PR. Post your proposed policy interface and held-out evaluation split in #25 before changing shared APIs. Keep the independent verifier unchanged.

## Reproduce in simulation

Use Python 3.12, uv, curl and Node 24. From the repository root, install MuJoCo 4.1.0, robot assets and roughly 2 GB of vision assets. No private scan, API key or GPU rental is required.

```sh
uv venv --python 3.12 .venv-training
source .venv-training/bin/activate
uv pip install -r requirements-vision.txt sentencepiece==0.2.1 scipy==1.18.1
npm ci
npm run fetch-sample
python -m pipeline.room_mesh
python -m pipeline.training.prepare
python pipeline/training/prepare_vision.py
reports="$(mktemp -d)"
echo "$reports"
python scripts/qualify-semantic-lift.py --props fish apple "water bottle" \
  --seeds 582601 --query "Pick up the apple" --held-starts 3 \
  --skill-library "$reports/skills.json" --json "$reports/search.json"
python scripts/qualify-semantic-lift.py --props fish apple "water bottle" \
  --seeds 582601 --query "Pick up the apple" --held-starts 3 \
  --skill-library "$reports/skills.json" --warm-read-only --json "$reports/replay.json"
python scripts/qualify-semantic-lift.py --props fish apple "water bottle" \
  --seeds 582601 --query "Pick up the dolphin" --query "Pick up the shark" \
  --grayscale --absent --json "$reports/absent.json"
```

The grid command creates `output/kitchen/mesh-grid.npz` locally. Without it, the kitchen replay can show only simulated geometry. Check that the command reports the kitchen’s interior area.

**Check the reports.** Start with a fresh library so an old skill cannot mask a failed search. Require a verified apple lift and three registered kitchen starts in both search and read-only replay. Check that the replay source is `frozen_replay`. Both grayscale requests must return `absent` with zero control steps. On the original branch both requests moved toward the fish and failed with `lift_short`. A missing model or configuration error invalidates the run.

For the UI, run `python -m pipeline.training.server` in the activated environment. In a second terminal at the repo root, run `npm run dev -- --port 5197`. Open [Kitchen discovery](http://127.0.0.1:5197/?view=discover&room=kitchen) and choose mixed props. This is a simulated G1 with a supported manipulation rig and a sample kitchen backdrop. Hardware performance is unverified.

## Code path and ownership

- [Discovery UI](../src/discovery-view.tsx) → [job service](../pipeline/training/discovery_service.py) → [semantic lift](../pipeline/training/semantic_lift.py) for search, skill reuse and held-out trials.
- Own the action policy behind [vision_policy.py](../pipeline/training/vision_policy.py), [semantic_grasp.py](../pipeline/training/semantic_grasp.py), [semantic_pinch.py](../pipeline/training/semantic_pinch.py) and focused tests. Compare a reusable vision-conditioned policy with the existing bounded search in `learn`. Keep the current search available for comparison.
- Input consists of the selected visible surface, live camera observations, calibration and command history. Output must respect the rig’s action limits and stop on loss of valid evidence. Coordinate any changes to `semantic_lift.py` with the perception team.
- Use the instruction, first-person RGB-D, calibration and camera history. Keep fixture labels, known geometry, fixed colours, object IDs and simulator poses out of control decisions. [The verifier](../pipeline/training/vision_verifier.py) may use ground truth to grade trials. Avoid seed-specific thresholds and object exceptions.

## Acceptance checks

1. Measure physical success conditional on correct selection and over all requests. Separate recognition refusals, wrong contacts, misses and slips. Include an initial blackout, a mid-run blackout and ambiguous targets. Verify zero further commands after invalid observations. Test saved reuse in colour because grayscale skips library loading.
2. Pair negatives with present targets across tabletop and pantry, colour and grayscale, and unseen seeds. Report false moves and correct selections before and after on identical scenes. Rejecting every prompt fails. Require verified identity, physical lift and 3/3 held starts for any claimed successful skill.
3. Run `python -m pytest -q tests/test_semantic_lift.py` plus your tests. Track existing failures in `test_real_held_out_selection`, `test_held_out_set_and_same_colour_false_accepts` and `test_expanded_held_out_set`. Include seeds, counts and remaining failures in the PR.

See [discovery](discovery.md) for evidence formats, [training](TRAINING.md) for services and [kitchen vision](KITCHEN_VISION.md) for navigation. Use the environment above for this task.
