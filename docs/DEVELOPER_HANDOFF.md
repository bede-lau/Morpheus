# G1 camera skills · developer handoff

**Own the decision to move when a requested object may be missing.** G1 reaches for a fish when asked for a dolphin or shark. A failed lift comes too late. Stop the wrong reach before the first actuator command, including during skill reuse.

Branch from `codex/g1-camera-skills-handoff` and target it with a focused PR. Fork if needed. The original running snapshot is `de3e34b`. Other contributors own integration, grasp mechanics and post-lift verification.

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
python scripts/qualify-semantic-lift.py --props fish apple "water bottle" \
  --seeds 582601 --query "Pick up the dolphin" --query "Pick up the shark" \
  --grayscale --absent --json /tmp/g1-absent.json
```

The grid command creates `output/kitchen/mesh-grid.npz` locally. Without it, the kitchen replay can show only simulated geometry. Check that the command reports the kitchen’s interior area.

**Expected failure before the fix.** The qualification command exits 1 and writes `/tmp/g1-absent.json`. Both cases selected the fish and returned `lift_short` on the Mac. A clean run on the integrated branch issued 7,316 commands per request. Counts vary. Use the full command above because `--reject` checks recognition alone. A missing model or configuration error invalidates the result.

For the UI, run `python -m pipeline.training.server` in the activated environment. In a second terminal at the repo root, run `npm run dev -- --port 5197`. Open [Kitchen discovery](http://127.0.0.1:5197/?view=discover&room=kitchen) and choose mixed props. This is a simulated G1 with a supported manipulation rig and a sample kitchen backdrop. Hardware performance is unverified.

## Code path and ownership

- [Discovery UI](../src/discovery-view.tsx) → [job service](../pipeline/training/discovery_service.py) → [semantic lift](../pipeline/training/semantic_lift.py) for search, skill reuse and held-out trials.
- **Own [semantic_perception.py](../pipeline/training/semantic_perception.py) and focused tests.** Trace `SemanticTracker.recognize`, `select_visible` and `choose`. SigLIP 2 and OWLv2 can both rank the same wrong crop first. Check evidence for the complete request even when the runner-up scores much lower.
- Use the instruction, first-person RGB-D, calibration and camera history. Keep fixture labels, known geometry, fixed colours, object IDs and simulator poses out of control decisions. [The verifier](../pipeline/training/vision_verifier.py) may use ground truth to grade trials. Avoid seed-specific thresholds and object exceptions.

## Acceptance checks

1. Both repro cases must report `absent`, `no_motion=true` and `commanded_control_steps=0`. Save no skill. Cover ambiguity, similar objects, stale memory and randomized candidate order. Test reuse in colour because grayscale skips saved-skill loading.
2. Pair negatives with present targets across tabletop and pantry, colour and grayscale, and unseen seeds. Report false moves and correct selections before and after on identical scenes. Rejecting every prompt fails. Require verified identity, physical lift and 3/3 held starts for any claimed successful skill.
3. Run `python -m pytest -q tests/test_semantic_lift.py` plus your tests. Track existing failures in `test_real_held_out_selection`, `test_held_out_set_and_same_colour_false_accepts` and `test_expanded_held_out_set`. Include seeds, counts and remaining failures in the PR.

See [discovery](discovery.md) for evidence formats, [training](TRAINING.md) for services and [kitchen vision](KITCHEN_VISION.md) for navigation. Use the environment above for this task.
