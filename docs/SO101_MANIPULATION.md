# The same grasping pipeline on the G1 and the SO-101

Issue 31. One typed request, one recognition stack, one policy, one trainer and one verifier, on two very different hands.
**Everything here is simulation.** No hardware was connected or driven.

The robot is an option on the same entry points:

```bash
python -m pipeline.training.prepare --so101                                   # the pinned arm model
python -m pipeline.training.train_grasp --robot so101                         # its own weights
python scripts/benchmark-robots.py --split pilot --robots g1 so101 --weights g1 own --out .morpheus/training/robots/pilot.jsonl
python scripts/replay-robots.py --robot so101 --seed SEED --request OBJECT --props A,B,C --library .morpheus/training/robots/skills.json
```

The worker API takes `"robot": "so101"` beside `"controller": "vision"`. Leaving it out means the G1.

## How the arm is set up

The arm stands on a 10 cm block at the far side of the same counter and faces the camera. The camera is in the same place as the
G1's, so both robots get the same scenes, seeds and pictures. [Adding a robot](ADDING_A_ROBOT.md) explains the code.

| | G1, supported hand | SO-101 |
|---|---|---|
| Hand | Two fingers, both move, point forward | One fixed finger and one that rotates, point down |
| Opening | 10.4 cm | 8.4 cm, and the open jaw slopes |
| Reach | A box over the counter | A ring 14 to 31 cm from the pan axis |
| Lift | 12.5 cm | 10.5 cm |
| Room under the palm | No limit, the palm is behind the object | 4.4 cm, the palm is above it |
| Wrist | Turns freely | An end stop blocks about 40° |
| Camera | On the head, behind the hand | Same place, so it faces the arm |
| Limits enforced | Tool and jaw speed, reach | The same, plus 3 rad/s on every joint and each joint's range |

**The block is needed.** Clamped directly to the counter, this arm cannot keep its fingers vertical through a full verified lift at
any distance. Beyond about 20 cm the fingers lean outward, up to 33° at full reach.

## Where the two-finger assumption breaks

The shared code assumed two mirrored fingers around a fixed point. Five things had to become questions for the rig:

- **The middle moves.** Only one jaw closes, so the arm shifts sideways while closing. It uses the measured jaw angle, so the shift
  stops when an object stops the jaw.
- **A grasp and its mirror image differ.** Training must not flip examples left to right for this hand.
- **The palm limits depth.** An object that rises more than 4.4 cm above the fingertips meets the housing. The arm therefore holds
  tall objects near the top, where many narrow and slide out.
- **The moving pad tilts.** At wide openings the pads are up to 35° from parallel and squeeze a round object downward.
- **The hidden side is behind the hand.** The camera faces this arm. The G1's weights expect the unseen half of an object ahead of
  the hand, so they aim 1.5 to 3 cm off on the arm.

The first four are handled in the rig. The last one is what adapting the weights has to fix.

## Safety

- The executor and its checks are the same code for both robots. A lost, stale, blank or invalid frame ends the run before another
  command is written. `tests/test_rig_contract.py` counts **zero commands after the fault** on each robot, for faults while travelling,
  descending and lifting, on both camera streams.
- `LiftTelemetry` and its thresholds are unchanged. For the arm, a mapping says which solids are fingers, counts every other part of
  the arm as the palm, and turns positions to the direction the grader expects. A test checks that no rule is overridden.
- The policy receives camera frames, its own commands and the rig. Simulator poses, object names and contact forces stay in the grader.

## Pilot results

**These are development results, not the final comparison.** Issue 30 is still changing the trainer. Once its trainer is frozen, the
arm is retrained with the same budget and the held-out split in `scripts/robots-split.json` (seeds 97000000 and up) is run once. Those
scenes have not been run.

Scenes and requests are the same for every row. The pilot scenes (62500000 to 62500023) were reserved before any weights were compared on
them. The first three were then used to find a stall, which was fixed, and the whole set was run again. Ranges are 95% Wilson intervals.

**Correct target supplied**, one lift per request, 72 requests:

| Robot | Weights | Verified lifts |
|---|---|---|
| G1 | G1 | 68 (94%, 87–98%) |
| SO-101 | G1, unchanged | 51 (71%, 60–80%) |
| SO-101 | Adapted from the G1 | **64 (89%, 80–94%)** |
| SO-101 | Trained from nothing on the same grasps | 62 (86%, 76–92%) |

Adapted against unchanged: 15 requests gained and 2 lost (exact McNemar, p = .002). Adapted against trained from nothing: 3 and 1 (p = .63).

**What transfers.** Everything except the grasp scorer runs unchanged: recognition, target surface, tracking, retries, safety stops, skills
and grading. Even the G1's scorer lifts 71% on an arm it never saw.

**What needs retraining.** Only the scorer. Starting from the G1's weights gave no measurable benefit over starting from nothing at this
budget, so the useful part is the arm's own practice.

**Cost of adapting.** 675 generated scenes, 22,589 simulated grasps, 17.6 minutes on one CPU core including fitting. Seeds 40000000 to
40000674, procedural shapes only.

| Object | G1 | SO-101, unchanged | SO-101, adapted |
|---|---|---|---|
| Apple | 8/8 | 5/8 | 8/8 |
| Avocado | 8/8 | 4/8 | 7/8 |
| Cup | 8/8 | 7/8 | 8/8 |
| Fish | 6/8 | 7/8 | 7/8 |
| Lemon | 14/16 | 15/16 | 16/16 |
| Sponge | 8/8 | 8/8 | 7/8 |
| Water bottle | 16/16 | 5/16 | 11/16 |
| Tabletop / pantry | 34/36, 34/36 | 26/36, 25/36 | 34/36, 30/36 |
