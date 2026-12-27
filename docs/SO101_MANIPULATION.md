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

**These are development results, not the final comparison, and they come from an older scorer.** The arm is being retrained with issue
30's fixed trainer (`370f561`). The budget and the rule for using the held-out split (seeds 97000000 and up) were written in
`scripts/robots-split.json` before training. Those scenes have not been run.

**The G1's numbers on this page were measured with the old friction settings**, under which a held object could creep out of a firm grip.
`dc75770` fixes that on the G1's bench. Do not compare these G1 numbers with later ones. The arm's bench always had the fixed settings, so
its physics did not change.

Scenes and requests are the same for every row. The pilot scenes (62500000 to 62500023) were reserved before any weights were compared on
them. The first two were then used to find a stall, which was fixed, and the whole set was run again. Ranges are 95% Wilson intervals.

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

**Full requests, from the text**, first 12 pilot scenes, adapted weights on the arm. Every request is counted:

| | G1 | SO-101 |
|---|---|---|
| Requests for an object that is there | 36 | 36 |
| Refused by recognition (ambiguous, absent) | 18 (12, 6) | 20 (10, 10) |
| Wrong object chosen | 0 | 0 |
| **Verified lift** | **18 (50%, 34–66%)** | **13 (36%, 22–52%)** |
| Lift when recognition accepted | 18 of 18 | 13 of 16 |
| Lift, then 3/3 unseen starts | 3 | 3 |
| Tabletop / pantry | 10/18, 8/18 | 8/18, 5/18 |
| Neighbour touched or moved | 0 | 0 |

- **Recognition limits both robots.** It turns down about half of all requests, and most failed unseen starts are refusals too.
- **Missing objects.** All 16 requests for something that was not there (6 toy car and 2 bottle per robot) were refused, and nothing moved.
- **A flaw in this pilot split.** "Bottle" was also meant to be missing in 4 scenes that hold a water bottle. In all 4 such requests per robot,
  recognition chose the water bottle. The verifier rejected any lift as the wrong identity. The held-out split has no such pair.

## Creep in the arm's hand

With elliptic cones and `impratio` 10, held objects still slide slowly in the arm's jaw. The arm lifted four objects and kept still:

| Object | After 5 s | After 10 s |
|---|---|---|
| Lemon | 4.9 mm | 10.7 mm |
| Cup | 3.3 mm | 6.7 mm |
| Sponge | 2.9 mm | 5.2 mm |
| Apple | 12.1 mm | fell |

One grip per object. No grip that was tried lifted the avocado or the fish in this test. A verified lift holds for under a second, so
this matters for long carries and not for lifts. MuJoCo's `noslip` pass removes it, but it costs about 56% more per physics step and is
not switched on.

## Save, then replay in a fresh process

`scripts/replay-robots.py` lifts once, tries three unseen starts, saves only at 3/3, then a new Python process loads the file and runs three
other starts. **Each robot has one verified 3/3 replay.** These scenes were picked because they had already passed or
nearly passed, so they show that saving and replaying work, not how often. Every attempt:

| Robot | Scene | Request | Unseen starts | Fresh-process replay |
|---|---|---|---|---|
| SO-101 | 62500003, pantry | fish | 3/3, saved | **3/3** |
| SO-101 | 62500002, tabletop | fish | 2/3 (`no_grasp`) | not saved |
| G1 | 12, pantry | avocado | 3/3, saved | **3/3** |
| G1 | 62500009, pantry | fish | 2/3 (`slip`) | not saved |
| G1 | 62500009, pantry | water bottle | 2/3 (`absent`) | not saved |
| G1 | 62500005, pantry | water bottle | 2/3 (`absent`) | not saved |
| G1 | 62500008, tabletop | fish | 1/3 (two `slip`) | not saved |

The scenes hold fish, water bottle and sponge, except seed 12 (avocado, cup, apple) and 62500005 (apple, water bottle, lemon). No replay
on the tabletop layout has been saved yet, on either robot.

## Failure cases

| Seed | Request | Robot | What happened |
|---|---|---|---|
| 62500009 | fish, pantry | SO-101 | Slipped, then the fish was no longer found (`target_lost`) |
| 62500009 | sponge, pantry | SO-101 | Slipped once near the edge of the reach, then no good grasp was left (`no_grasp`) |
| 62500002 | water bottle, tabletop | SO-101 | No grasp: 12 cm tall, see below |
| 62500005 | water bottle, pantry | SO-101 | Lifted, then 0/3 unseen starts: two `no_grasp`, one refusal |
| 62500010 | apple, tabletop | both | Lifted, then 0/3 unseen starts, all refused by recognition |

- **Tall objects are the arm's weak spot.** The water bottle accounts for 5 of its 8 failures with the correct target, and 4 of those are the same
  near miss: the lowest grip that the palm allows is 2 to 10 mm above the highest one that leaves room for a 10.5 cm lift. Lifting 1 cm less
  would allow them, but four bottles that do pass sag to 8.8–9.0 cm of lift, and the verifier needs 8. Nothing was changed.
- Objects more than 31 cm from the pan axis are refused. 4 of the 72 pilot requests were centred out of reach.
- An object that slips from the arm can roll out of view or out of reach.

## The G1 was unchanged by the pilot code

This was measured before issue 30's new policy and the friction fix were merged. Both change the G1 on purpose.

Every actuator command, body pose, phase and piece of evidence was hashed on `85ab628` and on this branch at `211e85d`. **12 of 12 match byte for byte**:
lifts on seeds 62000100 to 62000103, moves and lifts at both stations on 62000110 to 62000113, and the training examples of seeds 40000200
to 40000203. `vision_verifier.py` and `semantic_evaluator.py` have no changes at all.

## Bugs that only a second robot exposed

Each has a regression test that fails on the old code.

- **The hand moved sideways when it should go straight up** after a slip. On the G1 the two happened to be the same.
- **Grasps were accepted that the arm could not leave.** It ran into its wrist's end stop and waited until time ran out.
- **Every training grasp was labelled a failure.** Training sent a command once per five physics steps, so the arm's joint speed limit
  slowed it to a fifth.

## Limitations

- Pilot size only: 72 requests with the target supplied and 48 full requests per robot, on development objects.
- The gripper's friction and torque are assumed, not measured. Its torque is set to half of the servo's stall torque.
- The app's viewer does not draw the arm yet. It shows the counter, the block and the objects.
- Moving an object uses the same code but has not been evaluated on the arm yet. `scripts/benchmark-robots.py --actions move` measures it.
- Issue 33's carry monitor must not be used on the arm yet. Its lag and hand outline are the G1's. The arm's own (`trail` and `on_hand` in
  `so101_rig.py`) exist, but the monitor's other limits have not been checked on this hand.
