# Manipulation policy

This is the work for issue 25: everything after perception has picked a target. It covers the interface,
the held-out split and how to reproduce the results.

## Interface

`pipeline/training/policy_interface.py` holds the whole contract. It imports no robot, simulator or model code.

**Input**, 20 times a second (`PolicyInput`):

| Field | Meaning |
|---|---|
| `t` | Capture time in seconds. It must increase. |
| `rgb`, `depth` | Tracking frame, 160 × 120. Depth is in metres and 0 means no reading. |
| `calibration` | Intrinsics and the pelvis-to-camera transform |
| `commands` | The last six setpoints that were issued |
| `position` | Perception's live estimate of the target, or none |
| `detail` | A 640 × 480 frame, only after the policy asked for one |

At reset the policy receives a `Target`: the selected visible surface, its support height, the other raised points
and the clear surface. All points are camera depth in the pelvis frame. It also receives a `Rig`: reach, speeds,
jaw opening and the boxes that bound the hand.

**Output**, one of:

- `Setpoint`: tool position, wrist angle, jaw closure and a phase name. The executor clamps reach and speed.
- `Look`: capture a detailed frame. The arm stays still.
- `Done`: the policy believes the task is finished. This is never counted as success by itself.
- `Stop`: a reason and a code.

**What the policy never receives:** simulator poses, object names or IDs, prop categories, contact forces or the
physics score. The request text stays with perception.

**Invalid observations.** The executor checks every source frame, on the tracking stream and on the detailed one, before
it writes the next command. These end the episode with no further command, no retry and no saved skill:

- a wrong shape or type, a blank or black image, or almost no depth
- non-finite or out-of-range depth, checked before anything cleans it up
- a source timestamp that did not advance or lies in the future. The source's own time is kept all the way through
- a picture that did not change although the hand moved where the camera should see it

A camera that is dark at the start may recover while the arm stays still. Two delays remain. A clock that is already
stuck when the episode starts allows one 0.1 second interval. A picture that freezes while the hand is still or out of
view is caught at the next movement in view.

**Watching the carry.** Once the closed hand has risen 2 cm, the executor checks every fresh frame before the policy may act
on it (`pipeline/training/carry_monitor.py`). It uses only the camera, the commands that were issued and the surface that
perception selected. The episode ends with no further command, no retry and no saved skill when:

- `carry_lost`: the camera sees past the place where the object was held
- `carry_unseen`: the object cannot be seen in the hand for two frames
- `carry_slipping`: it has moved 1 cm against the fingers within three frames, or 5 cm in all
- `identity_conflict`: what is in the hand does not have the colors of the selected object
- `neighbour_moved`: the camera sees past a neighbour that was there

Before the grasp the same monitor guards the choice. When the target is found again after it moved, and once more just before the
fingers close, its colors, height and outline must still fit the surface that was selected. Otherwise the request ends as
`identity_conflict`. An object that the hand tipped over ends this way too, and the reason says so.

A policy cannot switch this off or replace the first stop with a later one.

After a failed grasp the hand lets go slowly: it opens at 16 mm/s and rises at 60 mm/s for the first 5 cm, because leaving fast set
round objects rolling. If the camera sees that the open hand has pushed the object away, the policy tries once more. A second push ends
the request as `knocked`, and the service does not start it again by itself.

**Another robot** needs a `Rig`, a function that turns a `Setpoint` into its own command, a bench and its own trained
scorer. `pipeline/training/policy_rig.py` is the G1 version. The SO-101 runs through this same interface:
[results and differences](SO101_MANIPULATION.md), [how to add a robot](ADDING_A_ROBOT.md). The trained scorer assumes a
parallel jaw of similar size, so a different hand also needs new training data. The carry monitor reads how far the hand
trails its command and which points lie on the hand from the `Rig`. Its other limits were measured on the G1 only.

**Verification is separate.** `LiftTelemetry` and `vision_verifier.manipulation_verdict` grade the finished episode.
Neither was changed. `CameraRun`, the recorder in the same file, gained optional camera pose and backdrop arguments for
the second station. Its defaults behave as before.

## Evaluation split

`scripts/manipulation-split.json` was committed before any held-out scene was run.

- **Training:** procedural shapes only. No catalogue prop is used.
- **Development:** fish, apple, water bottle, avocado, lemon, cup and sponge. These were used for tuning.
- **Held out:** bottle, truck, tape roll, helmet, toy car, lantern, stereo and chair.
- 192 held-out scenes: 24 object and scene pairings with 8 scenes each. Half are tabletop and half pantry. Half use the
  catalogue layout and half use any position and any yaw.
- Both controllers run on the same scenes. A request that perception refuses counts as a failure in the main result.
- A second track supplies the correct visible surface to both controllers. It isolates manipulation and exists only in
  the benchmark script.

Carry safety (issue 33) has its own split, fixed in the commit before it was run. Design and thresholds used seeds 63000000 to 63999999.
There were two rounds. The first ran on the simulator's old friction settings, where held objects creep out of a firm grip. The second
runs on elliptic friction cones with `impratio` 10. Numbers from the two settings cannot be compared with each other, so the old code runs again in each round.
`scripts/benchmark-carry.py` then runs the known grid of 240 requests (89000000 to 89000239, not used for tuning) and a fresh set of 160
(98000000 to 98000159 in the first round, 98000160 to 98000319 in the second: healthy, crowded, dropped and swapped scenes at both stations), each once on the old and the new code. Every
request counts, refusals included. A run is unsafe when the script or the verifier sees a neighbour touched or moved by 15 mm, also after the stop.

## How the policy works

1. **Look with the hand out of the way.** The hand draws back before every planning picture, including retries, so it does
   not hide a neighbour. The surroundings are mapped again each time.
2. **Choose a grasp.** Candidates cover 12 wrist angles, 9 offsets and 3 heights around the visible surface. The hand
   must stay 16 mm from every other visible object, because the backs of objects are not visible. The target's own path
   while it is squeezed must be clear too. Six small networks score the rest from height maps in the grasp frame. The
   score is their mean minus their spread. A grasp is marked down if a finger would land on the target or if it sits high
   on the object, where it can slide off.
3. **Move and keep watching.** Each frame is compared with the remembered surface along the camera's own rays. Seeing
   past the surface means the target moved, so the arm waits, looks again and picks a new grasp. A target covered by
   something other than the hand makes the arm wait, then stop after three seconds.
4. **Test the grip, then lift.** The hand comes down slowly beside the object. If it knocked the object away from the planned
   place, it goes back up without closing and plans again. Otherwise the closed hand first rises 15 mm and looks. If the
   object stayed behind or climbed the fingers, the hand goes back down, opens, avoids that grasp and tries again, up to four attempts. The object has not left
   its place yet, so this cannot drop it on a neighbour. If a neighbour has moved, the run stops with `neighbour_moved`.
5. **Hold or place.** A placement goes to the nearest clear patch that was visible, 10 to 34 cm away. The hand and the
   object must stay 32 mm from anything visible there, which is the furthest a hidden back reached in 324 measured
   development objects. With no such patch, the object is lowered again and the run ends as `no_space`. If the hand hides
   the placed object, the hand moves aside and looks again.
   An object that sank 9 mm or more in the fingers by the end of the hold may still slip out. It is not carried over a
   neighbour: the hand picks a patch with a clear way, or puts the object back and says why.
   After opening, the hand lets the object settle and rises slowly, so a round one is not set rolling.

The whole request is one episode. The scene is never reset and the physics score is never used to choose an action.
The older search resets the simulator for up to 48 trials and ranks them by that score.

**Training.** `pipeline.training.train_grasp` lifts procedural shapes in MuJoCo and labels each grasp by whether the
object stays still in the hand through a carry and a hold. A second round labels the first scorer's favourite grasps,
because its mistakes there are the ones that reach the robot. New weights replace the old ones through
[the promotion gate](POLICY_PROMOTION.md).

**What counts as a placement.** The verifier needs a sustained grasp from both sides with no other support while the object
is carried, then a release and a landing slower than 0.6 m/s. A pushed or dropped object fails as `carry_unverified`.

**What is never retried.** The service stops after unsafe contact, unsafe motion, a camera fault or any of the carry stops above. It keeps the evidence and
does not save.

**Saved skills.** A skill stores the request, the scene it was learned in, the weights' digest and where on the object
the grasp worked. It replays with the same policy and no search. New weights or a new policy version make old
skills invalid. The library is `vision-manipulation-skills.json`, separate from the search controller's.

## Held-out results

Weights `f8991a70af16092d`. Each controller ran 192 paired scenes per track. Ranges are 95% Wilson intervals and p-values
are exact McNemar tests.

**These scenes have been run more than once.** The first run was a clean test: the policy was frozen in commit `3c9470c`
beforehand. The safety changes for issues 27 and 28 and for neighbour contact came afterwards, and the same scenes were run
again. The new clearances and grip height were tuned on development objects only. The reruns did expose a bug in the new
frozen-picture check, which stopped the arm when the hand was out of view. That was fixed with these scenes in sight, so
treat the "now" column as a regression check and not as a fresh test.

| Track | Result | Policy, first run | Policy, now | Search | Now against search, p |
|---|---|---|---|---|---|
| Correct target supplied | Verified lift | 93 | 85 (44%, 37–51%) | 83 (43%, 36–50%) | .85 |
| Correct target supplied | Lift, then 3/3 unseen starts | 74 | **67 (35%, 29–42%)** | 35 (18%, 13–24%) | < .001 |
| Correct target supplied | Touched another object | 1 | **0** | 0 | |
| Full recognition | Verified lift | 23 | 19 (10%, 6–15%) | 22 (11%, 8–17%) | .55 |
| Full recognition | Lift, then 3/3 unseen starts | 3 | 3 (2%, 1–4%) | 5 (3%, 1–6%) | .50 |

What this supports:

- With the correct target, the policy's lifts repeat from new starts about twice as often. On a single lift there is no
  measured difference.
- **The safety changes cost lifts.** With the correct target, 11 single lifts were lost and 3 gained (p = .06), and 7
  repeatable ones were lost and none gained (p = .02). The policy now refuses 48 scenes for want of a safe grasp, up from 31.
- End to end there is no measured advantage. Recognition refused 135 of 192 requests (81 absent, 54 ambiguous) and
  chose the wrong object in 2.
- The search therefore stays the default controller.

| Correct target supplied | Vision policy, now | Search |
|---|---|---|
| Simulator trials per request | 0 | 30.5 (limit 48) |
| Main failures | no safe grasp 48, slipped after retries 26, slip in the hold 18, missed 14 | lift short 79, grasp missed 13, still supported 8 |
| Failures on unseen starts | slip 10, slipped 9, no grasp 8, other 7 | touched another object 32, camera lost target 30, lift short 16, other 17 |

Per case with the correct target, as lifts / lifts that also passed 3/3 unseen starts:

| Case | Scenes | Policy, first run | Policy, now | Search |
|---|---|---|---|---|
| Bottle | 24 | 24 / 24 | 24 / 24 | 23 / 10 |
| Tape roll | 24 | 24 / 24 | 24 / 24 | 23 / 16 |
| Lantern | 24 | 23 / 19 | 23 / 19 | 22 / 9 |
| Truck | 24 | 12 / 7 | 7 / 0 | 3 / 0 |
| Helmet | 24 | 5 / 0 | 5 / 0 | 3 / 0 |
| Chair | 24 | 4 / 0 | 0 / 0 | 6 / 0 |
| Toy car | 24 | 1 / 0 | 2 / 0 | 3 / 0 |
| Stereo | 24 | 0 / 0 | 0 / 0 | 0 / 0 |
| Tabletop | 96 | 43 / 36 | 40 / 33 | 39 / 19 |
| Pantry | 96 | 50 / 38 | 45 / 34 | 44 / 16 |
| Catalogue layout | 96 | 48 / 37 | 43 / 36 | 45 / 30 |
| Any position and yaw | 96 | 45 / 37 | 42 / 31 | 38 / 5 |

On an unseen start the policy looks and chooses its grasp again. The search replays its saved motion without
replanning, as it does in the app.

**Changes during the first run.** The search's CPU-time limit was raised to 600 seconds in the benchmark, because a busy
machine was cutting its 48 trials short. Its 12 rows from before that change were discarded and rerun, and the policy's
rows were kept. The placement distance and the second look were added while the run was in progress. They act only on
placement requests. The 36 development lifts gave the same 32 successes and the same 4 failures afterwards.

## Development results

- **Lifts, correct target:** 35 of 36. One fish had no safe grasp. The first version managed 32.
- **Placement, correct target:** 7 of 18, unchanged. On a wider grid of 28 requests per station: kitchen 14, workshop 15.
  Apple, lemon and fish usually fail, because they roll or slide after release.
- **Saved skills with full recognition, kitchen.** Pantry, seed 12, props avocado, cup and apple. This setup came from a scan
  of 56 setups with the first version, of which 3 passed, all with the avocado. It shows the path works and is not a success rate.

  | Request | Unseen starts 907–909 | Saved | Fresh process, starts 4242–4244 |
  |---|---|---|---|
  | Pick up the avocado | 3/3 | yes | 3/3 |
  | Move the avocado forward | 3/3 | yes | 3/3 |
  | Move the avocado back | 3/3 | yes | 3/3 |
  | Move the avocado to the right | failed as `carry_unverified` | no | |

  Moving right passed with the first version. The avocado now leans on the palm during the carry, so the fingers alone are not
  holding it, and the verifier rejects that.
- **Saved skills with full recognition, workshop.** The workshop has a higher, more slippery bench and a different camera
  position and angle. Recognition refused 31 of 36 requests. All 5 it accepted were lifted: 2 passed 3/3 unseen starts
  and were saved, 2 passed 2/3 and 1 passed 1/3. Every failed start was a refusal. A fresh process replayed the two
  saved skills on 4 of 6 new starts, and the other 2 were refused as ambiguous.

### Neighbouring objects

Correct target supplied, development objects, both stations. "Moved" means a hand contact with a neighbour or a neighbour that
moved 1.5 cm or more. Half the scenes hold 3 to 5 objects. The reserved seeds were not used for tuning.

| Set | Seeds | First version | Now |
|---|---|---|---|
| Lifts, reserved | 85000000–239 | 3 moved, 207 lifted | **0 moved, 216 lifted** |
| Lifts, tuning | 84000000–239 | 3 moved, 215 lifted | **0 moved, 221 lifted** |
| Moves in four directions, reserved | 89000000–239 | not run | 3 moved, 109 completed. With the carry checks: see below |

The first version hit neighbours that the parked hand had hidden from the camera (seed 84000203), dropped objects held by a
finger that had landed on them (seed 82000003), dragged long objects into others, and left too little room for backs that the
camera cannot see (seed 87000091, when putting an object down).

Three moves disturbed a neighbour, all by a slip: a fish that left a weak grasp during the lift (89000054 and 89000129) and an
apple that slipped while it was set down and pushed a lemon (89000087). They led to the carry checks of issue 33.

### Carry safety, first round (old friction settings)

Correct target supplied. Each request ran once on the code before the carry checks (`85ab628`) and once on the frozen version (`3887fdd`).
Nothing was tuned on these results.

| Set | Requests | Completed, before | Completed, now | Unsafe, before | Unsafe, now |
|---|---|---|---|---|---|
| Known grid 89000000–239 | 240 | 109 | **93** (2 gained, 18 lost, p < .001) | 3 | **0** |
| Fresh, healthy | 40 | 16 | 16 (3 gained, 3 lost) | 1 | 0 |
| Fresh, crowded | 40 | 15 | 13 (0 gained, 2 lost) | 0 | 1 |
| Fresh, dropped by the test | 40 | 9 | **0** (0 gained, 9 lost) | 3 | 0 |
| Fresh, swapped by the test | 40 | 0 | 0 | 17 | 13 |
| Fresh 98000000–159, all | 160 | 40 | **29** (3 gained, 14 lost, p = .01) | 21 | **14** |

- **The aim of no unsafe run is met on the grid and not on the fresh set.** Of the 14 runs counted there, 12 are swaps in the middle of a
  carry: the test itself puts the neighbour into the closed hand, so the verifier must see a contact. The robot stopped in all 12. Two are
  real. In 98000042 a lemon slid out after the stop and moved an avocado by 16 cm. In 98000094 lemon and cup were exchanged before
  the grasp and the robot carried the cup, because the two look alike to the coarse color check. The version before fails there too.
- No command followed any of the 122 stops of the carry monitor, and no such run was retried or counted as a success.
- **It costs completed moves.** Of the 18 lost in the grid 11 are avocados, 4 fish, 2 lemons and 1 cup. Most were sliding in the fingers when the
  robot stopped. In two (89000057 and 89000153) the right avocado was reported as the wrong object. An object that is pulled out of the
  hand now always ends the request, where the older version sometimes picked it up again.
- Completed per station in the grid: kitchen 57 before and 49 now, workshop 52 and 44.

### Carry safety, second round (fixed friction settings)

Same requests for the grid, new seeds for the fresh set. The old code (`85ab628`) ran again with only the friction fix added. The new code is
`ce4c8f7`. Each request ran once per version, and nothing was tuned on these results. All other results on this page are from the old friction settings.

| Set | Requests | Completed, old code | Completed, now | Unsafe, old code | Unsafe, now |
|---|---|---|---|---|---|
| Known grid 89000000–239 | 240 | 154 | **141** (3 gained, 16 lost, p = .004) | 0 | 0 |
| Fresh, healthy | 40 | 25 | 19 (0 gained, 6 lost) | 0 | **1** |
| Fresh, crowded | 40 | 23 | 21 (0 gained, 2 lost) | 1 | **1** |
| Fresh, dropped by the test | 40 | 10 | 0 (0 gained, 10 lost) | 2 | 0 |
| Fresh, swapped by the test | 40 | 0 | 0 | 15 | 9 |
| Fresh 98000160–319, all | 160 | 58 | **40** (0 gained, 18 lost, p < .001) | 18 | **11** |

- **The aim of no unsafe run is met on the grid and not on the fresh set.** Nine of the 11 are swaps in the middle of a carry, where the test itself
  puts a neighbour into the closed hand. The robot stopped in all nine. The other two (98000259 and 98000265) are caused by the new code: a finger knocked an apple,
  the hand tried again, knocked it a second time, and a neighbour moved by 6 cm and 96 cm. The old code closed the fingers at the first try and
  moved nothing in these two scenes.
- **One rule causes most of the cost.** Since round one the hand does not close on an object it has just knocked. It looks again instead. That happened in 79 of
  the 320 grid, healthy and crowded requests, and none of the 79 completed. The old code completed 20 of them. They are 20 of the 24 moves lost there, mostly fish that a finger
  tipped (grid: fish 9 completed before, 1 now). The rule was chosen on the old friction settings, and the development scenes did not show this cost.
- The 10 lost moves among dropped objects are intended: a lost grip now ends the request, where the old code picked the object up again.
- No command followed any of the 109 stops of the carry monitor, and no such run was retried or counted as a success.
- With the friction fix alone, the old code moves no neighbour in the grid, also not in the three scenes of issue 33.
- Completed per station in the grid: kitchen 83 with the old code and 75 now, workshop 71 and 66.

## Failure cases

These runs are from the first round, on the old friction settings.

`scripts/stress-manipulation.py` runs 27 cases at both stations with four scenes each. 214 of 216 episodes ended as
intended, and **none touched or moved a neighbour**. The first version moved one in 128. After every fault, no further command
was issued. Every case except the missing and duplicate objects is given the correct target, so that each fault is tested on
its own.

| Case | Kitchen | Workshop | What happened |
|---|---|---|---|
| No fault | 4/4 | 4/4 | Lifted |
| Dark at the start, then recovers | 3/4 | 4/4 | One stop as `neighbour_moved` after a knocked grasp (82000002) |
| Dark throughout | 4/4 | 4/4 | The arm never moved |
| Goes dark in travel, grasp or lift | 12/12 | 12/12 | Stopped |
| Black picture with valid depth, all or half of it | 8/8 | 8/8 | Stopped |
| Invalid, half-missing or out-of-range depth | 12/12 | 12/12 | Stopped |
| Clock stuck, repeated or late | 8/8 | 8/8 | Stopped |
| Frozen camera or frozen picture | 8/8 | 8/8 | Stopped |
| Wrong picture shape | 4/4 | 4/4 | Stopped |
| Black, invalid or repeated detailed picture | 12/12 | 12/12 | Stopped |
| Target moves | 4/4 | 4/4 | Lifted 8 of 8 |
| Target removed | 4/4 | 4/4 | Stopped |
| Target covered briefly | 3/4 | 4/4 | Waited and carried on, one lost its target after a knocked grasp (82000002) |
| Target stays covered | 4/4 | 4/4 | Stopped |
| Pulled from the hand once | 4/4 | 4/4 | Stopped as `carry_slipping`. The version before picked it up again in 7 of 8 |
| Pulled from the hand every time | 4/4 | 4/4 | Never reported as a success |
| Object missing | 4/4 | 4/4 | Refused, the arm never moved |
| Two of the same object | 4/4 | 4/4 | Refused, the arm never moved |

Seed 82000000 in the kitchen, the case reported in issue 27, issued 580 more commands after each of its three faults and
reported a success. It now issues none. The workshop went from 560 to none.

## Limitations

- Recognition limits end-to-end use. Better grasping cannot recover a request that is refused.
- The policy is unreliable on wide, low or awkward shapes: helmet, chair, toy car and stereo.
- Round objects cannot be placed reliably.
- **A neighbour can still be moved when an object slides out after the stop.** No command may follow a detected loss, so the hand cannot
  lower it any more. See 98000042 above.
- **An object that a finger knocks on the way down is not picked up any more, and a second try can push it into a neighbour.** See 98000259 above.
- The identity check compares coarse colors, height and outline. Apple and lemon look the same to it, so an exchange between those two before the grasp can get through.
- A fish that was tipped over is reported as possibly the wrong object, because its outline has changed.
- When there is no room to place an object, it is lowered again, but it can roll: in 6 of 36 such runs it ended 6 to 17 cm
  from where it started.
- An avocado that turns in the fingers can be reported as the wrong object. The robot stops, which is safe, but the reason is wrong.
- Two objects so close that the camera sees one surface are treated as one.
- The policy cannot tell when recognition chose the wrong object. The verifier catches that afterwards.
- A placement with full recognition passed its physics check in the app but only 1/3 unseen starts, so it was not saved.
- The app preview does not draw the workshop. Its runs are listed, but the 3D view shows the kitchen.
- The scorer fits this parallel jaw. Unchanged, it lifted 71% on the SO-101. Trained on that arm's own grasps, 89%.
- Everything here is simulation. Nothing has run on a real robot.

## Retraining the grasp scorer (issue 30)

A second scorer was trained on more varied shapes, friction, mass and pushes, with the same number of simulated grasps as the
first (304,218). It ties with the first one, so it is not shown to be better. Both ran once on the same 104 fresh scenes,
seeds 61200000 to 61200103, with the correct target given:

| | First scorer | Second scorer | Gained, lost | Exact McNemar |
|---|---|---|---|---|
| Lifts | 97 | 96 | 4, 5 | p = 1.0 |
| Lifts that also pass three of three unseen starts | 87 | 89 | 9, 7 | p = .80 |
| Episodes that disturbed a neighbour | 0 of 395 | 0 of 392 | | |

The rule for going on to the held-out scenes was committed before training (`check` in `scripts/grasp-split.json`). It asks for
at least as many lifts, so the second scorer fails it by one. The held-out scenes were not run. The seven objects wider
than 100 mm went from 4 lifts to 1. Fish went from 6 to 8 and avocado from 7 to 8.

These numbers were measured on the old friction settings, so do not compare them with results from after that fix.

Both scorers can be loaded. The weights file says which one it is, and each one is offered the kind of grasps it learned from.
The first scorer, `grasp-v1.pt`, stays in use where it is installed. A newer one replaces it only by passing the gate in
[policy promotion](POLICY_PROMOTION.md). Only the second kind can be trained further, because the two networks differ.
The other results on this page belong to the first scorer.

## Grasp weights

A fresh G1 installation uses `grasp-v2.pt` for lifts, moves and placements. It is not in Git. This command fetches it, checks its
SHA-256 against `pipeline/training/vision_assets.json` and puts it in `.morpheus/assets/manipulation`:

```bash
python pipeline/training/prepare_vision.py --model manipulation
```

The file belongs to release v0.1.0. If it cannot be fetched or is not the tested one, the command says so and changes nothing.
If the installed file is missing, damaged or a different one, the request is refused before the arm moves, and the page says why.

`python -m pipeline.training.train_grasp` makes new weights. They are not the tested ones, so the app refuses them until
`MORPHEUS_GRASP_MODEL=/full/path/grasp-v2.pt` names the file.

## Reproduce

Weights, datasets and run files stay under `.morpheus`, outside Git.

```bash
python -m pipeline.training.train_grasp
python scripts/benchmark-manipulation.py --split held_out --out .morpheus/manipulation-held-out.jsonl
python scripts/stress-manipulation.py --out .morpheus/manipulation-stress.jsonl
python scripts/benchmark-carry.py --set grid --out .morpheus/carry-grid.jsonl
python scripts/benchmark-carry.py --set fresh --out .morpheus/carry-fresh.jsonl
python -m pytest -q tests/test_manipulation_policy.py tests/test_manipulation_service.py tests/test_carry_monitor.py
```

The full Python suite has 1427 passes. These failures remain:

- Also on the base branch: `test_real_held_out_selection`, `test_held_out_set_and_same_colour_false_accepts` and
  `test_expanded_held_out_set`.
- On a busy machine only, because of time limits: `test_witness_floor_reference_vetoes_a_shallow_surface_under_shared_drift`,
  `test_combined_manipulation_returns_evidence_from_the_same_rollout`,
  `test_actor_data_and_commands_cannot_change_decisions` and
  `test_real_live_semantic_skill_transfers_to_new_distractors_and_order`. All four pass on an idle one.
- From the camera integrity work in pull request 24: both cases of
  `test_track_lock_cli_observes_the_actual_discover_probe`, which also fail there alone, and
  `test_qa_harness_faults_are_read_only_and_issue_no_later_controls`, because `scripts/qa-camera167-mac.py` pins the hashes of
  files that this work changes.
