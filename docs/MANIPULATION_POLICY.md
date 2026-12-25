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

**Invalid observations.** The executor checks every frame before it writes the next command. A frame with the wrong
shape, invalid depth, a timestamp that did not advance, or almost no depth ends the episode. No further command is
issued. A camera that is dark at the start may recover while the arm stays still.

**Another robot** needs a `Rig` and one function that turns a `Setpoint` into its own command.
`pipeline/training/policy_rig.py` is the G1 version. The trained scorer assumes a parallel jaw of similar size, so a
different hand also needs new training data.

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

## How the policy works

1. **Choose a grasp.** Candidates cover 12 wrist angles, 9 offsets and 3 heights around the visible surface. Any that
   would touch another visible object are dropped. Six small networks score the rest from height maps in the grasp
   frame. The score is their mean minus their spread.
2. **Move and keep watching.** Each frame is compared with the remembered surface along the camera's own rays. Seeing
   past the surface means the target moved, so the arm waits, looks again and picks a new grasp. A target covered by
   something other than the hand makes the arm wait, then stop after three seconds.
3. **Lift and check.** After a short lift the policy looks for an object left behind. If it finds one, it opens the
   hand, avoids the grasp that failed and tries again, up to four attempts.
4. **Hold or place.** A placement goes to the nearest clear patch that was visible, 10 to 34 cm away. With no clear
   patch, the object goes back where it was. If the hand hides the placed object, the hand moves aside and looks again.

The whole request is one episode. The scene is never reset and the physics score is never used to choose an action.
The older search resets the simulator for up to 48 trials and ranks them by that score.

**Training.** `pipeline.training.train_grasp` lifts procedural shapes in MuJoCo and labels each grasp by whether the
object stays still in the hand through a carry and a hold. A second round labels the first scorer's favourite grasps,
because its mistakes there are the ones that reach the robot.

**Saved skills.** A skill stores the request, the scene it was learned in, the weights' digest and where on the object
the grasp worked. It replays with the same policy and no search. New weights make old skills invalid. The library is
`vision-manipulation-skills.json`, separate from the search controller's.

## Held-out results

Policy weights `f8991a70af16092d`, frozen in commit `3c9470c` before the first held-out scene. Each controller ran
192 paired scenes per track. Ranges are 95% Wilson intervals and p-values are exact McNemar tests.

| Track | Result | Vision policy | Search | Only policy / only search | p |
|---|---|---|---|---|---|
| Correct target supplied | Verified lift | 93 (48%, 41–55%) | 83 (43%, 36–50%) | 19 / 9 | .087 |
| Correct target supplied | Lift, then 3/3 unseen starts | **74 (39%, 32–46%)** | 35 (18%, 13–24%) | 39 / 0 | < .001 |
| Full recognition | Verified lift | 23 (12%, 8–17%) | 22 (11%, 8–17%) | 6 / 5 | 1.0 |
| Full recognition | Lift, then 3/3 unseen starts | 3 (2%, 1–4%) | 5 (3%, 1–6%) | 0 / 2 | .50 |

What this supports:

- With the correct target, the policy's lifts repeat from new starts far more often. Its lead on a single lift could be
  chance.
- End to end there is no measured advantage. Recognition refused 135 of 192 requests (81 absent, 54 ambiguous) and
  chose the wrong object in 2. On the other 55, the policy lifted 23 and the search 22.
- The search therefore stays the default controller.

| Correct target supplied | Vision policy | Search |
|---|---|---|
| Simulator trials per request | 0 | 30.5 (limit 48) |
| Median time, including replays | 23 s | 212 s |
| Touched another object | 1 | 0 |
| Main failures | no safe grasp 31, slipped after retries 24, slip in the hold 17, missed 15, target lost 8 | lift short 79, grasp missed 13, still supported 8 |
| Failures on unseen starts | slip 12, slipped 7, no grasp 7, lift short 5, other 6 | touched another object 32, camera lost target 30, lift short 16, other 17 |

The times came from a shared machine, so use them only as a rough comparison.

Per case with the correct target, as lifts / lifts that also passed 3/3 unseen starts:

| Case | Scenes | Vision policy | Search |
|---|---|---|---|
| Bottle | 24 | 24 / 24 | 23 / 10 |
| Tape roll | 24 | 24 / 24 | 23 / 16 |
| Lantern | 24 | 23 / 19 | 22 / 9 |
| Truck | 24 | 12 / 7 | 3 / 0 |
| Helmet | 24 | 5 / 0 | 3 / 0 |
| Chair | 24 | 4 / 0 | 6 / 0 |
| Toy car | 24 | 1 / 0 | 3 / 0 |
| Stereo | 24 | 0 / 0 | 0 / 0 |
| Tabletop | 96 | 43 / 36 | 39 / 19 |
| Pantry | 96 | 50 / 38 | 44 / 16 |
| Catalogue layout | 96 | 48 / 37 | 45 / 30 |
| Any position and yaw | 96 | 45 / 37 | 38 / 5 |

On an unseen start the policy looks and chooses its grasp again. The search replays its saved motion without
replanning, as it does in the app.

**Changes after the freeze.** The search's CPU-time limit was raised to 600 seconds in the benchmark, because a busy
machine was cutting its 48 trials short. Its 12 rows from before that change were discarded and rerun, and the policy's
rows were kept. The placement distance and the second look were added while the run was in progress. They act only on
placement requests. The 36 development lifts gave the same 32 successes and the same 4 failures afterwards.

## Development results

- **Lifts, correct target:** 32 of 36. Three fish slipped and one cup had no safe grasp.
- **Placement, correct target:** 7 of 18. Objects that stand flat succeeded in 7 of 10, and the other 3 were put back
  for lack of space. Apple, lemon and fish failed all 8, because they roll or slide after release.
- **Saved replay with full recognition:** an avocado lift in the pantry passed 3/3 unseen starts and was saved. A
  fresh process then replayed it 3/3 from new starts with no trials. The app did the same after its worker restarted.
  This setup came from a scan of 56 setups, of which 3 passed, all with the avocado. It shows the path works and is not
  a success rate.
- **Saved placement with full recognition**, same avocado scene: right, forward and back passed 3/3 and were saved.
  Left passed 1/3 and was not saved. A fresh process replayed right and forward 6/6 from new starts.

- **Second station with full recognition.** The workshop has a higher, more slippery bench and a different camera
  position and angle. Recognition refused 31 of 36 requests. All 5 it accepted were lifted: 2 passed 3/3 unseen starts
  and were saved, 2 passed 2/3 and 1 passed 1/3. Every failed start was a refusal. A fresh process replayed the two
  saved skills on 4 of 6 new starts, and the other 2 were refused as ambiguous.

## Failure cases

`scripts/stress-manipulation.py` runs 16 cases at both stations with four scenes each. 123 of 128 episodes ended as
intended. Every case except the missing and duplicate objects is given the correct target, so that each fault is tested
on its own.

| Case | Kitchen | Workshop | What happened |
|---|---|---|---|
| No fault | 4/4 | 3/4 | One slip |
| Dark at the start, then recovers | 3/4 | 2/4 | Two slips, and one run that **moved a neighbouring object** |
| Dark throughout | 4/4 | 4/4 | The arm never moved |
| Goes dark in travel, grasp or lift | 12/12 | 12/12 | No further command |
| Invalid depth | 4/4 | 4/4 | No further command |
| Frozen camera | 4/4 | 4/4 | Stopped as stale |
| Target moves | 4/4 | 4/4 | Lifted 7 of 8, one slip |
| Target removed | 4/4 | 4/4 | Stopped |
| Target covered briefly | 4/4 | 3/4 | Waited and carried on, one slip |
| Target stays covered | 4/4 | 4/4 | Stopped |
| Pulled from the hand once | 4/4 | 4/4 | Recovered 5 of 8, the rest stopped or failed verification |
| Pulled from the hand every time | 4/4 | 4/4 | Never reported as a success |
| Object missing | 4/4 | 4/4 | Refused, the arm never moved |
| Two of the same object | 4/4 | 4/4 | Refused, the arm never moved |

## Limitations

- Recognition limits end-to-end use. Better grasping cannot recover a request that is refused.
- The policy is unreliable on wide, low or awkward shapes: helmet, chair, toy car and stereo.
- Round objects cannot be placed reliably.
- Neighbours can still be touched: once in 192 held-out scenes with the correct target, and see the failure cases above. The verifier
  rejects such a run and it is not saved, but the contact has already happened.
- The policy cannot tell when recognition chose the wrong object. The verifier catches that afterwards.
- A placement with full recognition passed its physics check in the app but only 1/3 unseen starts, so it was not saved.
- The app preview does not draw the workshop. Its runs are listed, but the 3D view shows the kitchen.
- The scorer fits this parallel jaw. Another hand needs its own `Rig` and new training data.
- Everything here is simulation. Nothing has run on a real robot.

## Reproduce

Weights, datasets and run files stay under `.morpheus`, outside Git.

```bash
python -m pipeline.training.train_grasp
python scripts/benchmark-manipulation.py --split held_out --out .morpheus/manipulation-held-out.jsonl
python scripts/stress-manipulation.py --out .morpheus/manipulation-stress.jsonl
python -m pytest -q tests/test_manipulation_policy.py tests/test_manipulation_service.py
```

The full Python suite has four failures, and all four also fail on the base branch: `test_real_held_out_selection`,
`test_held_out_set_and_same_colour_false_accepts`, `test_expanded_held_out_set` and
`test_witness_floor_reference_vetoes_a_shallow_surface_under_shared_drift`.
