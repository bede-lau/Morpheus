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
Neither was changed.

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
4. **Hold or place.** A placement goes to the nearest clear patch that was visible. With no clear patch, the object
   goes back where it was.

The whole request is one episode. The scene is never reset and the physics score is never used to choose an action.
The older search resets the simulator for up to 48 trials and ranks them by that score.

**Training.** `pipeline.training.train_grasp` lifts procedural shapes in MuJoCo and labels each grasp by whether the
object stays still in the hand through a carry and a hold. A second round labels the first scorer's favourite grasps,
because its mistakes there are the ones that reach the robot.

**Saved skills.** A skill stores the request, the scene it was learned in, the weights' digest and where on the object
the grasp worked. It replays with the same policy and no search. New weights make old skills invalid. The library is
`vision-manipulation-skills.json`, separate from the search controller's.

## Reproduce

Weights, datasets and run files stay under `.morpheus`, outside Git.

```bash
python -m pipeline.training.train_grasp
python scripts/benchmark-manipulation.py --split held_out --out .morpheus/manipulation-held-out.jsonl
python scripts/stress-manipulation.py --out .morpheus/manipulation-stress.jsonl
python -m pytest -q tests/test_manipulation_policy.py tests/test_manipulation_service.py
```
