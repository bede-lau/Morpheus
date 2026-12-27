# Adding a robot to the grasping pipeline

The policy, the recognition, the trainer, the safety stops and the verifier are shared. A new robot supplies four things.
The G1 (`policy_rig.py`) and the SO-101 (`so101_rig.py`, `so101_bench.py`) are the two examples. Everything here is
simulation only.

## 1. A rig

A `Rig` is all that the policy knows about the robot. Fill in the reach, speeds, jaw opening, home position and the boxes that
bound the hand. A plain two-finger hand that points forward needs nothing else. Override a method only where the hand differs:

| Override | When | SO-101 |
|---|---|---|
| `reaches(grasps)`, `nearest(tool)` | Reach is not a box | A ring around the pan axis, checked with the arm's own joint limits |
| `hand(tool, yaw)` | The hand changes shape or tilts as it moves | The fingers lean outward far from the base |
| `arm(tool, yaw)` | The camera sees the rest of the arm | Four links |
| `wind(grasp)` | The wrist cannot turn all the way round | An end stop leaves a gap of about 40° |
| `aside(tool)` | Drawing back is not "toward the robot" | Toward the pan axis |
| `pace(current, following, dt)` | A joint can be slower than the tool limit | No joint exceeds 3 rad/s |
| `trail` | The hand follows its command at another rate than the G1's | Almost at once, so 0 |
| `on_hand(points, tool, yaw, jaw, margin)` | The fingers do not close evenly from both sides | One finger rotates about its hinge, the rest shifts sideways |
| `mirrored`, `depth`, `rise` | One finger moves, or the palm is above the object | One moving jaw, 4.4 cm under the palm, 10.5 cm lift |

`trail` and `on_hand` are for issue 33's carry monitor, which is not in this branch.

Keep this file free of simulator imports. It may use only what the real robot would know.

## 2. A bench

The simulation needs the members of `So101Bench`: `command`, `signals`, `drive`, `telemetry`, `reset`, `frame`, plus `sides`
(geom to finger) and `body_geoms` (every other solid of the robot). Use `add_props` so that all robots meet the same objects.

`telemetry` may only say which solids are fingers and which way the robot faces. It must not override
`LiftTelemetry.evaluate`, and a test checks that.

## 3. Two entries

- `robots.py`: the rig, the bench, the camera pose and the volume where objects may be. The request service, the benchmark and
  the saved skills then accept the robot by name.
- `ROBOTS` in `train_grasp.py`: the same rig and bench, plus how to scatter training objects within reach.

## 4. Its own weights

```bash
python -m unittest tests.test_rig_contract
python -m pipeline.training.train_grasp --robot NAME
python scripts/benchmark-robots.py --robots NAME --weights own --out .morpheus/training/robots/NAME.jsonl
```

`tests/test_rig_contract.py` builds its cases from `robots.py`, so a listed robot is tested without writing a test. It checks
that limits hold, every accepted grasp can be driven to, the simulated hand is where the rig says, objects are in view at both
stations, a healthy run ends in a verified lift, and **no command follows a lost or stale camera**.
