# Train a motion across robot variants

The local **axis step** benchmark asks a small, measurable question. Given a requested displacement, can an actuator move one joint to that target and slow down? It works on the original MuJoCo model for each variant. The viewer's GLB contains no usable dynamics.

The shared reward uses displacement and terminal velocity. The action adapter translates a normalized target into two consecutive control pulses. An arm may rotate its shoulder, a gripper may pull a tendon and a drone may vary collective thrust. Each model learns its own gains. Walking, balancing, identifying objects, grasping and carrying need their own tasks, observations and acceptance tests. The [SO-101 tabletop and kitchen trainers](TRAINING.md) remain separate.

## Run it locally

Run `python3 scripts/train.py --catalog` to prepare the full pinned catalog and both local services. Allow about 2 GiB for the physics assets. Open the [local library](http://127.0.0.1:5197/?view=robots), select a variant and click **Train one axis**. The result names the axis and shows the six test outcomes. You can download the verified policy and tests as JSON. Unsupported models show the reason. The browser accepts only known catalog IDs.

Use the Python environment from the [training setup](TRAINING.md#so-101-tabletop). The benchmark needs MuJoCo and NumPy. An already prepared SO-101 works without additional downloads.

```sh
mkdir -p .morpheus/qa
python -m pipeline.training.embodiment train so101 --joint shoulder_pan --output .morpheus/qa/shoulder.json
python -m pipeline.training.embodiment import /path/to/trusted/arm.xml --output .morpheus/qa/custom.json
```

Only open trusted local MJCF and its referenced assets. The import command runs locally. It does not upload user files or require a GPU.

For additional variants, set `MORPHEUS_MENAGERIE` or use `--root` with the [pinned Menagerie checkout](ROBOT_LIBRARY.md#rebuild-the-assets). To download a separate copy of the whole catalog, allow roughly 2 GiB of extracted files and use an empty destination.

```sh
export MORPHEUS_MENAGERIE="$PWD/.morpheus/qa/menagerie"
mkdir -p "$MORPHEUS_MENAGERIE"
curl -fsSL https://codeload.github.com/google-deepmind/mujoco_menagerie/tar.gz/526cc497b73413ecd990200b926be9357c6e6b26 \
  | tar -xz -C "$MORPHEUS_MENAGERIE" --strip-components=1

python -m pipeline.training.embodiment audit --output .morpheus/qa/bench-audit.json
python -m pipeline.training.embodiment train franka-emika-panda-hand
python -m pipeline.training.embodiment sweep --output .morpheus/qa/bench.json
python -m pytest -q tests/test_embodiment.py
```

The audit lists model IDs, source paths, candidate joints, pre-existing task profiles and blockers. A candidate still needs training and verification. Use `--joint NAME` to target a specific supported drive. The default selects a measurable axis automatically. A single unverified run exits with status 1. A sweep completes the report even if some entries fail. Check each row's `status` and `reason`. The report records the catalog revision, and callers supply the corresponding assets.

Replay a saved policy at 71% of its calibrated travel from the same reset state.

```python
import json
from pathlib import Path
from pipeline.training.embodiment import MODELS, model_path, replay

row = json.loads(Path(".morpheus/qa/shoulder.json").read_text())["models"][0]
print(replay(model_path(MODELS[row["id"]]), row, .71))
```

## What a pass measures

1. Compile the native MJCF. Reset to the first keyframe when available. For the joint test, disable gravity to isolate actuator dynamics from posture and ground support. Vertical thrust uses the drone's hover keyframe and gravity. Commands respect the model's limits. Unbounded unit motors and slide servos get simulation-only probe caps of ±0.1 and ±0.05 respectively.
2. Probe bounded commands. Reject absent or unstable responses, excessive neutral drift and sampled joint limit violations. Measure travel in metres or radians. Each target is 50–100% of one signed calibration displacement.
3. Use the cross-entropy method to search the two pulse gains. Reward is the negative sum of maximum sampled position error and 20 ms of terminal speed, divided by absolute target travel. For nonlinear responses the trainer can fit separate endpoint commands and interpolate. It uses 21 calibration points to select a policy and pulse duration from 60, 150 and 240 ms per pulse.
4. Reload the model, freeze the selected policy and test six separate target amplitudes. Position must be within 20% of requested travel at the endpoint and about 20 ms earlier. Terminal speed multiplied by 20 ms must be at most 10% of the travel. All 21 calibration points and all six tests must pass. A no-command baseline must fail all six.

## Measured coverage

On the pinned [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26) models with MuJoCo 4.1.0 and training seed 17, **91 of 94** entries passed the axis benchmark. The 91 policies passed **546 of 546** held-out targets. Each policy was tested at a single reset pose on one axis. The same six normalized target fractions were used across models.

| Category | Passed / total |
|---|---:|
| Arms and dual arms | 36 / 36 |
| Hands and grippers | 16 / 16 |
| Humanoids and bipeds | 13 / 13 |
| Mobile manipulators and bases | 14 / 14 |
| Quadrupeds | 9 / 9 |
| Drones | 2 / 2 |
| Biomechanics | 1 / 3 |
| Sensors | 0 / 1 |

The RealSense D435i and IIT SoftFoot models have no actuators. MS-Human-700 requires a muscle activation adapter. No success is inferred for those entries. This test provides no evidence of full-body task success or safe hardware deployment.
