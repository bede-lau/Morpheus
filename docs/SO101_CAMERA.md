# SO-101 camera observations

Choose CPU and camera observations for the SO-101 pick-and-place task, or run the following after [preparing the arm](TRAINING.md#so-101-tabletop). No display, OpenGL context, camera hardware or cloud account is needed.

```python
import torch
from pipeline.training import compute

torch.set_num_threads(1)
setup = {"device": "cpu", "sensor": "camera"}

def report(point, episode):
    print(point["update"], point["placed"], episode["camera"]["failure"])

actor, best, history, trials = compute.train(report, lambda: None, setup)
print(best, sum(t["placed"] for t in trials), len(trials))
```

For a measured desk pass `desk=cfg` to `compute.train`, where `cfg` is the reviewed plan returned by [the capture extension](../extensions/capture/arm.py). Keep the desk revision and sensor mode alongside the policy. The actor still uses the task's three calibrated motion primitives, so a change in camera mounting or target geometry needs another validation run.

## Use the desk viewer

1. Follow the [Capture setup](../extensions/capture/README.md), run `python -m extensions.capture.server` and open [Capture](http://127.0.0.1:8791/).
2. Choose **Try SO-101 desk** for a synthetic scan. Select the orange block, the blue bowl and 35 g.
3. Choose **Local CPU** and **RGB-D camera**, then **Train and watch**. The graph shows the eight selection starts. The animation shows the latest complete probe. **Stop** cancels the active job.
4. After training, compare **Before** and **Replay policy**. Download **Reusable policy JSON** and load it under **Start from a policy** with matching observations to continue from the saved actor weights. Each run starts a fresh critic and optimizer. The separate PyTorch archive includes the local scene configuration and should be kept private.

Local CUDA appears when the capture Python environment has Torch CUDA and MuJoCo Warp. Modal additionally needs its client and authentication, plus explicit operator enablement with `MORPHEUS_MODAL=1`. A local `MORPHEUS_WORKERS` profile can register a trusted custom worker. The browser requires confirmation before each remote run. The task payload includes desk dimensions, arm placement, collision geometry, mass and any selected actor weights. Raw splats, object names and the text prompt stay local. Only register workers and images you trust. Charges may apply even when a job is cancelled.

## What the actor sees

1. Before reach, grasp and carry, an off-axis pinhole camera samples the scene using MuJoCo rays. The nearest visible collision surface supplies range and a flat synthetic color. This headless renderer includes the gripper and desk obstacles. The pickup is painted orange and the bowl rim blue in the synthetic image.
2. [The estimator](../pipeline/training/so101_camera.py) takes only RGB, radial range, camera calibration and known object dimensions. It projects the visible pickup top into the arm frame and fits a circle to rim pixels. Missing pixels, a poorly fitted rim or insufficient visibility block further native motion for that attempt. The report records a failure instead of substituting exact coordinates.
3. The nine actor inputs combine a three-value phase indicator, estimated pickup Y and X, estimated bowl X, estimated pickup height, and measured pan and jaw joints. The network receives these features rather than raw images. Native contact, lift, release, stability and desk collision checks still determine success independently of the image estimates.

The seeded perturbations include camera displacement (0.35 mm standard deviation per axis), range noise (0.45 mm standard deviation), 0–4% depth dropout, 0.78–1.02 brightness gain and 0.9–1.1× jaw sliding friction. The underlying task also varies object placement. Repeating a seed reproduces calibration, noise and friction.

Each episode's `camera` record contains `failure`, `gripScale` and per-phase `readings`. The latter contain estimated pickup and bowl coordinates in metres and the number of pickup and rim pixels used. Read the 24 held-out starts separately from the eight starts used to select the checkpoint.

## Scope and checks

This experiment assumes calibrated, color-marked simulated objects. A scan supplies the desk layout and collision shapes. Its original surface textures do not drive the policy. The setup does not establish performance with arbitrary real-world colors, camera calibrations or physical hardware.

Complete the [Capture setup](../extensions/capture/README.md) first. In a second terminal at the repository root, run the tests with Capture’s Python environment.

```sh
.morpheus/capture-env/bin/python -m pytest -q tests/test_so101_camera.py tests/test_so101.py extensions/capture/test_arm.py extensions/capture/test_arm_compute.py
```

The checks cover noisy pose estimates, corrupt simulator observations, missing depth and masks, open jaws, obstacle collisions, repeated seeds and learning on held-out starts.

In a local CPU check with training seed 17 and 40 updates, the practice table selected update 33 and placed 24 of 24 held-out cubes. The reconstructed synthetic desk selected update 12 and placed 23 of 24 with no perception stops. The latter result was reproduced through the Capture API. These are single-seed simulation checks on two related layouts.
