# Run SO-101 training

## Train from the website

Open [Teach → Tabletop arm](https://morpheus-swart.vercel.app/?view=train&robot=so101). Keep the cube and bowl task. No Git checkout is needed.

1. **Browser CPU** runs entirely in the tab. Press **Train and watch**. Keep the page open until the held-out score appears. Use **Try a fresh start** after 20/24 placements, or compare the starting and selected policies. Download weights before leaving. Reloading stops training and clears browser results.
2. For **Local NVIDIA GPU**, **Modal via helper** or **Native CPU**, download **Morpheus Connect** from the trainer. In the download folder run the command displayed on the page, for example `python3 morpheus-connect.py --modal`. Use `--cuda` for a CUDA-capable NVIDIA computer or `--cpu` for native CPU. Windows can use `py` instead of `python3`. Start with Python 3.10+ and internet access. The helper installs uv if needed, an isolated Python 3.12 environment, PyTorch, MuJoCo and the pinned arm under `~/.morpheus/connect`. First setup may download several GB.
3. Keep the terminal open, allow local network access if prompted and continue in the new paired tab. Select the sensor and any starting weights there. Simulated RGB-D requires native compute. Modal uses your own CLI login and credits. Choose the GPU and confirm charges for each job. Check your provider after a disconnect before submitting again. Ctrl+C closes the helper. To pair again, rerun the command. If your browser blocks the connection, stop the helper and add `--local-viewer` to the same command. This serves the live site's public trainer files from the helper on loopback so viewer and trainer share one origin. It still requires internet for the interface. Use the latest helper download.
4. The helper binds only to 127.0.0.1. A random session key travels in a private URL fragment that the page removes. Never share the pairing link. Only the paired origin can use the restricted tabletop API with that key. With the helper, the website receives no Modal credentials. Cloud runs send the simulated task inputs, arm assets, trainer code and optional starting weights to your account. Cloud results are checked locally.

The free path uses MuJoCo 4.1 WebAssembly in a dedicated worker. TypeScript implements clipped PPO with a 9–48–48–3 actor and critic, 40 updates of 48 episodes, eight fixed practice starts and 24 separate checks. PPO adjusts reach, grip and release within a fixed motion sequence. The viewer plays complete measured probe clips while the optimizer progresses. Browser trials use the same simulator as training. Native runs use PyTorch and verify in native CPU MuJoCo even for GPU jobs. Random streams differ across implementations. Scores describe this simulation only.

The browser collision model derives from [MuJoCo Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/robotstudio_so101) under [Apache 2.0](../src/web-arm/LICENSE.txt). After preparing the arm, regenerate with `python -m scripts.export_web_arm`. The generator removes visual geometry and adds the native tabletop. Three.js draws the arm separately.

## Hosted CPU

[Start a hosted run](https://morpheus-swart.vercel.app/?view=train&robot=so101&compute=hosted) or select **Hosted CPU** under **Compute**. Choose simulator state or the simulated RGB-D camera. Press **Train and watch**. The browser can close after the run starts. Return to its URL in the same browser to see progress, compare the before and after replays, download the JSON policy or try a fresh start. Imported weights require explicit confirmation.

The Railway service runs native MuJoCo 4.1 and CPU PyTorch in a separate process. It uses the same pinned SO-101 collision model as the browser. Training runs 1,920 episodes, selects on eight practice starts and evaluates the selected weights on 24 held-out starts. At least 20 placements unlock a fresh trial. Each trial uses a new start and returns a recorded physical rollout. This exercise covers one simulated cube and bowl.

**Capacity and privacy.** The shared service runs one job at a time. If it is busy, choose Browser CPU or try again later. In 15 minutes each visitor can start three training runs and 12 trials. The service allows eight training runs and 40 trials in the same window. The time limits are seven minutes for training and 45 seconds for a trial. Cancel stops the worker. The service retains at most 24 runs in memory, accessible for up to an hour after completion. A restart clears them. Download the weights to keep them.

**Deployment.** Run one Railway replica. Vercel forwards the visitor digest and job through the authenticated gateway. Training does not need Blob storage or a separate API key. The Dockerfile installs the training environment under `/opt/arm` and sets `MORPHEUS_ARM_PYTHON`. The kitchen keeps its original runtime. To test the full gateway with native CPU training in both sensor modes, run `MORPHEUS_TEST_HOSTED_TRAINING=1 .venv-training/bin/python -m pytest -q tests/test_hosted_arm.py` after installing the training requirements.

## Hosted Modal GPU

Use **Modal GPU · API token** to train without installing anything. Read the [token access, billing and optional OAuth instructions](MODAL_OAUTH.md) before entering a dedicated token.

## From a checkout

Install Node 22.12+ with npm and Python 3.10+ or a current Python 3 with uv. Run this in the repository root.

```sh
python3 scripts/train.py
```

The launcher bootstraps uv in an isolated environment if missing, installs the Python 3.12 training environment, prepares the pinned SO-101 arm, installs the frontend dependencies if needed and opens [the workbench](http://127.0.0.1:5197/?view=train&robot=so101). First setup requires network access. Ctrl+C stops both services. Use `--install-only` for preparation or `--no-browser` on a workstation without a browser.

1. Keep **Local CPU** for a first run. Use **Simulator state** for the baseline or **RGB-D camera** for measured observations of marked objects. Choose **Train and watch**.
2. The graph scores the same eight arrangements at every update. The viewer plays complete probe clips as they arrive. The depth inset shows the actual decision frames, with brightness representing range and orange and blue representing the observed markers. A probe can finish after the next update arrives.
3. The final 24 independent trials run on the local CPU, including for cloud jobs. A successful placement requires a two-jaw grasp, lift, release and a stable resting pose inside the bowl. A minimum of 20 placements unlocks **Try a fresh start**. The scan extension also checks contacts with obstacles. Its completion status indicates a finished job, so inspect the actual test count.
4. **Download PPO weights** saves an actor in JSON format. **Import PPO policy** uses compatible weights and the matching sensor mode to initialize training with a fresh optimizer and critic. Imported policies are re-evaluated. The saved file contains no private scene.
5. Use the [Capture desk workflow](SO101_CAMERA.md) for reviewed scan geometry. The separate [actuator bench](EMBODIMENTS.md) supports other catalog variants and trusted local MJCF files. The G1, Go2 and Stretch task workbenches retain their own controllers.

## Compute choices

| Mode | Setup | Execution |
|---|---|---|
| Local CPU | Default | Native MuJoCo and PyTorch, no cloud account |
| Local NVIDIA | `python3 scripts/train.py --cuda` on a compatible CUDA machine | MuJoCo Warp, 48 simultaneous simulations |
| Your Modal account | `python3 scripts/train.py --modal` after authentication | Ephemeral cloud worker and streamed previews |
| Other hardware or cloud | Set `MORPHEUS_WORKERS` before starting | A named command you install and trust |

The native trainer connects through a loopback service. Credentials remain on your machine. The compute selector applies to SO-101 PPO. A CPU-only Mac can submit cloud jobs. GPU choices include L4, L40S, A10, two A100 sizes, H100 and RTX PRO 6000. Availability and model support depend on the host. A GPU run never silently switches to CPU.

For first-time Modal setup, run `python3 scripts/train.py --install-only --modal`, then `.venv-training/bin/modal setup` and follow [Modal authentication](https://modal.com/docs/cli/latest/setup). Run `python3 scripts/train.py --modal`. For Capture, install the Modal client in that worker's environment and start it with `MORPHEUS_MODAL=1`. Each remote submission needs explicit confirmation. Only use accounts and images you trust.

The default Linux image uses Python 3.12, mujoco-core 4.1.0, mujoco-warp 4.2.0, warp-lang 1.20.1, PyTorch 2.15.0 and NumPy 2.x. To supply your own compatible public base image, set `MORPHEUS_MODAL_IMAGE` to a registry reference before startup. Pin the digest and preinstall these dependencies. Morpheus mounts the training code and prepared arm assets. Only geometry needed for physics and optional starting weights accompany a desk job. Geometry can reveal private information even without a raw scan. The raw splat, labels, user instruction and local storage paths stay local.

The worker uses [Modal spawn and an ephemeral queue](https://modal.com/docs/guide/migrate-generators) for updates and an on-demand kernel cache volume. Cancellation requests remote termination. Check the provider dashboard after connection loss. The worker has a 900-second timeout plus provisioning overhead. Billing is by the provider, including startup and other resources. Your account may retain the kernel cache. There is no Morpheus billing service.

### Use another worker

Create a local JSON file such as `~/morpheus-workers.json` outside the checkout. Here is an example for a Linux CUDA workstation with the same repository revision, prepared assets and environment. Configure the SSH host and its keys separately.

```json
{
  "lab": ["ssh", "-T", "-o", "BatchMode=yes", "gpu-lab", "cd /opt/Morpheus && .venv-training/bin/python -m pipeline.training.compute"]
}
```

```sh
MORPHEUS_WORKERS="$HOME/morpheus-workers.json" python3 scripts/train.py
```

The browser can select a registered name only. Command arguments come from local operator configuration. The command can also be a wrapper for a container image, a different scheduler or a custom learning algorithm. Keep credentials out of command arguments. On termination, custom wrappers must stop any remote resources they started.

Each command receives one newline-terminated JSON object on stdin. Its fields are `format` (`morpheus.so101.ppo.v1`), `sensor` (`state` or `camera`), `seed`, `updates`, optional `desk` and `initial` (an actor or null). Write one JSON object per line on stdout and logs on stderr. Send optional `hardware`, then `point` and `clip` together for update 0 through the requested count, then a final object with `best`, `policy` and optional `seconds`. See [the reference worker](../pipeline/training/compute.py) and [PPO reporting](../pipeline/training/so101_ppo.py). The parent validates messages, requires all updates, and independently evaluates the returned actor. A policy is a matching format and sensor plus six weight/bias arrays for the 9 → 48 → 48 → 3 actor. The importer rejects incompatible shapes and nonfinite values. ACT, VLA and unrelated network architectures need their own observation, action and verification adapters.

## Compare compute

```sh
.venv-training/bin/python -m pipeline.training.benchmark_compute cpu
# Optional paid benchmark, using your own Modal account
.venv-training/bin/python -m pipeline.training.benchmark_compute L4 L40S --paid
# Test a downloaded tabletop policy on 256 new arrangements
.venv-training/bin/python -m pipeline.training.check_policy /path/to/policy.json
```

The commands print JSON lines. Use the same seed, updates and sensor mode for each device. The state-based run below used seed 17, 40 PPO updates, 48 episodes per update, the same eight selection arrangements and 24 local held-out starts. Times include setup within the job, cloud startup, training, selection, return of weights and verification. Installation time is excluded. GPU caches were available on the repeated benchmark. Timings are observations on shared machines, and GPU execution varies across runs.

| Device | First update | End to end | Lifted | Placed | Mean final error |
|---|---:|---:|---:|---:|---:|
| Apple Silicon CPU, one torch thread | 4.2 s | 28.3 s | 24 | 23 | 4.92 mm |
| Modal L4 | 65.8 s | 103.7 s | 24 | 23 | 2.99 mm |
| Modal L40S | 32.7 s | 57.8 s | 24 | 24 | 1.86 mm |

On earlier runs the L4 placed 24 and the L40S placed 23. That one placement difference is weak evidence for ranking GPUs. Compilation alone took several minutes on a cold cache. In the repeated runs, 334 of 1,920 L4 episodes and 351 L40S episodes reached a finite solver or line-search iteration cap during at least one step. The worker reports those counts and rejects hard overflows. Local evaluation checks the actual returned policy.

A separate live L40S run passed the 24 starts but missed a new attempt at seed 422638. That frozen policy lifted 256/256 and placed 254/256 in a separate sweep starting at 900000, missing 900032 and 900208. These are simulated arrangements of one fixture. They establish neither real-world grasp reliability nor safety.

For this three-decision task, local CPU is the fastest and least expensive default tested. The GPU runs the batched physics and optimization. Native probe scoring and camera readback still cost CPU time. Larger tasks require a fresh benchmark. See [Modal's published rates](https://modal.com/pricing) for current per-second costs.
