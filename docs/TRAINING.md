# Train a robot in Morpheus

Open **Space → Import a scan**, choose your Gaussian splat, then [check your room and train a route](ARCHITECTURE_GOAL.md#train-in-a-splat). You can also [import measured JSON](ARCHITECTURE_GOAL.md#try-a-measured-room). Both workflows run locally with G1 or Go2 and require no model key.

In **Teach → Walk a route**, choose **Rustic kitchen** for the [mapped kitchen demo](http://127.0.0.1:5197/?view=train&room=kitchen). Use **Practice area** for the original standalone training tasks. Both run locally in MuJoCo 4.1.0. The separate cinematic demo still plays its saved rollouts.

## SO-101 tabletop

**From the website** — [open the tabletop trainer](https://morpheus-swart.vercel.app/?view=train&robot=so101) and press **Train and watch** for free in-tab PPO. [Hosted CPU](PORTABLE_TRAINING.md#hosted-cpu) runs training on the server with simulator state or RGB-D. [Choose compute](PORTABLE_TRAINING.md#train-from-the-website) for native CPU, local NVIDIA or Modal. This route supports the cube and bowl simulation only.

**From a checkout** — run `python3 scripts/train.py` with Node 22.12+ installed. This sets up a Python 3.12 environment, downloads the arm and starts the two local services. See [compute choices and costs](PORTABLE_TRAINING.md), [camera observations](SO101_CAMERA.md) and [training other variants](EMBODIMENTS.md). The manual instructions below still work.

Open [Train SO-101](http://127.0.0.1:5197/?view=train&robot=so101) or select **SO-101 · Tabletop** under **Teach → Tabletop arm**. Enter “Pick up a cube and place it in a bowl” and choose **Train and watch**. This local task runs on CPU without an API key. The prompt parser accepts variations of that single task and requests clarification for unsupported steps.

From a fresh local checkout with the training files, install dependencies and prepare just [the pinned Menagerie SO-101](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/robotstudio_so101).

```sh
uv venv --python 3.12 .venv-training
uv pip install --python .venv-training/bin/python -r requirements-training.txt
.venv-training/bin/python -m pipeline.training.prepare --so101
.venv-training/bin/python -m pipeline.training.server
```

This task trains its own cube policy. For the camera-based grasping that the SO-101 shares with the G1, see [the SO-101 setup and results](SO101_MANIPULATION.md). To install, roll back or resume a policy version offline, see [policy bundles](POLICY_BUNDLES.md).

Run `npm ci` and `npm run dev -- --port 5197` in a second terminal. The default worker on port 8097 serves all four robots. To keep an existing kitchen worker running independently, set `MORPHEUS_ARM_PORT=8098` in the ignored `.env.development.local` and start a second worker with `MORPHEUS_TRAINING_PORT=8098 .venv-training/bin/python -m pipeline.training.server`. Remove the override when returning to one worker.

Unless you import a policy, the arm starts with random network weights using seed 17. Each CPU PPO update samples 48 native MuJoCo episodes with randomized cube and bowl positions. The actor and critic each have two 48-unit tanh layers and three phase outputs. Both modes observe the phase and measured joint state. Simulator state supplies object coordinates directly. RGB-D mode estimates positions from the simulated camera. The actor chooses a pickup angle, jaw closure and carry angle in sequence. A fixed trajectory interpolator handles the remaining motion, including the lift and gripper opening. Learning uses measured alignment, contact, height, transport error and placement rewards. The table, 36 mm cube and straight-sided bowl are a local practice fixture with assumed dynamics.

The chart tracks eight fixed evaluation starts after every update. While the optimizer runs, the viewer plays the newest available probe from one consistent start at 2× speed, switching only between complete attempts. The chart may advance ahead of the displayed attempt. After 40 updates, the highest placement count wins, with ties broken by lifts and then mean placement error. A separate 24-start test gates **Try a fresh start** at 80%. This button runs the selected network on a new arrangement and streams physics state to the viewer. **Before training** and **Selected policy** replay the same start at 1× speed.

Passing requires both jaws to maintain contact while the cube is raised by more than 32 mm for 100 ms. The released cube must then rest against the bowl bottom for 300 ms, with low linear and angular velocity and its bounding sphere inside the rim. No weld or object teleport is used. These results apply only to this narrow simulated distribution.

Runs save `policy.json`, `so101-ppo.pt`, `events.jsonl` and `report.json` under `.morpheus/training/<run-id>/`. Completed reports remain viewable after a restart. Retrain to launch new trials after a worker restart. Run `.venv-training/bin/python -m pytest -q tests/test_so101.py` for the physical and learning checks.

## Train in the Rustic kitchen

For first-person object recognition, moving targets and partial scan tests, see [Kitchen vision](KITCHEN_VISION.md).

Select an object under **Mapped in this scan** to inspect it. Use **Reset view** to return to the robot. Enter a task and choose **Train and watch**. The plan is reviewed, a policy is trained on the requested transitions, and the activity panel records the error change and PPO updates. During the four accelerated checks the viewer samples simulated poses. A qualified policy starts a fresh live run automatically. Pause, nudge, slow down, resume, cancel and run again are available. Reloading a saved run never starts one automatically.

| Robot | Example request | What the verifier checks |
| --- | --- | --- |
| G1 | Walk to the bowl, wait one second, then go to the sink. | Stop alongside each target in the aisle and maintain the hold. |
| Go2 | Visit the cup, then the bowl, pause for one second, go to the plate and return to the start. | Visit the shelf cup, west bowl and fruit plate in order, then back up to the start. |
| Stretch | Push the bowl 6 cm, wait one second, then push it another 6 cm. | Contact the simulated bowl and slide it to the 6 cm and 12 cm marks without tipping. |

The gold ring identifies a mapped object. The green ring marks the current goal for the robot or bowl. Coordinates are metres in the room frame with estimated scale. Walking starts at (2.02, −0.91) and follows the clear aisle in the positive Y direction, reversing as needed. Each named goal projects the object's Y coordinate onto the aisle. These are stops alongside objects. There is no physical grasp, turning to face each item or free exploration of other rooms. Stretch starts beside the bowl. It uses a simulated replacement and a level counter contact patch. A small rendered board covers the hole left when masking the scanned bowl.

The room is the World Labs Rustic kitchen sample. Its 500k Gaussian splat provides the appearance. Training reads saved multi-view detections from `public/discovery/report.json` for the bowl and plate, the registered shelf cup from `output/simready/scene.json`, and the reviewed sink anchor from `output/kitchen/landmark-review.json`. These are four selected landmarks. The app does not run fresh camera inference or detect arbitrary new objects. The simulator supplies the robot pose. Room coordinates, measured positions and target positions are retained with each completed action. For a task that includes a moving floor target, use **Check camera-guided task** from this same task box, then open the first-person view. See [the camera-guided task walkthrough](KITCHEN_VISION.md#start-from-the-kitchen-training-box).

The companion mesh supplies a 5 cm floor grid. The code checks the scan and mesh hashes, matches the scene transform, checks the central aisle for clearance, and constructs conservative collision boxes from groups of four cross-sections. The simulated floor is level. Rendering uses the fitted plane to follow the visual slope. This is an approximation of the accessible kitchen aisle. Rebuild the map and review the landmarks before using a different capture.

For a new checkout, run `npm run fetch-sample` and `.venv/bin/python -m pipeline.room_mesh` with the original project dependencies installed to create `output/kitchen/mesh-grid.npz`. Then start the training services below. The kitchen tests require the scan, collision grid and prepared robot assets. Run `.venv-training/bin/python -m pytest -q tests/test_training_kitchen.py` offline. With both services running, `.venv-training/bin/python scripts/training-browser.py --kitchen` exercises the paid browser flow for all three robots. Apple Silicon uses Metal for this rendering test.

## Practice area

| Robot | Try typing | Physical acceptance test |
| --- | --- | --- |
| Unitree G1 | Walk halfway to the mug, wait one second, approach it, back up halfway, then approach it again. | Stop near a floor marker 55 cm before the object, upright and without touching it. |
| Unitree Go2 | Make three round trips to the bowl. | Visit the marker, then back up to the starting zone. A one-way approach also works. |
| Stretch 3 | Push the bowl 6 cm, wait one second, push another 6 cm, wait one second, then push the final 6 cm. | Use the arm to push the bowl 18 cm along the table, with measured robot contact, no table strike and no tip. |

Use up to 4,096 characters and 12 ordered steps with one object. Both walkers can approach, stop halfway and return home. Stretch can slide one bowl to increasing distances of 6, 12 or 18 cm from the original position. Explicit holds last 1–5 whole seconds. Unsupported requests such as switching objects, grasping, lifting, waiting for a signal or branching on a condition need revision. The input stays intact if it exceeds the limit.

Select **Train in simulation**. The facilitator asks you to revise unsupported requests. If all checks pass, choose a simulation speed and **Start live run**. Drag to orbit and scroll to zoom. Try **Nudge robot** or **Nudge bowl**. Type “slow down”, “normal speed”, “pause”, “resume” or “cancel”. On the approach, “stop farther away” adds 15 cm of clearance. For Stretch, “push it farther” moves the marker another 3.5 cm. A marker change can happen once. Pause freezes simulation time. Cancel ends the run. An OpenAI request already sent may still be billed.

## Engineering plan and evidence

1. **Lock the task before generating programs.** [Prompt2Policy](https://github.com/krafton-ai/Prompt2Policy) implements clarification, PPO and automated judging on benchmark environments. [RoboGen](https://github.com/Genesis-Embodied-AI/RoboGen) generates scenes and skill supervision. Both leave robot integration work here. [ARPG, November 2026](https://arxiv.org/abs/2611.04974) shows why the environment, action and reward definitions must agree. Sol selects an allowed robot, action and object combination. The server checks the vocabulary, object, transitions, explicit trip counts and numbered steps. A separate orchestrator call compares the original text with the entire ordered plan before commissioning any code. These checks reduce omissions. Two model decisions cannot guarantee that every free-form sentence is interpreted correctly.
2. **Constrain specialist code.** Sol coordinates three concurrent Terra calls. They write one restricted statement each for scene parameters, reward terms and PPO architecture/settings. The compiler checks operations, types and numeric bounds. Python imports, file access and arbitrary execution are unavailable. The physics adapter loads pinned bodies and a convex hull from the selected NVIDIA mesh. [SR-Platform](https://arxiv.org/abs/2605.14700) also stages asset choice and scene assembly. A new skill still needs a trusted adapter and test.
3. **Train the smallest policy that controls the task.** A feedback controller labels 3,072 states. A student network learns velocity and steering, or arm extension speed. A separate value network estimates returns during clipped PPO. Reduced dynamics support fast randomized rollouts on CPU. Full robot dynamics determine acceptance. [RoM-Nav](https://arxiv.org/abs/2609.19272) and [HU2NUT, December 2026](https://arxiv.org/abs/2612.12609) motivate the separation of task decisions and locomotion. Walking weights stay fixed.
4. **Judge separately.** [Eureka](https://arxiv.org/abs/2310.12931) motivates reward programming with measured feedback. A prompt alone cannot establish success. The verifier checks simulator state for half a second, with navigation error below 14.5 cm or bowl error at most 1.4 cm, bounded drift, and failure on lost balance. Four fresh starts cover clean motion, a brief force pulse, a speed change and both. If any fail, a Sol critic sees the results and commissions one revision. Failed attempts remain on disk. Four trials are a smoke test, not a reliability estimate.
5. **Keep changes local and immediate.** The service applies validated commands under the simulation lock. A 120-character limit rejects oversized edits. A declined instruction is logged separately and the resulting live run can only be marked partial if the original task succeeds. [Tripwire](https://arxiv.org/abs/2611.27182) motivates monitoring between model turns. New goals, disturbances outside the tested range, arbitrary language edits, obstacle avoidance and fall recovery require separate tests. This is simulation only. There is no physical robot connection.
6. **Defer larger models.** The simulator already supplies pose and contacts. [LIBERO-Plus](https://arxiv.org/abs/2510.13626) documents VLA sensitivity to changes in the scene. [ProWorld](https://arxiv.org/abs/2610.15294) studies learned alternatives for costly evaluation. Revisit vision when the policy must infer state from cameras. Revisit a world model if measured simulator throughput becomes limiting. [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) has a [Go2 training example](https://genesis-world.readthedocs.io/en/latest/user_guide/policy_training/examples/locomotion.html). Keeping MuJoCo preserves a single target for checkpoint and contact validation.

## Run locally

Use Python 3.12 in a separate environment. The legacy project environment stays on its original dependency versions. From the repository root, with OPENAI_API_KEY already set in the server shell, run

```sh
uv venv --python 3.12 .venv-training
uv pip install --python .venv-training/bin/python -r requirements-training.txt
.venv-training/bin/python -m pipeline.training.prepare
.venv-training/bin/python -m pipeline.training.server
```

In a second terminal, run

```sh
npm ci
env -u OPENAI_API_KEY npm run dev -- --port 5197 --strictPort
```

Open [the training workbench](http://127.0.0.1:5197/?view=train). The API listens on loopback port 8097. The Vite proxy forwards only the training route to it. Use this on a trusted local machine. Keep the key out of Vite variables. The facilitator sends task text to OpenAI. Subsequent agents receive the task contract, briefs or trial results. Meshes, images and keys stay out of prompts. Run reports contain task text, model outputs and usage, so keep them private.

The default model names are `gpt-6.2-sol` and `gpt-6.1-terra`. Set MORPHEUS_SOL and MORPHEUS_TERRA on the server to override. A facilitator refinement uses one API call. A coverage rejection uses two. A successful first attempt uses five. The maximum is nine per submitted training job, 900 output tokens per call, one active worker, two attempts and a five-minute cooperative timeout per training or live run. Replaying a qualified policy and intervening use zero model calls. Training runs on the Mac CPU. There is no GPU rental, scheduled job, LoRA or LLM fine-tuning.

Each run writes `events.jsonl`, a policy checkpoint per attempt and `report.json` under `.morpheus/training/<id>/`. The eight most recent in-memory jobs can be operated. Older reports and reports from previous processes open read-only. Each verified live step is saved by atomic file replacement. After a crash, opening an active report marks it interrupted. Its policy cannot resume automatically. Start a new training job to create an interactive session.

## How a run is checked

Each step uses the same MuJoCo world and simulation clock. A fresh target is computed from the current state after a nudge, speed change or accepted marker change. If a walking target moves more than 2.5 cm inside the test lane, the controller tracks its new position. Larger changes outside the lane stop the trial. The walker stays upright and clear of the object. Stretch slows near each mark and needs measured contact. Its one-way push cannot retrieve a bowl that has overshot the target.

A move needs 25 consecutive 20 ms samples in range. An explicit hold adds its own full window. The test checks the span of all measured positions and drift between the first and last five samples. Maximum span and drift are 7.8 and 4.7 cm for locomotion and 9 and 7 mm for the bowl. Every move records its index, action, elapsed time, hold duration, target, measured position, error and contact. The qualification gate rechecks the evidence against the approved sequence and expected interventions. After a failed attempt, the next training batch includes 512 nearby samples from the measured failure observations. Verification uses fresh starts. A health fault ends the attempt.

## Simulated faults and hardware assumptions

The simulation checks an injected telemetry sample before each control step. Normal temperatures are synthetic constants. The model does not infer heat from load, current or cooling. The following values are test inputs only.

| Robot | Evidence and test setting |
| --- | --- |
| G1 | [Unitree SDK termination helpers](https://github.com/unitreerobotics/unitree_sdk2/blob/main/include/unitree/robot/g1/common/terminations.hpp) compare casing and winding readings against 85 and 120 °C. The simulation trips at equality too. The SDK also exposes a 1,000 ms connection helper. |
| Go2 | [MotorState](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/idl/unitree_go/msg/dds_/_MotorState_.py) reports temperature. [LowState](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/unitree_sdk2py/idl/unitree_go/msg/dds_/_LowState_.py) carries a tick and checksum. The 70 °C injection is synthetic. No verified cutoff for a particular Go2 motor or firmware was available. |
| Stretch 3 | [Hello Robot SE3 parameters](https://github.com/hello-robot/stretch_body/blob/master/body/stretch_body/robot_params_SE3.py) configure 72 °C on specific Dynamixel channels. This models a wrist channel only. The [stepper driver](https://github.com/hello-robot/stretch_body/blob/master/body/stretch_body/stepper.py) has separate watchdog and runstop handling. [ROBOTIS](https://emanual.robotis.com/docs/en/dxl/x/xl430-w250/) documents shutdown and reboot requirements. |

Missing, nonfinite, stale, future, replayed or corrupt samples, a changed boot ID, runstop, power loss, controller failure and excess heat latch a fault. The synthetic freshness window is 100 ms. Browser heartbeat loss is a separate 10-second wall-clock timeout, including while paused. Each live run has a new control token. Faults stop simulated time and clear simulated actuator commands and external forces. Recovery requires an explicit fresh trial. This does not implement a physical stop. Cutting torque on a standing robot could cause it to fall.

Before hardware transfer, identify the exact actuators, firmware and telemetry units, validate temperature, current, braking and latency against measured traces, and test independent stop, power recovery and operator rearming on a restrained platform. Validate contact geometry, sensor noise and state estimation before any untethered trial. No motor commands are sent by this feature.

## Verify

```sh
.venv-training/bin/python -m pytest -q tests/test_training.py tests/test_training_resilience.py --hypothesis-show-statistics
npm test
npm run build
```

For a paid end-to-end browser check with both services running, install Playwright into the training environment, install its Chromium browser and run `.venv-training/bin/python scripts/training-browser.py`. Use `--robots stretch` to limit it to one job. The script checks mobile width, long prompts, live model calls, four verification conditions, pause, a typed change, a physical nudge, ordered completion and reload. Including Go2 adds a mixed-object refinement test. The offline tests require no model calls.

## Dependencies and fidelity

- [Unitree G1](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) uses the 12-joint walking model with a fixed upper body. The viewer reuses Morpheus’s G1 visual mesh for those joints.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/b0655057a9df2abe39ea7fc989914ba6f248301c) supplies Go2 and Stretch 3. Go2 uses a [third-party ONNX walking policy](https://huggingface.co/diasAiMaster/unitree-go2-velocity-flat/tree/9a723b7ab0784cd86abb942836aa1f208ddde891) with training-order joints and adjusted damping. Stretch uses native actuator control.
- [NVIDIA SimReady Assets](https://huggingface.co/datasets/nvidia/simready-assets/tree/4763fbfaa4f8e97658e68b57d01b4c86659e08b5) are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The prepared bowl and mug are centered, converted to metres, rendered as GLB and simulated with convex mesh contact, estimated mass of 0.2 kg and configurable sliding friction. The tests do not establish calibrated material properties or real-world transfer.

### Recheck a saved checkpoint

Run `.venv-training/bin/python -m pipeline.training.stress .morpheus/training/<id>/policy-1.pt` with your saved path. Additional checkpoint paths can follow. The default sweep uses ten new starts per policy. It alternates the force direction, varies the timing, reduces speed and moves the goal. Exit status is nonzero if any trial fails or misses an intervention. This loads only local tensor checkpoints and makes no OpenAI calls.

## Practice area verification on 10 December 2026

The original practice area verification covers a single-user Mac running the simulator, the loopback API and the browser UI. The evidence covers a flat lane and a tabletop. It does not establish reliability for arbitrary homes, hosted multi-user deployment or physical actuation.

| Check | Recorded outcome |
| --- | --- |
| Chromium through Vite, real OpenAI calls and MuJoCo 4.1.0 | G1 completed five steps from 394 characters, Stretch five from 390, and Go2 six from 364. Each passed four qualification runs, then a live run with pause, slowdown, a force pulse and resume. Each saved run reopened with all steps. |
| Former truncation case | The browser and server preserved all 424 characters. The facilitator requested one object and a timed hold. No training began. A 4,097-character task and a 121-character change stayed visible with submission blocked. |
| Wider native runs | All 24 trials across six more five- or six-step plans passed. All 36 fresh stress trials passed with a force pulse, slower motion and a shifted target. The 12 qualification trials, three live runs, 24 variants and 36 stress runs together supplied 404 checked action records. These are finite regression cases, not a deployment success rate. |
| Replay of previous failures | All 18 original checkpoint scenarios completed the underlying motion. 100 of 102 requested edits applied. Two late Go2 goal changes during return were declined. A live run with declined changes is labelled partial. G1 seed 432210 recovered after three rapid pulses with a 0.6-second steering delay. |
| Recovery | 40 injected sensor and controller faults across the three models stopped movement and latched. A separate worker was killed after one verified step. Its restarted service retained that step, refused stale controls and showed an interrupted read-only report. A forced policy stall triggered a fresh training attempt with measured failure samples. |
| Regression | 44 training tests passed, including 700 passing generated examples across seven properties. 58 JavaScript tests passed. The older Python environment passed 34 tests and 20 subtests, skipping the two training modules run separately above. The production build passed with a large export bundle warning. The pinned G1 controller emits a PyTorch TorchScript deprecation warning. |

The local evidence archive is `.morpheus/training/verification-v2.zip`. It includes the individual action measurements, trial seeds, logs, test reports and browser screenshots. The active run token is removed from exported reports. Model calls are bounded per job. These test results are local and do not authorize any robot hardware deployment.
