# Morpheus architecture goal

Run user-supplied measured environments in local MuJoCo, independent of the kitchen demo. Check the initial physics before optimizing, refine the policy in the simulator, then verify completion on separate starts. Hold motion when camera evidence disagrees.

## Semantic person detection in the realistic kitchen

[Try the cabinet comparison](http://127.0.0.1:5197/?view=crossing&crowd=right&scenario=tower&robot=g1) · [Run the tests](KITCHEN_VISION.md#reproduce-the-moving-obstacle-tests)

G1 and Go2 completed 22 final browser trials in native MuJoCo 4.1.0 with zero obstacle contacts at 14.50–14.95 decisions per wall-clock second. Twenty runs covered both starting sides with a pedestrian and a suitcase, basket, second pedestrian, full-height cabinet or potted plant. The cabinet matches the nearer pedestrian's collision dimensions and trajectory. The plant is absent from the comparison prompts. Two further trials added a blocked aisle, reversal and camera outage.

The local SigLIP 2 encoder scored foreground RGB crops. The evaluator counted 5,220 correct person labels in 5,239 matched front-camera pedestrian observations and zero person labels on 2,649 matched non-person observations. The 19 abstentions occurred in the two interruption trials. These are repeated observations of simulated models, conditional on valid tracks and a visible front crop. They exclude missing proposals, side-only views and the first two hits. See [detection details](KITCHEN_VISION.md#how-person-detection-works).

During development, partial edge views of a cabinet and suitcase produced false positives. Requiring consecutive strong scores removed those errors in the final matrix. An earlier interruption also hid a pedestrian for the entire track lifetime. The evaluator now checks expiry and fresh classification in that case. All 20 uninterrupted runs still require stable IDs. No recognition model was fine-tuned. Appearance and lighting changes outside these scenes remain untested.

## Earlier depth-only obstacle trials

[Live demo](http://127.0.0.1:5197/?view=crossing&crowd=right&scenario=case) · [Controls, sensor boundary, limitations and repeatable tests](KITCHEN_VISION.md#moving-obstacles)

G1 and Go2 completed all 18 browser trials without obstacle contact in native MuJoCo 4.1.0 on this Mac. The 12 baseline runs used two moving people or one person with a suitcase or rolling basket, mirrored for both robots. Four runs added a blocked aisle, reversal and camera outage. Two more sent a pedestrian back across the aisle after the robot started moving. Walking straight produced contact in all 12 native baseline controls.

The browser ran at roughly 15 decisions per wall-clock second. In 5,686 obstacle observations before the first pass with both tracks currently measured and at least three hits each, median horizontal position error was 5.6 cm and the 95th percentile was 10.8 cm. Median lateral prediction error 0.6 s ahead was 3.5 cm, the 95th percentile was 19.0 cm and the largest error was 45.5 cm. These errors exclude missing observations. Abrupt changes of direction can invalidate a forecast. The pilot rechecks every frame.

These earlier trials used a conservative height heuristic. The current system retains height for clearance and uses the visual classifier above for labels. This is a two-obstacle simulation in a marked aisle with a supplemental side depth view. General crowd navigation, unrestricted rooms and human safety on hardware remain unverified.

## Predictive detours in the realistic kitchen

Open [Predictive detours](http://127.0.0.1:5197/?view=crossing&detour=right). See [implementation, controls, limits and test commands](KITCHEN_VISION.md#predictive-detours).

G1 and Go2 passed ten browser trials in native MuJoCo 4.1.0 on this Mac. All ten crossed the cart's longitudinal position while it was rolling in the lane, kept a live forecast at the pass and returned toward the marker with no obstacle contact. Straight walking collided with the cart in all four mirrored native controls. Different approach velocities ending at the same camera image produced different decisions in the synthetic test. With matching camera inputs and gyro, changing simulator metadata and cart commands left the immediate action unchanged.

| Trials | Runs | Sideways displacement at pass | Maximum final lateral error | Median / 95th percentile forecast error |
| --- | ---: | ---: | ---: | ---: |
| Recorded desktop, both sides | 4 | 27.4–29.0 cm | 1.5 cm | 1.2 / 8.9 cm |
| Reverse and cover camera, both sides at 390 px | 4 | 27.5–28.8 cm | 2.2 cm | 1.6 / 9.2 cm |
| Block and release, cart on right | 2 | 28.0–28.3 cm | 0.5 cm | 1.8 / 13.7 cm |

The camera loop delivered 14.89–14.99 decisions per wall-clock second, advancing 60 ms of simulated time per request. Forecast errors pool absolute 600 ms lateral prediction errors before passing, with 410, 423 and 310 predictions in the three groups. The worst error was 20.6 cm during a forced blockage. Steering therefore also checks current depth and holds when the path closes. The block tests had 51 and 45 yielding frames. These are repeated trials of a known red trolley in one simulated aisle. They do not establish safety around people or performance on hardware.

The local evidence folder is `.morpheus/training/browser/detours/`. See `video.log`, `challenge.log`, `block.log`, the matching JSON files, four WebM recordings and screenshots. `scripts/detour-browser.py` reads evaluator coordinates after the fact. `pipeline/training/detour_control.py` receives only optical measurements, camera calibration and integrated gyro feedback. The previous wait-and-resume trial and imported room training remain separate.

## Camera-guided crossing in the realistic kitchen

Completed for G1 and Go2 in local MuJoCo 4.1.0. Open [Camera navigation](http://127.0.0.1:5197/?view=crossing). See [controls, implementation and repeatable tests](KITCHEN_VISION.md#yield-to-a-moving-cart). This mode uses first-person RGB and depth to follow a marker, brake, wait for the cart and resume. The scan planner described below remains a separate workflow.

The final Chromium runs all reached the marker with no MuJoCo obstacle contacts. The delayed trials ran at a 390 × 844 viewport. Pauses are included in the intervention frame rates.

| Robot | Trial | Decisions/s | Wall time | First yield in simulation | Final marker distance |
| --- | --- | ---: | ---: | ---: | ---: |
| G1 | Automatic | 15.00 | 15.24 s | 1.98 s | 0.754 m |
| Go2 | Automatic | 14.97 | 17.05 s | 1.92 s | 0.825 m |
| G1 | Camera loss, pause and blocked aisle | 14.40 | 16.96 s | 1.98 s | 0.761 m |
| Go2 | Camera loss, pause and blocked aisle | 14.49 | 19.29 s | 1.86 s | 0.823 m |
| G1 | Manually delayed crossing | 15.01 | 15.09 s | 2.76 s | 0.750 m |
| Go2 | Manually delayed crossing | 14.99 | 16.91 s | 2.70 s | 0.807 m |

Straight walking without camera feedback struck the same cart on both robots. Intervals between browser replies had a 95th percentile of 69.5–71.3 ms across the six runs. Each step represents 60 ms of simulated time. After the first yield command, measured forward travel before resuming was at most 6.8 cm at frame boundaries. A zero command does not stop a walking body instantaneously.

Evidence is local under `.morpheus/training/browser/crossing/` in `final.log`, six per-run JSON traces, screenshots and two automatic WebM recordings. The training and camera test suite passed 517 tests, the legacy suite passed 34, and all 69 frontend tests passed. The build succeeded with a bundle size warning. Torch reported its existing JIT load deprecation. No real hardware was connected.

## Train in a splat

1. Open [Import a scan](http://127.0.0.1:5197/?view=train&room=custom&robot=g1) on this Mac and choose a Gaussian splat. Use one level of a room, with a visible floor and furniture captured from several sides.
2. Check the top view. Green marks obstacles and amber marks missing evidence. Check the detected up direction and compare the start-to-goal distance against a measurement. Multiply metres per unit by the real distance divided by the displayed distance. Recheck the new suggested markers after calibration. A wrong scale can make impassable gaps look safe.
3. Click **Start** or **Goal** and click the map, or focus the map and use the arrow keys. Add up to six named stops. Confirm the scale and orientation, then select **Use this room**. Review **Physics** next to **Original scan** before running. Rescan missing floor or cropped hazards. The editor does not allow declaring unseen space clear.
4. Choose G1 or Go2. Try “Visit the goal, wait 1 second, then return home.” With an added stop named island, try “Visit the island, wait 1 second, go to the goal, hold for 1 second, visit the island, then return home.” The local parser accepts named visits, holds of 1–5 seconds and returns, up to 12 steps.
5. Choose **Train and watch**. Accelerated practice can reset between episodes. Four independent checks must pass before live playback. Try **Pause**, send “slow down”, click **Nudge robot**, then **Resume**. The robot replans from its measured pose. The line shows the remaining route.

### Scope and design

- The browser worker in `src/scan-source.ts` decodes SPZ, 32-byte SPLAT, binary little-endian Gaussian PLY and KSPLAT v0.1. Tests cover SPZ v2 and uncompressed KSPLAT. Files are limited to 128 MiB, 3 million splats and 256 MiB expanded gzip. Arbitrary PLY meshes and unsupported variants can fail. The original file stays in the browser and must be reselected after refresh. The task and derived floor layout go to the local worker. Session storage keeps the draft and local run folders retain the manifest and results.
- `src/scan-compiler.ts` estimates a support plane near a signed coordinate axis, with roughly 11° tilt tolerance. It transforms centers with opacity at least 0.3 to level metres. In 14 cm cells, returns within 5 cm of the floor support traversal. Any return above 6.5 cm through 1.95 m blocks the column. Cells without evidence stay unknown. The compiler merges rectangles conservatively and suggests connected endpoints at least 1 m apart. It limits the floor to 60 m per side and the combined obstacle and unknown layers to 1,200 rectangles. No scene lookup or companion collider is required.
- `src/scan-import.tsx` collects corrections. `src/training-scan.ts` and `src/training-scene.ts` apply the same level transform, origin and heading as the collision model. The display cuts away upper walls above 1.45 m. Physics retains the full inferred obstacle heights.
- `pipeline/training/environment.py` compiles version 2 into static MuJoCo boxes. `scan_planner.py` uses bounded A* with exact swept-disk checks on segments and shortcuts. It prefers 58 cm clearance and requires at least 51 cm on nominal routes. A disturbed robot can recover inside that buffer only with 45 cm clearance, which is also the runtime stop threshold. Search can conservatively reject narrow paths. Distances and margins are simulation settings.
- `steering.py` and `trial.py` follow waypoints, compensate lateral drift and replan after disturbances or stalls. The policy learns speed and steering over existing walking controllers. `native_ppo.py` rewards progress along the remaining route so moving around a wall can earn credit even while moving away from the final goal. The planner supplies the route. Training does not rediscover A* or learn walking from scratch.
- `preflight.py` checks physics before optimization. `server.py` compares native PPO with the baseline and requires four independent conditions. Verification rechecks the measured sweep at every 20 ms control tick, rejects discontinuities, checks room and robot coordinates against the named stops, and requires stable holds within 14.5 cm. Raw model scores cannot qualify a run. Camera perception from the kitchen demo is separate. These routes rely on simulator pose and a static floor map.

### Mac verification

The table records live browser runs on MuJoCo 4.1.0, including a pause, reduced speed, a physical impulse, resume, and reload. Each run passed all four qualification conditions and made zero OpenAI calls. The public examples use assumed simulation scale. The [World Labs examples](https://docs.worldlabs.ai/marble/export/specs) are generated scenes. The alternating-wall course is a known-size synthetic fixture with an obstructed straight path. The Spark fireplace comes from the [Spark example catalog](https://github.com/sparkjsdev/spark/blob/main/examples/assets.json).

| Uploaded scene | Robot | Steps | Native PPO | Final error | Local run |
| --- | --- | ---: | --- | ---: | --- |
| Rustic kitchen | Go2 | 1 | Reverted | 8.85 cm | `86b5e31dba6e45097302f4f4` |
| Elegant library | G1 | 1 | Retained | 5.70 cm | `a5a3f0c2ee7e0fe8e2bd350f` |
| Traditional kitchen | Go2 | 1 | Reverted | 8.97 cm | `5e50c8f5aff73739b0d04ad5` |
| Slalom | G1 | 1 | Retained | 7.92 cm | `40cde658691da3595d9deafe` |
| Rustic kitchen with island pin | G1 | 6 | Reverted | 9.04 cm | `ea1df0d11434fbecd9c0d872` |
| Slalom | Go2 | 1 | Retained | 9.99 cm | `8f27c7de77255649fd969adc` |
| Spark fireplace | G1 | 3 | Reverted | 6.42 cm | `015ff121976ba92a70180c15` |

The seven saved policies passed 56/56 independent replays and 56/56 repeats with both start coordinates offset by ±2 cm. Each set used two rounds of four conditions per policy, with seeded heading variation. The offset set reused the same seeds to isolate placement error. Across 104,367 checked movement intervals, the worst terminal error was 12.97 cm. These are repeated evaluations of seven policies on five layouts. The trial count does not measure the percentage of new homes that will work.

The Mac regression run passed 492 Python training and integration tests, 34 legacy Python tests and 69 Node tests. The production build passed with a large Spark bundle warning. PyTorch warned about the existing G1 TorchScript loader. Logs are in `.morpheus/training/scan-{full,legacy,node,build,replay,offset}.log`.

The first narrow kitchen proposal failed three of four qualification checks in its final attempt (`9171cee3b322c10a48c80a02`). That exposed insufficient allowance for gait drift. Revised endpoint selection, buffered planning and lateral correction passed. The two-wall slalom produced a 9.25 m path with eight points across SPLAT, PLY and KSPLAT. The three World Labs runs use smaller detours around the preferred clearance boundary. After adding accelerated native previews, browser reruns passed on Go2 kitchen and G1 slalom (`fd8779153628904d367913ff`, `3df59a9304a73bcd05514c65`).

The [Carsamba fixtures](https://huggingface.co/datasets/Carsamba/gaussian-splats/tree/main) iPhone room and Museum 1 failed floor support checks at the tested scales. Spark Forge lacked continuous floor for the required route. No geometry was fabricated. Successful runs do not establish accuracy in a measured home. Small hazards, transparent items, stairs, people, doors, ramps and overhangs are outside the verified model. No hardware commands were issued.

### Reproduce

With the app and training service running as described in [Training](TRAINING.md), use the Python environment with MuJoCo 4.1.0, PyTorch, Hypothesis and Playwright. Run from the repository root. Test scripts select the assumed unit convention for fixtures. Never use their automatic confirmation as a real-world measurement.

```sh
npm run fetch-sample -- --asset=splat
node scripts/fetch-scan-tests.mjs
python scripts/scan-course.py
npm test
npm run build
python -m pytest -q tests/test_scan*.py tests/test_turns.py tests/test_environment.py tests/test_native_ppo.py
python scripts/scan-browser.py --robot go2 --detour public/samples/rustic-kitchen-500k.spz
python scripts/scan-browser.py --robot g1 --pin .60 -.60 --task 'Visit the island, wait 1 second, go to the goal, hold for 1 second, visit the island, then return home.' public/samples/rustic-kitchen-500k.spz
python scripts/scan-browser.py --robot g1 --detour .morpheus/training/scans/slalom.splat
python scripts/scan-browser.py --preview --detour .morpheus/training/scans/slalom.ply .morpheus/training/scans/slalom.ksplat
python scripts/scan-replay.py 86b5e31dba6e45097302f4f4
python scripts/scan-replay.py --offset 86b5e31dba6e45097302f4f4
```

Use the run ID printed by the browser on another checkout. Evidence lives under `.morpheus/training/browser/scans/`. Leave scans, derived manifests, screenshots, model checkpoints and private task logs out of Git.

### Ownership and next priorities

Devin Cloud Fusion supplied the independent planner. ZCode supplied detour and blocked-gate tests and a property test whose input geometry needed correction. Codex workers implemented the compiler, worker, editor and closed-loop controller. Integration added a reusable clearance index, preflight, registration, training previews, independent verification and replay.

1. Validate captures against measured rooms, including thin objects, floor gaps and calibration error. Add visual alignment anchors and guided recapture before widening automatic acceptance.
2. Add live depth updates, uncertainty and dynamic obstacles with a separate requalification step. Keep unseen floor blocked.
3. Extend verified locomotion to terrain and multiple levels. Hardware transfer needs independent validation of contact, sensing and emergency stops.

## Acceptance checks

- Reproduce the lost side-camera target during stationary recovery on both walkers. Require fresh evidence before moving.
- Compile two different metric layouts into collision geometry and robot-relative goals. Reject unknown and obstructed routes before training. Keep the original kitchen available as a demo.
- Run preflight, imitation, PPO, native MuJoCo refinement and independent qualification through the local API. Exercise live execution and archive replay.
- Compare perception and control alternatives on this Mac. Keep benchmarks separate from release decisions.
- Run property, native, UI and browser checks. Record any unsupported model, task or environmental assumption.

## Ownership

Codex integrated and tested the changes. ZCode measured initial contacts and standing drift. Codex repeated those measurements and implemented preflight. Devin Cloud Fusion returned the native PPO implementation and tests. Codex corrected a synthetic test controller that overshot its goal, stabilized the test joint and made controller faults abort optimization. Parallel workers handled the camera regression, import interface, encoder replay and controller comparisons.

## Try a measured room

Start the local training worker and Vite as described in [Training](TRAINING.md). The imported-room workflow requires prepared walker assets and no API key. Open [Practice area](http://127.0.0.1:5197/?view=train&robot=g1), choose **Import room** and load [Studio](../public/rooms/studio.json) or [Gallery](../public/rooms/gallery.json). Use G1 or Go2. In Studio try “Visit the desk, wait 1 second, go to the window, pause for 1 second, visit the desk, then return home.”

The version 1 input is a JSON document up to 32 KiB in the UI. All positions are in metres in a level, surveyed XY plane. Each field in the examples is required.

| Field | Meaning |
| --- | --- |
| `version`, `name`, `units`, `scaleConfirmed` | Use 1, a short name, `m`, and true only after measuring the scale. |
| `bounds`, `start`, `headingDegrees` | Floor rectangle [minX, minY, maxX, maxY], starting [x, y] and counterclockwise heading from positive X. |
| `stops` | Map lowercase names to measured stopping points. Use hyphens between words. The controller can reverse along one line. Stops must be 0.4–3.5 m forward and at least 30 cm apart. |
| `obstacles` | Each entry contains [minX, minY, maxX, maxY, height]. Boxes begin at floor level. |
| `unknown` | Each entry is a rectangle without a height. Treat all unmeasured floor as unknown. |

The compiler rejects a route if any stop would require turning or if the route to the farthest stop overlaps an obstacle, unknown area or boundary within a conservative 65 cm margin. It rotates geometry into the robot frame for simulation and maps observations back into the room frame for reporting. The original manifest is saved with its run. The operator is responsible for measurement completeness. The importer cannot infer missing obstacles, friction, articulation, floor height or scale from an image or splat.

Imported layouts use a local parser for explicit visits, one-to-five-second holds and returns home. They never send the layout or prompt to a model. The kitchen demo and existing practice tasks retain the bounded language-agent flow. The dedicated camera demo still relies on the calibrated kitchen, synthetic depth feeds and simulator pose.

## Physics and training

1. Validate the task and configuration. Compile geometry in MuJoCo. Before training, reset and hold for 200 ms. Check contact penetration, floor support, time progression, finite telemetry, drift, object support and balance. These tolerances are specific to the simulation models.
2. Initialize a small policy by imitation and reduced-dynamics PPO. The walking networks still use the pinned low-level controllers.
3. Run up to four batches of 1,024 control ticks using native MuJoCo trials. Two matched evaluation starts compare the initial and refined controllers. Regressions revert to the prior policy. A retained candidate can tie its baseline. Hardware-style telemetry faults stop the job.
4. Require all requested steps on four independent starts with clean, physical, speed-change and combined conditions. These checks are separate from model selection. Save the trial evidence under `.morpheus/training/<run-id>/report.json`.

The first-person demo checks the initial physics and uses its own approach controller. Camera observations update its destination at run time. Closed-loop training on vision features remains open. The SO-101 tabletop retains its separate native contact-based curriculum.

## Evidence and remaining limits

On the Mac with MuJoCo 4.1.0, 449 training, perception, benchmark and property tests passed. The legacy Python environment passed 34 tests, Node passed 59 tests and the Vite production build succeeded. PyTorch warned about TorchScript loading and Vite flagged large bundles. Logs are under `.morpheus/training/p0-*.log`.

The following browser runs completed clean, nudge, speed change and combined qualification. All five then completed live with a pause, slowdown and nudge. The decision column compares the extra native PPO stage to the initial imitation and reduced-dynamics PPO controller. Only the Studio candidate was retained, and its completion times tied the baseline. These runs establish integration, with no demonstrated performance gain from extra optimization.

| Room and robot | Steps | Native candidate | OpenAI calls | Local report ID |
| --- | ---: | --- | ---: | --- |
| Studio G1 | 6 | Retained | 0 | `9bc97e1913e967cdee583a53` |
| Gallery Go2 | 6 | Rolled back | 0 | `372656ece6f62ec71de96589` |
| Demo kitchen Stretch | 3 | Rolled back | 5 | `173c2061f9e96d12ec776d9d` |
| Demo kitchen Go2 | 5 | Rolled back | 5 | `38b529236339a0f0f12066f5` |
| Demo kitchen G1 | 3 | Rolled back | 5 | `be889bc077c795b77212fc23` |

The kitchen worker also requested clarification for an unsupported 424-character Go2 task after one OpenAI call. It started no training for that task. The three demo runs and the rejection used 16 calls together. The imported-room tests used none.

- [Encoder replay](ENCODER_BENCHMARK.md) and [controller comparisons](RL_BENCHMARK.md) describe their data and limits. These comparisons do not justify replacing the production encoder or optimizer.
- `scripts/environment-browser.py` exercises both room imports with a deliberately unconfirmed scale first. It checks six ordered actions, four verification conditions, pause, slowdown, a physical nudge, completion and page reload. Raw evidence is in `.morpheus/training/browser/imports/`.
- `scripts/vision-shadow-browser.py` tests missing target observations. The left and right fault tests recorded five held replies before fresh confirmation on both robots. The final expired-frame run used gain 0.47 and tint 0.35. Go2 held before the target moved under stronger tint 0.59. This is a remaining false stop. See `.morpheus/training/browser/vision/p0-check-*`.
- Both walkers completed the six-step two-target demo at a 390 px viewport. See `.morpheus/training/browser/vision/p0-multi-final/`.
- Simulation only. A stopped simulation cannot establish braking safety or transfer to hardware. See the scan priorities above for remaining work.
