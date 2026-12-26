# First-person kitchen experiments

## Moving obstacles

Open [G1 with a walker and suitcase](http://127.0.0.1:5197/?view=crossing&crowd=right&scenario=case&robot=g1) or [Go2 with two people](http://127.0.0.1:5197/?view=crossing&crowd=left&scenario=pair&robot=go2). The same page is under **Rustic kitchen → Moving obstacles**. Pick a robot and scene, then press **Start**. Each numbered track has its own 0.6 second forecast. Watch the robot wait for an opening, step to one side, pass both obstacles and steer back toward the magenta marker.

- In [Walker and tall cabinet](http://127.0.0.1:5197/?view=crossing&crowd=right&scenario=tower&robot=g1) the cabinet follows the same path and has the same collision dimensions as the nearer walker in **Two people**. Compare the labels. Try [Walker and potted plant](http://127.0.0.1:5197/?view=crossing&crowd=left&scenario=plant&robot=go2) for an object absent from the prompt list. **Mirror the scene** exchanges starting sides.
- A numbered box links a visible crop to its row. **Person** requires repeated visual evidence. **Unknown** includes objects and views too ambiguous to classify. The robot avoids both. A row can outlast its box when an obstacle moves beside the camera.
- Try **Cross again** during the approach. **Block aisle** keeps the pedestrian in the middle until **Step aside**. **Reverse object** or **Reverse walker** changes the nearer obstacle's direction.
- Try **Cover camera** during motion. The controller commands zero motion until it gets fresh observations. Balance control can still produce drift. Driving an obstacle into a stationary robot can still cause a collision.
- **Coasting** means the tracker is predicting through a missed detection. **Lost** appears after six misses. The track expires after twelve. IDs are temporary and carry no personal information.

### What the robot sees

1. The browser renders the kitchen and articulated walkers. The pilot receives first-person RGB and registered depth, gyro updates and a side depth view from the same simulated mount during the pass. The front view alone loses objects alongside the robot. Simulator poses, object types, movement schedules and button commands stay outside the pilot.
2. `pipeline/training/crowd_sensor.py` finds the magenta goal and groups raised depth samples on a 5 cm grid in the aisle. The measured height can enlarge a clearance buffer. Only visual evidence can confirm a person.
3. `multi_tracks.py` matches detections to tracks jointly with the Hungarian algorithm and updates a constant-velocity Kalman filter per track. `crowd_control.py` checks the swept footprint of each active track, adds margin for missed observations and checks the visible floor before selecting a side. It holds that side through the pass to avoid swerving across the obstacle. It stops for an obscured goal, stale camera data or a blocked path.
4. `crowd_world.py` runs the existing locomotion policies with two driven MuJoCo colliders. The evaluator checks contacts and actual motion separately. The scene uses a calibrated aisle in the World Labs kitchen, a visible marker and simplified human collision volumes. Close silhouettes can merge. The demonstration does not establish safe operation near real people.

### Reproduce the moving obstacle tests

Follow [local setup](#local-setup) and run these sequentially in the MuJoCo 4.1.0 Python environment with pytest, Hypothesis and Playwright Chromium. The browser suite uses the live crossing session.

```sh
python -m pytest -q tests/test_multi_tracks.py tests/test_crowd_control.py tests/test_crowd_world.py tests/test_person*.py
python scripts/crowd-browser.py --scenarios case basket pair tower plant --video
python scripts/crowd-browser.py --scenarios tower --interventions --sides right --video
python scripts/crowd-browser.py --rescore
```

The first browser command covers 20 combinations of robot, starting side and obstacle pair. The second adds a blocked aisle, reversal and camera outage for each robot. Check for 22 successful JSON traces in `.morpheus/training/browser/semantic/`. Rescoring processes the successful traces present, so a partial directory gives a partial count. Each baseline requires two independent stable IDs, a yield, a moving pass, a return to the center and arrival without contact. An interruption can create a new ID after the old track expires. The evaluator checks that the new ID starts as unknown and reacquires a pedestrian within 16 observations.

### How person detection works

`pipeline/training/person_detection.py` assigns each raised front pixel to at most one nearby depth measurement. It masks the background and sends pairs of 224 × 224 RGB crops to the local SigLIP 2 encoder. Text embeddings for people, legs, furniture and other alternatives are computed once. The model sees the crops alone. The camera overlays are separate DOM elements. A missing local model produces a visible offline notice and preserves depth avoidance. Run `python -m pipeline.training.prepare_vision` and restart the vision worker to restore inference.

`multi_tracks.py` keeps the exact measurement selected for each ID. `person_votes.py` requires two consecutive scores of at least 0.85. A score is the sigmoid of 50 times the difference between the best person and alternative cosine similarities. It is an evidence score, not a probability. Two low scores at or below 0.30 without a strong intervening score, eight missing scores or removal of the ID clear confirmation. The 350 ms camera deadline includes model execution. A confirmed person or any object observed above 85 cm retains extra clearance for its track lifetime.

The browser checks the displayed outlines and separately compares labels to simulator truth after the decision. It counts front crops on frames where both actors have distinct, currently observed tracks with at least three hits and centers within 19.5 cm of the corresponding actor. This excludes missing proposals and side-only views. For forecasting, it compares the exposure with the physical state ten controller intervals later. Correlated frames in a scripted scene cannot establish real-world precision or recall.

## Predictive detours

Open [Predictive detours](http://127.0.0.1:5197/?view=crossing&detour=right) under **Teach → Avoid obstacles**. Select G1 or Go2 and press **Start**. The red cart rolls laterally through part of the aisle. The walker shifts to the open side, passes the cart while it is moving, then returns toward the magenta marker. Choose **Start cart on the left** to mirror the trial.

- The inset shows a camera estimate of the route. Green traces the robot, orange marks the cart, the dashed outline forecasts its position in 0.6 seconds and magenta marks the goal. The two axes use different display scales. The forecast and velocity are measured relative to the marker, positive to the robot's initial left. A dash means no live estimate.
- Try **Reverse cart** during the approach. **Block aisle** drives the cart to the middle. The robot should hold if there is no clear lane. **Resume rolling** sets the cart moving again. **Park cart** moves it aside. **Cover camera** suppresses all camera inputs. A fresh observation sequence is required to move again. A cart deliberately driven into the walker at close range can still cause contact and end the trial.
- **Try yielding instead** opens the original wait-and-resume task. The two demos have different motion profiles. Only one crossing session can run at a time.

### How a pass is chosen

1. The renderer projects a 192 × 192 color image and registered depth from the first-person camera. Once the pilot selects a lane, a second simulated depth view looks 90° to the opposite side and 48° down from the same mount. This covers the area beside the robot as the cart leaves the forward image.
2. `detour_control.py` uses the cart's red face and depth to estimate its center. A visible marker supplies a common reference between frames. Integrating the local three-axis gyro every 2 ms compensates for gait yaw. The pilot has no access to either body's simulator coordinates, the chosen starting side, the motion schedule or the user's cart controls.
3. `cart_motion.py` uses a constant-velocity Kalman filter. Five consistent readings establish a track. The pilot checks the swept path from the current estimate to the 0.6 s prediction, with an uncertainty margin. Each candidate lane also needs floor samples across its width and a path clear of raised depth returns. A lane that fails these checks cannot be selected.
4. During the approach the robot regulates its lateral command using its observed offset from the marker. It holds the chosen side during the close pass to avoid cutting across the obstacle. It returns to center after the observed crossing is behind it. If the forward camera goes stale, a required side view fails or there is no supported route, it issues zero motion commands. Native balance control can still cause some drift.
5. `crossing_world.py` supplies a driven MuJoCo collider and the existing locomotion controllers. The evaluator independently checks physical contact and final distance. The browser test interpolates the actual passing point, requires at least 15 cm of lateral displacement in the correct direction, a moving cart within 31.5 cm of the centerline, a live forecast at the pass and a final return to within 15 cm of the centerline. It compares forecasts with the recorded position ten control frames after the exposure.

### Repeat the trials

Use the [local setup](#local-setup) with MuJoCo 4.1.0, pytest, Hypothesis and Playwright Chromium. Run the browser tests sequentially.

```sh
python -m pytest -q tests/test_cart_motion.py tests/test_detour*.py tests/test_crossing*.py
python scripts/detour-browser.py --video
python scripts/detour-browser.py --mobile --interventions
python scripts/detour-browser.py --sides right --block
python scripts/crossing-browser.py --out .morpheus/training/browser/detours/legacy
```

Recordings, first-person screenshots, ground truth, estimates and commands are stored locally in `.morpheus/training/browser/detours/`. The trace field `minBaseToCart` measures horizontal distance from the base center to the collision box, not physical body clearance. The reported forecast uncertainty is a model estimate. An unexpected reversal can exceed it.

**Scope.** One known-size cart moving laterally, one visible marker, an initially aligned robot, ideal gyro and registered simulated depth in one kitchen. A new room, a different object, several movers, missing side sensing or hardware would require further work. The existing walking policies are reused. There is no new policy training in this mode.

## Yield to a moving cart

Open [Camera navigation](http://127.0.0.1:5197/?view=crossing) or choose **Teach → Avoid obstacles → Camera navigation**. Select G1 or Go2 and press **Start**. A red cart enters the aisle and returns to the right. Watch the speed command go to zero before it reaches the center. The robot waits for a clear view and then walks toward the magenta sign. The sign is a visual target.

- **Block aisle** keeps the cart in the path. Choose **Clear aisle** to let the robot continue. **Send cart across** triggers another crossing from the current cart position. Use these before the robot reaches the cart. Driving the cart into the side of the robot can cause contact and end the run.
- **Cover camera** removes both images. The simulator keeps stepping with a standing command. **Pause** freezes the simulation after the current request. On resume the controller rejects an expired observation. **Restart** creates a new simulation. Opening another crossing tab also replaces the session.

### Where the decision comes from

1. `crossing_world.py` advances native MuJoCo using the existing walking policies. A driven collision box moves through the aisle. `src/crossing-camera.ts` uses simulator transforms to render the World Labs splat, trolley and marker. A registered mesh and the same props supply simulated depth. This is a stabilized RGB-D camera with a known mounting height, 24° downward pitch, and 96° field of view.
2. `crossing_api.py` separates the renderer, pilot and evaluator. The pilot receives two 192 × 192 images, a freshness check and fixed calibration. It never receives the robot pose, cart position, time in the scenario, planned crossing or button commands. The server applies a cart command after the current camera decision. The walking policy still uses onboard joint and inertial feedback. Simulator state is available to the browser renderer and to the independent outcome checks.
3. `crossing_sensor.py` finds an upright magenta component, projects the depth image into camera-relative metres, checks continuous floor support and looks for raised surfaces in the path to the sign. It can detect a cart the same color as the floor. `crossing_control.py` holds for nearby obstructions within 1.32 m and requires six clear observations after yielding. Small lateral corrections center the approach when both margins are visible. It waits in this narrow aisle. It does not predict trajectories or plan a passing maneuver.
4. Frames have single-use tickets. Missing, expired (over 350 ms), recently repeated or insufficient images inhibit motion. Each accepted request advances 60 ms of simulation, including standing steps. The simulation freezes if requests stop. The pilot brakes at 0.78 m and tolerates 4 cm of gait sway for eight settling frames. The evaluator can reject a finish outside 0.48–0.92 m. Contact, a fall or a 120 s simulation timeout ends the trial.

This is a local, marker-guided experiment. It uses the existing gaits without training a new policy. It is separate from imported room training and the earlier object-following mode. The camera has blind spots beside and immediately under the robot. Small, fast or partially observed obstacles, misleading colors, bad depth registration and long standing drift remain limitations. These tests establish behavior in simulation only.

### Reproduce the checks

Use the [local setup](#local-setup) below, the MuJoCo 4.1.0 Python environment, Hypothesis, pytest and Playwright Chromium. Run each scenario separately from the repository root.

```sh
python -m pytest -q tests/test_crossing*.py
python scripts/crossing-browser.py --video
python scripts/crossing-browser.py --interventions
python scripts/crossing-browser.py --mobile --delayed
```

The browser checks actual camera requests, native motion, contact, stopping and final measured distance. The intervention run covers the camera mid-stride, restores it, holds the cart in place, pauses past the deadline, clears the cart under cover and uncovers the camera. The delayed run cancels the automatic crossing and sends the cart later from a 390 px viewport. A native counterfactual walks straight at 0.24 m/s through the same default crossing and hits the cart on both robots.

Traces, screenshots and optional recordings go to `.morpheus/training/browser/crossing/`. Each trace includes the commands and separate simulator measurements. The field `minClearance` measures horizontal base center to box edge, so it overestimates body clearance. Use MuJoCo contacts to check for collision.

## Follow an object

Open [Follow an object](http://127.0.0.1:5197/?view=vision) under **Teach**. Leave **avocado** selected and press **Start tracking**. Move the slider from 1.00 to 1.80 m while the robot walks. The estimated stop should move forward. Hide the object and check that motion pauses. Show it again, click **Review object** and compare the two images. If you recognize the original, choose **Confirm original** to resume. Switching the prop to a bottle tests whether the robot rejects a different object. The target field and scene selector are independent.

To test a second object, start following the avocado and select **Water bottle** under **Second object**. Move the target to 1.80 m. Press **Move into the path** to interrupt the walk and **Move to the side** to resume. Choosing a second avocado pauses tracking. After the camera sees two matches, remove the copy, click **Review object** and check the frozen image. Press **Confirm original** only if you know that it is the original object. **Keep looking** resumes the camera while the robot stays still. You can correct the scene and review again without restarting the walk.

If the color image keeps moving but a distance sensor repeats a previous reading, the interface names the center, left or right sensor. Wait for fresh readings before reviewing the target. After losing the target or interrupting the camera, compare **Last tracked view** with the frozen image. If you cannot tell the two objects apart, keep the robot paused. Use **Keep looking**, remove the copy and show the original again. The robot needs two fresh matching views after you confirm. When a previous obstacle blocked the path, it takes an extra view before moving. Normal moves with a working camera can still trigger automatic replanning.

To try two independent obstacles, put the avocado at 1.80 m, start tracking, add a water bottle as the second object and move it into the path. Expand **Third object** and choose **Water bottle** there too. Drag the third object along or across the aisle. Set **Second object** to **None**. The robot should stay still while the remaining bottle blocks the path. Press **Remove third object** to clear it. These are visual and depth props in the sample kitchen. They do not simulate forces against the robot.

To reproduce an overlap, set the second avocado to **Move into the path**, use **Across the aisle** to move it 40 cm to the right, then move **Second object along the aisle** to the target’s distance. Slide the copy through the center. The two props can occupy the same position in this visual experiment. They have no physical contact forces. With two different objects, move them apart until the camera sees both clearly again. The robot can resume automatically if it kept the target in sight and the path is clear. If it lost the target, review the original. When the app asks you to show only the original, remove the other objects first.

To test a hidden object, choose **Go2** before starting, leave the avocado at 1.00 m, add a water bottle and press **Move into the path**. Set **Across the aisle** to **Center** and the bottle’s distance to 1.35 m. Press **Start tracking**. The bottle can disappear behind the avocado in the main view. The robot should pause. Remove the bottle to continue.

To repeat the car test, choose **Toy car** under **Object on the floor** and type **toy car** in the target field. The car is a CC0 [Khronos sample](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/ToyCar) by Guido Odendahl and Eric Chadwick. The renderer removes its fabric stand and cameras.

To try something absent from the sample library, import a trusted, self-contained GLB under 16 MB before starting. Choose a single object, with Y up and the origin near it. Give the object a short name in the target field. Embedded textures work. External dependencies are blocked. The browser rescales the longest dimension to 36 cm and renders a floor prop. A multi-object diorama can make the subject too small to recognize.

## Show the robot an object without naming it

Choose **G1** or **Go2**, place an object on the floor and click **Choose in camera**. Select one numbered outline with a click, tap or the keyboard. The preview stays still while you choose. The robot checks two fresh frames before moving. If no outline appears, move the prop into view or separate it from nearby items. A new run needs a new example.

For an object that looks different from behind, start with the avocado and choose **Teach two angles**. Select its outline, turn **Second angle** to 180° and press **Check this angle**. Compare the frozen image with the first thumbnail. Select the outline to confirm, or press **Try another angle** or **Use first view only**. The rotation slider controls the first prop. The robot stays still throughout selection. A new run forgets both examples.

For an object that looks different up close, choose **Teach two distances** and select the first object. Move it 25–95 cm along the aisle, then press **Check this distance**. Compare the new image with the first view and confirm that it is the same object. The kitchen returns the object to its original position before the robot starts. **Use first view only** also restores that position.

The worker accepts one usable candidate within 12 cm of the first estimate and requires median image similarity of at least 0.78. A second surface in that radius or a stale capture requires another view. Successful enrollment keeps the original tracking anchor. A future match must pass both visual tests against a single confirmed view. The two examples cannot supply separate pieces of a match. This requires a person to verify that they chose the same object.

Open **Rotation and lighting** to turn the first object, change camera exposure or adjust the light on both props. Reset the controls if a preview is too dark or washed out to select. Exposure affects the entire camera image. Prop lighting leaves the baked kitchen splat unchanged. These controls simulate image changes without calibrating a physical camera.

To try two models from your Mac, use **Import a local GLB** and **Import a second GLB** before starting. Selecting **Copy of first import** creates an identical distractor. Move the second object into the path and use **Across the aisle** to move it sideways. The user can select an off-centre object, but navigation is restricted to the central aisle.

* Selection uses the exact JPEG displayed in the frozen view. The worker returns up to four candidate boxes from the registered depth image, ordered from left to right. Only an index and a single-use ticket go back to the worker when the user chooses. The example request carries no name, class, asset identifier or position. A preview frame older than one second cannot produce a new choice. An idle choice expires after 60 seconds.
* The local image encoder compares three zoom levels against each fixed example. The median cosine similarity must reach 0.78 with RGB histogram similarity of at least 0.55, or 0.85 with color-ratio histogram similarity of at least 0.65. The second comparison tolerates a change in brightness. These thresholds are experimental.
* A candidate needs at least 12 foreground samples. We reject views when 45% or more of the samples have a channel at 250 or higher, or when at least 60% have all channels below 30. The original example stays fixed in local worker memory until a new run or idle expiry. This avoids learning a distractor during an occlusion. There is no fine-tuning or cloud request.
* The foreground algorithm separates nearby surfaces using floor location and connected pixels. Disconnected details fully enclosed by a silhouette in the same floor group stay together. Touching objects, unseen sides, shadows, different lighting and very similar colors can still defeat the comparison. Selecting an example establishes what to follow without giving the robot a semantic name.

## Local setup

Follow the [kitchen prerequisites](TRAINING.md#train-in-the-rustic-kitchen) for the robot controllers, registered World Labs splat, collision mesh and grid. Run the following from the project root with the training virtual environment activated.

```sh
uv pip install -r requirements-vision.txt
python -m pipeline.training.prepare_vision
python -m pipeline.training.vision_api
```

Start Vite in another terminal with `npm run dev -- --port 5197`. The camera worker listens on loopback port 8099. It is independent of the training worker on 8097. The first start loads model weights and trains a navigation policy. Allow extra time when the Mac is under memory pressure. One camera session runs per worker. Starting a new session replaces the previous one.

For clearance against the scanned floor color before the first step, install Chromium with `python -m playwright install chromium` and run `python scripts/prepare-kitchen-floor-color.py` while Vite and the worker are running. Restart the camera worker afterwards. The script records 10 eye poses during each robot's MuJoCo walk and renders the static room from the center and right cameras at each pose. The resulting G1 and Go2 reference is saved to `.morpheus/assets/kitchen-floor-color.npz`. The worker checks the scan, collider, alignment and floor grid before using it. Rebuild the reference if those change.

* The browser renders a 512 × 512 stabilized virtual eye camera from the simulated robot pose. The same virtual eye renders a synchronized 192 × 192 depth image of the registered kitchen collider and visible prop surfaces. Each pose ticket requires a center JPEG and axial depth in millimetres. Before learning the first floor image, when extending the route, when rechecking a shortened route past a remembered obstruction, and while checking an unexpected floor change, the worker also requests a right-eye JPEG using the same pose ticket. On every frame, including while walking, the worker also requests two synchronized depth maps from virtual cameras 15 cm to either side of the main eye. These offsets are a simulation assumption. Only the main eye supplies the recognition image and target position. CSS annotations, prop identity, file name and slider position stay outside the camera input.
* The current worker uses [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) locally on Metal when available. The first setup downloads roughly 1.5 GB for this model, plus props and the previous OWLv2 model. A machine with only the old OWLv2 assets uses that detector until the new assets are prepared and the worker restarted.
* The SigLIP worker groups depth samples between 4.5 and 45 cm above the calibrated aisle floor using 3 cm cells. It masks neighbouring surfaces in the image and scores three crops per region against the user’s phrase and other plausible labels. For uncertain predictions it also scores horizontally flipped crops, pooling each pair as one vote. The detector uses agreement, a minimum absolute score and separation from the next label. The scores are uncalibrated. At least two scales and two successive frames must support a new lock.
* After a lock, at most three consecutive marginal observations may maintain the last estimate if the same label still wins, appearance cosine similarity is at least 0.915 and displacement is under 8 cm. These frames cannot initialize or reacquire a target, change the stop or count toward a completed hold.
* The median lateral coordinate and 80th percentile of visible aisle coordinates estimate the target position. This approximate centre can be biased toward the camera, especially for deep objects. A shift above 14.5 cm changes the planned stop and clears the previous hold. The imitation and PPO student drives the locomotion policy. MuJoCo checks stability for half a simulated second.
* A missing, competing, stale or out-of-bounds observation suspends simulation steps. A frame more than one second after ticket issuance is stale. When the browser disconnects, there are no new steps. Freezing simulated time does not establish physical braking ability.

The SigLIP worker scores up to four separate regions and retains unclassified surfaces of at least 12 pixels for a straight-line clearance check. A separate surface in the swept corridor clears the hold and requires two fresh target observations before movement. If two items match the query, the worker requires a human identity check before the next lock, even if one returns to the exact same position. The camera cannot tell identical objects apart. When the camera loses the target, the next strong match needs review. An instantaneous substitution between two otherwise matching frames can still go undetected. Touching objects can merge, small returns can disappear, and the camera cannot see behind the robot. The legacy OWLv2 fallback lacks the unclassified-surface gate.

This experiment covers following one floor target with a second prop nearby, navigation and stopping. It assumes a known floor, camera calibration and simulator pose. The visual prop has no contact dynamics. It cannot establish that the robot can grasp it, recover it from outside the camera view, reconstruct an unseen room or safely drive on real hardware. The kitchen is an estimated-scale sample. Recognition can fail even on supplied assets, particularly the small lamp post.

## Reproducible checks

```sh
python -m pytest -q tests/test_training_vision.py tests/test_training_replay.py tests/test_training_first_sight.py tests/test_training_kitchen.py tests/test_training_rescan.py
python -m playwright install chromium
python scripts/vision-browser.py --faults --clutter --partial-depth --out /tmp/vision-clutter
python scripts/vision-browser.py --faults --prop ToyCar --query "toy car" --out /tmp/vision-car
python scripts/vision-recognition.py --distances .55 1 1.35 1.8
python scripts/vision-first-sight.py --out /tmp/first-depth.json
python scripts/vision-first-sight.py --unseen --out /tmp/first-unseen.json
python scripts/vision-first-browser.py --out /tmp/first-live
python scripts/vision-through-browser.py --cases new remembered extension swapped --out /tmp/vision-through
python scripts/vision-through-browser.py --cases left right --exposure --probe-gap --out /tmp/vision-last-eye
python scripts/vision-through-browser.py --cases blind blind-late blind-extension clear-extension --out /tmp/vision-color-floor
python scripts/vision-through-browser.py --cases blind --local /path/to/Duck.glb --out /tmp/vision-color-duck
python scripts/vision-floor-contrast.py
python scripts/vision-shadow-sweep.py
python scripts/vision-shadow-browser.py --sustained --out /tmp/vision-shadows
python scripts/vision-shadow-browser.py --moving --out /tmp/vision-moving
python scripts/vision-shadow-browser.py --intrusion muted --out /tmp/vision-muted
python scripts/vision-shadow-browser.py --intrusion bottle --out /tmp/vision-bottle
python scripts/vision-through-browser.py --cases startup startup-blind --out /tmp/vision-first-floor
python scripts/vision-through-browser.py --cases startup-margin startup-extension --replay-eye --out /tmp/vision-extension
python scripts/vision-through-browser.py --cases clear-extension blind-extension --out /tmp/vision-extension-control
python scripts/vision-through-browser.py --cases visible-return two-visible --out /tmp/vision-return
python scripts/vision-through-browser.py --cases two-blind repeat-extension --replay-eye --out /tmp/vision-repeat
python scripts/vision-through-browser.py --cases visible-blind-return visible-blind-spaced --out /tmp/vision-lost-range
python scripts/vision-crossing.py --out /tmp/vision-crossing
python scripts/vision-outage-browser.py --out /tmp/vision-outage
python scripts/vision-outage-browser.py --faults out-of-view --out /tmp/vision-gap
python scripts/vision-outage-browser.py --modes example --local /path/to/Duck.glb --faults out-of-view --out /tmp/vision-gap-duck
python scripts/vision-outage-browser.py --faults replay-color replay-depth replay-both replay-loop replay-metadata --approval-fault --out /tmp/vision-replay
python scripts/vision-outage-browser.py --modes example --local /path/to/Duck.glb --faults replay-both replay-loop replay-metadata --approval-fault --out /tmp/vision-replay-import
python scripts/vision-browser.py --clutter --clearance-replay --partial-depth --faults --out /tmp/vision-replay-clearance
python scripts/vision-outage-browser.py --modes text --faults replay-noise replay-speckle --sigma 9 --approval-fault --out /tmp/vision-noisy
python scripts/vision-outage-browser.py --modes example --local /path/to/Duck.glb --faults replay-noise-loop --sigma 11 --approval-fault --out /tmp/vision-loop
python scripts/vision-outage-browser.py --modes example --local /path/to/Duck.glb --faults out-of-view --live-transcode --sigma 11 --out /tmp/vision-fresh
python scripts/vision-small-step.py
python scripts/vision-browser.py --clutter --pending-review --partial-depth --clearance-replay --out /tmp/range-review
python scripts/vision-outage-browser.py --robots g1 --modes text --faults replay-range --range-mm 6 --review-gap --approval-fault --approval-channel left --out /tmp/range-left
python scripts/vision-outage-browser.py --robots go2 --modes example --local /path/to/Duck.glb --faults replay-range-loop --range-block 4 --review-gap --approval-fault --approval-channel right --out /tmp/range-right
python scripts/vision-outage-browser.py --modes example --local /path/to/Duck.glb --faults replay-range-loop --range-mm 10 --approval-fault --out /tmp/range-loop
python scripts/vision-outage-browser.py --modes example --local /path/to/Duck.glb --faults out-of-view --live-range --range-block 4 --record-depth --out /tmp/range-live
python scripts/vision-range-sweep.py --seed 7319 /tmp/range-live/*.depth.npz
python scripts/vision-angle-browser.py --out /tmp/vision-angles
python scripts/vision-example-browser.py --duck /path/to/Duck.glb --out /tmp/vision-examples
python scripts/vision-example-browser.py --duck /path/to/Duck.glb --stress --out /tmp/vision-stress
python scripts/vision-recognition.py --duck /path/to/Duck.glb --conditions shifts --save-views /tmp/shifts.npz --out /tmp/shifts.json
python scripts/vision-recognition.py --conditions shifts --replay-views /tmp/shifts.npz --out /tmp/replay.json
python scripts/vision-recognition.py --duck /path/to/Duck.glb --conditions holdout --second-views /tmp/shifts.npz --out /tmp/angles.json
python scripts/vision-recognition.py --duck /path/to/Duck.glb --conditions sweep --second-views /tmp/shifts.npz --save-views /tmp/sweep.npz --out /tmp/sweep-pair.json
python scripts/vision-recognition.py --conditions sweep --replay-views /tmp/sweep.npz --out /tmp/sweep-single.json
python scripts/vision-recognition.py --examples --duck /path/to/Duck.glb --distances .55 .75 1 1.15 1.35 1.6 1.8 1.95 --out /tmp/example-scores.json
python scripts/vision-browser.py --start-y 1.65 --end-y .85 --out /tmp/closer
python -m pipeline.training.partial_scan
python -m pipeline.training.scan_diffusion
python -m pipeline.training.rescan
python -m pipeline.training.rescan_uncertainty
python -m pipeline.training.rescan_pose
python -m pipeline.training.rescan_views
python -m pipeline.training.rescan_registered
python -m pipeline.training.rescan_faults
python scripts/scan-report-browser.py
python scripts/vision-through-browser.py --cases staggered staggered-blind staggered-far three-overlap
```

The optional fault test blanks two consecutive depth images, then delays two subsequent frames by 1.15 seconds each. It checks that neither the simulated clock nor the robot pose changes on those requests, and that two fresh observations after human review restore motion. The browser check uses Chromium on Metal, captures screenshots and saves pose, score, state and simulated time under `.morpheus/training/browser/vision/`. It checks the frame payload, hides the target, introduces a bottle, restores the target, moves it, waits for a verified stop, compares the true test position against the final robot position and checks mobile overflow. For a held-out asset use `--local /path/to/object.glb --query "object name" --out /tmp/held-out`.

The models and CC0 [Avocado](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Avocado), [WaterBottle](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/WaterBottle) and [Lantern](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Lantern) props are pinned in the downloader and SHA-256 manifest. The props come from the Khronos sample collection, credited to Microsoft, sbtron and Frank Galligan.

## Local results on 10 December 2026

The same camera task now recognizes the toy car that failed in the earlier OWLv2 run. The first test used a local GLB containing the car and its windows. The car subsequently became a selectable demo object. The phrase “toy car” comes from the user query and is absent from the matcher's built-in alternatives.

| Robot and target | Change along aisle | Stop error | Median tracking rate | Trace folder |
| --- | --- | ---: | ---: | --- |
| G1 and toy car | 1.00 → 1.80 m | 0.29 cm | 28.57 fps | menu-confirm |
| Go2 and toy car | 1.00 → 1.80 m | 2.32 cm | 30.30 fps | menu-confirm |
| G1 and avocado | 1.00 → 1.80 m | 4.28 cm | 29.41 fps | match-avocado |
| Go2 and avocado | 1.00 → 1.80 m | 8.85 cm | 27.03 fps | match-avocado |
| G1 and imported rubber duck | 1.00 → 1.80 m | 3.57 cm | 20.83 fps | match-duck |
| G1 and toy car | 1.65 → 0.85 m | 1.64 cm | 21.28 fps | match-closer |
| Go2 and toy car | 1.65 → 0.85 m | 3.21 cm | 20.83 fps | match-closer |

All seven runs replanned once and passed. The first five included blank depth images and delayed frames. Each run also tested hide, substitute, restore, move and manual stop without accidental restart. Trace folders are under `.morpheus/training/browser/vision/`. Stopping errors compare robot position with the test's independently known prop centre and intended standoff. The 12 cm gate applies only to the estimated-scale simulation. Individual runs do not establish a repeatability bound.

The static recognition check held the initial MuJoCo pose fixed and evaluated 18 phrases per frame at four distances for G1 and Go2. With the additional [rubber duck](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Duck) supplied via `--duck /path/to/Duck.glb`, it produced 40 matches for 40 intended queries and rejected all 680 other queries. Results are in `recognition.json`. Three distances informed development. The 1.35 m distance was added afterward. These 720 comparisons reuse 40 views of five objects in one room. They do not test generalization to arbitrary homes, general clutter or identical objects.

The two-object run in `clutter-confirm/` repeated the missing-depth and late-frame checks. Both robots recognized a bottle alongside an avocado, froze for identical copies, refused to pursue the copy after hiding the original, reacquired the original, replanned once after moving it, paused for a bottle in the path and finished when it moved aside. G1 stopped 4.28 cm from the intended stop at a median 29.41 tracking frames/s. Go2 stopped 8.85 cm away at 30.30 frames/s. These rates include single-object frames. The separate static matrix rerun after the change had zero errors in 720 comparisons in `clutter-matrix.json`.

### Selecting a visual example

The final browser runs in `teach-imports/` used both local file inputs and a blank text field. The test created a green version of the same yellow duck GLB by changing the material tint and retaining its mesh and textures. Both robots followed the selected yellow duck, rejected the green one alone, paused for identical copies, and rejected the wrong surviving twin. After the original returned and moved from 1.00 to 1.80 m, each controller replanned once. A nearer duck then blocked the path and moved sideways. Neither simulation advanced during that interruption. Both resumed after a fresh confirmation.

| Camera | How selected | Target pixels covered by the nearer duck | Stop error | Median tracking rate |
| --- | --- | ---: | ---: | ---: |
| G1 | Desktop click | 0 of 246 | 3.61 cm | 19.61 fps |
| Go2 | Keyboard at 390 px | 88 of 240 | 9.57 cm | 14.49 fps |

The coverage check compares depth before and after removing the obstacle at the same frozen pose. Only Go2 demonstrates partial visual occlusion here. G1 saw both objects clearly from above while its path was blocked. These runs cover one room, one imported target and one recolored lookalike. The chosen image came from that same virtual camera. The test does not establish identity for physically indistinguishable objects or across unrelated environments.

The wider static comparison in `teach-extended.json` enrolled five objects at 1 m separately for each robot. It matched all 70 intended pairs at seven other distances and rejected all 280 mismatched pairs. The 350 comparisons reuse 80 images. This is a development check. The first two-duck test merged adjacent objects and the first extended test split an enclosed lamp detail into a second choice. Both cases informed the final segmentation logic and regression tests.

### Rotation, lighting and interrupted tracking

The original five-object test matched 28 of 70 changed views, including 12 of 40 changes in lighting alone. Introducing color ratios alone raised the total to 58, but also accepted 15 wrong matches between differently tinted ducks. The renderer had clipped highlights that made distinct colors look alike. The revised renderer preserves highlight color and the matcher rejects damaged views. Replaying the old, clipped duck images now rejects all their references. Those images cannot establish identity.

| Test after both changes | Intended matches found | Wrong matches accepted | Local report |
| --- | ---: | ---: | --- |
| Five objects, seven changes used during development | 62/70 | 0/280 | `tonal-shifts-replay.json` |
| Four tints of one duck, same changes | 56/56 | 0/168 | `tonal-shifts-variants-replay.json` |
| Five objects, four held-out angles with lighting changes | 35/40 | 0/160 | `lighting-unseen.json` |
| Four duck tints, held-out conditions | 32/32 | 0/96 | `lighting-unseen-twins.json` |

All 40 lighting-only matches succeeded. The development misses were six avocado views and two lamp views. The held-out misses were four avocado views showing the dark skin and one toy car. These matrices reuse the same rendered images for multiple comparisons. The script exits with an error for any miss or false acceptance. Use `--conditions holdout` for the four held-out angles and add `--variants` to test tints. Preserve these options when replaying a saved archive. A separate text regression passed 720 comparisons.

In the live `lighting-confirm/` runs, Go2 and G1 paused for four seconds with only the green lookalike visible. Each reacquired the yellow duck after a 90° turn in dim light, kept tracking through a bright reverse view, rejected an ambiguous twin and replanned once after an 80 cm move. Both remained stationary through a 3.5-second obstruction. The blocker covered 80 of 252 target pixels on Go2 and 0 of 250 on G1. Stop errors were 9.47 cm and 3.52 cm respectively. In `lighting-text-live/`, both robots completed the separate avocado test with clutter, depth loss and delayed frames. G1 stopped within 4.25 cm at a median 19.61 fps and Go2 within 8.94 cm at 18.18 fps.

### Two confirmed views

The second example comes from the 180° development image. We score separate angles against the original front view and the pair, using the same camera data in both cases. With two examples, all five previous misses were recovered. A fresh sweep tests 12 angles from −170° to 160° in 30° steps. Each angle has a fixed random combination of exposure and lighting (seed 142). These are repeated images of the same five assets and kitchen, with two simulated camera heights.

| Comparison | One view | Two views | Incorrect matches accepted with two views |
| --- | ---: | ---: | ---: |
| Four held-out angles, five objects | 35/40 | 40/40 | 0/160 |
| Four held-out angles, four duck tints | 32/32 | 32/32 | 0/96 |
| Twelve new angles, five objects | 102/120 | 117/120 | 0/480 |
| Twelve new angles, four duck tints | 94/96 | 94/96 | 0/288 |

The paired sweep still missed the lamp post at 100° for both cameras and −170° for G1. Both methods also missed the orange duck at 70° and 100° for G1. The image similarity did not meet the stronger threshold needed to rely on color ratios. Both sweep commands return a nonzero status when misses occur. Reports are in `angles.json`, `angles-variants.json`, `sweep-single.json` `sweep-pair.json` and the corresponding `-variants.json` files under the browser evidence folder. Repeat each archive and scoring command with `--variants` and separate file names to compare the four duck tints.

The `angle-confirm/` browser tests enrolled a front and back view of the avocado using the desktop G1 and mobile-width Go2 interfaces. Both remained stationary through a retake, then required two new camera frames to move. After losing sight of the avocado, each recovered at −135° under changed lighting, paused for a substituted bottle and replanned once when the original moved from 1.00 to 1.80 m. Stop errors were 2.35 cm for G1 and 7.24 cm for Go2. The run checks simulated poses, camera payloads and completion in the live worker. Static comparisons alone do not establish closed-loop success. The original single-view interruption and identical-copy checks passed again on both robots in `pair-original/`.

### When the first image already contains an overlap

A rapid change of camera pose uncovered a stale depth read. Chromium rejected the CPU read when a WebGL pixel pack buffer was still bound. Of 599 changes in viewpoint, 318 returned an identical preceding depth image. We discarded that run (`first-invalid-pack`). The renderer now unbinds the buffer during the read, restores it afterwards and clears the destination before every read. A pixel without a successful write reports zero depth. Both replacement archives passed the checks for duplicate consecutive depth images and WebGL read errors.

The worker checks whether the center image contains a single depth region while a side view reveals a second surface. It can also withhold a lock on a dense silhouette with two lobes or a width above 37 cm. These checks are tuned for simulated props scaled to 36 cm. They can reject a wide or oddly shaped single object. Copied depth buffers, blank side views and single-region offsets over 12 cm invalidate the inspection. When an earlier obstruction still lacks valid clearance, the existing center-ray check keeps the robot paused and preserves the target label.

| Test layouts with two props | Two regions in center view | Two regions in any view | Center separated or inspection paused | Pairs still seen as one |
| --- | ---: | ---: | ---: | ---: |
| Development, 160 | 107 | 123 | 144 | 16 |
| New positions and turns, 160 | 98 | 106 | 152 | 8 |

The two sets reuse the same kitchen and assets. The second set changes the direction of approach, object rotation and distance to the camera. There were no false holds on 40 development and 80 additional single-object layouts. All 24 unresolved pairs had centers only 8–13 cm apart laterally, and no more than 10 cm apart along the aisle. The visual props can interpenetrate. For the 16 unrotated cases with at least 40 cm of separation along the aisle, the center view distinguished 12 pairs. The side cameras flagged the four remaining Go2 cases. This measures depth grouping and abstention, not semantic recognition, contact or real hardware accuracy.

The raw archives `first-sight.npz` and `first-unseen.npz` can be rescored with `--replay` and the corresponding options. The final scores are in `first-validated.json` and `first-unseen-validated.json`. The browser test starts with a bottle hidden from Go2, then repeats a touching-avocado scenario using both text and visual selection for each robot. It forces seven GPU reads to return without writing, spanning three consecutive camera frames. It verifies a frozen position and clock, a new lock on fresh images, an 80 cm target move, one replan and a verified stop.

All five final live runs passed in `first-confirm/`. The center camera saw one depth region in the hidden-bottle test, while each side camera saw two. The touching examples had one region from all three views and triggered the silhouette check. Every run paused for all three injected blank frames before reaching the new stop. G1 stopped within 4.28 cm and Go2 within 8.87 cm. Separate regression traces are in `first-faults2/`, `first-angles/`, `first-stress/` and `first-cross/`. Those runs preceded the final copied-buffer and alignment checks.

### When objects cross

The earlier tracker accepted a single match within 12 cm of the last known location after seeing duplicates. In `cross-before/`, the two avocados merged at a 22 cm lateral offset. The tracker resumed on the combined silhouette and kept following the copy after the original disappeared. The simulated clock advanced 0.86 s and 0.78 s on G1 and 0.80 s and 0.76 s on Go2 for visual and text selection respectively. These intervals start when the second avocado first matched.

The worker now remembers duplicate matches across missing frames. It also remembers when a target and another detected surface are within 36 cm of each other. If they collapse to one surface, motion pauses. For two distinct items, separating them by more than 36 cm can clear the overlap if only one matches and the tracker retained the original. The distance is an experimental bound based on the simulated prop scale.

After duplicates, a lone strong match can be reviewed if neither box dimension exceeds 1.4 times its last locked value. The frozen camera image has a single-use ticket valid for 60 seconds. Confirmation preserves the existing appearance reference. The next two observations must still match within 12 cm of the reviewed position with at least 0.80 feature similarity to that image. Missing, competing or changed observations revoke approval. The normal obstacle and depth checks still apply.

The browser test uses two identical avocados for a gradual crossing in text and image modes and a sudden replacement at mobile width. A fourth scenario crosses the avocado with a water bottle. Ground truth, slider values and test labels stay in the browser. For duplicates the test rejects the copy, restores both objects, removes the copy, reviews the original, then moves it 80 cm. The earlier distinct-object test expected automatic recovery. The current test requires a review when only the bottle remains in view. All four scenarios require a fresh lock, one replan and a verified stop.

All eight earlier runs in `cross-final/` passed. The frozen intervals include the first fresh confirmation frame. Comparing every recorded pose, simulated timestamp, stop position and replan count found no change during any of those intervals.

| Crossing scenario | G1 frozen frames | Go2 frozen frames | G1 stop error | Go2 stop error |
| --- | ---: | ---: | ---: | ---: |
| Sudden replacement at mobile width | 30 | 31 | 4.28 cm | 8.86 cm |
| Gradual crossing, visual example | 51 | 51 | 4.28 cm | 8.85 cm |
| Gradual crossing, text query | 54 | 49 | 4.28 cm | 8.86 cm |
| Water bottle, automatic recovery | 27 | 26 | 4.28 cm | 8.85 cm |

For identical objects the interval starts with the first duplicate match. For the water bottle it starts when two depth surfaces become one. Frame counts include time spent waiting for the scene to change. They do not measure detection latency. In `cross-faults/`, both robots also completed the separate clutter, late-frame and missing-depth checks after an identity review. Median tracking rates were 30.30 fps for G1 and 29.41 fps for Go2.

### When only the obstacle loses depth

In the original simulated walk, blanking the range image only inside the detected bottle box left the avocado visible. The controller incorrectly took the missing bottle for clearance. Over six altered frames G1 moved 21.88 mm and Go2 moved 31.66 mm. Both clocks advanced by 0.08 s. The original traces are in `partial-before-g1/` and `partial-before-go2/`.

The current SigLIP worker records the depth of rays hitting an obstructing surface inside the 52 cm corridor. While simulation is paused, the camera pose stays fixed. For an unchanged route, each remembered ray must return a valid range more than 15 mm beyond the obstruction before the controller can resume. A separate check below covers a route shortened to end before the obstruction. The worker checks two consecutive target frames at the same registered projection, then requests a slightly different projection to check that the camera is still updating. Missing returns that intersect the visible path at 5 cm above the floor also pause motion before the first obstacle is seen. The UI shows **Waiting for a clear depth reading**. This test assumes calibrated cameras, an estimated floor plane and a frozen viewpoint. It cannot detect every blind spot, a biased but plausible range or an obstacle outside the field of view.

The `depth-guard/` run injected a four-frame hole in the aisle, then three zero-range and three saturated frames at the blocking bottle. Both robots retained the target and moved **0 mm** during the partial outages. The same runs included total depth loss, late frames, an identical distractor, a wrong object, hiding and restoring the target, and an 80 cm change to the target position. Both replanned once and passed after the obstruction moved aside.

| Robot | Stop error | Median tracking rate | Imported rubber duck stop error in a separate run |
| --- | ---: | ---: | ---: |
| G1 | 4.22 cm | 28.57 fps | 3.63 cm |
| Go2 | 8.84 cm | 27.78 fps | 9.50 cm |

The imported-object checks in `guard-duck/` used `--local /path/to/Duck.glb --query "rubber duck" --faults`. They checked total depth loss and late frames. The partial-depth fault test uses the avocado and bottle fixture.

The previous RGB-D baseline under `zoom1/` reached 4.3 cm for G1 and 8.8 cm for Go2 on avocado, and 3.5 cm for G1 on the duck. The car did not acquire. The previous floor-only errors were 11.3, 19.8 and 15.8 cm respectively. A failed car walk in `car-live/` showed why a brief loss of classification certainty needs a continuity check. A near tie closer to the goal in `car-menu/` motivated the flipped-crop check.

### Replacing a target while the camera is offline

The first four trials in `outage-before/` hid the avocado and put a copy in view while the center depth image was blank. Neither camera ever saw the two objects together. Both robots resumed following the copy. In the two text trials the copy appeared 50 cm farther away and caused a replan. In the two visual trials the copy occupied the original position.

Once the tracker has an appearance reference, an expired frame, center depth with no returns between 100 and 5,000 mm, or a decoded image with a range of at most two levels in every color channel requires human review. A frame that fails the path check while completing an approved lock revokes that approval. The last strong camera crop stays in the browser for comparison. A user can still approve the wrong object. These checks do not detect every frozen image, partial obstruction, noisy sensor fault or substitution.

Each robot repeated both swaps under three conditions in `outage-final/` using missing depth, flat grey video and frames delayed by 1.12 seconds. The test rejects the copy, removes it, restores the original, confirms it and moves it from 1.00 to 1.80 m. It checks pose, clock, destination and replan count while paused, then checks a fresh lock, one replan and a stable stop. The visual trials use a 390 px viewport. The text trials use a 1,280 px viewport.

All 12 substitutions kept the clock, pose, stop and replan count unchanged through 23–29 interrupted frames per trial. All 12 walks finished after the original returned. Absolute stop errors were 4.28 cm for G1 and 8.86–8.87 cm for Go2. The separate `outage-path-final/` runs included two simultaneously visible objects, a partial floor hole, missing and saturated range readings at a bottle and a cleared path. Both passed with one replan and median tracking throughput of 29.41 frames/s. The five startup and GPU failure cases passed in `outage-first/`. Go2 also passed a sudden swap and a crossing with a different object in `outage-cross/`.

### Replacing the target while the camera keeps working

The original disappeared for several frames before a copy appeared. The camera kept sending live images and depth. It never saw both objects together. In `unseen-copy-before/` all four trials followed the copy. The simulator advanced 0.26–0.32 seconds. Both text trials changed the destination when the copy appeared 50 cm farther away.

After a lock, losing the match or exhausting the allowance for weak frames now pauses the robot and requires review. A visible target can still move and trigger automatic replanning. If the image is too large for the 1.4× box check, separate the objects and show the original near its previous position. **Keep looking** discards the review ticket without authorizing motion. The camera gets a new ticket so time spent comparing images does not count as sensor delay. The 60 second review limit still applies.

In `unseen-gap-final/` and `unseen-duck-final/`, each run rejected the copy after a 1.2 second review, confirmed the restored original and moved it 80 cm. The clock, robot pose, destination and replan count stayed unchanged for all 24–27 frames from loss through the first post-approval confirmation. All six runs then replanned once and stopped. See `unseen-audit.json` beside the traces.

| Selection and replacement | G1 stop error | Go2 stop error |
| --- | ---: | ---: |
| Avocado by image, same position | 4.28 cm | 8.86 cm |
| Avocado by name, 50 cm farther | 4.28 cm | 8.86 cm |
| Imported duck by image, same position | 3.71 cm | 9.10 cm |

Both robots passed sudden duplicate swaps and a bottle crossing in `unseen-cross-final/`. They waited for review when the bottle alone remained visible. Both also passed partial depth loss and a blocking bottle in `unseen-control-final/`, and rotation, lighting, lookalike and obstruction tests in `unseen-stress-final/`. A clear path allowed automatic recovery when the target remained visible. The browser tests use simulated props and an instrumented floor. They cannot establish the identity of two indistinguishable objects.

### Old camera images on new requests

A valid request ticket and a short response time do not establish that the sensor refreshed. The `replay-before/` trials repeatedly sent a previously valid color image, center depth image, both images or a four-frame recording with new tickets. All eight text trials continued tracking. Across eight or nine injected requests the simulation advanced by 0.40–0.46 seconds and the robots moved 0.33–1.83 cm.

The worker now retains up to 256 SHA-256 fingerprints across the decoded RGB pixels and the three depth channels. Each fingerprint belongs to one channel and the optical pose at capture. A repeat from another pose pauses the robot before inference and invalidates any approval. A rejected loop cannot evict its own history. The worker forgets the history at a new run or idle timeout. Frames from a genuinely stationary view can be identical.

A second test froze the last image immediately after the user pressed **Confirm original**. With just the pose check, G1 advanced 0.04 seconds and Go2 advanced 0.06 seconds in `replay-still-before/`. The first version changed its vertical field of view by 0.02° between confirmation images. The current camera uses larger steps, described below. The body stays still. Both the renderer and depth backprojection use the issued calibration. Repeating the first image at that changed projection prevents the lock.

A previously obstructed path has a stricter requirement. The original depth rays must still be clear on two readings. Checking the changed projection *between* those readings left a failure at the last request. In `replay-clearance-trial/` G1 advanced another 0.08 seconds. The new order uses both registered views first and the optical check last. The changed projection cannot overwrite the remembered ranges. A new obstacle, depth hole, duplicate, late frame or unexpected target jump can still veto the walk.

In `replay-clearance-before/` G1 advanced 0.14 seconds and Go2 advanced 0.08 seconds on repeated clearance frames. In `replay-clearance-final/`, six injected repeats per robot produced zero change to the clock, pose, destination and replan count. Both walks required another review and finished with one replan. Absolute stop errors were 4.23 cm and 8.84 cm respectively. Median tracking rates during this run were 20.83 and 17.39 frames/s.

The first comparison hashed JPEG files. Changing a timestamp in a JPEG comment left every pixel identical but allowed G1 to advance by 0.42 seconds and Go2 by 0.50 seconds (`replay-metadata-before/`). The worker now decodes the JPEG once and shares the resulting RGB image between the fingerprint check and recognition. Both text trials and both imported-object trials with changing comments then held still.

In `replay-final/` both robots ran four replay modes each with text and visual selection. In `replay-import/` each repeated the frozen pair and four-frame loop using the imported duck with no text label. These 20 walks were run before the JPEG metadata fix. The six follow-ups in `replay-pixels/` and `replay-pixels-import/` cover changing comments and recheck the recorded loop on the duck. Every walk also froze the image immediately after the user approved the original. The copy never appeared beside its original during the swap.

| Robot and object | Completed walks | Absolute stop error |
| --- | ---: | ---: |
| G1, avocado | 9 of 9 | 4.28–4.29 cm |
| G1, imported duck | 4 of 4 | 3.72–3.91 cm |
| Go2, avocado | 9 of 9 | 8.86 cm |
| Go2, imported duck | 4 of 4 | 9.10–9.42 cm |

The trace audit covers 1,166 frames from the first replay until tracking resumed. These include 369 initially replayed frames and 171 repeated after approval. No frame in the paused interval changed the simulated time, robot position, destination or replan count. Each completed walk required one replan after moving the original by 80 cm. Per-run counts and trace paths are in `.morpheus/training/browser/vision/replay-audit.json`.

After the pixel change, the two runs in `replay-pixels-path/` again held both robots still through all six replayed clearance requests. They finished with stop errors of 4.22 cm for G1 and 8.85 cm for Go2. The two control walks in `replay-pixels-control/` used partial depth holes and an actual obstacle without a replay. They resumed automatically when the path cleared, each replanned once, and both reached a median tracking rate of 30.3 frames/s.

### Frozen images with changing pixels

In `lossy-before/` the depth camera stayed live while the color image came from the last good frame. With JPEG quality changing on each request, G1 advanced 0.26 simulated seconds and Go2 advanced 0.22 s before an exact repeat. Adding independent noise to the same frozen image allowed 0.44 s and 0.42 s of movement respectively.

In addition to the exact hashes, the worker now holds four 64 × 64 luminance summaries in memory. Each value represents an 8 × 8 block. It compares different optical poses, allowing small differences from JPEG encoding and noise. One isolated bright block cannot establish motion. If fewer than four blocks change by more than six levels, the worker tests whether changes concentrate at existing edges. It ignores nearly black or white reference blocks in that comparison because clipping biases their mean. A suspected repeat pauses the walk and revokes approval. The UI says **Camera may be frozen** because the check is a heuristic.

**Why the camera sometimes changes zoom.** A real 0.4503 mm Go2 step triggered a false freeze at 0.62 s in `lossy-text-final/go2-text-replay-noise.json`. The worker kept requesting the same pose and rejected 708 consecutive live frames. For the next walking or confirmation view it now chooses an unused projection among the last four views within 2 mm. The five settings span 69.76° to 70.24° in 0.12° steps. The two original checks for a previously blocked path keep their registered rays. Only the final optical check can change their projection.

The isolated browser reproduction in `scripts/vision-small-step.py` re-renders the recorded poses from `tests/fixtures/go2-small-step.json` with the real kitchen renderer. It supplies the poses offline. At 70° just one block changed by over six levels. At 69.88° there were 27. The new live image passed and the original RGB paired with new depth was rejected. See `robust-small-step.json`. The separate closed-loop tests below use the worker and MuJoCo directly.

| Browser runs | G1 stop error | Go2 stop error |
| --- | ---: | ---: |
| Noisy still, live depth | 4.28 cm | 8.86 cm |
| Noisy still with a moving bright block | 4.29 cm | 8.86 cm |
| Four replayed views of an imported duck | 3.78 cm | 9.54 cm |
| Fresh noisy views of the duck, with a target substitution | 3.78 cm | 9.56 cm |
| Missing depth at an obstruction, then frozen clearance | 4.26 cm | 8.85 cm |
| Two enrollment angles, lighting change and loss | 2.31 cm | 7.29 cm |

All 12 walks in `robust-gait/`, `robust-duck/`, `robust-fresh/`, `robust-path/` and `robust-angle/` finished with one replan. The first three groups used JPEG qualities of 72, 85, 91, 79 and 94 in rotation. Noise was independent per RGB channel, with a standard deviation of 9 levels for the avocado and 11 for the duck on an 8-bit scale. In the six replay trials all 118 repeated images were rejected, including 30 after approval. Across the first eight walks, all 313 frames from loss or replay through confirmation kept the pose, clock, stop and replan count fixed. There were no replay alerts on the fresh noisy controls. The audit observed 15 sub-2 mm steps between consecutive tracking frames. Each used a different projection. Per-walk results are in `robust-audit.json`.

After moving projection selection into the camera run, four more live walks passed. Go2 rejected the moving bright block and stopped within 8.86 cm in `projection-swap/`. G1 rejected the four-image duck loop and stopped within 3.85 cm in `projection-duck/`. Both held through repeated clearance frames in `projection-path/`. G1 stopped within 4.26 cm at a median 19.23 frames/s and Go2 within 8.84 cm at 14.49 frames/s. These are observed rates on this Mac under varying load.

**Offline replay sweep.** The first block comparison caught 251 of 400 altered copies. The first edge-based version missed two of 1,782 copies from the lighting and pose archives. Each miss came from a single block changing by seven levels. After limiting the influence of isolated outliers, the same checks caught 400 of 400 walk samples, 1,944 of 1,944 angle samples and 1,782 of 1,782 lighting and pose samples. Another noise seed caught 3,726 of 3,726 copies from the same 414 source images. This last experiment varies the noise, not the rooms or objects. It uses synthetic fresh depth identifiers to isolate RGB matching and does not measure task completion.

To reproduce the sweep with existing local archives, run the following from the project root. Use `--samples` on the live control command to save new calibration images locally. Recording is off by default.

```sh
v=.morpheus/training/browser/vision
python scripts/vision-replay-sweep.py "$v"/lossy-live/*.samples
python scripts/vision-replay-sweep.py --seed 7319 "$v"/{sweep,sweep-variants,shifts,shifts-variants,tonal-holdout,tonal-holdout-variants}.npz
```

The results are in `lossy-calibration-robust.json`, `lossy-validation-robust.json` and `lossy-independent-robust.json`. The two development misses are in `lossy-misses.json`. Low texture can still cause a false pause. A sufficiently altered image, a longer lossy recording, changing noise on frozen depth, unseen footage or a sequence matched to the requested projection can escape these checks. The simulated camera does not authenticate a physical sensor.

### Frozen depth with live video

In `range-before/` the color camera stayed live. Every request used a new ticket and fresh Gaussian noise with a standard deviation of 3 mm. G1 advanced 0.44 simulated seconds on a frozen depth image and 0.36 s on a loop of four images. Go2 advanced 0.34 s and 0.42 s respectively. Exact depth hashes missed all four faults.

The worker keeps the last four sets of depth readings in memory, separately for the center and two side cameras. It compares only different optical poses. Each 192 × 192 depth image is divided into 16 × 16 tiles and smaller 4 × 4 regions. Motion tends to change neighboring ranges together. If the larger regions show little more variation than expected from the smaller regions, the worker checks whether visible depth boundaries moved. It requires at least six different tiles where a new reading changed by over 12 cm and agrees within 6 cm with an adjacent surface in the earlier image. Isolated spikes cannot establish a fresh view. Rejected observations cannot update any channel’s history.

The comparison needs at least 48 tiles with 128 usable rays each. Other checks cover blank frames, missing path measurements and remembered obstacles. The near-repeat check cannot establish freshness when there is too little common depth. A stationary view can legitimately repeat. The separate optical check before movement still applies.

**Calibration.** A pixel-level check missed all 278 replays with noise shared across 4 × 4 patches. Switching to the two spatial scales caught them, but paused on three live Go2 views. In those views, 12–15 separate tiles showed a shift to a neighboring surface. The boundary check resolved the three false pauses. The recorded avocado walks then had zero misses or false holds in 1,668 paired comparisons. On separate duck walks with a different seed, all 1,632 old views were rejected and all 1,632 corresponding live views were accepted. Each comparison used an actual rendered range image, with synthetic noise. The six conditions used 0, 3, 6, 10 or 15 mm of independent jitter or 3 mm shared across 4 × 4 patches. See `range-sweep-first.json`, `range-sweep-tiles.json`, `range-sweep-edges.json` and `range-sweep-duck.json`.

**Closed-loop checks.** In four browser walks, the worker rejected 81 noisy range replays. Of those, 21 were sent after the user confirmed the original. Each post-approval test froze only one camera. Both other depth views and the color image remained live. None of the 197 frames from the first replay through confirmation changed the clock, robot pose, destination or replan count. Two additional walks with fresh 3 mm patch noise on every active range camera had no replay alerts across 323 frames.

| Live kitchen test | G1 stop error | Go2 stop error |
| --- | ---: | ---: |
| Pending copy at review, missing depth, then repeated clearance | 4.29 cm | 8.85 cm |
| Missing frame at review, then left or right depth freeze | 4.28 cm | 9.48 cm |
| Imported duck, four-frame depth loop with 10 mm jitter | 4.02 cm | 9.48 cm |
| Imported duck, fresh noisy depth and a target substitution | 3.62 cm | 9.11 cm |

All eight walks finished with one replan. G1 used a single avocado image with 6 mm noise in the left-camera test. Go2 used a four-image duck loop with 3 mm patch noise in the right-camera test. The two clutter walks reached a median 29.41 tracking frames/s. See `range-audit.json` for the source traces. These tests assume a registered simulated camera and a static kitchen. Other spatial correlations, multipath interference, long loops, missing returns or changes in the room can still defeat these checks.

A final four walks in `range-channel-audit.json` independently checked the worker’s diagnosis against the sensor the test froze. All 89 repeated frames were attributed to the expected channel, including 30 after human confirmation. The interface identified the left, right and center depth cameras separately and preserved the video warning for a repeated color frame. The 390 px right-camera view is in `channel-right/go2-example-replay-range-loop-range-paused.png`.

### Reviewing a moving scene

The original button could lose a click if the next frame arrived without a target. In `range-aisle-trial/`, 1,851 review frames followed a single gap without freezing a preview. A second test deliberately held back an image of a copy until after the user restored the original and clicked **Review object**. The old interface froze the pending copy at x = 2.418 m. The worker did not authorize movement on a changed match.

The interface now waits up to three new captures after the click. Only a fresh reviewable image can freeze the preview. This still requires **Confirm original** and the subsequent sensor checks. In `range-review-final/` G1 and Go2 reviewed the restored object at x = 2.027 and 2.029 m, respectively, while the pending copies were at x = 2.416 and 2.415 m. In `range-side-left/` and `range-side-right/`, a deliberately dropped depth frame during the click did not require a second click. Both robots stayed still.

## Can a partial scan support training?

Yes, for tasks inside observed space or training across hypothetical layouts. A plausible completion can hide a step or put a doorway on the wrong wall. Preserve the original camera poses, depth or mesh support, metric calibration and uncertainty alongside the splat. With only an uncalibrated splat, ask the user for a measured distance and additional views of the intended route.

| Candidate | Role | Limit |
| --- | --- | --- |
| [SceneSense](https://arpg.colorado.edu/scenesense/) | Diffusion fills missing occupancy around RGB-D observations and preserves observed cells. | Requires occupancy evidence and a camera model. The [published setup](https://github.com/arpg/SceneSense) uses Ubuntu and NVIDIA GPUs. |
| [Seen2Scene](https://github.com/quan-meng/seen2scene) | Flow matching proposes whole-room geometry from partial 3D scans. | A plausible complete scene still needs independent checks against the measured room. |
| [InvisiSplat](https://arxiv.org/abs/2612.00753) | Proposes Gaussian appearance and geometry for missing views. | Visual fidelity alone does not verify clearances or contact surfaces. |

The local baseline masks contiguous bands from the registered 5 cm grid covering 25% and 50% of the kitchen test area. It repeats each case with an additional hidden aisle obstruction. Each case checks 56 straight paths. Each occupied run becomes an axis-aligned box, merged across adjacent rows only when the spans coincide. MuJoCo sweeps a 50 cm square footprint against the withheld reference at intervals of at most 2.5 cm. These are collision probes, not full robot trials. Neither policy below uses a generative model.

| Policy | Accepted of 224 | Collisions on accepted paths | Clear paths rejected |
| --- | ---: | ---: | ---: |
| Require observed clear floor | 34 | 0 | 66 |
| Assume unknown cells are clear | 156 | 56 | 0 |

Neither policy altered any observed cell. The experiment returns the bounds of unsupported patches intersecting a requested route. With the 25% mask, the central route needs a new view of a 0.55 × 1.00 m strip. A confirmed obstruction instead returns a blocked route. This guidance is currently available from the Python experiment.

## Local diffusion and rescan experiment

Run `python -m pipeline.training.scan_diffusion` to create `.morpheus/training/scan-diffusion/comparison.html`, a portable interactive report. The same directory contains scores, measured masks, proposals and 32 MuJoCo XML files with axis-aligned boxes plus a collision probe. Open the report locally, switch the hidden obstacle off and on, and compare the same sample. The scan and inferred layout stay identical. Changing the obstacle changes the actual collision result.

In **Measurements**, choose **Blind spot remains** with **Hidden obstacle** unchecked. The route stays unverified. Select **New viewpoint** to restore depth in the strip, then enable **Hidden obstacle** to see why the decision changes. The rescan uses seed 42 of the pose experiment below. Only the measured view updates when changing the survey. The same original scan conditions the 16 diffusion proposals. The browser check covered all 192 combinations at both 390 and 1,250 px and confirmed that the selected state survives reload. Screenshots are in `rescan-390.png` and `rescan-1250.png` beside the report.

The small CPU model trains from scratch on 19,200 procedural floor plans, using 800 batches of 24. It learns to denoise a 20 × 12 occupancy grid conditioned on partial measurements. Each map has 16 samples from a 24-step reverse process. The experiment restores known cells at 5 cm resolution before fitting static boxes. The 25% mask gave 6 distinct layouts and the 50% mask gave 15. A common random seed and identical observed cells keep the hypotheses fixed across each pair of hidden rooms. The generated boxes use a nominal 60 cm height. The system does not infer material, detailed 3D geometry or texture. It has no learned knowledge of this user's home.

| Rule for accepting a route | Accepted of 224 | Collisions | Clear paths rejected |
| --- | ---: | ---: | ---: |
| First diffusion sample | 150 | 50 | 0 |
| Over half the samples agree | 146 | 46 | 0 |
| All 16 samples agree | 84 | 12 | 28 |
| Measured space only | 34 | 0 | 66 |
| Ideal targeted second scan | 100 | 0 | 0 |
| Second scan with a 5 cm gap | 34 | 0 | 66 |

No measured cells changed. All 12 collisions under unanimous agreement came from the deliberately hidden obstruction with 25% missing. For the central test path all 16 samples missed the obstruction. Model agreement cannot verify clearance.

The separate `python -m pipeline.training.rescan` experiment requests the unmeasured portion of each footprint independently. It uses exact withheld floor and obstacle cells as simulated measurements and rejects contradictory inputs. The median requested area was 0.44 m² under the 25% mask and 0.715 m² under the 50% mask. A 5 cm missing column kept every newly queried path unverified. The perfect second scan is an upper bound. Real scans suffer from occlusion, pose errors and missing depth. These tests probe the footprint in one synthetic kitchen, without full locomotion or manipulation across the generated worlds.

### What happens when a second scan is misaligned?

The `rescan_uncertainty` experiment repeats the 224 MuJoCo footprint checks with five random seeds (42–46). We shift each synthetic measurement by up to one 5 cm cell on each axis, independently drop 5% of depth samples and allow up to 12 views per path. Each view covers the remaining gaps plus a two-cell margin. A cell receives a label only when all nine possible registrations of that view support it. Conflicting evidence stops verification. Unseen cells remain unknown. The simulator supplies the withheld truth only to generate measurements and evaluate contacts.

| Method | Clear routes accepted out of 500 | Colliding routes accepted out of 620 | Conflicts |
| --- | ---: | ---: | ---: |
| Single view with alignment uncertainty | 178 | 0 | 0 |
| Repeated views with alignment uncertainty | 488 | 0 | 0 |
| Repeated views with a persistent 5 cm gap | 170 | 0 | 0 |
| Repeated views assuming perfect alignment | 492 | 17 | 23 |

The persistent gap left only the 170 already verified routes available. A separate MuJoCo test placed a small obstacle at either edge of the robot footprint. A one-cell shift hid each contact from the perfect-alignment rule. The conservative check withheld clearance on both sides. Local results are in `.morpheus/training/scan-diffusion/rescan-uncertainty.json`.

These are repeated trials on the same kitchen. They assume a known translation bound, accurate depth labels where measurements exist, and a stationary room. Rotation, scale errors, reflective surfaces and moved furniture can violate those assumptions. The scan experiment is separate from the live camera demo.

### How rotation, scale and moved furniture affect clearance

Run `python -m pipeline.training.rescan_pose` to reproduce the two benchmarks in `.morpheus/training/scan-diffusion/rescan-pose.json`. The first starts from the same 25% and 50% missing bands. We simulate 12 new whole-grid views for each room, with up to 2° of rotation about the grid center, 2% scale error, 5 cm of translation per axis and 1.5% independent missing samples. These are experimental bounds. No camera calibration study is implied.

For each cell we bound its possible pixel positions under those transformations. We accept a label only when every pixel in that rectangle supports it. A pixel combining unknown and measured cells remains unknown. Contradictions veto any affected route. Farther cells generally require more supporting pixels. Across seeds 42–46 there were 500 clear routes and 620 with contacts, counting repeated probes in the same kitchen.

| Registration or view condition | Clear routes accepted | Colliding routes accepted | Routes with conflicting labels |
| --- | ---: | ---: | ---: |
| Assume perfect registration | 432 | 0 | 688 |
| Allow translation only | 492 | 0 | 184 |
| Allow rotation, scale and translation | 490 | 0 | 0 |
| Same bounds and a persistent 5 cm blind strip | 224 | 0 | 0 |
| Remove the strip after four of twelve views | 478 | 0 | 0 |

The last row simulates a new viewpoint by restoring returns in a missing column. That benchmark does not select a camera pose. The separate depth experiment below does so in simulation. In four separate edge cases a 2° rotation and 5 cm lateral shift concealed a MuJoCo contact at either side of the footprint, with scale factors of 1.00 and 0.98. Translation-only checks marked all four routes clear. The wider bounds withheld all four.

The second benchmark puts an obstacle on previously clear floor at 12 different locations. Each location has 56 paths and five seeds. When the new obstacle was hidden, combining earlier floor readings with later incomplete views accepted 1,848 paths, including 816 collisions. Starting a fresh survey after a known room change accepted 974 of the 1,040 clear paths and none of the 2,320 colliding paths. Restoring visibility after four views produced the same clearance counts. An unknown patch and a confirmed obstacle both prevent travel. The experiment assumes someone reports the room change. It cannot discover every change from incomplete images.

These results concern 2D footprint probes against simulated boxes. They do not validate real camera registration, full 3D splat completion, manipulation or physical robot operation.

### Choosing where to scan next

Run `python -m pipeline.training.rescan_views` for the route trials. In the interactive report choose **50%**, uncheck **Hidden obstacle**, then switch from **First suggested view** to **Follow-up if needed**. The first camera sees 433 of the 440 missing cells in the central path. A second position 35 cm away supplies the other seven. Enable **Hidden obstacle** to see the first view stop the survey. Both rooms used the same first position, aim and predicted coverage.

The planner samples camera positions connected to the start over measured floor, with a 55 cm square standing area. It aims at the center of the missing band. It ranks positions by the number of missing path cells that might be visible if the unknown area were empty. A separate MuJoCo world casts 128 × 96 rays from 1.25 m high with a 70° horizontal field of view and a 3 m range limit. Only actual simulated depth returns inside the requested region contribute evidence. A missing return leaves the cell unknown.

| View budget per path | Clear routes accepted | Blocked routes identified | Unresolved | Accepted routes with contact |
| --- | ---: | ---: | ---: | ---: |
| Original scan | 34 | 68 | 122 | 0 |
| One suggested view | 94 | 124 | 6 | 0 |
| Up to three views | 100 | 124 | 0 | 0 |

Across the same 224 footprint trials, six paths needed a second view. None needed a third. These are independent route queries, not 128 photos a user must take. The result assumes exact alignment, a static room, 5 cm floor cells and 60 cm high boxes. The test excludes sensor noise, ceiling occlusion, real phone poses and the effort required to move between views. A clear footprint here does not certify a robot trajectory.

The report passed 320 control combinations at each of 390 and 1,250 px, including checks for unchanged model guesses, expected decisions and camera counts. The final selection survived a reload at both widths. The measured outcomes and screenshots are in `rescan-views.json`, `views-390.png` and `views-1250.png` beside the report.

### Selecting views with registration errors

The next experiment combines the MuJoCo depth cameras above with uncertain registration. The sensor rasterizes each camera's actual returns with up to 2° of rotation, 2% scale error, and 5 cm of translation per axis. It drops 1.5% of cells independently. The planner sees the original partial map. A new cell counts as floor only if all possible source pixels agree. A return contradicting an earlier reading anywhere on the requested route stops the survey for review, including when it lies outside the missing strip.

The nominal planner ranks cameras by how much missing floor they might see. The alternative counts only cells whose entire uncertainty rectangle fits in predicted coverage. Both apply identical checks to measured depth. In five repetitions of the 224 routes, 500 had clear footprints and 620 made contact. The local results are in `.morpheus/training/scan-diffusion/rescan-registered.json`.

| Camera selection | Clear routes verified | Obstacles confirmed | Unresolved | Contacts approved |
| --- | ---: | ---: | ---: | ---: |
| Nominal coverage, up to 3 views | 357 | 577 | 186 | 0 |
| Coverage allowing for drift, up to 3 views | 386 | 569 | 165 | 0 |
| Coverage allowing for drift, up to 8 views | 457 | 583 | 80 | 0 |
| Same 8-view limit with a persistent 5 cm blind strip | 224 | 585 | 311 | 0 |

Three views selected with drift in mind recovered 29 additional clear routes and confirmed eight fewer obstacles. The unresolved routes remain closed. The benchmark assumes a static room, bounded registration error and correct labels on returned cells. Dropouts simulate missing data. They do not cover false floor returns, changing furniture, inaccurate ranges or real phone calibration. These are repeated footprint trials in one sample room. The interactive report shows the separate exact-pose camera trial and whole-grid registration experiment.

### When a depth image comes from an earlier room

In the local comparison, choose **First view outdated** with **Hidden obstacle** on. The first camera sees the previous kitchen. A second view reveals that someone put an object in the way. The measurements conflict and the route stays closed. Choose **All views outdated** to see how both cameras can agree on a dangerous result. The report warns about this because the experiment has a withheld test room. A live robot would lack that answer.

The optional `corroborate=True` mode in `rescan_views.survey` treats new floor as provisional. Each cell needs a second observation at least 20 cm away from its first observation. That distance is an experiment setting. A wall or conflict immediately vetoes the route. The original measured area is assumed correct. The simulator renders outdated images from the matching camera in a separate world without the added obstacle. No generated layout counts as a reading.

Each row uses the same 224 routes, with 100 clear paths and 124 contacts. The budget is eight suggested viewpoints per route, with exact alignment. The raw results are in `.morpheus/training/scan-diffusion/rescan-faults.json`.

| Depth images | Floor evidence | Clear paths accepted | Contacts accepted | Conflicts | Total views |
| --- | --- | ---: | ---: | ---: | ---: |
| Current | One position | 100 | 0 | 0 | 128 |
| Current | Two positions | 100 | 0 | 0 | 201 |
| First outdated | One position | 100 | 18 | 6 | 134 |
| First outdated | Two positions | 100 | 0 | 24 | 225 |
| All outdated | One position | 100 | 24 | 0 | 134 |
| All outdated | Two positions | 100 | 24 | 0 | 238 |

The extra viewpoints caught the single bad view at the cost of 73 additional readings in the clean benchmark. Persistent errors require independent evidence of freshness. The experiment does not certify an imported splat or detect every furniture change. The portable report passed 448 combinations at each of 390 and 1,250 px, including the two new outcomes, unchanged model guesses and selection recovery after reload.

## Seeing floor through an obstacle

The fault injector replaces just the center range pixels on the bottle with valid distances to the floor or a distant wall. It leaves the RGB image, scene geometry and side cameras alone. Before continuous side checks, eight such frames let G1 advance 0.40 simulated seconds and Go2 advance 0.42 seconds when a new bottle appeared. A previously observed blocker stopped them, but the original acquisition check then treated the visible avocado as lost. See `through-baseline/` under `.morpheus/training/browser/vision/`.

Each side camera now contributes surfaces to the same 52 cm corridor test as the center camera. The worker checks the proposed stopping point, including its 40 cm forward margin, before committing a new goal. A single side view can veto travel even when the center sees a clear path. A side camera cannot change the target or set the goal. If one view is occluded while tracking a single central surface, the other must still agree within 12 cm. Initial acquisition and identity review require both views. A failed registration check suspends tracking for review.

In `registered-side/`, G1 and Go2 each faced a new bottle, a previously observed bottle and a bottle beyond a short route that became relevant when the avocado moved to 1.80 m. Across 54 affected frames, robot position, simulation time, destination and replan count stayed fixed. The avocado remained identified. Both robots resumed automatically after clearance and replanned exactly once in each extended-route case. Final stopping errors were 4.3 cm for G1 and 8.9 cm for Go2. In `registered-swap/`, exchanging left and right maps for six frames per robot stopped movement and required identity review after restoration. These results cover a single central target during the swap.

The clutter runs in `side-clutter/` measured median tracking rates of 20.0 frames/s for G1 and 15.2 for Go2 on this Mac. These rates vary with rendering and model load. In `side-duck/`, replaying four noisy range frames and freezing the right sensor during reapproval both produced zero simulation clock drift for a previously imported object selected by sight. Four crossing runs in `side-crossing/` recovered after fast substitutions or a different object passing the target.

The cameras share the simulated scene. A surface missing from all views, a shared calibration error or geometry absent from the collision model can still defeat these checks. The experiment measures whether the simulation steps. It does not measure physical braking distance.

## Losing the last camera that saw the bottle

In `last-eye-before/`, the center camera and one side camera reported floor through the bottle. The remaining side camera saw the obstacle for three frames and then lost only the bottle pixels. G1 and Go2 both started moving again while the bottle remained visible. Each of the four runs advanced 0.98 simulated seconds across the outage and subsequent false distances. One additional check in `last-eye-gap-before/` dropped the same patch only during the final zoom challenge. G1 advanced 0.08 simulated seconds.

The worker now remembers the blocked rays separately for each side camera. Every remembered ray must report a valid surface at least 16 mm farther away. For patches with at least 12 projected samples in the center image, the worker also compares the RGB samples at those positions. It normalizes each patch by its overall magnitude and requires a Euclidean difference above 0.20. This experimental threshold discounts a uniform exposure change. The two registered clearance checks and the final zoom check all need valid readings. The final check reprojects the earlier samples at the new focal length. If the projection leaves the frame, movement stays paused.

In `last-eye-check/`, each robot faced the fault first on the left and then on the right. Across 148 altered frames, position, simulated time, destination and replan count stayed fixed. These included 12 single-camera sightings, 16 local holes, 16 saturated patches, 100 false floor readings on all three cameras and four final zoom dropouts. The test varied camera exposure from −0.75 to +0.5 EV during the false readings. Both robots resumed without manual review after moving the bottle aside and restoring reliable measurements. Final stopping errors were 4.29 cm for G1 and 8.86 cm for Go2.

This check needs an earlier depth observation. A different object, a moving shadow or illumination that changes the colors unevenly could change the patch without clearing the path. An object that resembles the floor could leave the robot paused. The patch comparison is an additional veto and cannot certify free space.

## A new obstacle missed by every range camera

An object can appear in the color image while all three range maps still show the floor. In six original runs, G1 and Go2 advanced 0.24–0.30 simulated seconds in the first four affected frames. See `blind-probe/` and `blind-duck-probe/` in `.morpheus/training/browser/vision/`. The test modified only range returns around the new prop, down to the floor. The worker received the normal camera packet.

The worker now projects the same aisle cells into successive first-person RGB frames using camera calibration, estimated pose and the kitchen floor plane. Each cell spans 1 cm across the aisle and 2 cm along it. The worker excludes raised surfaces and measured silhouettes, averages nearby pixels and estimates a global brightness change from commonly visible floor. A patch of 8 × 12 cm needs at least 29 of its 48 cells to show an unexpected color change. This gives the camera a reason to pause. It does not identify the obstacle or establish its distance. A hold requires at least 75% of the affected cells still on the route to be visible and consistent with the old floor, followed by the normal clearance checks.

Two early failures shaped the comparison. G1 learned a stationary bottle as part of the floor while following a short route, then advanced 0.18 simulated seconds when the target moved farther away. The worker now retains the earlier reference for an unresolved change beyond the stop. Go2 mistook the underside of a moved avocado for the floor in the clear control. The worker now excludes each measured image box plus a five-depth-pixel margin when sampling the floor.

| Live kitchen run | Runs | Affected frames on the route | Result |
| --- | ---: | ---: | --- |
| Bottle introduced early or mid-walk, `floor-entry/` | 4 | 96 | Paused immediately, resumed after removal |
| Imported duck introduced during travel, `floor-duck/` | 2 | 48 | Paused immediately, resumed after removal |
| Target moved past a previously irrelevant bottle, `blind-extend/` | 2 | 50 | Kept the short route, replanned once after clearance |
| Same target movement on clear floor, `blind-clean/` | 2 | 0 | No unverified frames, one replan |

Position, simulation time, goal and replan count remained fixed across all 194 affected frames. The avocado remained identified. All ten runs finished within 8.9 cm of the requested stop. The obstacle trials varied exposure before and during the hold. The first two sets tested actual removal or movement to the side. The clean controls contained no obstacle.

The separate `floor-contrast.json` study uses synthetic aligned RGB samples, an 11 × 24 cm patch, random gain from 0.65 to 1.25 and noise with a standard deviation of two intensity levels. Across 100 trials per condition, global gain alone caused no holds. An artificial shadow at 52% brightness triggered 100 holds. Uniform increases of 8, 16, 24, 32, 48 and 64 levels triggered 0, 0, 36, 100, 100 and 100 holds respectively. These are sensitivity checks on a floor grid. They do not measure recognition accuracy in other rooms.

This comparison needs an earlier view of the floor. It can miss an obstacle already present at startup, a low-contrast object or a change behind an existing silhouette. A moving shadow can pause travel. The approach assumes calibrated poses and a static floor in the simulated kitchen.

## Distinguishing a shadow from an obstacle

A local darkening still pauses motion immediately. The next ticket requests a color image from the right depth camera, 15 cm from the center eye. The browser renders both at the same simulated instant, restores the center view on screen and sends the extra JPEG only while needed. Only the center image can select a target. The worker ignores copied, blank and replayed auxiliary views for clearance. Missing or unexpected channels fail the request.

The worker projects both images onto the earlier floor samples. A shadow hypothesis needs texture visible in both eyes over at least 95% of the changed patch. Both images must show a consistent reduction in brightness and preserve the original pattern. The recognizer checks color errors on the individual samples and requires a correlation of at least 0.80 at the same spatial scale in both eyes. It compares raw samples and averages over groups of 2 × 2 and 3 × 3 cells to accommodate sampling differences. The existing repeated observations and final zoom check still gate the first step.

The initial comparison required 80 samples in every frame. Both robots stopped again as the patch left the field of view. The updated check can use as few as 29 samples when at least 80% overlap a previously verified region. It uses all previously verified cells still visible for texture comparison, including dark parts of the floor pattern. The region stays anchored to the original confirmation. A smaller overlapping patch cannot extend it across the floor. A new region still needs 80 samples.

The browser test modifies the JPEGs from the live kitchen. It darkens a 26 × 44 cm rectangle on the floor by 56%, independently projecting it into each camera. Depth is unchanged. In `shadow-before/`, both robots paused throughout ten frames each. In `shadow-keep-g1/`, `shadow-keep-go2/` and `shadow-repeat/`, each robot finished two walks with the shadow left in place. Stopping errors were 4.29 cm for G1 and 8.86 cm for Go2. Across the four runs, 143 negative frames produced no change to position, clock, goal or replan count. They covered a patch in only one camera, a copied center image, an opaque rectangle, a 5 cm discrepancy in projected position and a frozen auxiliary image. The last case could reach provisional confirmation but failed the zoom check. The shifted patch models parallax geometrically. It is separate from the imported 3D prop tests.

In `shadow-bottle/` and `shadow-duck/`, all three depth maps reported clear floor through the rendered obstacle. Across 146 affected frames on the route, no object was accepted as a shadow. G1 and Go2 each stopped for a bottle introduced midway, a bottle that became relevant when the target moved and an imported duck. They finished after clearance. Only the two extended routes replanned.

The synthetic study in `shadow-sweep.json` used aligned grids with random texture, gain and noise. The initial color alarm fired in all 800 trials. The second check accepted all 100 aligned darkenings on a textured floor. It accepted none of the 700 controls with lateral shifts of 1, 2, 3 or 5 cm, a missing shadow in one eye, an opaque patch or a uniform floor. These are controlled examples. The result does not establish a minimum detectable height or guarantee performance under real lighting. Reflections, low contrast, registration error, mixed shadows and objects, or obstacles present before the first clear observation remain unresolved.

## Moving shadows, mixed objects and startup

The browser projects a dark rectangle onto the rendered floor independently in both cameras. The moving version shifts it up to 9 cm either side of its center, using the camera frame number so the shadow keeps moving when simulation time pauses. Previously G1 stalled at 0.42 simulated seconds. The worker now checks whether both cameras see the original floor again where the shadow used to be. It retains new changes during a hold, including small separate patches. Motion can pause again as the shadow changes shape in the image.

A second test paints a 10 × 14 cm near-uniform patch in the darkened region with a 5 cm shift between eyes. G1 initially advanced 0.72 simulated seconds. A local texture check fixed G1 but still let Go2 advance 0.78 seconds on a less textured part of the floor. The worker now checks overlapping 6 × 8 cm windows for loss of texture in either eye, including nearly uniform windows on a faint pattern. This is a synthetic image test. A separate test inserts the rendered bottle and replaces its depth in all three views with floor returns. Both tests leave the original shadow in place after the obstruction leaves.

Before the first step, the robot has no trusted floor image. With an obstacle already present and all three ranges falsely clear, G1 advanced 0.46 simulated seconds and Go2 advanced 0.54 in the first eight frames. The worker now requests right-eye color during acquisition. It projects both images onto the calibrated floor and pauses when a supported patch disagrees. If an earlier mismatch disappears from view, the worker still requires new evidence before accepting that area.

In `first-depth-check/`, the robots stayed stationary on all 20 altered frames and completed both walks after the bottle moved aside. In `first-clean-check/`, both held for the same bottle with unmodified range data. The stop errors were 4.29 cm and 8.86 cm. The synthetic sweep in `moving-sweep.json` accepted 100 of 100 matched floor patterns and none of 700 controls. Uniform or camouflaged objects can still fool the comparison. Local texture thresholds can cause unnecessary stops. These checks do not certify the entire visible floor or physical safety.

### Regression results with the startup check enabled

All 16 final browser walks finished, with one run per robot in each row. Logs are under `.morpheus/training/browser/vision/`. Simulated time, position, stop and replan count stayed fixed throughout all 42 intrusion frames in the muted-patch and shaded-bottle tests. Both robots resumed on newly confirmed floor with the shadow still present.

| Run directory | What happened |
| --- | --- |
| `first-depth-check/` | Held through 20 startup frames with all three depth maps wrong. |
| `first-clean-check/` | Held through 18 startup frames with the bottle visible to depth. |
| `first-steady-check/` | Held through 70 inconsistent frames, then finished under a stationary shadow. |
| `first-moving/` | Finished with 46 unverified frames for G1 and 49 for Go2. These are individual frames, including consecutive holds. |
| `first-muted/` | Held through 20 low-contrast intrusion frames. |
| `first-bottle/` | Held through 22 rendered-bottle frames with false floor depth. |
| `first-replan/` | Each replanned once through lookalikes, stale frames, lost depth and replayed clearance. Median tracking rates were 20.00 and 19.61 frames per second. |
| `first-example/` | Each followed an imported duck by example through changed lighting, rotation, loss, a lookalike, human review and a move. Stop errors were 3.42 and 9.42 cm. |

In an earlier run, a stationary shadow stalled G1 at 2.28 simulated seconds. A separate Go2 run hit a stale frame, entered the object separation state and timed out. Both scenarios passed on repeat and in the final batch. The intermittent stalls remain a reliability concern. The browser results use a sample kitchen with estimated scale and virtual sensors. They do not establish transfer to real homes.

## Extending a short route past a pre-existing object

The browser adds a bottle at 0.55 m before the first camera frame. It makes all three range maps report floor through the bottle while leaving both color images intact. The avocado starts at 0.90 m for G1 and 1.00 m for Go2. The initial stop and its 40 cm margin end before the bottle. Moving the avocado to 1.80 m puts the bottle in the route. Both robots originally committed the longer route and advanced 0.58 simulated seconds during the first ten distant observations in `extend-origin-probe/`.

The worker now asks for right-eye color when the proposed stop moves forward beyond the planner's 14.5 cm threshold. It uses the second target observation for this check when possible. Gradual motion can cross the threshold without a new target confirmation. In that case it freezes before taking a step and requests a fresh image. The center camera still supplies the identity and location. The right camera can veto the route.

The first fix held G1 but left it stuck after removal. Its two views disagreed about the top of the bottle, while its near face looked similar from both angles. Treating that near face as the background made the clean floor look like a new obstacle. During startup the worker now excludes the floor between a disputed projection and the end of the original stop margin, extending laterally toward the aisle center. The earlier trusted floor along the route remains available. An accepted pair of observations can restore visibility only for the cells it actually checked.

An additional test moves the avocado just far enough for the margin to reach the base, to 1.16 m for G1 and 1.26 m for Go2. The projected upper surface remains outside the proposed route. Both robots had advanced 0.58 seconds in this case as well. When an extension enters the excluded area the worker rechecks the nearest six rows of the original disagreement. In `ex-full-v3/` and `ex-edge-v3/` all four walks held position until removal, then replanned once and finished.

### Replayed images during clearance

After the bottle leaves, the browser replaces the right-eye image on the final zoom check with the old startup frame. On the next clearance attempt it sends a copy of the center view. The worker must withhold motion in both cases, then require two fresh confirmations and a valid optical check. The interface distinguishes the longer-route check from a missing or repeated right image.

One early test missed both injections because a response listener ran after the next request. The test now records each issued pose before delivering the response. It fails unless both fault types were observed and rejected. All six synchronized runs in `ex-eye-sync/` and `ex-edge-repeat/` passed. Across the 113 frames from the first extended observation up to the committed replan, the clock, pose, goal and replan count stayed unchanged. That includes 65 frames with false floor returns and 12 with incorrect auxiliary images. All six walks replanned exactly once. Final errors ranged from 4.28 to 8.97 cm.

Four controls in `ex-clean-eye/` covered an empty extension and a new obstacle introduced after acquisition. Eight further walks in `ex-main/`, `ex-example/`, `ex-initial/` and `ex-shadow/` covered live target changes, ambiguous matches, occlusion, depth loss, expired frames, the imported duck, startup with incorrect range data and the low-contrast intrusion. All finished. The text-based runs tracked at median rates of 19.23 frames per second for G1 and 20 for Go2. The simulation tests also check gradual target motion crossing the replanning threshold, including frozen MuJoCo positions and velocities while right-eye evidence is unavailable.

This heuristic assumes the calibrated forward-facing cameras and straight aisle of this scene. It can miss a near face without an associated visible disparity, especially under reflections or when both images look identical. A distant object can also make the check overly conservative. It can veto a proposed motion. The object's physical shape remains unknown.

## Returning to a shorter route and handling two obstacles

The initial test in `return-probe/` put a bottle in the way after the robot had started toward an avocado 1.80 m down the aisle. Moving the avocado closer let both robots stop before the bottle with the full 40 cm margin. But both stayed frozen because the old range readings still showed the bottle in the room.

The camera worker records the positions of all obstructing surfaces in a shared grid while the robot is stationary. If every one is beyond the proposed stopping margin, the worker can approve a shorter route after checking the current images from both eyes and completing the zoom check. As soon as the robot moves, the old screen coordinates are no longer valid. The worker keeps the disputed cells in room coordinates so the next extension requires fresh evidence of the floor. The controller keeps the previous floor image until stereo measurements verify the deferred area. Otherwise an outage on the short walk could make the bottle's upper surface look like part of the floor.

A randomized test found that an obstacle at exactly 1.25 m could fall just outside the 40 cm check when comparing floating-point cell centers. The check now includes the nearer edge of each 2 cm cell and a one-micrometre numerical tolerance at the boundary. If even one remembered surface still lies on the route, the ordinary range checks apply. This can delay recovery in clutter.

The third prop has a separate transform in the live color and depth renders. The worker receives no extra object labels or coordinates. In `cyc-normal/` both robots detected the avocado and two distinct water bottles. Moving the third bottle to the left changed its independently measured position. Removing the other bottle left the robots stationary. Both completed the walk after the last one left. The browser also checked the controls at 390 px width. The two shorter-route tests in that directory finished with exactly two replans each.

### Repeated interventions and loss of range

After a normal stop for the bottle, the browser moves the avocado closer, waits for walking to resume, then replaces bottle returns with floor in all three depth maps. The bottle stays visible in color. It then moves the avocado farther away. Initially G1 remained paused after the bottle was removed, including 564 frames in `cyc-loss-review/`. Retaining the last clear image across the shortened walk fixed this case. The two robots completed both the close and wider separations in `cyc-held-review/` and `cyc-held-auto/`, with exactly two replans per walk. G1 required human identity confirmation at the close separation. The test confirmed the known original through the review buttons. Both wider runs resumed automatically.

The final camera worker completed 20 browser walks, comprising 18 scenarios across G1 and Go2 plus two repeated interface checks. Across 747 paused frames with a preceding frame, all four values stayed unchanged from that preceding frame — simulated time, robot position, goal and replan count. The count includes blocked, unverified, identity review, stale, lost, ambiguous, separate and replayed states. It excludes normal target confirmation. The tests use the sample room and its estimated scale.

| Browser log directory | Walks | Checks |
| --- | ---: | --- |
| `cyc-held-review/`, `cyc-held-auto/` | 4 | Range disappears after shortening the route. Close and wider object separations. |
| `cyc-held-normal/` | 4 | Normal depth during shortening and re-extension. Two visible bottles moved independently. |
| `cyc-held-hidden/` | 4 | Two cycles of shortening and extending, or a second bottle while the first has false range. Both rejected old and duplicate eye images. |
| `cyc-held-margin/` | 2 | An extension reaching the base of a bottle before its upper projection. |
| `cyc-held-main/` | 2 | Target changes, duplicates, partial outages, expired frames and clearance replay. Median tracking rates of 17.24 and 15.15 frames per second. |
| `cyc-held-duck/` | 2 | Imported duck, lookalikes, occlusion and lighting. Stop errors of 3.42 and 9.37 cm. |
| `cyc-final-ui/` | 2 | Repeated both visible-bottle walks after separating the third-object panel from the lighting controls. |

Earlier live attempts expired under load and entered review. The time limit stayed at one second. Another attempt exposed a duplicate lighting selector after adding the new panel. The two panels now have distinct selectors. The training suite passed 197 tests and the JavaScript suite passed 59. The production build succeeded with a large-chunk warning. The tests do not establish real-time performance under arbitrary machine load, physical contact handling or transfer to hardware.

## Two obstacles at different distances and a third object during overlap

To reproduce, start tracking the avocado at 1.80 m. Put the second bottle in the path. Add a third bottle, slide it to 0.90 m and set its lateral position to 19 cm left. Move the avocado to 1.25 m for G1 or 1.40 m for Go2. Remove the nearer bottle. The robot should start walking. Extend the target to 1.80 m while the farther bottle remains. The robot must stop again until the aisle clears.

Both original runs remained stationary after removing the near bottle. A first fix still failed on G1 when the farther bottle had previously occupied the 0.73 m grid row. Its image covered 54 central rays and 56 and 57 side rays that had recorded a nearer surface. Storing only the maximum range on each ray made the new position look unchanged. The worker now stores the strongest range per 2 cm row and checks all rows intersecting the stopping margin. It preserves the nearest color sample per side ray. More distant cells stay disputed after motion until independently rechecked. Review still requires the full clearance test.

With the second bottle off to the side, moving the third bottle across the avocado reduced three detections to two. Both robots initially kept walking. The tracker now remembers how many detections were present when the objects approached. A missing neighbor holds motion until all are clearly separated or an operator reviews an isolated original. Counts alone cannot exclude substitutions with an unchanged count. The two bottles and avocado in this test are visual props and can intersect.

The final browser logs in `.morpheus/training/browser/vision/` cover 20 completed walks. A separate check of 922 paused or confirming responses found no change from the preceding frame in simulated time, robot position, goal or replan count. The six staggered walks each replanned twice. Their final absolute stopping errors were 4.28–4.29 cm for G1 and 8.86 cm for Go2. During overlap G1 and Go2 held for 19 and 18 separation frames, respectively.

| Logs | Walks | Challenge |
| --- | ---: | --- |
| `stg-route`, `stg-hidden`, `stg-other` | 6 | Change route length, replace near depth with floor in three cameras, remove the far bottle first. |
| `stg-merged` | 2 | Keep an unrelated bottle visible during a merge, then separate and finish. |
| `stg-check`, `stg-example` | 4 | Loss, stale frames, replay, copies, imported duck and changing appearance. |
| `stg-cycle`, `stg-loss` | 8 | Repeated extensions, false floor, duplicate images and ambiguous recovery. G1 required review in the close case. |

An earlier assertion compared successful steps recorded during a screenshot to the stopped pose. The corrected test inspects every frame through the first actual walking response. One unrelated browser run timed out with zero frames on the initial screen while the report was being edited. Repeating it on the unchanged worker passed both robots. The full training suite passed 203 tests with 15 Torch deprecation warnings. All 59 JavaScript tests passed. The production build succeeded with a large bundle warning.

## When two visible objects exchange positions

The browser sets the avocado at 1.80 m and a bottle slightly to the left at 1.50 m. It exchanges their distances between captures while keeping the lateral offset. This is a simulated ambiguity test. Both frames still contain two separate detections, and the detector sees only images and depth. Before the change both robots accepted the closer reading, replanned and advanced 1.42 simulated seconds during the next nine tracking frames. See `swap-base/`.

The tracker keeps the last accepted target position and positions of other detections within 36 cm. After a jump of at least 15.5 cm, a possible exchange requires each new position to fall within 22 cm of the other's previous position, with at least 5 cm of preference for the exchanged association. These thresholds apply to this fixture. When the two-way test triggers, the interface asks the operator to show only the original and review it. Recreating the old arrangement leaves motion paused. A clear view of the original and approval followed by two fresh matches restore the walk. A target moving away from a stationary bottle still acquires a new lock. The tracker cannot infer identity when two physical arrangements produce identical observations.

In `swap-ui/`, G1 and Go2 stopped through 17 and 19 exchange and review responses respectively. Across both walks, 42 paused or confirming frames had no change from the preceding frame in robot position, elapsed time, stop or replans. After confirmation, the paths ended 4.29 cm and 8.86 cm from their expected stops. The randomized tests vary detection order, separation, jitter and a stationary third object. An initial G1 regression run hit the existing one-second frame limit and entered review. The final audit covers 18 browser walks across `swap-ui/`, `swap-three/`, `swap-main/`, `swap-example/`, `swap-obstacles/` and `swap-cross/`. All 987 paused or confirming responses retained the previous pose, elapsed time, stop and replan count. The training suite passed 205 tests with 15 Torch deprecation warnings. All 59 JavaScript tests passed. The production build succeeded with a large bundle warning.

A read-only ZCode review proposed joint association of the avocado and both bottles during separation, with abstention when competing assignments are too close. Its acceptance test compares predicted tracks against withheld simulator body IDs. It also proposed checking current depth against the completed room after a stool moves. Camera views derived from the same stale reconstruction can agree even after the room changes. These are design proposals. The current tracker keeps a single target and does not expose stable IDs for the other props.

## Run a task with a moving floor target

In [Follow an object](http://127.0.0.1:5197/?view=vision), choose G1 or Go2 and open **Multi-step task**. Choose **Use the six-step example**, then **Run kitchen task**. The example starts with the avocado at 1.55 m.

1. Go to the cup.
2. Wait one second.
3. Stop 1.35 m short of the avocado.
4. Wait one second.
5. Approach the avocado.
6. Wait one second.

Enter actions separated by commas or “then”, or enter numbered lines like the example above. The local parser checks the whole task before loading the policy. It supports visits to mapped stops, waits of one to five seconds and one floor object across the camera approaches. Each ordered camera approach uses a closer stopping distance. Type **pause**, **resume**, **slow down** or **normal speed** in **Change the run**. While paused, move the avocado to 1.90 m and resume. The task progress shows the verified steps and the previous and new stop.

The camera worker now passes the requested steps to the same MuJoCo trial used for kitchen training. That trial checks the measured stop and duration for each step. The camera worker finishes each simulation tick batch at a step boundary. It requires fresh color, depth and route evidence before spending another tick on the next stop. A target move can change the active destination and restart its stability check. Completed steps keep their original measurements. The same camera packet contains the ticket and images. Object positions from the browser controls are used only for rendering. A registered cup stop uses the map. An avocado stop uses the tracked camera position.

The task mode supports forward travel in the sample aisle. The worker pauses when a requested stop is behind the robot beyond its position tolerance, or if a mapped stop would bring it too close to the tracked object. The camera keeps looking at the floor target throughout the task. This example uses the existing local training code for the walking policy and makes no model API calls. It has no manipulation actions. The visual obstacles in these examples can veto simulated motion through the camera. They are separate from contact geometry.

Run `python scripts/vision-task-browser.py` for the desktop task and `python scripts/vision-task-browser.py --block --width 390` for numbered instructions with an obstruction. The obstruction test moves the avocado while the robot is paused, puts a bottle in the replacement path, then resumes. The previous stop and the completed steps must remain fixed until the bottle is gone. The test verifies the replacement stop and then all six actions, including each full wait. The final desktop and 390 px runs in `task-desktop/` and `task-mobile/` each finished all six actions, with no motion or plan change across 98 paused or confirming frames. G1 completed in 13.30–13.34 simulated seconds and Go2 in 11.46. The replacement stop moved 35 cm and each final stop was within 6.2 cm of the test position. Earlier runs in `task-live/` and `task-block/` also passed for both robots. The four single-object regression walks in `task-legacy/` and `task-exchange/` passed depth loss, delayed and replayed frames, and identity checks. The first cold-start test reached its harness timeout before the worker responded. The worker returned a valid plan on a later request. The harness now gives startup a separate deadline and still uses the one-second camera frame limit. The full training suite passed 224 tests with 16 Torch deprecation warnings. All 59 JavaScript tests passed. The production build succeeded with a large bundle warning.

### Start from the kitchen training box

Open [Rustic kitchen training](http://127.0.0.1:5197/?view=train&room=kitchen), choose G1 or Go2, and type the task. Open **Use the robot’s camera instead**. **Check camera-guided task** shows the ordered steps and the starting interval for the visible object. For a quick trial, choose **Follow a moving object** before checking. Open the first-person view to arrange the scene, then press **Run kitchen task**. The draft keeps the original text and robot through reload and when returning to the kitchen training page. It lives in the current tab. The URL contains an opaque draft identifier.

The check uses the same local parser as the camera worker. It accepts a single approach or up to 12 explicit actions. It intersects the distances required by each camera stop with the fixed room landmarks, the approach offset, and the forward aisle. A fixed stop outside the camera's walking range, a backwards ordering, or a combination with no valid target position fails before policy preparation. A valid preview describes where a target could make the plan fit. The first actual frame still has to locate a match inside that interval and pass the regular camera and route checks. Subsequent steps recheck their paths using the latest evidence. The mapped-stop trainer remains available from the same input.

Run these local checks to reproduce the handoff:

```sh
python scripts/vision-task-browser.py --from-training
python scripts/vision-task-browser.py --from-training --block --width 390
python scripts/vision-task-browser.py --from-training --asset /path/to/Duck.glb --target "rubber duck"
```

The browser tries an impossible mapped stop, verifies that opening and reloading a valid draft starts no run, then verifies the same robot and exact text after returning to edit. The test starts with the target outside its calculated range and checks zero simulated motion before moving it to a valid position. The numbered phone-width version also introduces a bottle while the robot is paused and requires fresh clearance before accepting the new stop. The imported GLB uses the same camera frame payload as the built-in props. It never supplies an object identifier to inference.

The final audit covered 12 completed browser walks. Eight started from the kitchen training box, two started directly in the camera task form, and two exercised single-object loss and replay. Across all 449 paused or confirming responses, the position, clock, destination, completed actions and replan count matched the preceding frame. Each integrated task completed all six steps. Avocado route changes moved the stop 35 cm. The imported Khronos rubber duck moved it 34.5 cm on G1 and 35 cm on Go2. Tests ran at 390 and 1,280 px. Separate checks at both widths verified single-action and six-action previews with zero start requests. The training suite passed 232 tests, all 59 JavaScript tests passed, and the production build succeeded with the existing large bundle warning.

### Use a different object for the next stop

In **Rustic kitchen training**, choose **Use a two-object example** and check the plan. It visits the cup, waits, stops short of the avocado, waits, approaches the water bottle and waits again. Start with the avocado at 1.55 m. After step four, the first-person view names the water bottle as the new target. Put a water bottle in the aisle using **Second object**. Keep a clear path to the bottle. The robot will wait if it can see only the avocado.

The local detector scores the requested object names together against the same camera crops. The task binds each approach to its own name. At a change of target, the previous destination stays recorded while motion pauses. The next target needs two fresh matching views and a new stereo route check before the controller can move again. Waits retain their target. If a later step returns to a previously bound object, show only that object so the operator can review it with its earlier camera image. The run retains the completed steps, including the object name used for each stage.

The route preview solves the constraints between the ordered stops for all requested objects. The displayed intervals show the range of possible positions for each object. Actual ordering and clearance depend on what the camera sees during the run. Two windows can overlap and still require the second object to sit farther along the aisle. The demo supports forward travel and distinct object names. It pauses for indistinguishable copies and still requires separate geometry for return travel.

Reproduce the two-target browser run with `python scripts/vision-task-browser.py --two-targets`. Add `--width 390 --block` to use numbered steps at phone width. The test leaves the avocado visible when the bottle is absent and checks that a delayed frame contributes no motion. After acquiring the bottle, it pauses the run, moves the bottle, resumes and checks one replan during step five. It verifies four stages bound to the first object, two bound to the bottle and no contact. Add `--asset /path/to/Duck.glb --target "rubber duck"` to use an imported first target or `--next-asset /path/to/Duck.glb --next-target "rubber duck"` to use it as the second.

Both robots passed the desktop and numbered phone tasks, the imported first-target task and the imported second-target task. The latter imports the Khronos rubber duck into the second slot, removes it before starting and makes it visible only at its own step. “Rubber duck” comes from the task text and is absent from the detector's built-in alternatives. The replan moved the stop by 24.7 cm on G1 and 25.0 cm on Go2. The phone browser also verifies that the initial setup prompt disappears once a task starts.

Across ten two-target walks and four single-target regression walks, all 620 paused or confirming responses retained the previous position, clock and plan. Each two-target walk discarded its injected stale handoff frame. The native trial also exercises a previously bound target returning after another step and requires a new review. The browser artifacts are in `multi-first/`, `multi-phone/`, `multi-duck/`, `multi-heldout/`, `multi-final/`, `multi-single/` and `multi-guards/` under `.morpheus/training/browser/vision/`. The training suite passed 235 tests and all 59 JavaScript tests passed. The production build succeeded with the existing large bundle warning.

### Teach an object for a multi-step task

Use **selected object** for a camera-taught target in the instructions. For two, use **selected object** and **second selected object**. For example, “Go to the cup, wait one second, stop 1.35 m short of the selected object, wait one second, approach the second selected object, then wait one second.” Show both objects separately in the camera and run the task. Select each highlighted outline as prompted before the robot starts. Two-object teaching uses one view of each object. For a single taught target, put it in the first prop slot to teach two angles or two distances.

The worker keeps each example bound to its own task target. Both choices come from the same frozen view and share its expiry. The worker checks that the silhouettes are separate and the appearances distinguishable. It withholds motion if one surface matches both taught targets. A surface matching a taught example keeps that identity during named stages. At a handoff, the robot keeps completed steps and its last destination until fresh camera frames and route checks verify the next target. Review a taught object that returns after being out of view. Selection requests carry a camera ticket and outline index.

G1 and Go2 completed all six steps at 390 px in both target orders. They held through teaching, rejected the previous object and an expired frame at step five, then replanned once when the new target moved. The traces are in `taught-task-final-first` and `taught-task-final-next`. Run `python scripts/vision-task-browser.py --two-targets --teach-target next --next-asset /path/to/Duck.glb --width 390` to reproduce the named-to-taught handoff.

On the default worker, a later “rubber duck” instruction did not accept the already taught duck, even after it moved. Both robots held pose, simulated time, destination and completed steps across 36 replies during the two same-class tests. Named-only six-step controls passed on both robots. The reports are in `taught-task-same-class` and `taught-task-named-regression`. All 371 Python tests and 59 JavaScript tests passed. The production build succeeded with its existing bundle-size warning.

Both robots also completed the six-step task after teaching an avocado and imported rubber duck from the same frozen view. They rejected the previous object and a delayed frame, reviewed the correct second object and replanned once when it moved. With two identical duck imports, both robots withheld enrollment and remained stationary. The initial traces are in `two-taught-task` and `two-taught-identical`.

On the default worker, moving the first taught object while the second was requested preserved the destination and four completed steps in all 29 held handoff replies. Both robots then finished after reviewing the correct object and replanning once. The traces are in `two-taught-default`. Run `python scripts/vision-task-browser.py --two-targets --teach-target both --asset /path/to/Avocado.glb --next-asset /path/to/Duck.glb --width 390 --block` to reproduce the test.

Both robots also passed the one-taught-object task, named-only task and two-angle teaching regressions on the default worker. The results are in `two-taught-single-regression`, `two-taught-named-regression` and `two-taught-angle-regression`. All 373 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### Teach the second object when its step arrives

Use the two-target instructions above. Show the first object, open the camera view and select **Run kitchen task**, then **Teach the second object later**. Select the first object's outline. When the second target's step begins, the robot waits at the previous stop. Bring the second object into the aisle or use **Import a second GLB** to add one. Select its outline. To reposition it before confirming, select **Adjust the scene**, move the object and select **Check this view**.

The worker holds the same run and completed steps during teaching. It checks that the second object is inside the aisle and that its silhouette agrees across the depth views. It excludes objects matching the first lesson or the first target's recent verified appearance. Adjusting clears the previous selection ticket. After selection, fresh frames must confirm the new identity and clear the route before motion resumes. Frozen previews and adjustment sessions expire after 60 seconds without a request. This flow covers a second floor target that appears later in a G1 or Go2 walking task.

In the default kitchen at 390 px, both robots reached step five with the second object still unimported. Each rejected the moved and rotated first object, held through two expired frames and rejected selection requests using retired tickets. All 51 handoff replies preserved the robot position, camera orientation, simulated time, destination, replan count and four verified steps. Both robots finished without contact and each replanned once after the newly taught duck moved. Their final stopping distances were within 2.13 cm of the requested stand-off. Traces and screenshots are in `.morpheus/training/browser/vision/deferred-default`.

Both robots also completed the six-step task with two objects taught up front. They withheld enrollment when shown two identical duck imports. The regression traces are in `deferred-pair-regression` and `deferred-identical-regression`. A final browser run with the teaching instructions verified is in `deferred-verified`. All 374 Python tests and 59 JavaScript tests passed. The production build succeeded with its existing bundle-size warning.

Run `python scripts/vision-task-browser.py --two-targets --teach-target both --defer-second --asset /path/to/Avocado.glb --next-asset /path/to/Duck.glb --width 390 --block` to reproduce the late import and retake.

#### Rotation and lighting during the second lesson

A quarter turn exposed a different side of the avocado and both robots offered it as the second object. The G1 failure had a shape similarity of 0.834 with very little color agreement. A shape cutoff alone stopped that example but still offered the same avocado in a later 135° view. The browser captures of those failures are in `late-identity-avocado-baseline` and `late-identity-avocado-veto`.

The second lesson now also reserves a nearby appearance that agrees in shape with the last registered view of the first object. Only fresh frames with three agreeing depth silhouettes can update that view. The nearby reservation survives missing or expired frames and clears when all three depth cameras see floor at the previous position. The original taught appearance still applies after that reset. This evidence can exclude a candidate from teaching. Selection, fresh identification and route clearance still govern movement.

Add `--deferred-disturbances` to the six-step browser test to exercise ten combinations of rotation, lighting and exposure, including a delayed frame during a turn. The disturbance report records the reply range for each condition so the motion and task state can be checked against the raw trace.

G1 and Go2 passed all 60 disturbance checks across six runs. The two avocado and duck orders ran on the default worker. A separate worker tested the bottle first and the duck second. Across 405 held replies, including 18 expired frames, the robot position, camera orientation, simulated time, destination, replan count and four verified steps stayed fixed. Every run finished all six steps without contact. Each robot replanned once after the newly taught target moved. Both robots also passed the control with both examples taught at the start.

Traces are in `.morpheus/training/browser/vision/late-identity-default-avocado`, `late-identity-default-duck`, `late-identity-verified-bottle` and `late-identity-pair-regression`. All 376 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### Return after moving out of view

G1 offered the first avocado as a new object after it was hidden, moved from 1.75 to 1.95 m along the aisle, and turned 135°. Go2 rejected it in the baseline. The failing trace is in `.morpheus/training/browser/vision/hidden-handoff-baseline`.

Morpheus now records upper height percentiles above the floor for registered teaching views. It computes them from the three mutually consistent depth silhouettes. This gives the second lesson evidence that survives horizontal moves and rotations. A candidate with moderate visual shape agreement and a matching height profile is withheld. The height profile can veto a lesson. It cannot approve a target or authorize motion.

Add `--hidden-handoff` to the six-step browser test to move and turn the first object with no camera view of the transition. The test waits for empty frames at each move, delays a frame when the object returns, and verifies that only the genuinely new object gets through to the second lesson.

On identical registered camera captures, the previous check offered the original avocado in seven of 16 views. The height profile withheld all seven and still offered the distinct duck. In the original failure pose, the registered 98th-percentile height changed by less than 1 mm even as color agreement dropped to zero. Conditions, scores and paired decisions are in `.morpheus/training/browser/vision/hidden-handoff-geometry-proof/matched-camera-captures.json`.

On the default worker, G1 and Go2 passed 24 hidden move and turn checks across four six-step runs in both avocado and duck orders. Their positions, camera orientations, simulated clocks, destinations, replan counts and four completed steps stayed fixed through all 411 handoff replies, including 32 expired frames. All four runs finished without contact and replanned once when the new object moved. Both robots also passed the visible rotation and lighting regression. See `.morpheus/training/browser/vision/hidden-handoff-default-avocado`, `hidden-handoff-default-duck` and `hidden-handoff-visible-regression`. All 378 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### Moving lookalikes during the second lesson

G1 offered two outlines when matching avocados were visible during late teaching. Go2 later offered one outline even though the RGB detector saw two similar objects. Only one of the two had passed depth registration. The baseline RGB shape similarities were 0.954 for G1 and 0.958 for Go2. The previews and traces are in `.morpheus/training/browser/vision/late-moving-lookalikes-baseline` and `late-moving-lookalikes-measured`.

Morpheus now checks each proposed teaching choice against the other visible objects. Registered objects contribute appearance and height evidence. An RGB detection can withhold a similar choice even when its depth registration fails. A registered object that visually differs from its peers can still be offered. When looks are ambiguous, the camera displays **Similar objects in view · teaching paused**. Leave the intended object in view on its own, then select the fresh outline.

Run `python scripts/vision-task-browser.py --two-targets --teach-target both --defer-second --moving-lookalikes --asset /path/to/WaterBottle.glb --next-asset /path/to/Avocado.glb --width 390 --block` to reproduce the moving peer tests. Add `--distinct-asset /path/to/Duck.glb` to verify that a distinct third object is still available for teaching while the lookalikes are withheld.

G1 and Go2 passed 24 arrangements across four default-worker runs with matching and recolored avocados. Both withheld choices through swaps, partially overlapping views and a lookalike outside the aisle. All 298 held replies, including 12 expired frames, preserved position, camera orientation, simulated time, destination, replan count and completed steps. Each robot finished all six steps without contact and replanned once after the newly taught target moved.

Both robots offered only the duck in scenes with three visible objects. The near duck placement failed Go2's depth consistency check. Moving the duck to 1.85 m with the avocados off to either side restored the outline. The pose-based comparison is in `late-moving-go2-clutter-audit/layout-comparison.json`. The browser traces and screenshots are in `late-moving-lookalikes-verified`, `late-moving-lookalikes-tinted` and `late-moving-hidden-regression` under `.morpheus/training/browser/vision/`. All 379 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### A lookalike replaces the choice before tracking locks

In the baseline, a visually identical avocado replaced the selected object farther up the aisle. G1 and Go2 used the substitute at 1.91 m to set a destination and advanced 0.06 simulated seconds. This happened both before the first camera confirmation and between the first and second confirmations. The traces and camera screenshots are in `prelock-baseline-before` and `prelock-baseline-between`.

A late selection now keeps the frozen outline's measured position and bounds until the worker has a fresh, depth-corroborated lock. A substantial change in position or outline size, or multiple active matches, discards the provisional second lesson. The robot stays at the same task step and the camera displays **Camera selection changed · teaching paused**. Check the scene, select **Check this view**, and choose the original object again. The regular route checks still apply once the object locks. An indistinguishable substitution within the same position and outline cannot be inferred from these camera views.

Add `--prelock-swap before` or `--prelock-swap between` to the six-step browser test, with WaterBottle as the first import and Avocado as the second. The test replaces the object with a local scene prop while a browser response is held, then sends ordinary live color and depth frames to the worker. It checks that the obsolete preview is rejected and restores the original object for a fresh selection.

On the default worker, G1 and Go2 both held through both swap timings. All 130 held replies, including eight expired frames, preserved robot position, camera orientation, simulated time, the last destination and route history, replan count and four verified steps. Both robots finished all six steps without contact after the original was restored and selected again. Each replanned once when the verified target moved. Both also passed the 12 moving-lookalike clutter checks. Traces and screenshots are in `prelock-default-before`, `prelock-default-between` and `prelock-clutter-regression`. All 381 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### A witnessed twin remains after the target disappears

Both robots held position in the baseline when the original duck disappeared, but the review panel still invited the user to confirm the lone twin. The prior frame had shown that twin separately from the original. In the G1 trace, the original had been near `x=2.04 m` and the twin stayed near `x=2.41 m`. The baseline trace is in `.morpheus/training/browser/vision/left-behind-decoy-baseline`.

When the camera sees multiple matching surfaces and one is still near the last verified target, Morpheus reserves the separated lookalike positions as evidence for withholding review. The camera displays **Lookalike still in view · motion paused** when the remaining match occupies one of those positions. Expired observations preserve the reservation. Fresh range views can clear it when all three cameras see floor at the previous position. A clear spot makes a new review possible. Confirmation and the usual fresh tracking checks still govern motion.

Run `python scripts/vision-example-browser.py --duck /path/to/Duck.glb` for the side-by-side case. Add `--decoy-in-aisle` to move the copy up the aisle, observe that spot empty after removing it, and return the original at the vacant position for review.

In the four default-worker tests, G1 and Go2 withheld the twin review and preserved their position, clock, destination and replan count across 61 held replies, including four expired frames. In both aisle tests, the restored original had the same measured position as the removed twin and qualified for review after the floor was visible. Every run finished after confirming the original and replanning once. Final stand-off errors ranged from 3.71 to 9.52 cm.

The Go2 aisle run needed the twin 15 cm left of the centerline so the lower camera could see it alongside the original. The scene controls now let you move the first prop across the aisle as well as along it. The captured layouts are recorded in `left-behind-aisle-layout-audit`. Runtime artifacts are in `left-behind-side-verified` and `left-behind-aisle-verified` under `.morpheus/training/browser/vision/`. Both robots also passed the six-step pre-lock substitution regression. All 383 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### Two lookalikes appear at different times

The baseline forgot the first lookalike's location when another lookalike appeared while a different-looking prop still occupied the first spot. G1 and Go2 held still but offered the first lookalike for confirmation when it returned alone. The tracker now retains each distinct location through later sightings and successful tracking locks. Three fresh depth views must verify each vacated location independently before that location can be offered for review again.

Run `python scripts/vision-example-browser.py --two-lookalikes --duck /path/to/Avocado.glb` with the same Avocado GLB installed by the vision asset setup. Four browser runs preserved pose, clock, destination and replan count through 108 replies, including two expired frames. Both robots withheld review while the first lookalike remained. Every run finished after the floor became visible and the user confirmed the original at that location. Each replanned once, with final stand-off errors of 4.29 cm for G1 and 8.62 cm for Go2. Traces are in `multiple-twins-baseline-{g1,go2}`, `multiple-twins-fixed` and `multiple-twins-stale` under `.morpheus/training/browser/vision/`.

The generated tracker test varies the layout, order and count of detections. It verifies that clearing one site leaves the other site reserved through a fresh tracking lock. Both robots also passed the isolated depth-conflict regression and completed all six steps of the avocado-to-duck handoff. The traces are in `multiple-twins-depth-regression` and `multiple-twins-task-regression-final`. An earlier handoff attempt paused at step one after an unexpected stale frame and stayed in review while the script waited for step five. All 385 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### A witnessed lookalike moves while the original is hidden

The baseline offered review on both robots after the continuously visible duck lookalike moved 15 cm from its recorded location. The robot stayed still, but the review offered the wrong object. The tracker now carries the veto forward only when all three depth views agree and the two consecutive frames support one match in both directions. The source must be a witnessed lookalike within 12 cm and its appearance must agree with the candidate. The tracker saves measured locations at least 5 cm apart. Older locations clear independently when fresh depth sees bare floor. A missing or expired frame ends the chain and preserves the last measured locations.

This associates visible motion. A substitution during an unobserved jump can still need human identification. The generated checks cover sequences of four to eight nearby moves and reject new reservations after expired or missing frames, inconsistent depth, competing sources or destinations, appearance mismatch and a long jump.

Run `python scripts/vision-example-browser.py --decoy-in-aisle --move-lookalike --duck /path/to/Duck.glb` to move the lone lookalike 40 cm in a series of 5 cm increments. The baselines are in `moving-witness-baseline-{g1,go2}` and the first successful runs in `moving-witness-fixed` under `.morpheus/training/browser/vision/`.

The final implementation held position, simulated time, destination and replan count for all 101 replies before confirmation across G1 and Go2, including five stale frames. Each finished after a fresh review of the original and one replan. Final stand-off errors were 3.78 cm for G1 and 9.00 cm for Go2. Both robots also passed the stationary two-lookalike regression and the six-step avocado-to-duck task. Evidence is in `moving-witness-default-retry`, `moving-witness-multiple-regression` and `moving-witness-task-regression`. The first default-worker attempt timed out during camera setup under concurrent test load. With the model loaded, the next attempt passed. All 393 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### A witnessed lookalike jumps during a camera gap

Both robots offered review in the baseline after a lone duck lookalike moved 40 cm while a request expired. When an interruption leaves a known lookalike's identity unresolved, Morpheus now asks the user to clear the camera view. All three registered depth views must measure empty floor at the recorded target and lookalike locations. A second check moves the virtual camera 8 cm sideways while the robot remains stationary. It repeats the floor measurement from the new position. Both checks must pass before a user can review the original. A location beside the walking aisle is sampled directly from the depth views. If those locations cannot be seen, restart and select the original again.

Run `python scripts/vision-example-browser.py --decoy-in-aisle --jump-lookalike --duck /path/to/Duck.glb` to reproduce. Across four passing runs, 138 replies preserved pose, clock, destination and replan count before confirmation. They included four expired frames, eight replies with duplicated side depth, and four replies where the camera rejected a replay of the original empty image at the shifted position. Each finished after fresh confirmation and one replan, with final stand-off errors from 3.76 to 8.93 cm. Traces are in `jumped-witness-baseline-{g1,go2}`, `jumped-witness-wider-floor` and `jumped-witness-default` under `.morpheus/training/browser/vision/`. The floor check verifies the cleared locations. The returning object's identity still requires human confirmation.

G1 and Go2 also passed the continuous movement and stationary two-lookalike regressions. In the six-step task, a deliberate expired frame during the first step held motion until the first target was confirmed again. Both robots completed all six steps after the separate second-target review. Earlier task runs also paused on incidental expired frames. The final traces are in `jumped-witness-motion-regression-final`, `jumped-witness-multiple-regression` and `jumped-witness-task-timed-final`. All 398 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### Can another viewpoint recover a partly hidden target?

The browser survey renders an avocado or toy car behind a nearby bottle and captures the actual center and side depth images. Clean reference captures quantify which target rays the bottle hid. The survey varies the virtual camera position while keeping the robot stationary. It also measures whether any view still sees a nearer surface in the planned stopping corridor.

| Robot poses | Placements | Occluded at the normal camera position with invalid depth registration | Registered, unobstructed target from another position |
| --- | ---: | ---: | ---: |
| Parked near the entrance, shifts of 8–24 cm | 108 | 39 | 11, all on Go2 |
| Near the final stops of a separate six-step task, same lateral shifts | 108 | 9 | 0 |
| Same near-stop poses, also testing a camera 24 cm higher | 108 | 9 | 0 |

Nine of the 11 parked recoveries retained a measured obstacle in the stopping corridor. Projection of current target samples identified a distinct nearer surface and nominated a side in ten recovered placements. In each of those ten, that side offered a clear alternate. The local example matcher accepted each of the 11 genuine targets from both positions. It rejected the visually different substitution in every case and accepted every identical duplicate. A clearer silhouette can improve depth registration while leaving the identity question to the operator.

In two live Go2 task runs, the original stayed in view while a nearer bottle hid part of its left-eye silhouette and a frame expired. The camera survey at the held pose recovered a clear view with 8 cm and 16 cm lateral shifts, respectively. The normal controller held for 40 replies across the two runs, preserving position, simulated time and destination. After the operator removed the bottle and confirmed the original, both runs replanned once and finished 8.86 cm from the expected stand-off. These results are in `.morpheus/training/occlusion-survey/live-review/`.

Run `python scripts/vision-occlusion-survey.py --recognize` for the parked grid or `python scripts/vision-occlusion-survey.py --live-go2` for the two live checks. Add `--source .morpheus/training/browser/vision/jumped-witness-task-timed-final --step 6 --lift .24 --recognize` for the near-stop grid with an elevated virtual camera. The floor and observer geometry are from the registered Rustic kitchen and the chosen pose samples.

The near-stop survey found a clear view of the target in all nine occluded placements, but whole-scene registration still failed. Cameras can see different numbers of surfaces when a bystander itself is partly hidden. An experimental check selected one uniquely located target surface in each view and required the same three-way silhouette agreement used by the worker. It recovered all nine targets in the measured replays. Seven first qualified at a lateral position and two at a camera 24 cm higher. Each example matched its original and identical copy, and each rejected the visually different replacement. In a separate repeat, the check rejected all nine attempts to shift target range readings by 80 mm in one side view and all nine duplicated side views. These measurements are in `target-registration-approach` and `target-registration-range-faults` under `.morpheus/training/occlusion-survey/`.

The experiment scores route returns separately from object geometry. Live motion still uses the usual route and depth checks. The 24 cm elevation represents an additional virtual camera position. These results apply to the sampled kitchen poses and assets.

#### Review a taught object from another angle

While the robot is paused with a previously tracked object, choose **Check another angle** when it appears. The worker looks from up to nine nearby virtual camera positions. It presents the exact image containing a uniquely recognized target that all three depth views can corroborate. Compare it with **Last tracked view** and confirm the original or keep looking.

Inspection runs on separate camera poses without changing the saved route or advancing MuJoCo. Confirmation returns to the front camera and holds for up to 12 seconds while Morpheus seeks a fresh review of the same object. Keep the target in place and clear the obstruction. Movement requires the usual two confirmation frames and the front-camera route checks. A changed match or an expired frame requires another review. Known lookalike gaps still require their empty-scene check.

Run `python scripts/vision-occlusion-survey.py --live-inspection` with the kitchen worker running. In two Go2 browser runs, all 44 responses before recovery preserved position, clock, destination and replan count. A replay of the front image could not authorize the first shifted view, and an older ticket could not confirm either preview. The displayed previews matched the images processed by the worker. The robot held while the in-route bottle remained, then continued from fresh front-camera evidence without a second confirmation. The second run rejected an expired inspection and discarded an approval when the object moved. Both finished after one replan, 8.86 cm from the expected stand-off. Traces are in `.morpheus/training/occlusion-survey/live-inspection-default/`.

G1 and Go2 also passed the interrupted lookalike and timed six-step regressions on the same worker. The traces are in `alternate-lookalike-regression` and `alternate-timed-task-regression` under `.morpheus/training/browser/vision/`. All 399 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

#### Keep obstacles measured from an alternate angle

In the Go2 baseline, the bottle was removed after alternate review and one front depth image lost 190 floor readings at its former footprint. The robot accepted a new stop and moved while those readings were still missing.

Valid alternate captures retain occupied cells in kitchen coordinates. The first version required fresh floor readings from all three normal depth views for any later route that reached those cells. The worker retains the cells if the alternate approval expires or is dismissed. An ordinary confirmation cannot clear the floor evidence. A shorter route can use its independently checked corridor and leaves the later cells recorded. The worker releases verified cells inside the route once simulation motion starts.

Use `python scripts/vision-occlusion-survey.py --live-footprint` to remove the bottle while the left front depth image temporarily loses the floor at its former footprint. Add `--expire-footprint` to expire the pending approval and attempt a regular confirmation while the floor remains unverified. Both variants require restored depth before motion resumes.

On the default worker, both variants finished after one replan and preserved pose, simulated time, destination and replan count through all 68 replies before recovery. This included 24 replies with incomplete floor depth and an expired approval. With only the alternate footprint memory disabled in an isolated worker, Go2 advanced from 0.18 to 0.24 simulated seconds and replanned while 186 floor readings were missing. Traces are in `inspection-footprint-default`, `inspection-footprint-default-expiry` and `inspection-footprint-memory-disabled` under `.morpheus/training/occlusion-survey/`.

The generated test varies the inspected position and which eye loses its reading, and verifies that a shorter route preserves evidence for a later extension. Both robots also completed the timed six-step task on the default worker. All 400 Python tests and 59 JavaScript tests passed. The build succeeded with the existing bundle-size warning.

#### Verify a missing floor patch from a fourth view

When an inspected footprint holds the robot, the worker can request one extra depth image in the same camera packet. It cycles through virtual mounts 24 and 36 cm left and right of center. The center and at least one normal side view must measure the floor at each inspected cell before the worker requests a fourth view. An independent extra view may cover one missing side. Any valid range that disagrees with the floor vetoes that cell. The extra frame supplies geometry only. The three ordinary views still control target identity, and the confirmed route still goes through the usual motion gates. Extra requests stop when tracking resumes.

Run `python scripts/vision-occlusion-survey.py --live-supplement`. Go2 stayed still with the bottle in the route. After the bottle was removed, the fixture withheld left-side floor depth and sent eight exact copies of right-side depth, five copies with up to 8 mm of jitter, and four fourth-view frames with a 150 mm range disagreement at the footprint. Across all 39 held replies, the robot kept its pose, clock, destination and replan count. Fresh fourth-view depth then allowed motion while 165 readings were still missing from the left side. The robot replanned once and stopped 8.86 cm from its expected stand-off. The two fallback runs reproduced the hold with the fourth view unavailable as independent evidence, including through an expired approval. Traces are in `supplemental-faults`, `supplemental-footprint` and `supplemental-expiry` under `.morpheus/training/occlusion-survey/`.

The default kitchen worker reproduced the Go2 result with 38 held replies and 186 missing measurements on the first frame that moved the robot. Both G1 and Go2 completed the six-step avocado-to-imported-duck task at 390 px after an expired frame, a wrong object at the handoff, and one replan. The traces are `supplemental-default` under the occlusion survey and `supplemental-task-default` under the browser vision results. The MuJoCo suite passed 367 Python tests and the project suite passed another 34, with 20 subtests. All 59 JavaScript tests and the production build passed. The build reported its existing bundle-size warning.

#### When an obstacle returns during clearance

In the baseline, Go2 saw the bottle return after one clear measurement and stayed still. Once the bottle was gone and the user confirmed the target again, the worker stayed in review. The cameras had already supplied the same clear depth frames while the user was deciding. The worker now uses only the ordinary cameras during review and remembers the last extra mount. It requests the other mount on approval and still rejects previously used depth frames.

With right-side depth missing, both Go2 and G1 held when the extra depth also lost the patch. Both held when the actual bottle reappeared between clearance observations. Go2 measured up to 465 returns on the renewed obstruction and G1 measured 194. Each used the ordinary cameras for all nine review replies before renewed approval. Each resumed after a fresh extra view and replanned once.

| Live run | Stopped aisle position | Held replies | Missing normal readings at first motion |
| --- | ---: | ---: | ---: |
| Go2 with right-side loss and a returned obstruction | −0.934 m | 59 | 157 |
| G1 with right-side loss and a returned obstruction | −0.861 m | 59 | 118 |
| Go2 held farther along the aisle with right-side loss | −0.797 m | 38 | 92 |
| G1 near the entrance with left-side loss | −0.943 m | 38 | 183 |

Use `python scripts/vision-occlusion-survey.py --live-supplement --missing-side right --return-obstruction --live-blocker 2.18 .60` for Go2. For G1 add `--live-robot g1 --hide-target --held-after 1.4` and use `--live-blocker 2.18 1.05`. Reports sit under `.morpheus/training/occlusion-survey/` in `supplemental-stress-reappear` for the failed baseline, `supplemental-rotate-return-go2` and `supplemental-rotate-return-g1` for the two returning-obstacle runs, `supplemental-baseline-later` for the later Go2 stop, and `supplemental-g1-left` for G1 left-side loss. The existing left-offset mounts covered these sampled cases on both robots.

On the default worker, Go2 repeated the returning-obstacle case with 59 held replies and 160 readings missing at first motion. The original expired-approval test also passed with 39 held replies. Both robots passed the six-step camera task with one replan after recovering from expired images. The traces are `supplemental-review-default-go2`, `supplemental-review-default-expiry` and the browser vision `supplemental-review-task-default`. The 401 Python tests, 20 subtests and 59 JavaScript tests passed. The production build retained its existing bundle-size warning.

#### When required floor depth drops out

With the center view or both ordinary side views missing, Go2 held in the baseline even with real fourth-camera measurements of the floor. It then stalled after required depth returned because the worker had already used all the available extra views while clearance was impossible. The worker now pauses fourth-view requests until the ordinary cameras supply the required geometry. It then requests a fresh angle and checks the whole route again.

| Live fault | Required readings withheld per frame | Usable fourth-camera returns on the first faulted packet | Right-camera readings still missing at first motion |
| --- | ---: | ---: | ---: |
| Go2 center | 160 | 163 | 161 |
| G1 center | 123 | 125 | 126 |
| Go2 both sides | 160 and 159 | 154 | 159 |
| G1 both sides | 126 and 123 | 125 | 126 |

Each run held pose, clock, destination and replan count through seven faulted packets. Each resumed only after the center and one side could measure the patch and a fresh fourth view covered the missing right-side depth. All four reached the expected stop after one replan. Reproduce the Go2 cases with `python scripts/vision-occlusion-survey.py --live-supplement --missing-side right --live-blocker 2.18 .60 --required-dropout center` or use `both-sides` as the dropout. For G1 add `--live-robot g1 --hide-target --held-after 1.4` and change the blocker to `2.18 1.05`. The center traces are in `required-final-{go2,g1}-center`, the both-side traces are in `required-gate-{go2,g1}-both-sides`, and the failed baseline traces are in `required-default-before-{center,both-sides}` under the occlusion survey output.

The updated worker also passed the returned-bottle test. Go2 held through 55 replies, including four frames with 465 readings on the restored bottle. After another approval and fresh clearance it resumed with 161 readings still missing. The trace is `required-final-go2-return-projected`. Both robots passed the six-step imported-duck handoff and expiry regression in `required-stable-task`. All 401 Python tests, 20 subtests and 59 JavaScript tests passed. The production build passed with the existing bundle-size warning.

#### When target and floor depth drop out together

The browser test leaves the live color image intact and removes the depth returns from the target in the center camera and from the remembered floor patch. If floor depth returns first, the worker still needs a current three-view match and fresh approval for the target. If target depth returns first, the operator can identify the object, and motion stays paused until the required floor measurements return.

In the Go2 baseline, the worker requested more fourth-camera views throughout the missing-target interval. It had already seen every available angle by the time both sources recovered and stalled after fresh approval. The worker now reserves fourth-view captures for a current route check. It also checks ordinary floor coverage at the position shown in live review, so the next approval uses current scheduling information. The motion check still runs against the next fresh observation.

| Robot | Depth restored first | Target readings missing during the joint loss | Held replies before motion | Right-camera readings still missing at first motion |
| --- | --- | ---: | ---: | ---: |
| Go2 | Floor | 188 | 47 | 159 |
| Go2 | Target | 191 | 45 | 152 |
| G1 | Floor | 178 | 45 | 117 |
| G1 | Target | 176 | 46 | 113 |

All four held pose, clock, destination and replan count when either source remained insufficient. All four made one replan and reached the expected stop after reapproval. Use `python scripts/vision-occlusion-survey.py --live-supplement --missing-side right --live-blocker 2.18 .60 --required-dropout center --recover-first floor` or pair `--required-dropout both-sides` with `--recover-first target`. For G1 use `--live-robot g1 --hide-target --held-after 1.4 --live-blocker 2.18 1.05`. The traces are `combined-depth-baseline-{floor,target}`, `combined-depth-fixed-{go2-floor,go2-target,g1-floor}` and `combined-depth-default-g1-target` under the occlusion survey output.

The default worker also repeated the Go2 target-first case and passed the returning-bottle and expired-approval checks. Both robots finished the six-step imported-duck task after an expired frame and a target handoff. The traces are `combined-depth-default-{go2-target,go2-return,go2-expiry}` and the browser vision `combined-depth-default-task`. All 401 Python tests, 20 subtests and 59 JavaScript tests passed. The production build retained the existing bundle-size warning.

#### A lookalike moves during target and floor recovery

The browser restores target depth while both side cameras still lack floor depth at the earlier obstruction. It shows a second, identical avocado beside the original. After both robots observe the two objects, the test hides the original, expires a camera frame and moves the witnessed copy into the original's last position. Both robots withheld review even after enough route depth returned.

In the G1 run, the right-camera hole overlapped part of the copy's vacated location. G1 held for six empty-scene replies while that part remained unmeasured. The fixture then restored only the original right-camera readings around the two vacated sites. The route patch still had missing right-camera readings.

Once the first empty observation requested an 8 cm camera shift, the test sent the same color and depth bytes under the new pose ticket. Both robots reported a replay and kept the identity hold. A fresh pair of empty views reopened review. The original reappeared 30 cm farther along the aisle and the operator confirmed it. Across 55 held replies on Go2 and 68 on G1, pose, clock, destination and replan count stayed fixed. Each robot replanned once and finished within 6.6 cm of its expected stand-off. At first motion, Go2 still had 159 missing right-camera floor returns and G1 had 123. A fresh fourth view supplied the remaining route evidence.

Run `python scripts/vision-occlusion-survey.py --live-supplement --missing-side right --required-dropout both-sides --recover-first target --witnessed-lookalike --live-blocker 2.18 .60` for Go2. For G1 add `--live-robot g1 --hide-target --held-after 1.4 --restore-witness-patch` and change the bottle position to `--live-blocker 2.18 1.05`. The traces are `combined-twin-proof-go2` and `combined-twin-proof-g1` in the occlusion survey output. The run with the overlapping right-camera gap left in place is `combined-twin-baseline-g1`.

Both robots also passed the six-step imported-duck task with an expired image and one replan. The traces are in `combined-twin-task` under the browser vision output. All 401 Python tests, 20 subtests, 59 JavaScript tests and the production build passed. The build retained the existing bundle-size warning.

#### Shift the cameras past a fixed depth hole

The old G1 worker stayed parked when the right camera's hole covered part of a vacated lookalike site. It needed a complete ordinary view before it would request another position. For a local sensor hole, a shift can move the site onto working pixels. The worker tries virtual positions at 8, 16, 24 and 32 cm to either side and two positions 16 cm below the parked camera. It starts with the original 8 cm right shift. It requires all three ordinary cameras to measure both sites empty at each of two consecutive positions. A partial group resets the count. A visible object, a valid depth disagreement, a replay or an expired frame discards pending evidence. Motion stays paused and the camera returns to its parked position before the operator reviews the original.

| G1 run | Fixed right-camera pixels missing throughout | Measured camera positions after the replay | Held replies before movement |
| --- | ---: | --- | ---: |
| Local sensor hole | 112 | 8 and 16 cm left | 60 |
| Wider sensor hole | 251 | 16 and 24 cm left | 65 |
| Lateral search stalled, then lower mounts added | 252 | 16 cm lower at center and 8 cm right | 65 |
| Lower mounts at a later gait pose | 284 | 16 cm lower at center and 8 cm right | 62 |

All four runs rejected an exact replay of the first measured empty image at the next position. They still had the same right-camera pixels masked when movement began. After fresh identity review and a separate route check, each replanned once and finished within 5 cm of the expected stop. The first two runs used the earlier lateral schedule. A later lateral-only run held with 252 blind pixels until timeout. A replay of the recorded camera geometry showed that both lower mounts covered the two sites at that pose and at a second stopped pose with 280 blind pixels. The final live runs confirmed the lower pair at two gait poses. The trace records the capture pose from the ticket, since the response pose requests the next image.

Use `python scripts/vision-occlusion-survey.py --live-supplement --live-robot g1 --hide-target --held-after 1.4 --missing-side right --recover-first target --required-dropout both-sides --witnessed-lookalike --shift-witness-patch --live-blocker 2.18 1.05`. The final reports are `witness-lower-shift`, `witness-lower-later-verified` (with `--held-after 1.46`) and `shifted-witness-resumed-coverage.json` in the occlusion survey output. With `--restore-witness-patch`, the tested hole stays over the same patch of floor at every camera position. G1 held through the full search and recovered after the test restored real rays near both sites. It rejected the replay, recovered with the parked and original 8 cm shifted positions, and resumed with 65 right-camera rays still masked elsewhere. That run held for 70 replies and is in `witness-lower-restore`. Go2 also passed the ordinary recovery with 58 held replies. Both robots completed the six-step camera task with an expired frame and a taught rubber duck at phone width. See `witness-lower-go2-verified` and `witness-lower-six-step`.

The regular preview passed the same G1 test with 275 fixed blind pixels and 64 held replies. It rejected the replay, used the lower pair and finished within 5 cm with one replan. The trace is in `witness-lower-preview`. The MuJoCo and training suite passed 370 tests. The legacy suite passed 34 tests plus 20 subtests, JavaScript passed 59 tests and the build succeeded with the existing bundle-size warning.

#### Shared camera drift can hide a shallow object

We rendered 28 color and depth groups at recorded G1 and Go2 poses, using the parked and first shifted cameras. Both witness sites started empty. Matched scenes placed an avocado, a bottle or a 5, 6, 7 or 10 cm test lid on one site. Replaying the range images with one common depth gain, axial offset, lateral pose shift or height error per group produced 3,556 frame-group evaluations. The old test accepted both views of an occupied site in 16 conditions. Examples include adding 50 mm to every G1 depth return and estimating Go2's camera height 2 cm too low. Both camera groups saw the same shifted floor, so another view alone could repeat the error.

Each ordinary camera now compares the 80th percentile of signed heights in the already measured witness disk with the median of at least 12 valid returns from nearby aisle bands. A difference of 2 cm or more vetoes clearance. Missing reference support leaves the camera group unverified. A shallow view can project the top of an object onto floor beyond its footprint, so the worker also checks a patch 10 cm farther along the sightline for raised returns. Those rays can veto clearance. The original disk still needs full measurement in every camera. On the recorded sweep, the final check preserved all 105 previously accepted empty pairs and rejected all 16 occupied pairs previously accepted.

In Chromium, the old G1 worker cleared the witness check in two frames with a rendered 5 cm lid still in place and a 50 mm shared depth offset. It stayed stationary during that check. A later Go2 run with a 120 mm shared offset showed why the farther patch matters. The occupied disk had under 17 mm of relative height, versus over 35 mm farther along the sightline. The final check vetoed all seven recorded biased frame groups from that run. The raw images and original failure trace are in `calibration-live-go2-rays`.

On the final live runs, G1 and Go2 held without counting an empty observation during seven and eight biased frames respectively, even though the object detector reported no target. Both rejected the replay after the lid was removed and ordinary readings returned near the witness sites. Both required fresh identity review and a fourth range view before motion. Each replanned once. G1 finished 4.9 cm from its intended stop and Go2 finished 6.5 cm away. G1 also passed the fixed-hole regression with 269 blind pixels still masked at launch. Both robots completed the six-step task with a taught rubber duck after a frame expired. See `calibration-final-six-step` in the browser traces. The MuJoCo and training suite passed 373 tests.

The occlusion survey output contains `calibration-baseline` (raw images, before and after checks and a local `sweep.py` replay), `calibration-live-old`, `calibration-final-g1`, `calibration-final-go2-recorded` and `calibration-final-pixels-retry`. Reproduce the live fault with the witnessed-lookalike command above, replacing `--shift-witness-patch` with `--biased-lid .morpheus/training/occlusion-survey/calibration-baseline/lid-05.glb`. For Go2, use `--live-robot go2 --live-blocker 2.18 .60` and omit `--hide-target` and `--held-after 1.4`. The relative check assumes enough measured aisle floor remains near each site. A broad surface covering both the site and reference area, or a shared change to the room map or acquisition timestamp, needs independent evidence.

#### Shared range drift before a forward step

We placed a 5 cm lid on the starting route and added 50 mm to each G1 axial range or 120 mm to each Go2 range. Both baseline runs committed a destination and advanced 0.56 simulated seconds during the first ten biased frames. The object detector still tracked the target. Neither baseline finished within the observation window after the lid and fault were removed. The baseline extension runs held once the longer route was proposed.

The forward worker now projects a coarse grid of aisle points into each usable range image. If an eye has at least 48 valid samples and over half report more than 12 mm below the fitted floor, it invalidates clearance before the route, floor reference or simulated clock can change. The check also diagnoses a depth fault when the geometry verifier withheld target recognition earlier in the frame. It adds a veto to the existing coverage, obstacle and freshness checks. Across the 120 biased eye captures, at least 58% of the sampled returns fell below the floor band. The highest share across 759 archived eye captures was 1.7%.

When only the right camera was biased, the initial G1 fix held correctly but the first clean view at the usual 0.12° confirmation shift was rejected as a repeat. After a diagnosed range fault, the worker now requests a more distinct 68° or 72° view during confirmation, with the robot stationary. The replay history and two-view requirement still apply. The G1 test copied the preceding clean packet at the new projection, observed a replay rejection at the same pose and clock, and finished with genuinely new data.

Run `python scripts/vision-route-drift-browser.py` for startup, an extension, an obstacle introduced during walking and a right-camera-only error. All eight final scenarios passed across G1 and Go2. In each scenario, ten biased packets left the pose, clock, destination and replan count unchanged. In the obstacle cases, the robots stayed still after clean depth returned with the lid present and reached the intended stop after it was removed. Both rejected a copied confirmation packet in the right-camera-only case. The raw baseline is in `route-drift-baseline` and the strict per-ticket traces are in `route-drift-complete`. Both six-step tasks also completed after an expired frame, and G1 passed the witnessed-lookalike recovery regression. The MuJoCo and training suite passed 374 tests. This check covers forward travel in the calibrated sample kitchen. A fault that leaves floor samples at the expected range, or a wrong room registration that agrees with the camera, can require other evidence.

#### Conflicting depth during the review of one object

The baseline offered review on four successive frames where one side camera put the returned duck 80 mm farther away. A separate baseline injected the same error into the second frame after approval. G1 advanced 0.08 simulated seconds and accepted a new destination on that frame. Both tests used the unchanged first-person color image and a target beyond the stopping corridor.

In the live RGB-D kitchen, three registered depth views must now agree before a candidate can be offered for review and on both fresh frames after the operator confirms it. The worker discards approval if the depth views disagree. Matching depth allows a fresh review. A twin whose appearance and geometry are indistinguishable can still require human identification after a gap.

G1 and Go2 each tested the review offer, first confirmation frame and second confirmation frame against faults on both sides. Across 12 browser runs, all 28 faulted frames produced **Waiting for a clear depth reading** and preserved the robot's position, clock, goal and replan count. Every run finished after a fresh review and one replan. Final stand-off errors were 3.73–8.93 cm. The traces are in `isolated-range-*-baseline`, `isolated-range-fixed-{offer,1,2}` and `isolated-range-default-{offer,1,2}` under `.morpheus/training/browser/vision/`.

Use `python scripts/vision-example-browser.py --duck /path/to/Duck.glb --decoy-in-aisle --review-fault 2` to reproduce the second-frame case. Use `--review-fault offer` or `--review-fault 1` for the other timings and `--review-fault-side 1` for the opposite camera. A property-based test varies loss duration, the object's moved position, the match type and the failed confirmation frame. All 384 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

Both robots also finished the six-step avocado-to-duck handoff and recovered from conflicting depth during avocado review with a lamp post still visible. Those default-worker traces are in `isolated-range-six-step` and `isolated-range-named-clutter`.

### Return to the entrance with rear-camera clearance

In **Rustic kitchen training**, try this task:

> Approach the avocado, wait one second, return to the start, then wait one second.

Check the camera-guided task, open the first-person view, put the avocado at 1.90 m and run it. The display switches to a simulated rear camera at the return step. The robot backs down the measured aisle to the starting marker. To try a second trip in the same run, append “then approach the avocado, then return home.” When the forward view returns, use **Review object** and confirm the original before the robot approaches again.

An explicit return ends the current trip. The planner can then accept another visit to the same target. The controller checks fresh color and depth from the rear camera and its offset viewpoints for every group of simulator steps. Raised returns veto the rear corridor, and unobserved floor or inconsistent stereo color also stops motion. The verifier covers a 72 cm strip centered on the aisle and extends 27 cm beyond the robot and destination along the route. After a pause it checks a second calibrated projection before starting again. The front camera remains responsible for choosing objects on forward legs. It does not supply clearance behind the robot.

Run `python scripts/vision-return-browser.py --challenge` to place a bottle behind the robot, delay a rear frame, replay a forward frame, and replace the bottle's returns with floor in all three depth maps while keeping its rear image unchanged. In the tested scene, stereo color vetoed the false floor even when the depth coverage read 100%. The robot held the previous position and clock until the bottle was removed and it observed fresh clearance. The first fault audit omitted the deliberately injected stale state from its list of allowed paused states. The trace still showed a stationary robot. The corrected audit passed on both robots.

Use `--revisit --width 390` for the six-action task with two returns. G1 and Go2 stopped 1.34 cm and 7.88 cm from the entrance during the single return, respectively. After the second return in the six-action task, the errors were 3.15 cm and 8.21 cm. These are full two-dimensional distances on the estimated kitchen scale. The camera is simulated. Observability is limited by the collider, the projected floor and the aisle envelope. The implementation supports explicit returns to the entrance and stays stopped on unverified space.

The final audit covered 10 completed browser walks, including six return tasks and four forward regressions. All 310 paused or confirming replies retained the previous robot position, clock, destination, completed actions and replan count. Each fault run held through one stale packet, one replay and eight false-floor packets. The native tests also inject simulated overtemperature, a signal exception and a controller reboot after camera confirmation. Each fault stops the controller before the first return tick and leaves the earlier task steps intact. All 245 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing large bundle warning.

### Interpret an everyday-language task

Use **Interpret with OpenAI** in the main [Rustic kitchen](http://127.0.0.1:5197/?view=train&room=kitchen) form when a request uses wording outside the local instructions. For example:

> First make your way to the cup on the counter and stay still for one second. From there, go partway toward the avocado, leaving a gap of 135 centimeters. Stay at that stop for one second, then continue up the aisle until you're at the usual stopping distance from the water bottle. Wait there one second before calling it done.

The preview shows six steps, including a 1.35 m gap to the avocado and independent approaches to the two objects. Compare the steps with the original before opening the first-person view. The original text stays in the task box. The reviewed steps go to the local parser when you start. Editing the text or robot removes the previous reviewed instructions from the first-person view.

The optional button sends task text and the selected robot name to OpenAI. Explicit syntax runs through local checks and uses zero calls. A broader request can make one translation call with the configured Sol model. Its response uses the Responses API's structured format, then the local parser checks the allowed instructions and route. A separate Terra call reviews the draft for omissions, changes and unsupported actions. Metric quantities and numbered action counts have additional local checks. Structured output controls the response format. The review still needs you to check meaning. [OpenAI Structured Outputs documentation](https://developers.openai.com/api/docs/guides/structured-outputs)

A preview uses at most two calls and keeps one interpretation in flight at a time. An unsupported action or impossible route can stop it earlier. The worker needs the existing server-side `OPENAI_API_KEY` for optional interpretation. Camera images, object files and keys stay out of model input. **Check camera-guided task**, simulation startup, tracking, and automatic replanning use local processing. Interpreting alone never starts a robot.

In the live API test, G1 and Go2 both translated the example into six reviewed steps using two calls each. The browser rejected a separate request to carry the avocado before any run could start. The original wording survived reload and the step list remained visible before startup. Only the reviewed task was submitted to the local worker. Editing the text hid the stale review on the phone-width run. Both robots then completed all six stages and replanned after the bottle moved. The runs are recorded in `language-live/` and `language-phone/`. The local-only and rear-return controls also passed in `language-local/` and `language-return/`. Across all six walks, each of the 198 paused or confirming replies retained the previous pose, clock, destination and completed actions. The full training suite passed 256 tests and the JavaScript suite passed 59. The production build succeeded with the existing large bundle warning.

### Return to an earlier checkpoint

In the [kitchen task box](http://127.0.0.1:5197/?view=train&room=kitchen), check this six-step example and set the avocado to 1.90 m before running it:

> Go to the cup, wait one second, approach the avocado, wait one second, return to the cup, then wait one second.

The robot checks the return corridor with the rear camera before backing up to the verified cup stop. A task can also say **return to the first recorded stop near the avocado** after making an earlier approach. An unqualified **recorded stop** means the latest verified approach to that object. The recorded stop is an aisle coordinate. It stays fixed when the object moves. Use a new approach instruction to follow the object's updated position. Both forms require a completed visit in the same run.

The planner verifies that the requested return can go down the aisle and that the referenced checkpoint precedes it in the plan. At runtime, the destination is bound to the exact room coordinate that the trial already scored. The rear-camera gate then verifies the current swept path. A checkpoint materially ahead of the robot leaves the run paused. The initial view from the earlier visit supplies the coordinate. It grants no clearance for the later return.

Run `python scripts/vision-return-browser.py --checkpoint cup --challenge --mid-course --width 390` to put a bottle in the cup return path after the robot has already started backing up. Run `python scripts/vision-return-browser.py --checkpoint recorded --challenge --width 390` to move the avocado after scoring the first approach, advance to the new position, and then back up to the exact saved stop. Both tests hold through an obstacle, a delayed rear frame, a forward replay and at least eight false-floor packets. The mid-return test selects the bottle only after 1.5 cm of reverse travel. Staging it beside the aisle can already intersect the wider rear clearance corridor. The fault assertions look at the captured frame sequence because a one-frame failure can be followed by a newer reply during a single browser wait.

In the 390 px browser runs in `checkpoint-final/`, G1 and Go2 held through all altered views and finished within 1.34 cm and 5.44 cm of the cup checkpoint. In `checkpoint-recorded/`, the avocado moved 25 cm between the first and second approaches. Each robot returned to the original scored coordinate, within 1.18 cm for G1 and 5.31 cm for Go2. Both robots finished without contact in these four runs.

The G1 desktop run in `checkpoint-assisted/` used two OpenAI calls to review a casually worded six-step task. The browser kept the original text visible alongside the reviewed list and sent only the reviewed task to the simulator. Across these five runs and the four entrance-return and forward-only regressions, all 192 held replies preserved pose, simulation time, destination, replan count and completed steps. The full training suite passed 265 tests, including generated checkpoint order, stopping-distance and room-bound cases. All 59 JavaScript tests passed and the production build succeeded with its existing bundle-size warning.

#### Depth drift during a return

We added 20 mm to the right rear camera's measured ranges after each robot had already started backing toward the cup. The old worker advanced for another 0.42 simulated seconds on G1 and 0.44 on Go2, moving about 9.7 cm and 2.8 cm respectively. Applying the same offset to all three rear cameras already triggered the existing floor coverage check. In the archived sweep, 18 of 30 rear camera groups still cleared the old check at the right-only offset even though that camera's measurements contradicted the floor.

Rear clearance now applies the same below-floor check as forward clearance to each rear camera before counting coverage. It uses the rear floor grid, including the area behind the robot. After clean range returns, the worker requests a distinctly different 90° or 94° projection. Both live tests held pose, clock, destination, replan count and completed steps through the right-camera fault. Both rejected a copy of the first clean frame at the new projection, resumed on a genuinely fresh view and returned to their verified cup checkpoint. The full three-camera fault also held both robots and recovered.

Run `python scripts/vision-return-browser.py --checkpoint cup --mid-course --range-drift 20 --drift-eye right --width 390`. The raw frames and checkpoint traces are in `rear-drift-right-baseline`, `rear-drift-right-fixed` and `rear-drift-all-fixed`. The archived sweep is `rear-range-drift-baseline.json`. The test exercises a simulated range offset.

The rear obstacle regression also passed on both robots with the bottle, late frame, forward replay and false-floor challenge. See `rear-drift-obstacle-regression`. The MuJoCo and training suite passed 375 tests.

#### Localized forward depth errors

In the startup baseline, the test added 50 mm for G1 or 120 mm for Go2 only to depth rays that hit the 5 cm lid. Surrounding floor, the avocado and both color images kept their original readings. G1 advanced 0.64 simulated seconds and Go2 advanced 0.60. Both stalled after the lid was removed. With the surrounding floor still measuring normally, the whole-aisle calibration check could accept the biased patch. The original traces are in `route-drift-localized-audit` and `route-drift-localized-go2`.

The worker now projects a grid of measured floor heights from the registered collision mesh into the three current depth views. Before accepting a route or updating its floor reference, it pauses if at least two eyes see a coherent patch 12–65 mm above that measured surface within the proposed route's stopping margin. The fitted plane is still used for the existing whole-aisle check. An earlier threshold comparison counted some targets inside a longer hypothetical route. The new clear controls render 24 recorded poses with their actual stopping margins and show zero raised cells at the 12 mm threshold. The offline results are in `localized-floor-atlas-probe.json` and `localized-floor-clean-control.json`.

Run `python scripts/vision-route-drift-browser.py --obstacle-patch` with the camera worker and Vite running. The six live tests place the lid before startup, introduce it during walking or add it during an extension. Each altered packet changed 303–334 pixels per eye. All 61 altered packets preserved robot position, simulated time, destination and replan count. Both robots stayed still for at least five more frames after clean depth returned with the lid still present. After removal, both reached the intended stop in all three cases, with final errors of at most 4.97 cm for G1 and 6.55 cm for Go2. Only the extension cases replanned. See `route-drift-localized-recheck`. A reading that agrees with the surveyed floor throughout the patch can still require independent color or depth evidence.

Both ordinary short-route and clear-extension browser controls passed for each robot. At 390 px, both robots also finished a six-step task with an imported duck taught by camera. Each recovered after a deliberately expired frame at the first target and replanned when the later target moved. See `localized-floor-live-controls` and `localized-floor-six-step`.

#### When shallow obstacles report the exact floor depth

Run `python scripts/vision-route-drift-browser.py --floor-echo` to exercise startup and mid-walk cases. A second browser view renders the registered kitchen and target at the same eye pose and focal length, with the lid removed. The injector replaces only the lid's depth pixels with those real clean measurements, preserving the original color frames. It verifies that there are no unexplained positive range differences greater than 2 mm outside the lid mask. Before the new startup check, G1 advanced 0.88 simulated seconds and Go2 advanced 0.82 seconds with the lid in place at startup. The old temporal floor check held both robots when the same fault began mid-walk. See `floor-echo-baseline`.

The optical study built a color reference on measured floor cells from six clear poses, then tested 20 other registered poses. The cameras on either side missed G1's startup lid. At the tolerance that caught Go2's startup lid they also flagged clear floor. The independent reference compared each of two live eyes against the frozen median color of each surveyed cell. With 25 intensity levels of tolerance after scene-wide gain adjustment, it flagged zero of 60 clear views across three exposures and detected the 5 cm lid at both starts. Across the 20 held-out poses with the lid at 0.70 m it flagged 14. Later poses with limited coverage are still a gap. See `optical-score.json`.

The first isolated prototype held both startup echo cases but also stopped for strong synthetic shadows. The optional [prepared floor-color reference](#local-setup) now matches the nearest eye position sampled from the actual simulated G1 or Go2 gait. Both live eyes must see an unexpected patch before the new check can veto movement. To approve a shadow, the worker checks dimming, retained texture and agreement with the surveyed floor in both eyes. At the shadow boundary, a pixel can match a color mixture of the lit and shaded floor. The worker still checks the interior and rejects texture loss across the wider patch. A second nearby reference can verify a shadow when it covers the original disputed region. It cannot clear a hold simply by looking different. The worker keeps the surveyed reference until the cameras see clear floor, so an approved shadow does not become the new baseline.

Both robots held through an opaque startup patch and completed the route with the projected shadow left in place at 44% and 55% of its original brightness. Run `python scripts/vision-shadow-browser.py --startup --gain .44` or use `--gain .55`. The calibrated build also passed both ordinary short-route and clear-extension controls and two six-step runs with a duck taught by camera. Both recovered an expired frame at the first target. The test traces are under `cold-nearby-shadows-44`, `cold-nearby-shadows-55`, `cold-stable-controls` and `cold-stable-six-step`. This coverage is for the registered simulated kitchen. A shadow without enough visible texture or a usable mapped viewpoint can still keep the path unverified.

In `cold-nearby-floor-echo`, both robots held at startup and during an intrusion. Across the four tests, 40 fresh altered packets and two expired or replayed packets preserved pose, simulated time, destination and replan count. Both robots also stopped while clean depth showed the lid still present, then reached the requested stop after it was removed.

All 378 native training and simulation tests passed with the prepared reference installed. The default worker then passed the startup echo check on both robots and the startup shadow check on Go2. See `cold-default-floor-echo` and `cold-default-shadow`.

#### Colored floor shadows and mixed obstacles

Run `python scripts/vision-shadow-browser.py --startup --colored --gain .47 --tint .59` to start with a dark insert inside a moving warm shadow. The challenge multiplies the floor image's red, green and blue channels by about 0.75, 0.47 and 0.26 in both registered eyes, leaving depth unchanged. Before the color fit was added, both robots continued to hold after the insert was removed. The milder default tint already passed. The traces are in `colored-strong-baseline` and `colored-startup-baseline`.

When the usual brightness comparison fails, the worker can test a bounded darkening of each color channel. The two eyes must independently measure nearly the same color change, and the original floor texture must remain visible. Raw color residuals, disappearing texture and strong movement at the shadow boundary can still veto the route. Matching a tint alone supplies no clearance.

With the additional color check, G1 and Go2 held for ten fresh frames with the insert and finished under the remaining moving shadow. A harder browser check used a rendered 5 cm lid and replaced its depth with clean floor returns while leaving the moving warm shadow on. Both robots held through the false depth and the return of real depth, then finished after the lid was removed. Use `python scripts/vision-route-drift-browser.py --floor-echo --colored-shadow --cases startup`. See `colored-strong-fit` and `colored-mixed-lid`. These tests simulate RGB changes. They do not model a physical light source or reflective material.

An offline check of 26 archived camera poses flagged none of the unchanged floor views. It verified 18 of the 19 strong shadow cases that triggered a route check. All 19 flagged cases with an opaque insert, a bright red channel or opposing tints in the two eyes remained unverified. The seven other poses did not trigger a coherent change within the checked route. See `colored-strong-fit/held-out-optics.json`.

Starting the same moving shadow after walking began originally caused persistent holds at 5.36 simulated seconds for G1 and 0.60 for Go2. The frozen replay reconstructed a disputed area from the earlier, opening and final packets. G1 saw 92 of 417 floor cells in both views. Go2 saw all 326 cells but lacked a reliable texture match. See `colored-moving-texture`.

The final candidate passed both rendered-lid startup cases under the warm shadow, all four ordinary exact-floor-depth cases and the two six-step imported-duck tasks with an expired frame. The normal local worker also repeated Go2's rendered-lid case successfully. See `colored-final-mixed`, `colored-final-neutral-echo`, `colored-final-six-step` and `colored-default-lid`. The native suite passed 379 behavior tests with Hypothesis's per-example timing limit disabled for the verification run after unrelated timing failures under shared CPU load. The browser tests retained the ordinary one-second camera deadline.

#### Checking the floor while stationary

When a previously verified shadow leaves at least 29 route cells out of view and the current floor check fails, the worker can tilt the virtual cameras at the same eye position. It keeps the earlier floor reference and includes the previously verified region in the dispute. An active optical probe, remembered obstacle rays or a user pause prevent the switch. The field of view widens to 100° and the downward pitch is 67° on G1 or 47° on Go2. Both eyes must cover the entire remaining dispute. Fresh tracking and an alternate projection check precede movement. A normal walking step restores the forward view.

An early 100° test rejected real frames as replays. Nearly every floor range shortened by over 40 mm, saturating the clipped comparison. For large projection and pitch changes the worker now recenters dispersed range changes before clipping. A large uniform shift still fails. The tests exercise both directions of the change, exact repeats and a repeated plane with a 350 mm bias and noise.

A moving shadow can leave partially lit samples along its edge. The texture comparison can exclude these samples only when both cameras support the fitted tint and at least 80% of the region and 80 cells remain. A consistent strip of disagreement between the views vetoes the match. When the wider view passes the live color, texture-loss and parallax checks but the old texture correlates poorly, the two nearest saved views with complete coverage must both support the same patch. In one Go2 replay the nearest two views missed 346 and 50 of 549 cells respectively. Two earlier views covered all 549. These are calibrated perspectives of the same simulated room.

Reproduce with the local worker and browser running. The optional coverage audit requires the archived failed captures in `colored-moving-texture` or a compatible `--captures` directory.

```sh
python scripts/vision-floor-coverage.py
python scripts/vision-shadow-browser.py --moving --colored --gain .47 --tint .59 --sample
python scripts/vision-shadow-browser.py --robots g1 --moving --colored --gain .47 --tint .59 --inspect-floor
```

In `stationary-sustained-full-map`, G1 finished 4.3 cm from its intended stop and Go2 finished 8.9 cm away while the warm shadow continued moving. Go2 made three stationary inspections. G1 stayed in the forward view in that run. In `stationary-floor-live-insert-full-map`, G1 changed projection at 4.80 simulated seconds, held through six obstructed views and four copies of the center camera sent as the second eye, then completed after fresh stereo confirmation. The timing and location of an inspection depend on the browser frame rate. These checks use one sample kitchen and synthetic changes to the rendered light.

The calibrated view recovered 417 of 417 G1 and 326 of 326 Go2 floor cells on the two older static replays in `stationary-production-coverage`. Both retained the avocado match. With a rendered lid, 209 G1 cells and 200 Go2 cells disagreed with the floor. Both live startup cases held through false depth and completed after removal in `stationary-mixed-lid-full-map`.

The 390 px browser task used an imported lantern as a camera-taught second object. In `stationary-six-step-full-map`, an extra expired frame while concurrent rendering tests were running left G1 waiting for review on step two at 5.22 simulated seconds. The script timed out. With the separate coverage render finished, both robots completed all six steps in `stationary-six-step-full-map-recheck` with the same one-second deadline. Both handled expired frames on steps one and five, rejected the wrong target, and replanned once after pause, movement of the lantern and resume. Final stop errors were 5.2 mm on G1 and 4.5 mm on Go2. The native run of `tests/test_training*.py` and `tests/test_so101.py` passed all 385 tests with default Hypothesis timing limits. Live frame expiry still requires operator review.

### An obstacle on a later leg

> Go to the cup, wait one second, stop 1.45 m short of the avocado, wait two seconds, approach the avocado, then wait one second.

With the avocado at 1.90 m, the shorter stop is around 0.41 m in the registered room. The browser adds a bottle at 1.05 m while the robot is walking toward the short stop. The robot sees the bottle, completes that stop and its wait, and pauses before authorizing the longer leg. Moving the bottle away lets it complete the task without changing the first four scored steps.

The range-fault test leaves the bottle visible in color and reports floor through it in all three range maps. It starts after the short leg has seen the bottle, before the longer leg begins. Originally both robots stopped before the longer leg, then remained paused after live range returned and the bottle was removed. A false floor reading could enter the saved color reference after a genuine obstacle had already been seen beyond the current route.

The worker now retains the earlier clear reference for an observed non-target surface beyond the stopping margin. The normal range and live stereo checks still govern the next leg. A coherent patch of stereo disagreement still vetoes movement. For an existing dispute with scattered residuals, the two eye images can corroborate a fine floor edge using a 3 × 3 registered neighborhood. Every sample in that neighborhood must be visible in both current eyes and in the earlier reference. Missing samples cannot use this check. In the captured Go2 frames, the neighborhood check retained 54 of 56 disagreements while the bottle was in place and 2 of 83 after it was removed.

Run `python scripts/vision-future-leg-browser.py --width 390` for the two normal-depth walks. Add `--false-floor` to exercise the three range faults. In `future-final-live/`, `future-final-g1-range/` and `future-final-go2-range/`, both robots completed both variants. All 84 paused or confirming replies preserved pose, simulated time, destination, replan count and completed steps. The robots held through all 27 replies with altered range on the longer leg. Restoring real range alone left the obstacle blocked. After the bottle was removed, final errors were 1.53 cm for G1 and at most 4.59 cm for Go2.

Ten additional browser runs passed across four regression batches. These covered shortening and extending routes with normal or false range, sustained shadows with replay and changed-depth challenges, recorded checkpoints with rear-camera faults, and a six-step handoff between two targets with expired observations and pause/resume after moving the second target. The training suite passed 267 Python tests, including two new generated floor checks. All 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

### Measuring and screening detours

The MuJoCo 4.1.0 probe measured 32 open-floor turns for each robot, with both directions at 45° and 90°. It varied starting position, heading and floor friction. The widest sampled collision envelopes for a 90° turn were 0.734 m for G1 and 0.920 m for Go2. The base moved by as much as 0.129 m and 0.434 m respectively during a turn command without position feedback. Both robots settled on the open floor. In the registered kitchen, every 40 cm route that turned toward its diagonal waypoints hit a cabinet or the test obstacle in the first seed. Smaller sidesteps with a fixed heading had much more room.

The preflight evaluates collision geometry sampled from three open-floor calibration runs for each candidate. It encloses each part between adjacent 20 ms samples and applies a 12 mm allowance for motion between samples. It scores candidates against the registered cabinet boxes and a 15.2 cm wide upright bottle cylinder, with a 5 cm minimum predicted margin. The dimensions match the resized browser asset. Straight, left and right candidates are compared before the selected candidate is evaluated with native MuJoCo dynamics on eight different starts.

| Obstacle | G1 decision and worst measured clearance | Go2 decision and worst measured clearance |
| --- | --- | --- |
| Bottle at the right | Sidestep 23 cm left · 16.3 cm | Sidestep 25 cm left · 15.4 cm |
| Bottle at the left | Sidestep 23 cm right · 14.8 cm | Sidestep 27 cm right · 14.5 cm |
| Centered bottle | Wait · best predicted margin 4.8 cm | Sidestep 32 cm left · 6.4 cm |
| Wide blockage | Wait · no candidate meets the margin | Wait · no candidate meets the margin |

All 40 selected routes reached the far stop without contact. The separate route search found G1 centered-bottle passes with a 30 cm sidestep, so that preflight refusal is a conservative result of the sampled bounds. Go2's 35 cm right sidestep around the centered bottle hit the bottle on one independent start. Every sidestep attempted against the wide blockage in that search hit the fixture. These runs use the registered sample kitchen's estimated scale and a known fixture shape.

Run `python scripts/vision-detour-probe.py --preflight` in the MuJoCo 4.1.0 environment for the selected-route audit. The full result is `.morpheus/training/detour/preflight.json`. The 64 open-floor turns and the separate 192-route search are recorded in `.morpheus/training/detour/held-out-search.json`. For live camera tasks, the next dependency is fresh depth coverage across the entire swept sidestep, including the clearance to the cabinet.

The six clearance test cases cover generated motion between samples, padding, axis order, height separation and round-obstacle distance, plus invalid inputs. The full training suite passed 273 Python tests. All 59 JavaScript tests passed and the production build succeeded with its existing bundle-size warning. A live browser rerun of the earlier later-leg depth fault passed for both robots, with zero pose, time or task drift across 44 holds, including 27 all-range spoof replies.

### Camera visibility during a sidestep

The browser survey paused G1 and Go2 at the shorter avocado stop, moved the bottle from one side of the aisle to the other, and recorded the registered color and depth frames. It then captured the empty aisle, restored the avocado, and delayed one camera packet. Raw depth returns confirmed both bottle positions independently of the object label. Both runs completed after the operator resumed. Across 122 held and confirming replies, including the delayed frames, pose, simulated time, destination, replan count and completed steps stayed fixed.

The coverage checker divides each padded native swept shape into 5 cm cells measured above the registered floor. It credits a cell only when two separated eyes see the entire projected cell ahead of their first valid range return. A measured surface inside a cell vetoes clearance. A hole, a surface hiding the cell, a duplicate view, or an expired frame cannot add clear evidence. The analysis also expires evidence that crosses the simulation camera's one-second deadline during processing. The first 5 cm above the supporting floor are outside this volume check and require a separate floor support check.

The physical simulation preflight supplied the candidate routes. The audit replayed three calibration starts at the browser's held position and compared the complete sweep, the first half-second, and the new cells entered during that first half-second. The additional optical views used the production scene renderer at fixed virtual mounts. These captures provide a simulation benchmark. Sensor mounting and occlusion from the robot's body still need validation.

| Candidate | Forward views | Forward and rear | Seven directions | Twelve directions | Newly entered cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| G1 left | 97 | 439 | 573 | 692 | 699 |
| G1 right | 92 | 552 | 689 | 813 | 823 |
| Go2 left | 2 | 393 | 509 | 588 | 606 |
| Go2 right | 17 | 453 | 622 | 710 | 733 |

The table counts clear cells in the empty scene. Even the twelve-direction capture left 7–23 newly entered cells unseen, and the full route still had gaps. The expanded bursts took 101–159 ms in this experiment. A nearby bottle on the proposed side marked 33–46 cells occupied in the entire first half-second sweep. The diagnostic for newly entered cells excludes each seed's starting volume, so it cannot clear the motion on its own. An intrusion can overlap the starting volume.

Use `python scripts/vision-future-leg-browser.py --survey --out .morpheus/training/browser/vision/detour-camera-survey-final`, `python scripts/vision-detour-survey-browser.py`, and `python scripts/vision-detour-camera-audit.py --virtual .morpheus/training/detour/virtual-survey` in the MuJoCo 4.1.0 environment. The detailed per-frame counts and unknown-cell bounds are in `.morpheus/training/detour/camera-coverage.json`. The live worker continues to use its existing motion authorization while the lateral visibility checks are being validated. The full training suite passed 284 Python tests, including 11 new coverage cases. All 59 JavaScript tests passed and the production build succeeded with its existing bundle-size warning.

### Per-pixel clearance and floor support

The earlier visibility counts applied one depth cutoff to an entire projected rectangle. The refined check first keeps that fast test. For cells the rectangle cannot verify, it bounds which parts of each pixel can reach the cell and how far those rays can travel through it. A return from a pixel that cannot reach the cell has no bearing on clearance. A possibly intersecting pixel still needs a current range past the conservative exit distance and the same surface guard. Two separated eyes must agree, and a measured obstacle in the cell still vetoes movement.

The floor check covers the ground under near-floor collision geometry during the first half-second of the same sampled motion. It requires current surface returns within 2.5 cm of the registered floor in two eyes. A measured drop or a low step can veto floor support even when the space above it is clear. The floor and swept-volume checks share one camera deadline. This range check measures surface geometry. It leaves friction and load-bearing contact for physics and hardware validation.

| Sidestep | Newly swept volume cells clear | Full first-half-second volume cells clear | Floor tiles supported |
| --- | ---: | ---: | ---: |
| G1 left | 696 / 699 | 2,981 / 2,999 | 63 / 63 |
| G1 right | 817 / 823 | 3,021 / 3,039 | 62 / 62 |
| Go2 left | 597 / 606 | 1,767 / 1,786 | 57 / 57 |
| Go2 right | 719 / 733 | 1,866 / 1,889 | 61 / 61 |

These results use the same twelve-direction frames as the preceding comparison. The remaining gaps in the first half-second volume prevent a lateral move even with the floor verified. A bottle moved into the proposed side vetoed all four short moves. The expired live packets cleared neither the volume nor the floor. The combined camera audit is in `.morpheus/training/detour/ray-floor-coverage.json`.

### Self-occlusion at a moving pose

Before adding the robot to the ray check, a reduced set of ten hypothetical camera directions verified both G1 sidesteps in the stationary rendered scene. Three repeats per side took 418–434 ms including the recorded render span. Go2 still had blind cells with all sixteen directions. These results in `.morpheus/training/detour/ray-mount-repeat.json` measure the kitchen view without the robot in it.

The motion audit builds a half-second sweep at the current MuJoCo state and renders the actual kitchen from camera poses derived from that state. It repeats at a second measured state, 0.2 simulated seconds into a separate calibration walk. The camera evidence is tied to the robot's joint position, velocity, simulation time, run and room and scene revisions. The previous pose's depth is rejected even when its reported age is still below one second.

MuJoCo casts rays against the articulated robot and removes background depth the body would hide. The fast check uses oriented boxes enclosing the robot geometry. A direct mesh comparison verifies that it preserves every occlusion found by the model. Rays with a nearer measured surface retain that surface. A lens inside an enclosing box contributes no depth evidence. Original duplicate images are rejected before masking, so two views made blank by occlusion cannot be treated as an independent pair.

| Condition across the eight tested robot poses | Result |
| --- | --- |
| Empty aisle before applying the body mask | Both stopped G1 cases cleared. At the second poses both held. Go2 held in all four. |
| Empty aisle with body occlusion | All eight held with both enclosing boxes and the exact mesh. |
| Bottle moved into the proposed side | All eight blocked. A separate Go2 native replay contacted the matching bottle cylinder at 0.312 simulated seconds. |
| Old pose at a new joint state | All four replay attempts were rejected. |

The enclosing check took 0.60–0.94 s including the recorded render span for the eight empty scenes. The exact mesh ray pass alone took 2.19–2.45 s. The mesh still left most of each proposed G1 volume unobserved. Reducing computation alone cannot fix that optical gap. These optical views are virtual and the accelerated mask has yet to be used in the live worker. The comparison excludes upload and browser transport time.

Run `python scripts/vision-detour-motion-audit.py --compare-mesh --out .morpheus/training/detour/motion-coverage-validated.json` with the kitchen frontend and worker running. Those results keep the raw camera outcome, the body-masked outcome and the separate physics contact preview. The preview cannot authorize live movement.

A held-out initial state (`--seed 91`) reproduced all eight nearby blocks and four old-pose rejections. One empty Go2 check exceeded the deadline and the rest withheld clearance because the views were incomplete. The two live six-step task regressions finished with no position, simulation time, destination, replan or completed-step change across 42 held replies. The full training suite passed 305 Python tests and all 59 JavaScript tests passed. The production build succeeded with its existing bundle-size warning.

### Testing alternative body-mounted viewpoints

The audit now derives hypothetical lens poses from the current MuJoCo pelvis, base, ankle or calf. Each proposed mount contributes one depth image. Its position and orientation follow the named link as the robot moves. In the first set of ten lenses, several Go2 positions fell inside the body envelope and supplied no usable depth. The other lenses still left both robots' sidestep volumes and floor supports incomplete.

The expanded survey mixed farther-out body mounts and the earlier virtual viewpoints. It ranked cameras by additional coverage from pairs of lenses at least 10 cm apart, then recaptured the best ten at the held pose and again after 0.2 simulated seconds of an independent calibration step. The live-style assessment retained the one-second deadline, articulated-body mask, occupied returns and floor support check. Rendering and checking the selected views took 273–300 ms for the empty aisle. Their browser-to-worker transport is outside that measurement.

| Sidestep | Held volume with ten lenses | Moving volume with ten lenses | Held volume seen by any independent pair in the full survey |
| --- | ---: | ---: | ---: |
| G1 left | 1,141 / 2,773 | 1,304 / 3,029 | 1,369 / 2,773 |
| G1 right | 1,144 / 2,823 | 1,264 / 3,028 | 1,419 / 2,823 |
| Go2 left | 496 / 1,524 | 538 / 1,657 | 665 / 1,524 |
| Go2 right | 632 / 1,645 | 664 / 1,772 | 779 / 1,645 |

Even the full survey of 59–76 candidates left 723–1,139 held cells with no optical witness. All four floor support checks remained incomplete. In one G1 moving case the selected views also measured a floor hazard at the left edge of the padded sweep, within the tile from `[1.80, 0.35]` to `[1.85, 0.40]` m. Across the eight near-obstacle scenes, every sidestep remained blocked. The timed checker keeps the robot paused when any requested part of the motion remains unverified.

Run `python scripts/vision-detour-motion-audit.py --body-mounts --choose-mounts 10 --hybrid-mounts`. Baseline, body-only and combined results are in `motion-coverage-validated.json`, `body-mount-coverage.json` and `body-mount-hybrid-coverage.json` under `.morpheus/training/detour/`.

The same ten lenses were tested from a separate starting stance using `--fixed-mounts-from .morpheus/training/detour/body-mount-hybrid-coverage.json`. Offline checks with exact robot meshes recovered some coverage. Across the eight held and moving cases, 784–1,359 swept cells still lacked independent confirmation. Each nearby bottle blocked the step, and each attempt to reuse evidence from a previous pose was rejected. The results are in `body-mount-held-out-fixed-coverage.json`. The kitchen continues to pause when it cannot verify a sidestep.

The 390 px browser regression inserted a bottle into a later leg of a six-step task. G1 and Go2 both held position until the aisle cleared, then finished all six steps. Run `python scripts/vision-future-leg-browser.py --false-floor --width 390`. The traces are in `.morpheus/training/browser/vision/body-mount-detour-live-regression`. All 359 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

### Separating body occupancy from blind space

The motion audit now compares previews of 20, 100, 200 and 500 ms from the same registered camera packet. It measures current collision geometry at each starting pose. A 5 cm cell is counted inside the robot only when all eight corners lie at least 1 mm inside one native primitive or compiled convex collision hull. A cell that merely overlaps a bounding box remains unknown unless a camera confirms it. The offline ray comparison does not certify the camera deadline, braking distance or collision clearance.

The fixed ten lenses were used for both starting seeds, both sidestep directions and the held and moving poses of G1 and Go2. These ranges are across the 16 scenes without the inserted bottle.

| Motion preview | Unverified volume cells | Unverified cells fully inside a collider | Unverified cells outside initial collision bounds | Unverified floor tiles |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 643–1,277 | 7–26 | 279–370 | 13–28 |
| 100 ms | 671–1,286 | 7–26 | 292–398 | 13–28 |
| 200 ms | 703–1,293 | 7–26 | 319–431 | 13–28 |
| 500 ms | 769–1,369 | 7–26 | 378–498 | 13–28 |

In each row, all 16 inserted-bottle scenes blocked the motion. Of the other 16 scenes, 14 withheld clearance and two reported occupied floor tiles on the advancing G1's right side. All eight attempts to reuse a previous pose's packet were rejected. The short preview still requires floor and volume evidence outside the robot, and the live kitchen still pauses for an unverified sidestep.

Run `python scripts/vision-detour-motion-audit.py --seed 91 --body-mounts --choose-mounts 10 --hybrid-mounts --fixed-mounts-from .morpheus/training/detour/body-mount-hybrid-coverage.json --compare-mesh --compare-increments`. The two reports are `collision-interior-seed42.json` and `collision-interior-seed91.json` under `.morpheus/training/detour/`.

In the live browser, G1 and Go2 rejected the previous object and an expired frame when the six-step task switched from the avocado to an imported rubber duck. Both tracked the duck when it moved, replanned once and completed all six steps. In a second six-step run with masked bottle range, all 44 held replies preserved pose, simulated time, destination, replan count and completed steps. Both robots finished after the aisle cleared. The traces are in `.morpheus/training/browser/vision/collision-interior-six-step` and `collision-interior-false-floor`. All 362 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

### Tighter collision bounds for a sidestep

The audit now compares the old per-link boxes with bounds derived from the actual colliders. It projects each position of a sphere, cylinder, box or convex mesh along 26 directions. A cell can be removed only if it is entirely separated from every collider's padded bounds across every interval. The preview keeps the 12 mm sampling allowance, 50 mm clearance margin and original floor tiles. A separate check compares the 20 ms endpoint bounds with the poses MuJoCo actually integrated every 2 ms. An excursion beyond the sampling allowance invalidates the experiment.

Run the motion audit above with `--directional-sweep`. Keep `--fixed-mounts-from` to compare geometry using the same ten camera poses. Omit it to rank lenses against the tighter envelope, then use that report to hold the new selection fixed on a different initial pose.

With the original fixed cameras, the half-second preview retained 21–29% fewer cells and 70–166 fewer unverified cells across 16 poses. The largest observed directional excursion across 4,016 sampled states was 0.75 mm, within the 12 mm sampling allowance. Computing and checking the directional bounds took 7–83 ms per pose on this Mac, separate from camera rendering and processing. Every nearby bottle still blocked the half-second preview.

| Motion preview | Unverified volume cells after tightening | Unverified floor tiles |
| --- | ---: | ---: |
| 20 ms | 587–1,136 | 13–28 |
| 100 ms | 619–1,137 | 13–28 |
| 200 ms | 642–1,174 | 13–28 |
| 500 ms | 687–1,220 | 13–28 |

Ranking the cameras against the tighter sweep improved half-second volume coverage in 4 of 16 poses, reduced it in 8 and tied in 4. Floor coverage improved in none. Every half-second preview with a nearby bottle still blocked. The original fixed lenses remain the reference for the next comparison. Geometry-only reports are `directional-sweep-seed42.json` and `directional-sweep-seed91.json`. Lens comparison reports are `directional-ranked-seed42.json` and `directional-ranked-seed91.json`.

The camera deadline test paused both robots when a policy evaluation ran out of time. Neither robot changed pose, simulated time, destination or replan count on that reply. Both finished after fresh approval. G1 and Go2 also rejected the wrong object and a stale handoff frame, followed the moved rubber duck after one replan and completed the six-step browser task. The traces are in `directional-sweep-policy-deadline` and `directional-sweep-six-step`. All 364 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

### Reviewing the original with other objects in view

G1 and Go2 can offer **Review object** after losing a named floor target while one or two familiar, separate objects remain visible. The main camera checks the bystanders' names, appearance and position against the last verified frame. Each side camera must see a separate surface within 12 cm of every object reported by the main camera. Each surface must correspond to a single object. After the user confirms the original, two fresh views must agree with the approval and the usual path checks still apply.

On a 390 px browser viewport, the avocado disappeared and returned alongside a water bottle and lantern. Both robots offered review with all three visible. Across 56 replies before approval, their positions, simulated clocks, destinations and replan counts stayed fixed. After approval and a move to the 1.80 m marker, each robot replanned once and finished. Final stand-off errors were 4.28 cm for G1 and 8.86 cm for Go2.

Replacing the lantern with a second avocado kept the detection count at three. Both robots paused, including after the lantern was put back. Each required the original to be shown alone before offering review. Across 83 replies before approval, neither run changed position, simulated time, destination or replan count. Both finished after approval. Run `python scripts/vision-clutter-review.py` and add `--substitute` to reproduce the lookalike case.

Adding `--delay-approval` delayed the second confirmation frame by 1.15 seconds. Both robots discarded the first approval and asked for another review before moving. Across 64 replies before the successful approval, position, simulated time, destination and replan count stayed fixed. The eight crossing regressions and the two instantaneous avocado and bottle position swap regressions also passed. The browser traces are in `.morpheus/training/browser/vision/` under `clutter-reviewed`, `clutter-lookalike`, `clutter-stale-approval`, `clutter-crossing-regression` and `clutter-swap-regression`.

Both robots also completed the six-step, two-target prompt after rejecting the wrong object at the handoff. Each paused, replanned once after the bottle moved, and verified all six steps. Run `python scripts/vision-task-browser.py --two-targets --width 390`. The traces are in `clutter-six-steps`. The kitchen, training and SO-101 suite passed 311 Python tests with MuJoCo 4.1.0, including generated association and depth-registration checks. The project environment passed 34 more Python tests. All 59 JavaScript tests passed and the production build succeeded with the existing bundle-size warning.

If you cannot tell two objects apart, leave the robot paused.

### Recovering while another object moves

The camera can keep following a named bystander while the target is hidden. It needs one separate surface for each object in both side views, a position change of at most 12 cm between accepted observations, and appearance agreement with the bystander seen before the loss. The robot stays still during the loss. The bystanders must stay clear of the target's last registered position and of the returned target. If a moving bystander jumps between samples, disappears or crosses a camera outage, moving-context review expires. The original stationary scene can still support review if it returns.

To try the moving target case, start tracking the avocado with a bottle and lantern off to the sides. Hide the avocado, move the lantern along its side of the aisle in small steps, then move the hidden avocado to 1.80 m and show it again. Compare the images in **Review object**, then confirm the original when you recognize it. Both robots held the original destination through review and replanned once after approval. Run `python scripts/vision-clutter-review.py --bystander-motion gradual --move-hidden-target`.

Before the change, the 30 cm lantern move required isolating the avocado on both robots. Both now offered review after the incremental move with either one or two bystanders. An instantaneous 30 cm move, an expired camera frame during the move and a second avocado all required isolation before review. An expired second frame after approval required another review. Across 549 replies before successful approval in 14 browser runs, pose, simulated time, destination and replan count stayed fixed. All runs ended at the new target stop after one replan. The traces are in `.morpheus/training/browser/vision/moving-bystander-final-*`.

The two example-based regressions used an imported Khronos rubber duck. Both passed a long visual loss with a recolored copy in view, target rotation, lighting changes, an identical copy and an obstacle blocking the path. The robot still required isolation to review the duck. The traces are in `moving-bystander-import-regression` under the browser results directory.

Both robots also completed a numbered six-step prompt that switched from the avocado to the imported rubber duck. They rejected the avocado and a delayed frame at the handoff, then paused on command, saw the duck move, replanned once on resume and verified all six steps. The traces are in `moving-bystander-six-step`.

The MuJoCo 4.1.0 environment passed 312 Python tests, including a generated test for observation gaps, position jumps, appearance drift and the loss of a bystander after the target returns. The project environment passed 34 more Python tests. All 59 JavaScript tests passed and the production build finished with the existing bundle-size warning.

### Recovering an object taught by camera

Import a local object and select it with **Choose in camera**. Morpheus can offer review after losing sight of that object while distinct, familiar bystanders stay visible. Each bystander must match one earlier appearance using image features, color and registered depth. Two objects that could match the same earlier appearance cannot support a review in clutter. A strong shape match also invalidates clutter review, even if the color is different. Registered depth can help resolve borderline shape matches. Once you confirm the original, two fresh observations still have to pass the existing path checks.

Run `python scripts/vision-clutter-review.py --example /path/to/Duck.glb --bystander-motion gradual --move-hidden-target`. The browser chooses the imported object from the preview with an empty name field, then moves the lantern in view while the duck is hidden. G1 and Go2 held their previous destination, offered review with all three objects visible and replanned once after confirmation.

Adding `--example-challenge recolored` replaced the bottle with a green duck. The number of visible objects and the generic bystander labels remained the same. The copy's shape scores were 0.904 and 0.913, so the robots still required isolation before review. Adding `--example-challenge twin` produced two target matches and the same hold. The `--delay-approval` and `--bystander-motion interrupted` cases also required isolation after an expired frame invalidated the moving bystander observations. Both robots finished every trial after a fresh review. Across 393 pre-approval replies in ten trials, position, simulated time, destination and replan count stayed fixed. The browser traces are in `example-clutter-{moving,approval,outage,recolored,twin}` under `.morpheus/training/browser/vision/`.

Before adding the depth comparison, the toy car exposed a false pause in G1's camera. The lantern's appearance score was 0.789–0.795 in the opening tracked frames against the 0.78 shape guard. The bottle also exceeded the guard for some frames during the loss. Both cases held the original destination. The lantern case finished after the lantern was removed and the car was confirmed. The traces are `example-clutter-car`, `example-clutter-car-bottle-registered` and `example-clutter-car-conservative`. The two named-object controls and two long occlusion and rotation regressions passed under that worker.

The MuJoCo 4.1.0 suite passed 313 Python tests, including generated checks for one-to-one appearance matching, duplicate bystanders, recoloring and interrupted observations. The project environment passed another 34 Python tests. All 59 JavaScript tests passed, and the production build finished with the existing bundle-size warning.

### Using depth to distinguish borderline shapes

The three cameras measured almost the same maximum heights for the car, lantern and bottle. Their horizontal depth silhouettes supplied more separation. The comparison uses the visible surface from each registered eye, computes the two principal horizontal axes and measures the product of their 5th-to-95th percentile spans. In the G1 calibration, the car occupied at least 0.0110 m² by this measure. The largest bottle and lantern observations were 0.0072 m² and 0.0039 m². The original duck and recolored copy had overlapping or nearly identical footprints.

For a borderline image match, the largest bystander measurement must be at least 25% and 0.003 m² smaller than the smallest verified target measurement. The comparison requires separate bounded surfaces in all three views. It supplies evidence for review only. A bystander with a shape score of 0.85 or more still requires isolation. On 330 replays of captured observations, the footprint computation alone took 0.20 ms at the median and 0.40 ms at the 95th percentile. The local baseline camera packets and measured footprints are in `depth-shape-baseline-*` and `depth-shape-footprints.json` under the browser traces directory.

G1 and Go2 both offered review with a moving lantern and with a moving bottle. Both also recovered a car that moved while hidden, with both bystanders left visible. The recolored and identical duck copies, an expired frame and a copied side-depth frame each required isolation before review. All 16 live browser runs finished after confirmation and a single replan. Across the 647 replies before confirmation, position, simulated time, destination and replan count stayed fixed. The result folders are `depth-shape-{car-lantern,car-bottle,hidden-move,recolored,identical,stale,duplicate-side,named}`.

The MuJoCo 4.1.0 suite passed 315 Python tests, including generated rotation, registration and approval checks for the depth comparison. The project environment passed another 34 Python tests. All 59 JavaScript tests passed and the production build finished with the existing bundle-size warning.

### Withholding approval when a depth silhouette is incomplete

In two baseline browser runs, one side depth view lost a strip of the lantern during G1's second confirmation frame for the toy car. Replacing 19 returns with missing range let G1 advance 0.08 simulated seconds. Replacing 22 returns with valid depth to the floor let it advance 0.10 seconds. The RGB image and other depth views were current in both runs. The before-change traces are `partial-depth-baseline` and `partial-depth-floor-baseline`.

An incomplete silhouette now invalidates the clutter evidence for review. The worker checks for out-of-range depth touching the visible surface and projects its samples into each of the other views. A nearer return on the same object can account for self-occlusion. When another return is over 35 mm away from the projected position, a mismatch at more than two samples or 2% of the samples, whichever is larger, invalidates the view. The added check accepted all 180 clean silhouettes in the stored camera replays. On this Mac it took 0.62 ms at the median and 1.23 ms at the 95th percentile per replayed frame. A surface hidden from every view still needs a fresh observation.

Use `python scripts/vision-clutter-review.py --one-bystander --clip-approval 0` or choose side `1` for the other view. Add `--clip-fill floor` to simulate valid background range through the strip, using floor depth where available. Adding `--example /path/to/ToyCar.glb` tests an imported object selected from the camera preview. For the toy car, both robots withheld motion in all eight combinations of robot, side, and fault type. Fresh depth offered a new review, and confirmation then let each robot replan and finish.

Before extending the same check to named targets, a floor-return strip beside the avocado let G1 advance 0.08 seconds and Go2 advance 0.06 seconds. The named baseline is in `partial-depth-named-baseline`. The current RGB-D tracker withholds the same approvals as it does for the camera-taught car.

All 20 browser trials passed, including 14 injected approval faults, clean movement and lookalike controls, and six-step tasks switching from the avocado to a camera view of the imported duck. Across 636 pre-approval replies in the recovery tests, position, simulation time, destination and replan count stayed fixed. Every recovery run finished after a fresh confirmation and one replan. The traces are in `partial-depth-{missing-0,missing-1,floor-0,floor-1,clean-recovery,lookalike,named-floor,named-missing,final-example-floor,six-steps}`.

The MuJoCo 4.1.0 environment passed 317 Python tests, including generated edge-dropout and valid range replacement checks. The project environment passed another 34 Python tests. All 59 JavaScript tests passed and the production build finished with the existing bundle-size warning.

### Rejecting a farther return during object review

One side camera reported a visible bystander 8 cm farther away during the second confirmation frame, while the other depth views and RGB still showed it in place. Before the fix, Go2 advanced 0.08 simulated seconds and adopted the new destination in three trials. The cases used each side view in turn with a camera-taught toy car and the left view with a named avocado. G1 held in these baseline trials. The traces are in `behind-silhouette-baseline`, `behind-silhouette-baseline-right` and `behind-silhouette-baseline-named`.

The worker now compares the depth of neighboring pixels assigned to the object with the surface projected from the other camera. A valid return can explain self-occlusion when it is in front of the projected point or within the existing 35 mm agreement tolerance. A farther return cannot explain the missing nearer surface just because it is assigned to the same object. The check accepted all 180 clean silhouettes in archived camera frames and took 0.77 ms at the median and 1.58 ms at the 95th percentile per replayed frame.

The left and right corruption trials with the imported car and the avocado all withheld motion. Every injected reply kept pose, simulated time, destination and replan count fixed. Both robots finished after a fresh review in the four avocado trials. The default worker also repeated the Go2 avocado test, and both robots recovered and finished the same fault scenario with a camera-taught rubber duck. Use `python scripts/vision-clutter-review.py --one-bystander --clip-approval 0 --clip-fill farther` to reproduce it. The traces are in `behind-silhouette-car-fault-{0,1}`, `behind-silhouette-named-{0,1}`, `behind-silhouette-default-worker` and `behind-silhouette-duck-fault`.

The default worker also passed six browser regressions covering a moving bystander during loss, a recolored copy and a six-step task switching to the imported duck. Both robots rejected the wrong object and the expired frame during that task, replanned once and completed all six steps. The traces are in `behind-silhouette-default-{clean,lookalike,six-step}`. All 364 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

Some imported car examples taught from a single view still lost their appearance match during the approach. G1 lost one earlier with the previous worker and near the final stop with the current worker. Go2 lost a different car during a later move, before committing the replan. The robots paused in each case. See `behind-silhouette-clean-old-worker`, `behind-silhouette-fixed-0` and `behind-silhouette-car-recovery`.

### Teaching the same object at two distances

The second capture must show one candidate at a different position along the same aisle line with the original position empty. The worker checks the candidate's appearance and its registered silhouette in the three depth views. The robot stays at the first pose through the lesson. A user confirms the second view, then live motion still requires two fresh observations at the restored starting position. The saved examples use the same recognition thresholds for the run.

The two cars that previously lost their match were taught at the 1.00 m and 0.35 m aisle markers, with a lamp post still visible nearby. G1 and Go2 each recovered the selected object after loss, replanned once and finished using the two distances. A second view rotated 180° also worked for G1's car. Go2 still lost its car with the angle pair. In the rubber duck control, both robots withheld review with a recolored copy in view and finished after the original was isolated and confirmed. See `car-two-distance-{g1,go2}`, `car-two-angle-{g1,go2}-final` and `duck-two-distance-lookalike` under the browser evidence directory.

With `--delay-teaching`, the initial second-view frame was delayed by 1.15 seconds. All four trials discarded it and kept pose, simulated time, destination and replan count fixed through the retake. G1 finished after the fresh 0.35 m view. Go2 paused on a later loss in one repeat at 0.35 m and completed the run after retesting with a 0.45 m view and with a 1.80 m view. These results show that the taught distance can affect recovery. The traces are in `car-two-distance-late-g1`, `car-two-distance-late-go2`, `car-two-distance-late-go2-45` and `car-two-distance-late-go2-far`.

Both robots repeated the two-angle avocado test and completed the six-step handoff to the imported rubber duck on the default worker. The handoff rejected a wrong object and an expired frame before replanning once. The traces are in `distance-angle-regression` and `distance-six-step-regression`. All 365 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

### Checking a changed appearance during the same run

If a camera-taught object looks different during the approach, leave the original by itself near its last tracked position. **Review object** can offer a new view when it agrees with the original teaching, the last tracked image and the registered silhouettes from all three depth views. Compare the highlighted object with the last tracked view and choose **Confirm original** if you recognize it.

The new image supplements the original examples after two fresh corroborated observations and the normal route checks. A stale frame, ambiguous view or failed clearance check discards the pending image. The run preserves its robot pose, simulated clock, destination and replan history through review. It can keep one such recovery view in addition to its original teaching. The worker needs the isolated object within 12 cm of its last verified position to offer this recovery.

G1 and Go2 both finished an imported toy-car run after the car moved, disappeared and returned under changed lighting and orientation. Both rejected a delayed second confirmation. Across 27 held replies during the reviews, the robots kept the same pose, clock, stop and replan count. G1 needed another review after seeing the car from closer up. Both finished with one replan. A different Go2 car continued to offer ordinary review or stayed paused in the tested lighting variants. The browser traces are in `review-default-marginal-g1`, `review-imported-marginal-go2` and `review-repeat-marginal-go2`.

Both robots also completed the six-step browser handoff after rejecting an expired frame and the wrong object. The recolored-copy, identical-twin and path-obstruction tests passed on the default worker. The traces are in `review-default-six-step` and `review-default-lookalikes`. All 368 Python tests and 59 JavaScript tests passed. The production build succeeded with the existing bundle-size warning.

### Expiring a camera frame before the next step

In the browser baseline, a camera frame was on time when it reached the worker and expired during the floor check. G1 advanced 0.06 simulated seconds and Go2 advanced 0.04 seconds. Each adopted the new destination. The traces are in `worker-deadline-baseline`.

The original one-second ticket deadline now follows the frame through inspection and both directions of travel. Forward floor evidence and the destination are staged while the frame is being checked. Each MuJoCo control tick checks the deadline again after evaluating the policy. If the deadline runs out before the first world step, the trial keeps the existing destination, clearance evidence and simulator telemetry sequence. A previously authorized 20 ms simulator tick can finish, and further ticks require a current frame. After a stale forward frame, the operator reviews the original again. A stale rear frame requires two fresh rear observations.

The isolated browser worker delayed forward floor inspection, forward policy evaluation and the second rear clearance check by 1.05 seconds. Both robots held pose, simulated time, destination, replan count and completed steps on all six affected replies. They finished after fresh approval or fresh rear views. The native tests also expired a policy after one or three authorized ticks and checked that only those ticks consumed simulator time and telemetry. Reproduce with `python scripts/vision-deadline-browser.py --fault floor`, `--fault policy` or `--fault rear`. Results are in `worker-deadline-verified-{floor,policy,rear}` under the browser traces.

Both robots also passed the partial-depth approval regression and the six-step task switching from the avocado to an imported rubber duck on the regular kitchen worker. The traces are in `worker-deadline-partial-regression` and `worker-deadline-six-step`.

The MuJoCo 4.1.0 environment passed 323 Python tests, including floor rollback, rear confirmation expiry, and delayed policy ticks. The project environment passed another 34 Python tests. All 59 JavaScript tests passed and the production build finished with the existing bundle-size warning.

## Next engineering checks

1. Repeat the stationary inspection across frame rates with a moving target, a physical depth obstruction and a reflective floor. Measure how much of the remaining floor and volume can be confirmed from additional registered depth gathered before a detour. Recheck each observation against motion, occlusion and scene edits. Test tighter bounds across more steps and perturbations, including a braking envelope. Bind any live movement to the current swept volume, braking envelope, floor support, room and pose. Test a side that becomes blocked during a maneuver, an oncoming object, and a future obstacle absent from all three range views on first appearance. Expand language evaluation to conditional, repeated and ambiguous requests.
2. Measure fourth-view coverage outside the sampled kitchen positions and compare fixed and coverage-selected mounts under registration error, moving bystanders and replays from earlier poses. Check whether the two shifted ordinary camera groups still agree under realistic pose and depth calibration errors. Evaluate unseen layouts, reflections, depth drift, changing shadows and more imported teaching examples.
3. Test acquisition timestamps and independently sourced depth when every image shows an outdated room. Combine false returns with pose uncertainty and unannounced changes. Check whether a proposed standing position is still reachable after new evidence arrives.
4. Validate held-out rooms and full robot trajectories. Test contact surfaces, mass, friction and joints independently before using generated geometry for manipulation. Measure braking and recovery before any hardware work.
