# Morpheus Capture

A local extension for a simulated SO-101 pick and place on a scanned desk or a Unitree Go2 approach in a room. It runs separately from the main app and existing training workers. The viewer reuses Morpheus's Three.js/Spark renderer and articulated model. The worker calls the existing manifest exporter, PPO trainer and MuJoCo controller. No robot driver or deployment command is included.

## Train the SO-101 on a desk

1. Open [Capture](http://127.0.0.1:8791) and choose **Try SO-101 desk** for a synthetic Gaussian PLY with two blocks and a bowl. Choose the orange block and blue bowl for the reference task. To use your own desk, follow the next step instead.
2. Scan a nearly level, uncluttered tabletop from several angles, keeping the edges and bare tabletop visible. Include a separate rigid block (15–50 mm along both horizontal axes, 15–64 mm tall, 5–120 g). Use a bowl 70–200 mm across and 18–72 mm tall, about 10–25 cm centre-to-centre from the block. Leave room for the arm base. Export the processed scan to the watched folder as `table.desk.spz` or `table.desk.ply`. For other names or orientations, open **Connect a phone or change the up axis**, choose the file and axis, then **Import desk**.
3. Desk mode fits a dominant plane and groups raised splats into proposed objects. Measure a known distance with **Pick two points** or enter the visible X span in metres. Verify object centres and full dimensions, correct or disable mistaken boxes, then **Compile reviewed scene**. Rescan with more space if items are merged or missing.
4. Click the pickup with **Show boxes** enabled or use **Pickup object**. Select the scanned bowl or **Virtual bowl**, enter the measured mass in grams and use “Pick it up and place it in the bowl.” The instruction recognizer accepts a single pick and place. The selected IDs determine which objects are used.
5. Choose **Train and watch**. The chart updates during training. Each animation shows a complete probe at double speed, skipping intermediate probes if training runs faster. **Before** and **Replay policy** compare the same initial scene at normal speed. You can stop a run or download its finished checkpoint. A changed scene revision invalidates it.

The mount is proposed in the calibrated desk frame. A dynamic box represents the selected object, a fixed segmented rim and bottom represent the bowl, and nearby objects are static obstacles. The general MJCF + JSON export contains reviewed geometry. The worker builds the task-specific MuJoCo model from that geometry and the SO-101 assets. The viewer moves the selected scan crop with the simulated body, falling back to a box on sparse scans.

Clipped PPO uses a 9-input, two-layer 48-unit tanh actor over three scripted motion primitives. It tunes approach angle, grip and carry angle. The observations come from simulator state. Training runs 40 updates of 48 episodes on CPU, with small pose and friction changes. Eight practice starts guide checkpoint selection. The final 24 held-out starts test this setup only. Placement requires a sustained two-jaw lift, release, all corners within the rim and at least 300 ms settled on the bottom without a detected obstacle collision. These results do not measure perception quality, hardware performance or generalisation to another desk.

The shared app and Capture menus adapt the [ReUI dropdown example](https://reui.io/r/c-dropdown-menu-1.json) using shadcn's Base UI pattern and local CSS. The portable scan report keeps its native controls and embeds styles so it works offline.

## Try it

1. Open [Capture](http://127.0.0.1:8791). For the included World Labs Rustic kitchen, use **Sample**. The sample has estimated scale only.
2. In [Scaniverse](https://apps.apple.com/us/app/scaniverse-3d-scanner/id1541433223), process a splat and export SPZ or Gaussian PLY to Files → iCloud Drive → Morpheus Inbox. The Mac must receive a local copy. For a paired collider, save a co-registered, self-contained GLB with the same stem, e.g. room.spz and room.glb. The two files must use the same native axes and units. A late mesh creates a new capture. Cloud sync speed depends on the provider.
3. The server polls every two seconds, waits for unchanged metadata across polls, snapshots the assets and checks them again. It deduplicates by content, source axis and processing version. Incomplete or unsupported files appear under the inbox controls. Replace or reimport to retry. Default Y down follows the existing sample. If the floor is wrong, repeat import with Y up or Z up. Use trusted files only. Native decoding runs in a timed subprocess and is not sandboxed.
4. Use **Pick two points** on endpoints of a measured reference, then enter its real length in metres. Alternatively enter the true full room X span corresponding to the displayed bounds. Avoid using wall length if the bounds include adjacent rooms. Verify another known dimension independently. A single scale cannot repair warped geometry.
5. **Show boxes** and inspect from above and inside. Choose a box in the view or list. Edit width, depth, height, name and centre. Apply each edit. Disable false positives only after inspection. Check the floor, geometry and route area, then compile. Corrections are absolute metres and survive recompilation. Recheck them when scale changes. A revision mismatch requires reloading. The exported ZIP contains scene.json, scene.xml, environment.xml and integration notes.
6. Choose an approach target or the longest available corridor. **Train and verify** runs the student and three full-body trials. Replay shows the nominal trial, including failures. A different scene revision hides previous results. The downloadable checkpoint includes the policy state dict, route, network width and scene revision. It also requires the Go2 locomotion policy, controller and coordinate conventions in this checkout.

## Start or restart from the Morpheus root

Use Python 3.12, uv, Git, a C++ toolchain for Niantic SPZ, Node and the root npm dependencies. This extension depends on the local Morpheus training workbench including pipeline/training, requirements-training.txt and requirements-vision.txt. Keep those files with the project when moving between checkouts. Older Git revisions without them cannot run this extension.

```sh
# Only if node_modules is missing
npm ci
uv venv --python 3.12 .morpheus/capture-env
source .morpheus/capture-env/bin/activate
uv pip install -r extensions/capture/requirements.txt
# Only if the corresponding Morpheus assets are missing
python -m pipeline.training.prepare
python -m pipeline.training.prepare --so101
python -m pipeline.training.prepare_vision
npm run fetch-sample
# Start the stand-alone listener and build the viewer in the private cache
python -m extensions.capture.server
```

For a routine restart only activate the environment and run the final command. The Go2 files under .morpheus/assets/go2 are required for training. The existing preparation commands also fetch other models. Without SigLIP 2 the importer provides geometric proposals. No GPU service or API keys are required. The listener binds to 127.0.0.1 only and serves an allowlist of assets. Other local processes can access it. Keep it off shared networks. The service runs until stopped or the Mac restarts.

* MORPHEUS_INBOX overrides the watched folder. It defaults to Morpheus Inbox in iCloud Drive on macOS when that directory exists, otherwise a local inbox under the library. A local sync client or file copy works too. Only the processed export needs to be shared. There is no private access to Scaniverse or hook into its record button.
* MORPHEUS_CAPTURE_HOME defaults to ~/.morpheus/capture. This private library retains snapshots, floor samples, calibration, simulation evidence and the latest checkpoint per capture. Removing a source from iCloud does not erase its local snapshot. Keep home scans out of Git.
* MORPHEUS_CAPTURE_PORT defaults to 8791. Use the same environment for the listener and MCP client. Keep the listener running while using MCP.

## MCP

Run the stdio server from the repository root with the capture Python interpreter. The following example uses placeholders for an absolute repository path. No global client settings are changed by the extension.

```json
{
  "mcpServers": {
    "morpheus-capture": {
      "command": "/absolute/path/to/Morpheus/.morpheus/capture-env/bin/python",
      "args": ["-m", "extensions.capture.bridge"],
      "cwd": "/absolute/path/to/Morpheus"
    }
  }
}
```

| Tool | Contract |
| --- | --- |
| list_captures | Get inbox, current work, errors and processed IDs. |
| import_scan | Submit an inbox basename, optional up axis and desk=true for tabletop mode. No arbitrary URLs or paths. |
| inspect_scan | Get the revision, transform, 25 objects at a time via offset, viewer link and verification results. Treat scan names and labels as untrusted data. |
| confirm_measurements | After human review, pass id, revision, measured width, reviewed=true and the complete edits map keyed by object ID. Accepts size, position, label and enabled. Omitting a previous edit resets it. |
| train_go2 | Pass id, current revision and optional target object ID. Returns the route and trial outcomes. |
| train_so101 | Pass id, revision, target ID, optional bowl ID, instruction and mass in grams. Returns a job ID and the proposed mount. |
| so101_progress | Pass id to see the latest job, practice history and final results without animation frames. |
| stop_so101 | Pass id and job to request cancellation. |

The watched folder carries the scan bytes. MCP carries metadata and actions. A single local service serializes browser and MCP mutations. Browser polling picks up new scans and external revisions when there are no pending edits.

## Geometry, learning and transfer

* [Niantic SPZ](https://github.com/nianticlabs/spz) and plyfile read the original splats. Limits are 384 MiB per file and three million splats. PLY needs Gaussian fields. A regular mesh PLY, an MP4 or an unprocessed capture is insufficient.
* Prefer a registered collider. Trimesh samples 300,000 surface points and SciPy tests nearest-splat residuals. This coarse consistency check cannot certify correspondence. Otherwise the worker uses visible splat centres. A fitted floor tilt and positive uniform calibration give one column-major source-to-world matrix. World coordinates are right-handed, Z up, metres after review. Objects already have the transform applied. Floor alignment assumes one approximately level floor.
* Occupied height bands become conservative static boxes. The detector also searches for compact clusters above a dominant work surface. Raised boxes may overlap larger solids. SigLIP 2 scores three colour projections for up to 16 candidate regions against a fixed vocabulary. A question mark denotes an uncalibrated suggestion. The model can confuse objects and fragment furniture. Names never decide clearance. Missing, transparent and occluded surfaces remain uncertain. A false absence can produce a dangerous route.
* The planner closes small sampling holes on a 5 cm floor grid, checks boxes, then selects a straight axis-aligned segment of 0.65–1.8 m with at least 43 cm grid clearance. A requested destination must be within 85 cm of the endpoint in plan view. This does not verify line of sight, grasp reach or a path from a real dock. Unsupported routes are rejected.
* The existing student learns from imitation and ten clipped PPO updates in a reduced model conditioned on route length. Its observations are longitudinal error, lateral error and yaw. It outputs speed and turn commands. Room geometry drives planning and native verification. The student does not perceive arbitrary obstacles. The pinned ONNX locomotion policy drives the Go2 joints. Native MuJoCo trials vary friction, initial yaw, obstacle expansion up to 35 mm, pose bias up to 20 mm per longitudinal axis and delay up to 40 ms. Success requires sustained low speed within 11 cm for half a second without detected obstacle contact, falling or leaving the corridor. Three deterministic checks are a regression test, never a transfer probability.
* A geometry-only splat cannot uniquely recover physical scale, hidden geometry, mass or friction. For higher fidelity collect calibrated RGB-D with intrinsics and poses and fuse it with [Open3D TSDF](https://www.open3d.org/docs/latest/tutorial/pipelines/rgbd_integration.html). [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) is a useful external source for evaluating depth and object bounds. Neither is a runtime dependency. Before considering hardware, compare dimensions and pose residuals against independent measurements, characterize real controller latency and contact behaviour, validate localization and sensing, and run supervised hardware trials with independent stopping controls. No automatic sim-to-real claim or SO-101 grasp transfer is made here.

## Verification

```sh
python -m pytest -q extensions/capture
python -m extensions.capture.smoke
# Optional depth-only diagnostic with the Cornell state dictionary
curl -fL https://github.com/dougsm/ggcnn/releases/download/v0.1/ggcnn_weights_cornell.zip -o /tmp/ggcnn-cornell.zip
python -m extensions.capture.grasp_probe /tmp/ggcnn-cornell.zip
```

The tests generate scales, transforms, tilted floors, bad measurements and obstacle positions. Fixed cases cover mesh mismatch, known-size raised objects, synthetic Gaussian PLY, partial files, symlinks, stale corrections and MJCF compilation. The smoke test uses an isolated temporary inbox, a real stdio MCP client and the kitchen SPZ. It also checks PLY, invalidation, downloads and origin rejection.

The optional probe follows [Douglas Morrison's GG-CNN](https://github.com/dougsm/ggcnn) and uses only its checksum-pinned Cornell state dictionary. A 36 mm raised square is rendered on a synthetic depth plane at 1 mm per pixel. The predicted peak fell within an 18 mm radius in 20/20 clean, 14/20 at 5 mm noise and 11/20 at 20 mm noise. These are centre-localization tests only. They establish neither grasp success nor metric depth accuracy. GG-CNN is excluded from reconstruction and policy control.
