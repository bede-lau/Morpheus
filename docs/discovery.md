## Try a standard object

These G1 tasks run locally in simulation. They do not require an API key. From the repository root with Python 3.12, uv, curl and Node 24 installed, run

```sh
uv venv --python 3.12 .venv-training
uv pip install --python .venv-training/bin/python -r requirements-vision.txt sentencepiece==0.2.1 scipy==1.18.1
npm ci
npm run fetch-sample
.venv-training/bin/python -m pipeline.room_mesh
.venv-training/bin/python -m pipeline.training.prepare
.venv-training/bin/python pipeline/training/prepare_vision.py
.venv-training/bin/python -m pipeline.training.server
```

In a second terminal, run `npm run dev -- --port 5197 --strictPort` and open [Discover skills](http://127.0.0.1:5197/?view=discover&room=kitchen). Under **Start with a standard object**, choose a cup, sponge, water bottle, bottle or tape roll. Select **Preview robot’s view**, check the objects, then select **Discover**.

Each example uses the vision policy on the tabletop at seed 0. The cup, sponge and water bottle share one arrangement. The other arrangement contains the cup, bottle and tape roll. Keeping the bottles separate makes the request unambiguous. The camera must still recognize the object and the simulator must verify the lift from the initial position and three new starts. Other objects remain available for experiments.

### Local GLBs for mixed kitchen props

Put trusted self-contained rigid GLB files in the service install's
`.morpheus/assets/props/`, or set `MORPHEUS_LOCAL_PROPS` for the service to a
dedicated local directory. No directory or file paths can be supplied through
the API. A file named `PaperCup.glb` is listed as **paper cup** with ID
`local-paper-cup`; use the label in the task. Use names formed from English
nouns/adjectives, letters, spaces, underscores or hyphens. Colliding normalized
names and symlinks are not listed.

In Discover skills → Kitchen → **Choose the objects myself**, add rows, choose the
local prop, and preview before discovery. Scenes accept up to 24 distinct IDs
and are checked against available reachable counter space, object clearance,
and the renderer's 160,000-triangle scene budget. Preview checks those limits but does not
guarantee every object will be visible or reachable by the learned grasp.

GLBs must use glTF 2.0 triangle meshes with an embedded binary buffer and
embedded PNG/JPEG base-color textures. The service rejects non-rigid animation,
external resources, non-finite geometry and degenerate meshes. Per asset, the
limits are 8 MiB including a 512 KiB JSON chunk, 32,000 vertices, 32,000
triangles, eight texture entries and eight embedded images. Images must have
one frame and be at most 1024×1024. Only images used as base colors by rendered
primitives are decoded; unused images still count against the limits.
The simulator scales the mesh to a grasp-sized range and uses a density-based
convex collision hull. The CPU RGB-D renderer samples texture colors per
triangle; browser replay uses a baked copy with no external resources. Keep the
original GLB unchanged for archived 3D replay; a different revision is not
substituted. Stored first-person recordings do not need the GLB.

From the install root, in the same environment as the service:

```sh
python scripts/qualify-semantic-lift.py --list-props
python scripts/qualify-semantic-lift.py --props local-paper-cup fish sponge \
  --seeds 41 --preview "$HOME/kitchen-preview"
python scripts/qualify-semantic-lift.py --props local-paper-cup fish sponge \
  --query "Pick up the paper cup" --seeds 41 --held-starts 3 \
  --skill-library "$HOME/kitchen-local-skills.json"
```

Repeat the qualification command to replay a saved skill. A new entry is only
written after all three physical revalidations pass. Existing built-in
archives and the `--held-out-categories` flag are unchanged.
# Supported G1 skill discovery

## Camera-only discovery jobs

New HTTP discovery jobs use the G1 head camera. POST `{room, task, seed?, variation?, observation?: "camera"}`;
`"state"` is rejected. Older job snapshots remain readable. Old skills are not reused by camera jobs, which keep
separate `camera-skills.json` and `camera-manipulation-skills.json` libraries with schema-8 camera provenance
and the `incremental-v1` policy marker. Camera2 programs lack this marker and are not reused. Python
discovery and skill lookup also default to camera; explicit `observation="state"` is for offline regression
and historical qualification. Evaluating or replaying a saved camera skill uses camera input automatically.

`job.observation.camera` gives 160×120 calibration, a 70° vertical field of view, the rigid `pelvis` head mount,
the 4×4 row-major optical-to-mount transform, 0.1–4 m optical-axis depth, and a 20 Hz sampling rate.
`job.camera.frames` describes sampled policy inputs, including `k`, `t`, `phase`, `blind`, and pixel-derived estimates.
Fetch `/api/training/discovery/{id}/camera/{k}?channel=rgb` (RGB PNG) or `?channel=depth`
(16-bit millimeter PNG, zero invalid). Stored camera images are bounded to 48 pairs and 3 MB per run; existing
third-person replay remains separate. A blind stop sets `progress.stage` to `blind`.

Python tests can pass `frame_hook` to camera discovery and to `evaluate` or `replay`. The callable receives
`frame.rgb`, `frame.depth`, `frame.t`, `frame.step`, and `frame.phase`; it returns a replacement frame of the
same shape and dtype or `None` to black out the image. `vision_hooks` provides `blackout(after_s=...)`,
`shift(dx_px, dy_px)`, and `occlude(rect)`. The hook changes policy pixels and published camera images,
not physical verification. Target estimates use visible RGB-D pixels in the calibrated work volume; a tracked
target can coast for at most six missing frames. Rendering uses CPU depth-tested primitives and does not
need a GL context. When available, the registered kitchen backdrop depth-tests against the room shell;
active physics geometry and the calibrated work volume are protected from scan occlusion. Perception
does not receive its layer or mask. Camera discovery grows candidate programs one primitive at a time from
visible affordances and ranks physically tested prefixes on scalar feedback. Stored actions resolve against
fresh pixels and prior issued commands, not hand encoders. Camera replay can search again after a failed
frozen program; loss of a required track stops that rollout. The combined camera path remains experimental.
For pushes, precise destinations take priority over redundant relational moves, and region goals prefer
the nearest interior point with clearance from the estimated object extent. Directional relations favor
the side that can be pushed away from the camera. Static scan projection is cached at roughly 1 mm
position and 0.0001 direction-component resolution; synthetic geometry uses the full camera pose.
Candidate paths still have to
pass the same fixture, excluded-region, contact and settling checks.

Reproduce camera manipulation qualification with
`python scripts/qualify-kitchen-manipulation.py --json camera-qualification.json`.
This runs five prompts, seeds 0–4, six physics perturbations plus baseline, and 12 independent scene/object
seed pairs for each of standalone and combined lifting. Use `--baseline-only` for a shorter matrix or
`--observation state --blind 0` for the historical offline qualification.

## Language-selected tabletop lifts (experimental)

In Kitchen, try `Pick up the cup` or `Pick up the water bottle`. The scene seed chooses the same scene
regardless of the description. Foreground depth components above the observed
counter supply padded RGB crops for local SigLIP2. The model combines four
prompt templates and contrast against generic descriptions. It also scores
everyday object alternatives and reduces confidence when the query trails
the best alternative. A small rank deficit is tolerated for overlapping
object names; substantially stronger alternatives incur an additional
penalty. It combines three context crops with a view
whose background is masked to neutral using the same depth component.
The absolute confidence and proposal-to-proposal odds thresholds use RGB
and grayscale development scenes at seeds 0–5 in the default layout. Six
other object categories are reserved for the recognition tests.
OWLv2 independently detects and ranks the depth proposals from padded RGB
crops. If the wide crop does not confirm a match, OWLv2 also scores the
tighter depth crop and ranks proposals by their strongest view. Both models
must agree and each must provide confidence and separation evidence. Strong
evidence from either model can confirm a lower-confidence but independently
ranked proposal from the other; neither model can accept a proposal alone.
If SigLIP2 meets its absolute floor and the log-odds lead is at least 7
(about 1,097× in odds), a strict OWLv2 first place above its support floor
can confirm a near-tie. A competing OWLv2 proposal with strong separation
blocks this fallback. The relative gate was checked on development views
from both layouts, not the held-out recognition categories.
Recognition reports selected, absent or ambiguous;
rejected or conflicting matches stop before control. The models are not used
for each tracking frame. The learner
uses the selected component's visible depth extent and prior commands plus
scalar reward. For tall components it proposes a pinch in a supported central
band across the available fixed jaw axis, with clearance before lateral
alignment. The separate verifier checks bilateral force, unsupported lift,
terminal hold and replay span, and rejects contact with or displacement of
distractors. After motion, a separate verifier checks that the lifted body
matches the unique named fixture. Labels never enter recognition or search
reward. An unverified lift cannot succeed or be saved. Only runs passing all three fresh-start checks enter the semantic
skill library. Existing task types and saved jobs are unchanged.

New semantic skills retain the normalized SigLIP2 image embedding of the
RGB crop actually selected by the two models. No fixture label, pose, or
image is stored in that reference. Reuse and unseen-start validation require
cosine similarity of at least .80, a .025 lead over the next proposal, and
fresh SigLIP2 language agreement at its absolute floor with a log-odds lead
of at least 5. Strong contrary OWLv2 evidence blocks motion. The similarity
gates were calibrated on development views from both layouts; a visual match
alone is not an absence test. Old semantic skills without the reference
are not reused; their archived runs remain available.

Run `python pipeline/training/prepare_vision.py` to install or verify the
attached asset manifest. The language path uses
`google/siglip2-base-patch16-224` (Apache-2.0, roughly 1.5 GB) in
`.morpheus/assets/siglip2/`, `google/owlv2-base-patch16-ensemble`
(Apache-2.0, 619,918,824 bytes for the weights, revision
`cfd3195ba4ea9592eec887ded089f4c08eff231d`) in `.morpheus/assets/owlv2/`,
and the GLBs in `.morpheus/assets/vision-props/`. To check or fetch OWLv2
alone, run `python pipeline/training/prepare_vision.py --model owlv2`.
Use `MORPHEUS_SIGLIP_DIR` and `MORPHEUS_VISION_PROPS` to override these paths.
Use the Torch version in the repository's `requirements-training.txt`;
`requirements-vision.txt` includes that file and pins `transformers==4.57.3`.
Install `sentencepiece==0.2.1` for the tokenizer. CPU is the default;
`MORPHEUS_SIGLIP_DEVICE=mps` explicitly opts into Mac GPU inference.
Workers load only local files and fail closed if either model or required assets
are missing. The first request also encodes the alternative labels; those text
embeddings are reused while the worker is running. Real-kitchen accuracy
and Mac timings are not established.
On the two-core Linux test host, an uncached OWLv2 batch of three padded
384×384 crops took about 2.7 s (median, excluding model load). The OWLv2
contrast-score floor (.003) and top-two gap (.001) were set using the same
development-only RGB and grayscale scene split.

Language recognition renders a separate 640×480 RGB-D exposure from the same
head pose and field of view before motion (75 ms median on the Linux test
host, without the registered scan). Control tracking and the camera
archive are still 160×120. Frame hooks can see either resolution, and must
preserve the shape of each frame they return. Run the browser runner with
`--modes kitchen-language kitchen-language-bottle` to check recognition,
different verified targets from identical initial pixels, sampled RGB-D and
archive reload on a running app. Each held-start result includes its seed,
recognition scores, failure code if any, and the available physics evidence.
Add `kitchen-language-pantry` to exercise the alternate layout and tape-roll replay.

Select **pantry** in the Object layout menu to try a different counter
arrangement with a toy car, lemon and tape roll. An HTTP semantic job can
also specify `"layout":"pantry"`; omitting the field keeps the default
tabletop scene.

In Kitchen, enable **Choose the objects myself** to choose three distinct catalogue
props and a scene seed before writing a language lift request. **Preview
robot’s view** shows the stationary 640×480 head-camera RGB and
colorized depth with a millimeter scale; changing
the props, seed or layout requires a new preview. The prompt never changes the
scene. Semantic skill lookup uses the normalized description, not the scene seed,
layout or prop order. Fresh language and stored crop evidence must agree before
a saved plan moves in the current scene. Depth proposals with centres less than
3.5 cm apart in the horizontal plane are not treated as isolated targets.
Physical association and contact scoring happen after command execution. If the
evaluator cannot associate the selection with one physical object, it rejects
the rollout without credit. All three unseen-start checks still
have to pass before saving. The original setup is retained only for explicit
replay of an archived skill.

The job API accepts `"props":["lantern","fish","truck"]` and `"seed":41`.
`POST /api/training/discovery/preview` takes the same scene fields
(`room`, `props`, optional `seed` and `layout`) but no task; it returns two
PNG data URLs and their depth color scale, and never starts a job. Custom run replay includes any recorded
wrist attempts, even if the lift did not qualify on all starts.
On recorded legacy manipulation runs, camera loss fails the run but keeps the
measured 20 Hz replay through the exact stop sample, including any time spent
waiting for vision. Replay progress is elapsed recording time, not task
completion. Physics evidence is partial, not verification.

On a running app, exercise the custom fish lift, its physical replay and
qualification status, and a missing target using:

```sh
python scripts/camera-discovery-browser.py --modes kitchen-custom-fish kitchen-custom-missing
```

Run the same physics and recognition checks independently from the app:

```sh
python scripts/qualify-semantic-lift.py --seeds 0 --query avocado --query "water bottle" --held-starts 3 --json pair.json
python scripts/qualify-semantic-lift.py --seeds 12 13 --held-out-categories lantern fish truck --query lantern --grayscale --held-starts 1
python scripts/qualify-semantic-lift.py --seeds 0 1 2 --query banana --absent
python scripts/qualify-semantic-lift.py --seeds 41 --held-out-categories lantern fish truck --query 'fish-shaped spoon' --reject
python scripts/qualify-semantic-lift.py --seeds 8823 --held-out-categories chair truck stereo --query 'either a portable radio or a small cargo truck' --reject
```

Language-selected lifts accept one positive object description; negation, exclusions, alternatives,
lists, and extra actions are unsupported. Modifiers can refine a request (for example, “small metal
lantern”). If the head does not select a proposal, the whole compound must be
better supported than its parts and the modifier alone cannot identify the
chosen pixels. Compound checks use spaces and hyphens, not substrings of
unbroken words. For a `with` or `for` clause, the post-lift description-evidence
rule also runs on the selected proposal's current crops before motion, using
the text preceding the clause as the bare phrase. If those crops do not
support the full request, the run stops with `unsupported_description`.
Static RGB-D cannot establish whether an object works or is charged. Requests
that explicitly claim a functional state (such as “broken”, “working”, or
“charged”) stop with `unsupported_description` before search or replay.
The independent lift verifier still requires the request to end with
the complete object category on token boundaries. “Fish-shaped spoon” requests
a spoon, not a fish. `--reject` probes recognition without issuing
controls, and succeeds only for an absent, ambiguous, or unsupported request.

The probe exits nonzero on failure, including a wrong identity, short hold,
or an absent query that was not rejected before motion. It reports the
nominal run and every requested independent start; for a nominal seed in the
held-start sequence, the probe skips that seed to avoid retesting it.

## Kitchen manipulation

The Kitchen Discover box and `POST /api/training/discovery` also accept:

- `Open the cupboard` (45°), or `Open the cupboard to 55 degrees` (20–80°).
- `Pick up the unfamiliar object`, or `Pick up unfamiliar object 314` (an unsigned 32-bit procedural object ID).
- `Open the cupboard and pick up the unfamiliar object inside`. The angle and the object ID can also be specified in this conjunction.

Text object IDs use a separate seed namespace from both ordinary starts and held-out starts. HTTP accepts an optional unsigned 32-bit `seed` and `variation`, for example:

```json
{"room":"kitchen","task":"Open the cupboard to 55 degrees and pick up unfamiliar object 314 inside",
 "seed":2,"variation":{"object":{"shape":"box","size":[0.029,0.027,0.03],"mass":0.12,"pos":[1.05,0.84]},
 "hinge":{"side":"right","damping":0.10,"friction":0.035,"handle_height":1.02}}}
```

Object size uses MuJoCo primitive conventions: XYZ half-extents for box/ellipsoid, radius and half-length for cylinder/capsule. Positions and sizes are in meters; mass is in kilograms. Accepted counter XY is X 1.02–1.29 and Y 0.69–1.02; for an inside pick-up, use X 0.96–1.075 and Y 0.794–0.926. Missing fields are generated deterministically. Poll `GET /api/training/discovery/{id}` for `kind: "manipulation"`, typed goals, progress, frames, measured `evidence`, and per-start frozen/replanned results under `revalidation`. The six pushing examples and their library are separate and unchanged.

The supported G1 drives a force-limited Cartesian hand with two articulated jaw slides. The door rotates on an unactuated damped/frictional hinge; the handle, solid panels and free object participate in MuJoCo contact. Each combined rollout starts with a closed door and one scene snapshot. There is no reset between opening and lifting, no weld or attachment, and only actuator-control writes after reset. An opening pass needs handle contact at the target angle, at least 0.25 s above the angle and no panel-driven opening. The lift predicate requires the COM to stay more than 8 cm above rest with both fingers exerting at least 1 N normal force each and no non-finger contact for at least 0.50 s continuously through the end of the rollout. Discovered and revalidated programs target at least **0.56 s** of that same continuous terminal hold. A recorded lift must also span at least **0.50 s** between the first and last qualifying frames in a contiguous run at 20 Hz, including the exact terminal frame.

Search evaluates variable-length Cartesian/jaw/duration controls. It grows prefixes using observed landmarks, scores them with measured physics, and mixes geometric proposals with adaptive Gaussian samples from elites. The ordinary search uses at most 192 trials, 18 segments and 160,000 integration steps. If it finds no passing plan but an 18-segment candidate ends in a valid partial lift, one final attempt can replay the best terminal hold with a stationary 19th segment (at most 120 nominal ticks). This retry requires a remaining trial and time; its entire replay may add at most 2,850 steps. Ordinary successes never go through recovery. Segment ticks represent 5 ms of physical time and scale to the selected integration timestep. The search checks a 14-second limit between candidates (thread CPU time standalone, active wall time in the service); recovery also checks that deadline during its rollout. The service shares one worker and allows about 28 active seconds including revalidation, with cancellation and pause/resume.

### Independent saved-policy evaluation

```python
from pathlib import Path
from pipeline.training.kitchen_manipulation import load_skill, evaluate

path = Path("output/skill-discovery/manipulation-skills.json")  # relative to repository root
skill = load_skill(path, "Pick up unfamiliar object 314")     # exact enrolled goal, or None
if skill is not None:
    frozen = evaluate(skill, seed=712, object_seed=992, record=True)
    print(frozen["success"], frozen["mode"], frozen["evidence"])
    adaptive = evaluate(skill, seed=712, object_seed=992, allow_replan=True)
```

Use `variation={...}` to hold specific physical attributes fixed. With no overrides, evaluation re-simulates the saved nominal start; an explicit seed draws a new start. `evaluate` is frozen by default: landmark-relative commands may retarget to observations, but their lengths, offsets, jaw commands and durations do not get refit. A fresh search after a failed frozen policy is explicitly marked `replanned`. `kitchen_manipulation_physics.py` contains the model and evidence logic. A saved entry is not a certificate; the server re-simulates before reuse and checks concurrent runs with the existing guard.

Manipulation skills use provenance schema 6, the MuJoCo version, and the G1 asset hash. Incompatible manipulation entries are cache misses and are rediscovered; the push library is unchanged.

### Evidence, replay, and qualification

The simulation refreshes transforms and contact forces together after every integration step. Evidence includes `door_angle_max_deg`, `door_angle_final_deg`, `handle_contact_s`, `lift_height_max`, `lift_sustained_s` (longest valid interval), `lift_terminal_hold_s` (valid interval ending at termination), `bilateral_contact_s`, `unsupported_s`, per-finger minimum and mean normal forces, and object and hinge parameters. The final frame matches the final door angle (radians in replay, degrees in evidence) and `object_final_pos`. The height maximum includes the terminal step. Replay and scrub reach the exact last frame.

Manipulation replay defaults to **G1 view**, on the side opposite the hinge. **Gripper close-up** changes only the camera, not replay time or play/pause state.

Reproduce the qualification from the repository root:

```sh
python scripts/qualify-kitchen-manipulation.py --json kitchen-qualification.json
python scripts/qualify-kitchen-manipulation.py --baseline-only --prompts combined numbered --seeds 0 2
```

The CLI covers all five prompts, seeds 0–4, baseline, friction ±20%, 4/6 ms timesteps, and 15/40 solver iterations. It records cold and held-out runs, reports frozen/replanned counts and minimum physics hold and replay span, and exits nonzero if any case does not qualify. Run the engine tests with `python -m unittest discover -s tests -p test_kitchen_manipulation.py`.

Cloud qualification uses MuJoCo 3.17.0; native Mac 4.1.0 is authoritative. Delta4 passed the entire Cloud matrix, but the reported native audit passed 174/175 cases: combined at +20% friction, seed 1 reached the segment cap without sustaining the terminal hold. Delta5 adds the bounded retry; native confirmation is pending. The combined shortcut remains **experimental**, separate from the four verified manipulation examples. New scenes may need replanning or fail within the budget; reported sweep results are not guarantees for arbitrary object/hinge variations.

## Pushing

Discovery fits low-level push controls from user-specified end conditions. It is not PPO, a language model, walking control, or a real-robot policy. The mounted G1 runs the stock 12-DOF pelvis and legs under force-limited actuators; its separate force-limited Cartesian tip pushes free objects through contacts alone. The unmeshed dynamics and the replayed G1 link transforms both come from the attached `.morpheus/assets/g1/robot/g1_12dof.xml`. Apply these sources to the existing repository with that asset in place; missing assets do not fall back to a proxy.

## Interface

```python
from pipeline.training.discovery import discover, replay, revalidate, save_skill, load_skill
from pipeline.training.discovery_goals import at, separate

goals = [at("red", (0.90, -0.33), 0.042), separate("red", "blue", 0.27)]
skill = discover("kitchen", goals, seed=0, budget=192)
if skill["status"] == "passed":
    held = revalidate("kitchen", skill, goals, starts=3, seed=907)
    if held["success"]:
        replay_frames = replay("kitchen", skill, record=True)["frames"]
        save_skill("output/skill-discovery/skills.json", skill)
        cached = load_skill("output/skill-discovery/skills.json", "kitchen", goals)
        # A load is not a pass. Apply the same replay and held-out verification to cached.
```

- `discover` returns JSON-safe dictionaries discriminated by `status`. A passed candidate includes bounded segments, goals, provenance, terminal metrics and trial count. It passed the nominal initial condition only. A failed result includes the best attempt's metrics and frames when available; a cancelled run does not emit a partial replay or a skill. Invalid inputs raise `ValueError`.
- The available predicates are `at(obj, xy, tol)`, `left_of(a, b, gap)`, `separate(a, b, gap)`, `row(objs, axis, spacing)`, `in_region(obj, rect)` and `avoid(rect)`. Coordinates are world meters; “left” means smaller X. All listed conditions are conjunctive. A row requires consecutive specified spacing and alignment within 22 mm, in the specified spatial order, not action order. Regions contain the object's conservative footprint. Avoid means that no object mentioned in the terminal predicates enters the rectangle at any simulation substep. Separation is a minimum horizontal Euclidean distance with no target pose. Goal order is canonicalized before optimization and persistence.
- Validation rejects unknown objects, malformed fields, off-surface or outside-workspace XY targets, blocked XY targets and certain obvious contradictions. It does not claim to prove general geometric feasibility. Infeasible or merely undiscovered valid tasks exhaust a bounded search and fail closed.
- `replay` returns `{success, score, metrics, frames}`. At a perturbed `start_seed`, it first tries the recorded program. If that fails, it tests the whole plan translated by observed reset offsets, then tries a warm search and fresh contact-aware proposals. Every variant is re-simulated. `revalidate` counts passes as-is and passes with replanning separately. It chooses distinct seeded XY perturbations (±10–12 mm by room).
- JSON persistence is atomic, limited to 64 entries, and checks schema, scene, and G1 asset hashes. A changed simulator version does not bypass a fresh nominal replay and held-out checks. The local service only saves after those checks pass, and only reports a persisted program after safe re-simulation.
- `check()` is polled at each rollout boundary and at most every 50 ms of simulated time during stepping. Returning `False` cancels, and other callback exceptions propagate. `progress` receives JSON-safe completed-trial updates with trial, budget, best score, stage and physics steps. At 20 Hz, frames contain G1 link meshes, tool primitives, a legacy primary `bowl/quat` pose slot, and an `objects` array with `{name, pos, quat, type, size, rgba}`. Quaternions are WXYZ.

## What is learned and what is fixed

A segment selects five deltas (tool XYZ and base XY) and a duration. Contact-aware proposals sample generic waypoint stencils around observed goal objects; hypothetical object displacements rank candidate endpoints using the same predicate residual, not a task-specific controller. The simulator scores real contact, proximity and measured end positions. The search also mutates raw variable-length vectors, updates its cross-entropy population from elite physics outcomes, and increases the control horizon on a plateau. The proposed tool waypoints do not command object poses or prescribe an order for satisfying predicates. The commanded servos interpolate between segment targets; after the last segment the robot holds the final command while physics settles. Success still requires actual tool contact with a goal object and displacement, no tool-fixture hit, no avoided-zone entry, every object supported within legal bounds, and 150 ms of consecutive contact-free settling with linear speed below 26 mm/s and angular speed below 0.30 rad/s. Six-dimensional support contacts include rolling resistance so a tipped cylinder cannot roll indefinitely. Only then do final predicates certify success.

The kitchen orange board is calibrated to the estimated west-counter registration: bounds X `0.758–1.418`, Y `-0.578–0.222`, on the `.67 m` counter with top `.710 m`. It does not occupy the original bowl, plate, sink or cooktop locations. This is a local level physical patch, not the full scan collider; the real splat is a visual layer. The workshop uses a higher, lower-friction steel bench with a heavier puck, rail, and bin region. The studio uses a lower, higher-friction table with a cylinder and box, fixture and marked zone. The two marked regions are goal patches, not containers with lid or bin-wall dynamics.

The qualified examples below are not a whitelist. Unknown or unconsumed clauses are errors. Positional text requests use a 42 mm XY tolerance.

## CPU and service limits

The simulator steps sequentially with one MuJoCo worker and no parallel candidate evaluations. Learning a push from the camera takes at most 96 tries, the offline state search at most 192 (hard maximum 384). One try has at most 12 segments × 100 steps at 5 ms plus 60 settling steps. The number of tries decides, not the clock, so a busy computer gives the same result as a quiet one. A search also stops at 200,000 simulation steps, and after 90 active seconds as a safety stop: that is reported as `ran_out_of_time`, not as a failed push. At most one bounded replay of the best attempt follows. A held-out start uses at most 48 tries from the camera (offline: 48 warm and 72 fresh, plus the nominal and up to five retargeted trials) and a bounded re-record. The service checks three held-outs and ends a push after 240 active seconds, excluding user pauses. No discovery worker (including a paused one) overlaps ordinary training or live play in the same service process.

- POST `/api/training/discovery` with `{room, task}` starts a local job; error 400 on invalid or unschedulable requests. GET `/api/training/discovery/{id}` reloads progress, result and recorded frames. POST `/api/training/discovery/{id}/cancel` accepts local cancellation. GET `/api/training/discovery/examples?room=kitchen` lists examples plus the scene descriptor used by the renderer.
- POST `/api/training/discovery/{id}/pause` and `/resume` preserve the current optimizer, simulator and trial count. GET adds `paused`, `progress.source` (`search` or `reuse` once known), `progress.segments` (count once there is a candidate), and `revalidation.as_is` / `revalidation.replanned` (successful starts only).
- `room` may also name a room you measured yourself, `room-…`. Then `room_digest` is required and an old version is refused with 409. See [measured rooms](MEASURED_ROOMS.md).
- The UI is `/?view=discover&room=kitchen`, with `&run=<id>` for persistent runs. Recorded replays contain validated nominal data on pass; recoverable failures may include a best attempt for scrubbing. Reload is local to the same machine and output directory.

## First integration snapshot and Mac setup

Unzip from the root of the **full Morpheus checkout** (preserve your changes separately first); this archive is a source overlay, not a checkout. Keep the existing G1 XML, exported G1 GLB/metadata, registered kitchen output, and public scan assets. Do not unpack the overlay into an empty directory and expect the UI or server to start. Use the checkout's existing training dependencies, including PyTorch and aiohttp. In a new Python environment, install the tested engine dependencies first, then the rest of the checkout's usual dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "mujoco==3.17.0" "numpy==2.2.6" aiohttp
# With the existing server's remaining dependencies installed:
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m pipeline.training.server
```

In another terminal, install frontend dependencies using the full checkout's lockfile/package manager (e.g. `npm ci` when using package-lock.json), then run `npm run dev` and open `http://127.0.0.1:5174/?view=discover&room=kitchen`. Use the existing kitchen asset setup if the registered splat cannot load. Keep the frontend/backend on their normal loopback ports 5174 and 8097.

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_discovery*.py' -v
npm test
npm run build
```

## Delta 1 — qualified prompts and timings

Apply over the v1 overlay. The contact physics changed, so the first successful save replaces the old v1 skill cache rather than trusting programs from incompatible physics. Archived run links remain readable. Editing a task clears the previous run, playback, and URL before submitting the new task.

Cloud HTTP timings include cold search, verification, replay and save on MuJoCo **3.17.0**:

| Room | Exact prompt | Unseen (as-is / replanned) | Cold HTTP |
|---|---|---:|---:|
| Kitchen | `Push the red block to (0.90, -0.33)` | 3/3 (0 / 3) | 0.56 s |
| Kitchen | `Put the red block 0.27 m left of the blue block` | 3/3 (2 / 1) | 0.76 s |
| Kitchen | `Push the red block to (0.90, -0.33) and separate the red block and the blue block by at least 0.27 m` | 3/3 (0 / 3) | 1.09 s |
| Kitchen | `Push the red block to (0.89, -0.34) and separate the red block and the blue block by at least 0.275 m` | 3/3 (0 / 3) | 2.46 s |
| Studio | `Push the cylinder into the marked zone and put the box right of the cylinder by 0.12 m` | 3/3 (3 / 0) | 0.77 s |

Each listed prompt passed from scratch for seeds 0–4, with 3/3 unseen starts for each seed. The same five seeds passed with friction scaled by 0.8 or 1.2, at 4 ms or 6 ms timesteps, and at 15 or 40 solver iterations (one factor at a time; 175 cold searches and 525 held-out passes including baseline). These are version-sensitivity checks, not a native 4.1.0 result. The Mac v1 failures are not a measurement of this delta.

The original kitchen detour did not converge in seeds 0–4. The inverted left-of solved nominally in 1/3 seeds (1/3 unseen for that candidate), the row in 0/3, and the workshop rail in 1/3 seeds (3/3 unseen for that candidate). None is published as an example. No full Mac build or visual check of the delta was performed here; board support, the local scan mask and camera framing need visual verification with the full registered assets.

## Delta 2 — workshop, multi-object search and replay

- The workshop bin patch east edge moved from X `0.94` to `1.04 m`. This leaves room for the entire puck to reach the bin on the open side of the existing rail. Rail, puck, bench, contact parameters, base and reach limits are unchanged. The original prompt `Push the puck into the bin past the rail` retains its avoid predicate: the puck footprint must stay clear of the rail rectangle at every step, and any tool-to-rail contact rejects the run.
- Cold search with an available waypoint stream reserves eight trials per ten for sampled waypoint controls, one for a raw CEM draw (trial 5, 15, etc.) and one for incumbent mutation (trial 10, 20, etc.). Results from either proposal source can become distribution elites at the current horizon; horizon and sampling spread adapt as before. The winning method is recorded as `metrics.search_source`.
- For conjunctions with separately targeted objects, the search can grow a physically evaluated prefix using the actual command target and measured object poses at its end. It allocates trials between fresh proposals, suffixes focused on remaining predicates, raw CEM samples, and mutations. Combined programs are always rerun from the original reset, with no pose writes or preset order. Two test-only conjunctions in different rooms require two objects to move more than 20 mm each, even after accounting for reset jitter and goal tolerance.
- Discovery mounts the pelvis facing −X and reverses its local Cartesian X/Y actuator axes so commands remain in world coordinates. The overhead kitchen camera is target-relative to the board, with an unchanged registered scene transform and a local splat cutout up to Z `1.7 m`. Replay Pause → Scrub → Resume keeps the scrubbed position; stale animation ticks cannot overwrite it.

Delta 2 cold HTTP timings on the Cloud (search through save):

| Published prompt | Unseen: as-is / replanned | Time |
|---|---:|---:|
| `Push the red block to (0.90, -0.33)` | 1 / 2 | 1.70 s |
| `Put the red block 0.27 m left of the blue block` | 2 / 1 | 1.05 s |
| `Push the red block to (0.90, -0.33) and separate the red block and the blue block by at least 0.27 m` | 0 / 3 | 1.45 s |
| `Push the red block to (0.89, -0.34) and separate the red block and the blue block by at least 0.275 m` | 0 / 3 | 4.33 s |
| `Push the cylinder into the marked zone and put the box right of the cylinder by 0.12 m` | 1 / 2 | 2.66 s |
| `Push the puck into the bin past the rail` | 0 / 3 | 2.03 s |

Each published prompt passed all five cold seeds (0–4) and 3/3 unseen starts per seed at baseline and in each one-factor sweep: friction −20% and +20%, 4 ms and 6 ms timesteps, and 15 and 40 solver iterations. Across all settings that is 210/210 cold searches and 630/630 held-out starts on MuJoCo 3.17.0. Baseline workshop search took 1.54–3.62 s: seeds 0–4 passed at trials `30, 30, 64, 60, 60` with 4, 4, 3, 4, and 4 segments, respectively. A seed-0 4 ms run for the 0.275 m kitchen separation conjunction selected a raw CEM candidate at trial 55 and passed 3/3 unseen starts. Native Mac 4.1.0 and the visual changes were not verified here.

Unpublished two-object requests `Push the red block to (0.88, -0.34) and push the blue block to (1.30, -0.36)` (Kitchen) and `Push the cylinder into the marked zone and push the box to (1.70, -0.25)` (Studio) both passed baseline seeds 0–4 and 3/3 unseen starts per seed. The learned programs had 6–12 segments, with both objects moving at least 70 mm in every baseline pass. The kitchen combination failed qualification at −20% friction and the studio combination at +20%; neither is offered as an example. The inverted left relation, three-object row and original kitchen detour remain unpublished.
