# Randomized geometric robustness experiments

Open `/?view=workspace`, choose **Robustness**, and review the proposed supporting regions. Orange boxes are unreviewed; green boxes are reviewed; blue boxes identify sink landing regions. Adjust bounds and top height in world metres, remove unsuitable regions, and confirm each remaining region. Mesh-derived proposals are approximate, not calibrated measurements. The sampler checks footprint support against the frozen 5 cm companion-mesh height grid (5 cm height tolerance), so narrow or uncertain regions may reject placements conservatively.

Select bowl→sink, cup→table, and/or plate→counter tasks; select robots, a seed, repetition count (1–1000), and maximum clutter count (0–10). Default: seed 42, 100 repetitions, Stretch, all three tasks and up to three added objects. Target identities can reference classified instances or synthetic instances. Unselected classified instances are also randomized when their category is in the eligible asset pool. Prepared same-category variants can replace targets; original scale is retained when retaining an original asset. New assets use their prepared metric dimensions. No random scaling or new external assets are downloaded.

Review regions once, preview a seeded layout, then run. Every layout has the same objects across robots and tasks, and each task begins from that snapshot independently. The rules planner replans each transfer offline. Experiment task labels avoid the demo staging overrides. Destinations use the center of the reviewed region selected in Target identities. Layouts are sampled sequentially, with area-weighted surface selection and uniform XY/yaw followed by bounded rejection. This is not a uniform distribution over all possible joint arrangements.

Original scan masks remain at the captured positions. Experiment objects are an overlay; the saved scene and built-in rollouts are not modified. Unedited room collision geometry is retained, including conservative residuals in captured object regions. Rejecting an object location does not remove collider geometry. A valid but unreachable layout counts as a planner failure, not a generation failure.

## Evidence and limitations

These are **geometric feasibility** outcomes, not physical manipulation successes. Reach is checked at the actual landing point. Source and landing footprints are checked against the support grid and landing overlap is checked against scenario objects. Base navigation uses the existing room occupancy/clearance planner. Stretch additionally checks a conservative carried-object proxy along its analytic replay trajectory at no more than 1 cm center spacing against room boxes and scenario objects. This is a proxy, not contact simulation. Full-arm collisions, carried-object sweeps for G1, grasp contact, mass/friction, fluids, perception errors and mid-task disturbances are **not validated**. A layout can still be physically unsuitable despite passing these proxy checks. G1 carried meshes follow an illustrative body-relative proxy with pickup/release interpolation, not validated hand contact. Existing room scale is assumed.

The report groups completed/partial/failed counts, failure reasons, planned durations, path lengths and minimum base clearance by task, robot and outcome. Generation exhaustion and evaluator errors are separate from the completion denominator. Wilson 95% intervals describe independent samples from the configured distribution; they do not estimate real-world reliability. No weighted composite score is used.

Progress persists after each completed trial. Cancel retains results; resume skips completed trials. Interrupted runs may still show `running` after a process restart: Resume safely acquires the worker lock and continues. One campaign runs per server process, across visitors. Hosted artifacts are isolated by the existing visitor ID. Configurations, scene/support snapshots and asset metadata are frozen; resuming rejects room/collider revision changes. Evaluator code, dependency versions and selected asset hashes are pinned and checked before resuming; changes require a new experiment. Exact floating-point results can still depend on platform.

Export JSON contains configuration, snapshots and the report; CSV contains one row per evaluated or errored trial. Neither export bundles sample binaries. Individual replay artifacts are fetched separately. Object assets retain their NVIDIA attribution and license metadata.

## Deployment requirements

Robustness experiments require a **persistent worker deployment** such as Railway or local development. The experiment evaluator runs trials in a background thread that writes results after each request returns. Serverless platforms like Vercel terminate background threads after the request completes and destroy the temporary directory, preventing experiments from running.

On serverless deployments:
- The Robustness button is disabled in the UI with an explanation
- API endpoints that start or resume experiments return 503 Service Unavailable with an error message
- Read-only endpoints (defaults, preview, get, export, csv) remain functional for viewing existing experiment artifacts

## CLI

Export a configuration from the panel, then run from the repository root:

```sh
pipeline/.venv/bin/python -m pipeline.experiments /path/to/config.json --output /tmp/morpheus-experiments
```

The CLI uses the same validation, sampler, evaluator and artifact layout as the UI. Each run directory contains `config.json`, `state.json`, `scenario-*.json` and `trial-*.json`. Default local results are ignored under `output/experiments`; hosted results are under each visitor's ignored directory.

## API

- `GET /api/experiments/defaults`: configuration proposals, source objects and prepared assets.
- `POST /api/experiments/preview`: validate/freeze a configuration and generate scenario zero.
- `POST /api/experiments`: validate/freeze a configuration and start a background campaign; returns its ID.
- `GET /api/experiments/{id}`: progress, trial rows and grouped statistics.
- `POST /api/experiments/{id}/cancel` or `/resume`: retain results or continue pending work.
- `GET /api/experiments/{id}/trial-{index:04}-{category}-{robot}`: snapshot and replay for a trial.
- `GET /api/experiments/{id}/export` or `/csv`: JSON or flat CSV download.

Existing task and replay endpoints remain unchanged. Hosted endpoints require the visitor header, including exports and cancellation. The UI supplies it automatically.
