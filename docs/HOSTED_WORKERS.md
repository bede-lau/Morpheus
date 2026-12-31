# Hosted simulation workers

Use the [production release procedure](PRODUCTION.md) for gateway credentials, deployment order and rollback. Vercel forwards jobs to Railway. The browser supplies its visitor ID and marks hosted experiment requests with `X-Morpheus-Worker: 1`. Railway stores jobs under the visitor digest on disk. Existing scenes remain in private Blob storage.

## Enable the workers

1. Attach a persistent Linux volume to the Railway service. Use an existing, writable absolute directory on that volume as `MORPHEUS_WORKER_ROOT`, or leave it unset to use `RAILWAY_VOLUME_MOUNT_PATH`. Keep the mount separate from the application and its assets. The probe checks directory access. Verify persistence across a restart yourself.
2. Build the repository Dockerfile. It verifies the G1 description and grasp model and sets `MORPHEUS_DISCOVERY_PYTHON=/opt/arm/bin/python` for the separate MuJoCo 4.1 process. Robustness needs the prepared kitchen assets and companion collider.
3. Verify the deployed revision on both services. In the app’s Network panel, check that `GET /api/workers/status` returns `{"experiments":true,"discovery":true}`. These flags indicate available prerequisites. Run the checks below to verify execution.

## Limits and recovery

- **Discover** supports only the [G1 tabletop chore](DISCOVER_ROOM_CHORE.md) in `sequence-demo`. The mug and sponge are simulated primitives. One run can execute at a time, with an eight-minute deadline. The 15-minute launch limits are three per visitor and eight overall. Finished runs expire after seven days or earlier under the six-per-visitor and 32-total caps. An interrupted run fails and requires a new launch.
- **Robustness** evaluates [geometric feasibility](EXPERIMENTS.md) in the kitchen. One campaign can run at a time, with at most 1,000 total trials across tasks and robots. Resume interrupted campaigns with **Resume pending trials** if the frozen inputs and evaluator still match. Monitor disk space and the [campaign limits](../pipeline/hosted_experiments.py) of eight per visitor and 64 overall. Export results you need to keep. Forgetting a run in the browser leaves its files on disk.
- The experiment worker reclaims jobs older than seven days during admission. Completed campaigns and campaigns that exhausted storage can be removed sooner under storage pressure. Starts and resumes require 256 MiB free after cleanup, including a 128 MiB campaign budget. Layouts and configuration share a 24 MiB export budget. A single trial can use up to 8 MiB. When a limit stops the campaign, export the saved results and reduce clutter or repetitions for a new run. The worker refuses to resume a job that has exhausted its budget.
- Missing or unwritable storage disables both workers. Missing G1 assets or interpreter disables new Discover runs independently. A failed status check keeps hosted launches unavailable. Discover needs 64 MiB free after cleanup. Check the saved job before retrying a lost response.
- If the Discover launch response is lost, retrying from the same visitor reconnects to an identical active chore. After that job ends, another launch starts a new run. Reload a saved link to replay the original scene without launching again.

## Release checks

Use an isolated staging visitor and the same browser origin throughout.

1. Open `/?view=discover&room=sequence-demo`. Check the mug-to-sink step precedes the sponge-to-table step. Select **Discover**. Require both steps verified and 3/3 unseen starts. Reload the run link, play the recording and pause it.
2. In **Workspace → Robustness**, select only cup and Stretch, seed 42, one repetition and zero clutter. Review support regions, preview and run. Reload, reopen Robustness and replay the trial. Match its verdict to JSON and CSV exports. A completed campaign can contain a failed trial.
3. Restart the staging worker with the same volume and reopen both records. A separate visitor must be unable to read or control them. With an invalid worker root in an isolated test deployment, expect both flags false, local setup guidance for Discover and a disabled Robustness button.

For an isolated loopback build with Playwright and Chromium installed, run the [browser check](../scripts/verify-hosted-workers.py) with a fresh output directory.

```sh
python scripts/verify-hosted-workers.py --url http://127.0.0.1:5391 --out .morpheus/qa/hosted-workers-01
```
