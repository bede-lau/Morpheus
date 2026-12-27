# From a room scan to a recoverable robot policy

Mattlo0546 owns integration and acceptance. Start by checking #27 and #28 on #26, then address #33. The room work can proceed in parallel. All trials run in simulation. Hardware commissioning remains unverified and outside scope.

## Dependency tree

- [ ] #25 Deliver camera-guided manipulation in Discover Skills. Verify each saved skill on three unseen starts and replay in a fresh process.
  - [ ] #27 Stop on bad RGB, stale frames or corrupt depth. Require zero later commands, retries or saves.
  - [ ] #28 Make hazardous contact terminal. Reject a push or bounce as a carry.
  - [ ] #33 After #27 and #28, detect dropped or misidentified targets during transport. Eliminate neighbour movement while retaining successful carries.
  - [ ] #29 After #27 and #28, improve selection on unfamiliar objects. Require zero motion on absent or unresolved duplicates.
    - [ ] #30 After #29, train on varied shapes and physics. Beat the current verified 3/3 count on a fresh paired split without extra unsafe contact.
      - [ ] #31 After #30, demonstrate the same training entry point and verified replay on simulated G1 and SO-101.
      - [ ] #35 After #30 and #33, compare successive candidates with the incumbent. Reject regressions and retain the last verified version.
- [ ] #34 Connect the XYZ editor to calibrated Gaussian splat rooms. Check visual and MuJoCo dimensions, support and collision geometry after reloading two rooms.
  - [ ] #36 After #34, #29 and #33, ground multi-step language requests in live observations. Verify every subgoal and resume safely after interruption.
- [ ] #37 After #31, #34, #35 and #36, stage a compatible package offline. Demonstrate fault stops, restart and rollback with a simulated receiver.

## Starting evidence

[Main at 9cb1bba](https://github.com/bede-lau/Morpheus/blob/9cb1bba/src/object-workspace.tsx) imports scans and edits selection boxes. Its asset fit uses uniform scale and exports unconfirmed calibration. [Kitchen planning](https://github.com/bede-lau/Morpheus/blob/9cb1bba/pipeline/task_planner.py) produces planned replays. Training #23, camera integrity #24 and manipulation #26 are open PRs. Coordinate the local XYZ editor, small-object detection, latency and identity-memory work with their owners before integrating. They are outside Matt’s implementation scope here.

[PR #26 at 85ab628](https://github.com/bede-lau/Morpheus/blob/85ab628/docs/MANIPULATION_POLICY.md) reports fixes for #27 and #28 pending review. On the reused 192-scene split, the supplied-target policy passed 3/3 starts in **67 scenes** (previously 74). Full recognition passed in **3 scenes** and refused 135 requests. Three of 240 move requests disturbed neighbours. Treat these as regression cases. Rerun the reported camera CLI and QA failures on the base and candidate before accepting integration.

**Optional experiment for #30.** [GG-CNN](https://arxiv.org/abs/1804.05172) predicts grasps from measured depth. It cannot supply missing room depth. Only after target lock, compare it with the current pinch in 100 paired held-out G1 simulations. Require at least five additional verified lifts and no new wrong targets, collisions or false skill reuse. Abstain if the target is absent or depth is missing or invalid.

**Final demonstration.** On a clean install, import a second room, calibrate and edit an object, execute a new instruction, train or reuse a compatible policy, verify, reload and replay. Inject a sensor fault and a failed update. Show a safe stop and restore the previous version. Publish commands, versions, seeds and all outcomes including refusals. Keep simulator truth in the grader and private scans, credentials, weights and run data out of Git.
