# Discover a two-step room chore

> Pick up the blue mug, place it beside the sink, then bring the sponge to the table.

## Run it locally

1. Use the [developer setup](DEVELOPER_HANDOFF.md#reproduce-in-simulation) through the vision asset preparation step. Run the simulator with `source .venv-training/bin/activate` and `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python -m pipeline.training.server`. In a second terminal run `MORPHEUS_NO_SERVICES=1 npm run dev -- --port 5197`.
2. Open [Discover → Chore](http://127.0.0.1:5197/?view=discover&room=sequence-demo). Select the exact sentence above or paste it. Check that the two moves appear and click **Discover**. The default kitchen has no recognizable blue mug. The Chore link keeps the request intact.
3. The G1 uses a supported parallel gripper at one work surface. A blue cylinder represents the mug, a yellow block the sponge, a grey surface the sink and a brown platform the table. “To the table” means on its surface. These are simulated rigid props. The test covers neither whole-room walking nor arbitrary real scans.
4. Watch the steps, then use **Replay** as soon as the first trajectory finishes. Playback has its own pause button. Only a verified first run and three successful additional starts allow saving. A new request in the same room revision can reuse the saved plan and grasp memory. A saved recording remains viewable after restart. Editing the room invalidates its prior skill for new requests.
5. To reproduce the independent checks, run `python scripts/qualify-room-chore.py --out .morpheus/qa/chore-check` with an unused output directory and inspect `scores.json` and the traces. The script imports synthetic calibrated scans into separate storage, then restarts, moves the sponge by 4 cm and checks the new revisions. A successful command exit alone does not indicate a physical pass.

## Results for the exact request

The measurements below describe development runs before PR review. The review revision restricts primitive recognition to reviewed synthetic imports. The controller selects the sink and table from visible RGB-D surfaces. Scene geometry and simulator contacts are used for grading. Two indistinguishable grey surfaces now cause a refusal. The independent grader also requires release before the next pickup and checks both table contact and resting height. Recreate traces with the current harness to include these fields.

| Simulation | G1 with supported gripper | SO-101 | Go2 |
| --- | --- | --- | --- |
| Imported galley | Passed the original layout and 3/3 new starts, independently graded | Unsupported | Refused before motion |
| Imported reading room | Passed the original layout and 3/3 new starts, independently graded | Unsupported | Refused before motion |
| Default kitchen | Stopped before motion, blue mug absent or unrecognized | Unsupported | Refused before motion |

The two imported scans are synthetic development fixtures with different scale, work height, geometry and clutter. Their fixtures are generated separately from the built-in Chore scene. They were used for debugging and are not a blind generalization benchmark. On both, SO-101 and Go2 returned HTTP 400 with zero physics steps. The SO-101 tabletop endpoint does not execute this sequence. No other robot substituted for either one.

- The galley used 6,240 commands. The mug and sponge rose 12.1 and 13.6 cm. The mug center finished 10.9 cm outside the sink footprint and the sponge center finished 1.7 cm from the table center.
- The reading room used 5,040 commands. The lifts were 12.1 and 13.6 cm. The corresponding distances were 8.7 cm and 1.1 cm. Chrome displayed 130 frames over 26.1 seconds and confirmed the save after reload.
- In both nominal runs the soap shifted about 0.3 mm, and neither moved prop drifted more than 0.01 mm over the final second at recorded precision. The imported scan can retain faint color at an object's original position. The moving solid and its recorded pose represent the simulated object.
- Independent local traces and reports are under `.morpheus/qa/{galley-first,reading-first}`. The earlier `smoke02` first phase timed out in the galley and mistook a broad surface for another sponge in the reading room. The independent reruns above followed the respective fixes. The extra layout edits in the second phase use new room digests, so they test a new request after restart.
- A separate calibrated-room integration test verified a fresh-process replay from the same room revision with 1.18 cm change in observed sponge position. It recorded 122 frames on each run, 4,700 then 4,730 commands, with 3/3 new starts each time.

### Edited scans and regression checks

After a 4 cm sponge edit and process restart, G1 completed the sequence again in both rooms. The galley used 4,680 commands and the reading room used 5,070. Both passed all three new starts with zero independent grading failures. Each stale request received HTTP 409 without advancing physics. The edits produced new digests, so these were fresh discoveries. The saved-policy tests above kept the digest fixed.

The four passing request traces (two initial, two edited) cover 16 physical starts across separate development runs. The initial runs are the focused reruns in the two room-specific folders. The edits are in `.morpheus/qa/smoke02/cells-replay.json`. Do not read the combined smoke02 counts as a final pass rate. They retain both superseded failures, the two kitchen refusals, and three checks run in separate tests. The original apparatus is unchanged between the independent judge runs. Executions span revisions of the implementation, including the placement speedup. All are local simulation results.

- `npm test` passed 164 and skipped four. `npm run build` passed with the existing large chunk warning.
- The sequence, plan, service and world regression run passed 280 with four deselections. After the placement change, 62 focused cases passed, including the physical demo and camera faults. Four additional manipulation cases with 12 subtests passed. Three imported persistence and recognition tests passed, including two independent processes. These runs overlap.
- The independent judge was run again against all four saved traces with no failures. The three local browser archives have the exact request, both steps verified and 3/3 starts. No deployment or hardware was used.

## Browser and simulation evidence

- Chore ran 4,410 control steps and recorded 115 poses. Restarted with seed 60317 ran 4,390 steps, recorded 114 poses and reported `saved_policy`. Both verified each move on the first attempt and passed 3/3 additional starts. Replay archives stay in local storage.
- Chrome showed the imported room plan and live progress, the verified state, saved reuse, and the replay controls during checks and after restart. The demo test physically nudged the sponge between steps and the camera updated its position by over 1 cm before the second pick.
- The independent judge reads MuJoCo contacts, poses and time without passing them to the controller. It checks lift, air time, release, order, placement, tilt, last-second stability, distractor motion and preservation of the mug. The runtime also checks support contact. Imported destinations require a reviewed calibration and visible depth. The proxy selector checks relative colour and shape. It does not identify arbitrary mugs and sponges.
- A missing mug, a second blue mug, a red replacement, a missing table and lost camera input stopped before control. Black frames, no depth, partially invalid depth, future timestamps and repeated frames stopped both imported rooms with zero commands. The separate fish transfer test on seed 18 failed in the semantic-lift suite. It is outside this proxy flow and remains open.

## Acceptance checks

- [x] Start from a clean app, import or open an unfamiliar calibrated scan, check scale and reachable objects, select a capable simulated robot and type the exact request above. No manual rewriting or scripted success.
- [x] Resolve the blue mug from camera evidence and check both destinations. Use an existing compatible skill when possible. Show which step is running and why it stopped.
- [x] Verify a real grasp, carry, release and stable placement beside the sink. Reobserve the sponge, including when moved, and place it on the table while keeping the mug in position.
- [x] Save the verified skill, reopen in a new process and replay in a changed arrangement. Test two unfamiliar rooms with G1 and SO-101. Record success, failure or unsupported for each combination. Go2 without a manipulator must refuse. Check missing or ambiguous targets and invalid camera data.
- [x] Smoke-test through the actual browser flow. Verify using an independent simulator judge and keep truth out of decisions.
