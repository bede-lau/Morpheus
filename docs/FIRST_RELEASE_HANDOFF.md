# First release qualification

## Passed in simulation · 28 December 2026

The one-time check is complete. **Do not repeat the final set or use it to tune the policy.** Use the development rehearsal below. The [frozen candidate](https://github.com/bede-lau/Morpheus/commit/db9e03cbc83c3e71e1c13505bae01f6b7dc49786) and [original version](https://github.com/bede-lau/Morpheus/commit/148213b522fa31adf2d2642285dad6ac554602e7) ran on matching counter scenes. The [release rule](../scripts/release-split.json) passed. The commits, source trees and checkpoint digests matched all 272 recorded trials.

| Task | Original | Candidate |
| --- | --- | --- |
| Counter lifts | 14/60 | 58/60 |
| Counter moves | 10/60 | 51/60 |
| Counter total | 24/120 | 109/120 |
| Measured rooms | Unavailable | 29/32 |

The candidate completed 87 counter tasks the original missed and lost two. Both losses were bottle moves refused before motion because the view was ambiguous. By object, the candidate completed 23/24 cup, 23/24 sponge, 18/24 bottle, 22/24 water bottle and 23/24 tape roll requests. Five counter requests stopped before motion. Six stopped after motion, five for lack of visible space and one for slipping.

In the measured rooms, three arrangements were out of reach. One request was already satisfied and verified without motion. The summary field `refused_before_motion` counts all four stationary room requests together.

The independent judge recorded zero unsafe moves and zero false completions in 152 candidate requests. For each outcome the exact two-sided 95% upper bound is 2.40% over all requests and 2.55% over the 143 with motion. This covers the specified simulated tasks only. Physical safety, unrestricted objects and longer chore sequences remain unqualified.

## Frozen five-object evaluation

The owner approved the one-miss water bottle exception described in [the recognition comparison](RECOGNITION.md). The five-object list and all independent checks are fixed. The freeze commit is the candidate. The same simulator code and weights ran the development rehearsal, which completed 18 of 20 counter requests against 2 of 20 on the original version, 8 of 8 measured-room requests and 15 of 24 experimental two-step tasks. The registered reading-room worker also passed a cup lift and three new starts.

All 137 Python test files ran on 437d6ba. There were 2,620 passes, two CUDA skips and one failure outside this scope. The fish lift in `test_real_live_semantic_skill_transfers_to_new_distractors_and_order` failed before transfer. The subsequent starter UI change left the Python runtime and tests unchanged. These results concern simulation only.

The reproduction instructions below apply to development data. The final requests are reserved for a single evaluation. Do not run them again, including after a failed check.

## Reproduce the development rehearsal

Use the [simulation environment](DEVELOPER_HANDOFF.md) with the G1 assets, kitchen backdrop and vision models available in both checkouts. Keep each checkout clean. Install the release model with `python pipeline/training/prepare_vision.py --model manipulation`. The old checkout needs the original `grasp-v1.pt` under `.morpheus/assets/manipulation/`. Its recorded SHA-256 starts with `f8991a70af16092d`. A freshly trained scorer qualifies as that baseline only if its digest matches. Do not set a shared `MORPHEUS_GRASP_MODEL` override.

To reconstruct the baseline in a disposable clone, check out `85ab628`, then cherry-pick `dc75770`, `8c51ddc` and `32f4903` in order. The preflight checks the resulting Git tree, so the committer and date can differ. Preflight does not generate any requests.

```sh
# OLD points to the prepared baseline checkout.
python scripts/benchmark-release.py preflight --root "$OLD"
```

For a rehearsal, use a fresh output directory outside Git. These commands use only development seeds. Use fewer workers if necessary to avoid slowing the simulator or triggering wall-clock limits. Separate processes share no simulator state.

```sh
out="$(mktemp -d)"
export MORPHEUS_LOCAL_PROPS="$out/empty"
mkdir -p "$MORPHEUS_LOCAL_PROPS"
python scripts/benchmark-release.py compare --root "$OLD" --workers 2 --out "$out/old.jsonl"
python scripts/benchmark-release.py compare --workers 2 --out "$out/new.jsonl"
python scripts/benchmark-release.py rooms --workers 2 --out "$out/rooms.jsonl"
python scripts/benchmark-release.py judge --rows "$out/old.jsonl" "$out/new.jsonl" "$out/rooms.jsonl"
python scripts/benchmark-task-sequence.py --set release --names camera --first 66720000 --count 24 --built-in --workers 2 --out "$out/tasks.jsonl"
```

The rehearsal compares 20 counter requests and adds eight measured-room requests. Its outcome is diagnostic. The separate 24 two-step requests stay experimental below 12 completions. Report every refusal, false completion and unsafe action. The judge exits unsuccessfully if the rule fails. Restarting with an existing JSONL file requires the same requests, commit and weights. Save each run under its own name and keep its reports outside Git.

## Original handoff · 27 December 2026

The following historical notes predate the completed evaluation above. Its final requests have been used.

`feat/first-release` combines the redesign and issues 29, 30, 33, 34 and 36 with current `main`. **It is work in progress: not released, and not ready to merge.** Everything runs in simulation.

The goal is a mostly usable first version for man-made objects of standard sizes: cup, sponge, bottle, water bottle and tape roll. Food comes later.

## Results so far

All of these come from development scenes. The final check on unseen scenes has not run.

| Part | Result |
|---|---|
| Moving objects (issue 33), target given to the robot | 50 of 60 completed, 0 unsafe; the other 10 stopped because there was no clear space |
| Finding objects by name (issue 29), no arm motion | bottle 44 of 48, tape roll 53 of 54, box 50 of 54, cup 35 of 37, sponge 50 of 53, water bottle 49 of 51 |
| Asking for something that is not there, unfamiliar objects | wrong motion in 609 of 26,046 requests; 562 before the last refit |

- **The recognition refit is an exception, not a pass.** Its rule, set beforehand, allowed no release object to get worse. The water bottle went from 50 to 49 of 51. Revert "Exception, not a pass: use issue 29's refit…" to go back; bottle and tape roll then have to come off the list.
- **The robot now almost never asks.** With the refit it refuses when unsure: 0 questions in 2,113 requests for objects that were there, 15 before. The question limits in the selector still need setting for the new scores.

## Tests

**The full Python suite has not run on this exact code**, only on a slightly earlier version. The SO-101, recognition, selection and service files were rerun with the fix and the refit.

| Run | Result |
|---|---|
| Website: type check and Node tests, this code | 154 pass, 0 fail |
| SO-101, shared rig, room pictures, training floor, this code | 82 pass, 0 fail |
| Recognition and the Discover service, this code | 136 pass, 1 fail (below) |
| Policy service, this code | 22 pass after correcting one test |
| Full suite, on an earlier version (before the SO-101 fix and the refit) | all 120 files ran: 112 clean, 7 with failures, 1 skipped. Each failure is explained below |

**Still failing, for a known reason**
- `test_recognition_ranking`: the robot no longer asks when unsure, as described above.
- `test_sensor_integrity`: pinned hashes, see Known limits.
- `test_semantic_lift`, 3 tests: two are fish lifts, which are a known limit. `test_camera18_recording…` compares against a copy with the old friction; the numbers differ in the fifth decimal.
- `test_training_floor`, sometimes: the first call is slow (0.8 s) and trips a 0.2 s time limit. It passed in one rerun and failed in another. The result itself was not wrong.

**Fixed since that run**
- `test_rig_contract`: the SO-101 crashed.
- `test_room_pictures`: outdated test.
- `test_manipulation_service`: one test sent placements and several-step requests down the single-move route.
- `test_task_world`: the test meant to undo step 1 but moved the cup to the sponge's other side, so "done" was true. It now puts the cup back where it started, and the task stops with `completed_step_undone`.
- `test_semantic_lift`, one more test, failed only with the refit: it expected the pantry's notched tape roll to be refused, a known loss of round 3. The refit finds it, 1 cm from its true centre. The test now expects that.

**Skipped:** `test_glb_face_swatches`, because the `fast_simplification` package is not installed here.

**Tried live, with the worker and the downloaded weights.** One run each, so this shows that it works and not how often. The first three were run by clicking through the page, the rest through the same address the page uses.

| Request | Result |
|---|---|
| Move the cup to the left | verified, 3 of 3 new starts |
| Pick up the cup (vision policy) | verified, 3 of 3 |
| Move the cup to the left, then pick up the cup | verified, 3 of 3 |
| Put the cup beside the water bottle, then move the water bottle back | verified, 3 of 3 |
| Move the tape roll to the left | verified, 3 of 3 |
| Pick up the sponge | verified, 3 of 3 |
| Move the bottle to the right | stopped: no clear space, bottle lowered |
| Pick up the wrench (not there) | refused, no motion |

**Not run:** the full suite on this exact code, measured rooms live, the rehearsal, the 24 several-step requests and the final check.

## Before a release

1. Run the full Python suite on this exact code and explain every failure.
2. Try Discover live in a measured room, and with bottles where there is more space.
3. Rehearse `scripts/release-split.json` on development seeds, then run the 24 several-step requests.
4. Freeze, then run the final check **once**: 120 counter requests, old code against this one, and 32 in measured rooms. It needs zero unsafe moves, zero false "done" and at least as many completed as the old code. **Keep seeds 103000000 to 103000119 and 103100000 onward unseen until then.**
5. The G1 grasp weights are already public as an early download, `grasp-v2.pt` on the [`v0.1.0` pre-release](https://github.com/bede-lau/Morpheus/releases/tag/v0.1.0). Get them with `python pipeline/training/prepare_vision.py --model manipulation`, which checks the SHA-256: `2daabd9de8b01a188a22d4e67e116ba335b2fb3181a57037ff9ba4ffcfef9190`. The tag points at work in progress, so **release the finished version under a new tag** and leave this file where it is.

## Known limits

- Fish, avocado, apple, lemon and flat objects are not part of the release.
- Boxes cannot be lifted in the measured rooms. The reading room's cup needs a separate look there.
- One water bottle move (seed 66000004) stops although nothing touched the bottle: its colour match is 0.177 and the limit is 0.20.
- Several-step requests stay experimental until at least half of the 24 finish.
- The SO-101 is experimental and its weights are not published. See its branch below.
- Hosted pages still send people to a local setup for teaching.
- `scripts/qa-camera167-mac.py` pins the hashes of files that this branch changes on purpose, so one test in `test_sensor_integrity.py` fails. The camera stop itself passed with the pin lifted. **Bede: please decide whether to update the pins.**

## Work that is not in this branch

| Branch | What it holds |
|---|---|
| `issue-31-so101` | Newest SO-101 carrying fixes. On merged code, development scenes with the correct object supplied: 8 of 12 lifts and 19 of 32 moves (cup 7 of 8, sponge 5 of 8, water bottle 7 of 16). The 13 other moves ended in a refusal or stop, and the healthy-lift test drops the lemon. Merging needs both sides kept in `grasp_policy.py` and `test_rig_contract.py` |
| `issue-29-round-4` | More development scenes for the next recognition round; nothing refitted |
| `issue-34-room-actions` | A grip for turned flat objects (fish), and a runner for typed kitchen lifts that has not been run |
| `issue-35-promotion` | Promotion checks. A stand-in passed both stages, which shows only that the path works |
| `issue-37-bundles` | Repair bundles, waiting for a promoted policy |

Issues 29 to 31 and 33 to 37 stay open, because their full goals are not met. Pull requests 26, 32, 39 and 40 are contained here; their review comments still apply.

Start with [the developer handoff](DEVELOPER_HANDOFF.md) for setup, then [the manipulation policy](MANIPULATION_POLICY.md), [recognition](RECOGNITION.md), [measured rooms](MEASURED_ROOMS.md) and [several-step requests](TASK_SEQUENCES.md).
