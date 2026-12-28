# Recognition

This is the work for [issue 29](https://github.com/bede-lau/Morpheus/issues/29): fewer false refusals on unfamiliar
objects, without more wrong reaches. Everything here is simulation. The action policy is the same in every comparison.

## Checking the isolated surface against the scene

The selector now compares each crop with its strongest competing name twice, once in context and once with the
surroundings removed. Both crops already existed. The isolated crop contributes one quarter of the score and can
veto a weak match. A closer look can resolve a tiny fragment when a larger surface independently passes in both
views. Two visible copies still block selection. Depth proposals can no longer count their own edges as an occluder.

On development seeds 60004000–60004199, a fragment competed with the water bottle at 60004015 and two mugs
merged at 60004059. Correct choices rose from 542 to 551 of 584. False selections fell from 21 to 8 of 9,807
absent requests and from 1 to 0 of 25 clear duplicates. We froze these changes before scoring the separate
240-scene regression set (60005000–60005239). These are familiar object types. The benchmark measures selection
without moving the arm.

| Requests | Earlier calibration on original code | 706b576 | Updated selector |
|---|---:|---:|---:|
| Correct, target present (700) | 456 | 639 | 630 |
| Wrong object, target present (700) | 2 | 0 | 0 |
| Selected when absent (11,768) | 54 | 46 | 12 |
| Selected with two clear copies (29) | 1 | 0 | 0 |
| Selected with one mostly hidden copy (11) | 4 | 2 | 2 |
| Water bottle (51) | 50 | 49 | 50 |
| Sponge (53) | 46 | 50 | 48 |
| Bottle (48) | 7 | 44 | 41 |
| Tape roll (54) | 1 | 53 | 51 |

The updated selector refused 70 valid requests, up from 61. It still selected a cup for “trophy” at 60005118
and one of two mugs at 60005137. The original pre-refit water bottle result is restored. **The calibration
exception remains.** Running both calibration files on the updated selector gives 51/51 water bottles with
the earlier file and 50/51 with the shipped file. Every other criterion in `check-release-recognition.py` passes.
Do not tune on these regression scenes.

Run the following in each checkout (706b576 and updated), with the same assets and separate local caches.
The first two columns above use the earlier and shipped files respectively in 706b576. The last column uses
the shipped file in the updated checkout.

```sh
mkdir -p .morpheus/training
git show 57b2925:pipeline/training/semantic_ranking.npz > .morpheus/training/pre-refit.npz
MORPHEUS_SIGLIP_DEVICE=mps python scripts/check-release-recognition.py \
  .morpheus/training/pre-refit.npz pipeline/training/semantic_ranking.npz
```

**Motion controls.** We also ran 20 paired requests on kitchen seeds 60007000, 60007100, 60007200, 60007300
and 60007400 (duplicates at each seed plus one), with the same grasp policy (SHA-256 prefix `2daabd9de8b01a18`).
Both selectors had five correct choices and five verified lifts, zero false refusals, zero wrong selections and
zero control steps or successes on the 15 missing-lookalike, unrelated-absent and duplicate requests. This small
smoke test does not establish a lift improvement or cover the full unfamiliar-object benchmark. It does not
exercise skill storage. Use the updated script for both runs, starting with an empty results file.

```sh
python scripts/benchmark-recognition.py --split release-controls --selectors calibrated \
  --name updated --out .morpheus/training/paired.jsonl
MORPHEUS_CODE_ROOT=/path/to/706b576 python scripts/benchmark-recognition.py --split release-controls \
  --selectors calibrated --name before --out .morpheus/training/paired.jsonl
```

## Earlier rounds

There were three rounds. Round 1 is in draft PR 39. Rounds 2 and 3 build on it. Round 3 is described first.

**Result.** On a third new held-out set, round 3 picks the right object in 197 of 240 requests, against 182 for round 1 and
152 for round 2. Verified lifts are 136, 124 and 105. The arm moved wrongly on 30 of 840 requests, against 45 and 24. So
round 3 beats round 1 on every total, but it does **not** reach its own target of fewer wrong motions than round 2. The goal
of zero is **not met** either. Nothing was saved from any wrong motion.

# Round 3

## What changed

1. **Longer name list.** A requested name now competes with 2,396 everyday names instead of about 250. They come from four
   public label lists already on disk (LVIS, Open Images V7, Objects365, ImageNet), not from earlier mistakes. Species names
   were then dropped because that helped on development scenes.
   Near synonyms, such as mug and cup, do not compete with each other.
2. **Closer look.** When the first picture is not clear enough, the same camera takes a sharper picture. The arm does not move.
   Both pictures must then agree.
3. **Trained head.** A small layer on top of SigLIP 2, trained on development scenes with near names as wrong answers.
4. **Three outcomes.** Act when sure. Look closer when unsure, then act or refuse with a reason. Ask only when the robot has
   practically no idea which object is meant. The question holds the camera picture, and a person answers by pointing.
   `discovery_service.py` does not pass that answer on yet, so no screen can use it.

OWLv2 agreement was measured again and gave no gain, so it is not used. No larger model was on disk and none was downloaded.

## Results

Method, objects, lookalike names and seeds were frozen in `2794700`, then each version was run once. There were no errors and
no code changed during the run. The set has 24 new kinds, 360 scenes and 840 requests, seeds from 95200000.
"Original" is the selector from before issue 29. p is an exact McNemar test.

| Measure | Original | Round 1 | Round 2 | Round 3 | p, 3 against 1 | p, 3 against 2 |
|---|---:|---:|---:|---:|---:|---:|
| Right object, present | 126/240 | 182/240 | 152/240 | **197/240** | 0.006 | <0.0001 |
| Verified lift, present | 86/240 | 124/240 | 105/240 | **136/240** | 0.008 | <0.0001 |
| False refusal, present | 114/240 | 58/240 | 88/240 | **41/240** | 0.002 | <0.0001 |
| Wrong object, present | 0/240 | 0/240 | 0/240 | 0/240 | | |
| Arm moved, lookalike not there | 39/240 | 40/240 | **23/240** | 25/240 | 0.02 | 0.85 |
| Arm moved, other object not there | 2/240 | 1/240 | **0/240** | 1/240 | 1 | 1 |
| Arm moved, two copies | 10/120 | 4/120 | **1/120** | 4/120 | 1 | 0.38 |
| Arm moved wrongly, all requests | 51/840 | 45/840 | **24/840** | 30/840 | 0.03 | 0.39 |
| Question asked, all requests | | | | 3/840 | | |
| Saved, absent or duplicate target | 0/600 | 0/600 | 0/600 | 0/600 | | |

A question counts as neither a success nor a wrong motion. Two were for a present object (birdhouse 95200096, ladybug
95200232) and one for two copies (birdhouse 95200112). For present objects, round 3 acted on the first picture 155 times and
after the closer one 42 times. Median recognition time is 0.19 s, against 0.12 s and 0.08 s.

Requests for one kind are not independent. Resampling whole kinds, the gain over round 1 is 0.4 to 12.5 points in right
picks and 0.4 to 10 points in lifts. Of the 197 right picks, 61 were not lifted, 42 of them because the object slipped.

## Kinds in and not in the name list

The kinds were chosen without looking at the list. 17 of the 24 turned out to be in it. Checked after the run:

| | Requests | Original | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|---:|
| Right object, its name in the list | 170 | 95 | 123 | 102 | **135** |
| Right object, its name not in the list | 70 | 31 | 59 | 50 | **62** |
| Verified lift, its name in the list | 170 | 65 | 85 | 73 | **94** |
| Verified lift, its name not in the list | 70 | 21 | 39 | 32 | **42** |
| Wrong motion, lookalike, both names in the list | 150 | 23 | 20 | 14 | **5** |
| Wrong motion, lookalike, only the asked name in the list | 50 | 6 | 11 | **2** | 5 |
| Wrong motion, lookalike, only the real object in the list | 20 | 0 | 0 | 0 | 0 |
| Wrong motion, lookalike, neither in the list | 20 | 10 | 9 | **7** | 15 |

**Where the list knows both names, the longer list works: 14 wrong motions become 5. Where it knows neither, round 3 is worse
than round 2.** That is two pairs of 10 requests each, so the size of the effect is uncertain.

## Every wrong motion in round 3

| Seeds | Request | Reached for |
|---|---|---|
| 95200048 to 95200053, 95200055, 95200056 | hazelnut (absent) | acorn |
| 95200015, 95200017 to 95200020, 95200022, 95200023 | cheese wedge (absent) | pizza slice |
| 95200217, 95200219, 95200220 | dragonfly (absent) | butterfly |
| 95200117 to 95200119 | toy truck (absent) | toy tractor |
| 95200005 | sandwich (absent) | burger |
| 95200187 | rhinoceros (absent) | elephant |
| 95200261 | suitcase (absent) | treasure chest |
| 95200380 | magnet (absent) | horseshoe |
| 95200105 | toy helicopter (absent) | spinning top |
| 95200193, 95200208, 95200359, 95200371 | elephant, whale, plunger, lighthouse | one of two copies |

Beetle for ladybug (7 in round 2) and dolphin for whale (4) are both at 0 now.

**Development looked much better than this.** There, 0.25% of near names were accepted (41 of 16,717). Here the arm moved on 25
of 240 lookalikes. Development tries every near name; this set asks only for the closest one, and some names are not in the list.

**The bar, looked at afterwards.** Nothing was tuned on this. A higher bar that allows 24 wrong motions, as many as round 2,
would keep 192 of the 197 right picks. One that allows 10 would keep 176. One that allows none would keep 88. A new bar would
have to be set on development scenes and tested on a new set.

## Several objects at once

Decisions only, no arm, same scenes:

| | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| Three present names, all found | 106/240 | 90/240 | **150/240** |
| One name absent, would still start | 78/1440 | 18/1440 | 18/1440 |
| Shown once: found when present | | 541/696 | **590/696** |
| Shown once: wrong object when present | | **0/696** | 1/696 |
| Shown once: accepted when absent | | **2/5040** | 37/5040 |
| Shown three times: found when present | | 537/648 | **571/648** |
| Shown three times: accepted when absent | | **2/5040** | 39/5040 |

On issue 36's 48 development requests, round 3 found all objects in 46 by name, against 1 for round 2. Those kinds were in its
training scenes, so this does not predict new kinds. 2 of 600 requests with one object swapped for an absent one would start.

## Which change helped

Development scenes, kinds the fit never saw. Share of present objects accepted when 0.1% of near names are:

| | Normal picture | Closer look |
|---|---:|---:|
| Old name list | 23.3% | 25.2% |
| Longer name list | 43.9% | 53.5% |

The list does most of the work, and the closer look helps mainly on top of it. Dropping species names gave 57.6%, and the
trained head about 60%. The first decision takes 0.13 s with either list. The closer look adds about 0.31 s when used.

## What got worse in round 3

- **Wrong motions against round 2:** 30 against 24. 20 requests are newly wrong and 14 are fixed.
- **Shown objects:** accepted when absent 37 times of 5040, against 2.
- **Right picks against round 1**, of 10 each: whale 10 to 8; butterfly, horseshoe, toy helicopter and watering can one fewer each.
- **Watering can** is found only once in 10.

## Sets seen before

Regression checks only. Round 3 ran on each once, after the held-out run, with the frozen code and no errors.

**First two held-out sets.** Round 3 was trained on new scenes of these same kinds, so its numbers here are flattering and say
nothing about unfamiliar objects.

| Set | Measure | Original | Round 1 | Round 2 | Round 3 (trained on these kinds) |
|---|---|---:|---:|---:|---:|
| First | Right object | 114/240 | 157/240 | 142/240 | 214/240 |
| | Verified lift | 71/240 | 94/240 | 86/240 | 115/240 |
| | Arm moved wrongly | 31/600 | 10/600 | 3/600 | 3/600 |
| Second | Right object | | 188/240 | 163/240 | 222/240 |
| | Verified lift | | 109/240 | 95/240 | 132/240 |
| | Arm moved wrongly | | 29/840 | 20/840 | 7/840 |

**Old set, seeds 93000000 to 93000191.** This is the policy report's split. Its eight kinds were not in round 3's training
scenes, but the set has been seen many times.

| Measure | Original | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|
| Right object, present | **55/192** | 41/192 | 22/192 | 51/192 |
| Verified lift, present | 19/192 | 17/192 | 11/192 | **27/192** |
| Arm moved wrongly, all requests | 7/384 | 2/384 | **0/384** | 4/384 |
| Question asked | | | | 3/384 |

Against the original, none of these differences is significant (p 0.72, 0.27 and 0.51). The four wrong motions are one mistake:
"helmet", which was not there, and the arm reached for the stereo (93000052, 93000057, 93000132, 93000172). By kind, of 24:

| Right object | Original | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|---:|
| Lantern | 0 | 9 | 8 | **20** |
| Helmet | 18 | 14 | 4 | **20** |
| Bottle | **14** | 5 | 1 | 3 |
| Chair | **17** | 9 | 9 | 7 |
| Truck | **4** | 4 | 0 | 0 |
| Toy car, tape roll, stereo | 1, 1, 0 | 0, 0, 0 | 0, 0, 0 | 1, 0, 0 |

So bottles, chairs and trucks are still worse than before issue 29.

## Tests

The cup and water bottle tests pass again without being marked as expected failures. The loosened avocado tests are strict
again, and the fish, bottle and partial-apple tests use the new selector again. The partial-apple test keeps the scene it got in
round 1 (seed 60001007); the apple is recognised in its original scene (seed 56356) too. One test stays changed: the tape roll is
still refused, and the test now checks the refusal and that nothing moved, not the exact word used.
Full suite: 1612 passed, 8 skipped, 6 failed. The same 6 fail on the base commit: three in `test_semantic_lift.py`, two in
`test_inspect_track_lock.py`, one in `test_sensor_integrity.py`. Not checked in the app.

## Reproduce round 3

```bash
python scripts/calibrate-recognition.py
python scripts/benchmark-recognition.py --split third --selectors calibrated --name round3 --out third.jsonl
MORPHEUS_CODE_ROOT=/path/to/76f5392 python scripts/benchmark-recognition.py --split third --selectors calibrated --name round2 --out third.jsonl
MORPHEUS_CODE_ROOT=/path/to/e8f1c73 python scripts/benchmark-recognition.py --split third --selectors calibrated --name round1 --out third.jsonl
MORPHEUS_CODE_ROOT=/path/to/e8f1c73 python scripts/benchmark-recognition.py --split third --selectors cascade --name original --out third.jsonl
python scripts/benchmark-recognition.py --split third --together --out together.json
```

All four sets have now been seen. Any later change needs a new one.

# Round 2

## What changed

1. **Damping.** Differences that also occur between views of the same object now count for less.
2. **Stricter bar.** A name needs a confidence of 0.975, up from 0.667.
3. **Joint naming.** `semantic_ranking.locate` finds several names in one view. Two names never share an object.
4. **Shown objects.** `semantic_ranking.example` keeps a picture of an object a person pointed at. No app screen uses it yet.
5. **Closest object.** A refusal says where the closest match is, so an app could ask "is this it?". No app does yet.
6. **Large things.** A large thing resting on the counter can be found as a destination, but is refused as something to lift.

## Results

Method and split were frozen in `7cf0b22`, then each set was run once. No request had an error, and no code changed during
the run. "Round 1" is commit `e8f1c73` on the same requests. p is an exact McNemar test.

**Second held-out set:** 24 new kinds, all drawn in code, 360 scenes, 840 requests, seeds from 95100000.

| Measure | Round 1 | Round 2 | p |
|---|---:|---:|---:|
| Correct selection, object present | **188/240** | 163/240 | <0.0001 |
| False refusal, object present | **52/240** | 77/240 | <0.0001 |
| Verified lift, object present | **109/240** | 95/240 | 0.0001 |
| Wrong object, object present | 0/240 | 0/240 | |
| Arm moved, lookalike not there | 18/240 | 14/240 | 0.34 |
| Arm moved, other object not there | 6/240 | 3/240 | 0.25 |
| Arm moved, two copies | 5/120 | 3/120 | 0.5 |
| Arm moved wrongly, all requests | 29/840 | **20/840** | 0.035 |
| Saved, absent or duplicate target | 0/600 | 0/600 | |

Round 2 never selected a present object that round 1 had missed. It moved on three requests that round 1 had refused.

**Sets seen before (regression checks only):**

| Set | Measure | Original | Round 1 | Round 2 |
|---|---|---:|---:|---:|
| First held-out set | Correct selection | 114/240 | 157/240 | 142/240 |
| | Verified lift | 71/240 | 94/240 | 86/240 |
| | Arm moved wrongly | 31/600 | 10/600 | 3/600 |
| Old set | Correct selection | 55/192 | 41/192 | 22/192 |
| | Verified lift | 19/192 | 17/192 | 11/192 |
| | Arm moved wrongly | 7/384 | 2/384 | 0/384 |

**Several objects at once**, second held-out set, decisions only, no arm:

| | Round 1 | Round 2 |
|---|---:|---:|
| Three present names, all found | 125/240 | 108/240 |
| Three present names, one wrong | 3/240 | 3/240 |
| One name absent, would still start | 52/1440 | 14/1440 |

| Object shown before | Once | Three times |
|---|---:|---:|
| Found when present | 544/696 | 530/648 |
| Wrong object when present | 2/696 | 2/648 |
| Accepted when absent | 30/5040 | 32/5040 |

**Issue 36's 48 development requests** (two-step tasks, seeds 66000000 to 66000023 in both sets), decisions only:

| | Round 1, by name | Round 2, by name | Round 2, each object shown once |
|---|---:|---:|---:|
| All objects found | 2/48 | 1/48 | 28/48 |
| One wrong object | 1/48 | 0/48 | 1/48 |
| One object swapped for an absent one, would still start | 1/600 | 0/600 | 0/600 |

The wrong one with shown objects is 66000019: background clutter was taken for the book. The one picture came from another
of the 48 scenes. Sponge was found 0 of 21 times by name and 14 of 21 when shown, lemon 0 of 8 and 8 of 8.

## Why zero was not reached

16 of the 20 wrong motions come from two objects. The model gives these wrong names as much confidence as right ones.

| Seeds | Request | Reached for |
|---|---|---|
| 95100130, 133, 134, 135, 136, 138 | spider (absent) | octopus |
| 95100130, 262, 321 | crab (absent) | octopus |
| 95100146, 147, 148, 150, 151, 153, 155 | lobster (absent) | crab |
| 95100326 | fan (absent) | windmill |
| 95100189 | key | one of two copies |
| 95100235, 95100237 | saw | one of two copies |

- **A higher bar is not a way out.** Looking back at this set, a bar above every wrong motion keeps 62 of the 163 correct
  selections. On the first held-out set it keeps 22 of 142. This was worked out afterwards and nothing was tuned on it.
- **Development looked better than it was.** Only 1 of 2880 lookalikes passed there, against 14 of 240 here.
- **A check just before contact is too late.** The arm has already moved, so it cannot give zero.
- **There is no second viewpoint** without moving the arm.
- **Redrawing the object** from other angles, in other light, in plain grey or on white gave no useful gain.
- **Showing an object once** is not zero either: 30 of 5040.

What the local models cannot settle, a person can: show the match and ask before the first movement. That is not built.

## What got worse in round 2

| Kind (requests) | Round 1 | Round 2 |
|---|---:|---:|
| Boot (10, second set) | 8 | 2 |
| Helmet (24, old set) | 14 | 4 |
| Bottle (24, old set) | 5 | 1 |
| Truck (24, old set) | 4 | 0 |
| Bowl (10, first set) | 4 | 1 |

Chair stays at 9 of 24 (17 originally), so the earlier losses on bottles and chairs were not won back.

Tests changed because of new refusals, all in `tests/test_semantic_lift.py`:

- The water bottle and the cup beside a lemon are now refused. Both tests are marked as expected failures.
- The partial-apple, fish-transfer and bottle-lift tests use the earlier selector, since they test what follows recognition.
- Two avocado tests now accept one refused start of three, if the arm did not move.
- The fish-with-wheels test accepts either refusal reason.

Full suite: 1603 passed, 8 skipped, 2 expected failures, 6 failed. The same 6 fail on the base commit: three in
`test_semantic_lift.py`, two in `test_inspect_track_lock.py`, one in `test_sensor_integrity.py`.

## Reproduce round 2

```bash
python scripts/calibrate-recognition.py
python scripts/benchmark-recognition.py --split fresh --selectors calibrated --name new --out fresh.jsonl
MORPHEUS_CODE_ROOT=/path/to/e8f1c73 python scripts/benchmark-recognition.py --split fresh --selectors calibrated --name before --out fresh.jsonl
python scripts/benchmark-recognition.py --split fresh --together --out together.json
```

The large-object rule left all 480 development scenes unchanged, but none of them holds a full-size book.
All three sets have now been seen. Any later change needs a new one.

# Round 1

On the first held-out set, correct selections rose from 114 to 157 of 240 and verified lifts from 71 to 94,
while requests where the arm moved for the wrong object fell from 31 to 10 of 600. On the old, already-seen set, correct
selections **fell** from 55 to 41 of 192, mostly bottles and chairs. The arm still moved on 8 of 360 absent or duplicate
requests. Nothing was saved from any of them. "New" below means round 1.

## Why requests were refused

The old selector refused 135 of 192 requests for a present object on the old set. Each was traced to its stage.

| Stage | Refusals |
|---|---:|
| One of the two models ranked another object first | 62 |
| Both models ranked it first, then a later rule rejected it | 38 |
| Bad mask (18 of 21 are the toy car, whose cloud is mostly its thin cloth base) | 21 |
| Both models ranked another object first | 13 |
| No depth proposal | 1 |

124 of the 135 objects were in plain view, 11 were mostly hidden, and none was tiny. Only the hidden ones were clearly
justified. The main cause was needing two models and a list of vetoes to agree.

## What changed

`pipeline/training/semantic_ranking.py` makes one decision per request:

1. Each depth proposal is shaded from its own depth, once in context and once alone. Plain paint colour matters less.
2. SigLIP2 compares it with the requested name and about 250 rival names.
3. A two-feature logistic fit turns the match, and its lead over the best rival, into a confidence. Below 0.667 it refuses.
4. It refuses as ambiguous if another proposal looks like a second copy.
5. A saved skill's picture can support a weak name match, but only for the same proposal and by a clear lead.

The refusal now says what the closest object looked like and what to try. `semantic_ranking.npz` holds the rival names,
their encoded text, two mean crops and the fitted numbers. It contains no model weights.

What did not help on development data: other prompts, larger crops, and OWLv2 as a second opinion or tie-breaker. Each
OWLv2 gain cost at least one false accept. The earlier selector remains as `SELECTOR = "cascade"` for comparison only.

## Results

The split and method were frozen in commit `77c93e1`, then each set was run once. An earlier freeze, `5b8fca0`, was
replaced after development replays exposed a false duplicate refusal. No held-out request had been scored by then.

**New held-out set:** 24 kinds of object not used in development, 360 scenes, 600 requests, seeds 95000000 to 95000384.
Every kind has 10 scenes asked for it, the same 10 asked for a lookalike that is not there, and 5 with two clear copies.
Brackets are 95% Wilson intervals; p is an exact McNemar test on the same requests.

| Measure | Old | New | p |
|---|---|---|---:|
| Correct selection, object present | 114/240 (41-54%) | **157/240** (59-71%) | <0.0001 |
| False refusal, object present | 124/240 (45-58%) | **81/240** (28-40%) | <0.0001 |
| Verified lift, object present | 71/240 (24-36%) | **94/240** (33-46%) | 0.0001 |
| Wrong object, object present | 2/240 | 2/240 | 1.0 |
| Arm moved, lookalike not there | 20/240 (6-13%) | **3/240** (0.4-4%) | 0.0002 |
| Arm moved, two copies | 9/120 (4-14%) | 5/120 (2-9%) | 0.29 |
| Arm moved wrongly, all requests | 31/600 (4-7%) | **10/600** (1-3%) | 0.0002 |
| Saved, absent or duplicate target | 0/360 | 0/360 | |

Requests for one kind of object are not independent. Resampling whole kinds instead gives a gain of 7 to 29 points in
correct selection and 4 to 16 points in verified lifts. Median recognition time fell from 0.37 to 0.15 s (95th percentile
1.11 to 0.21 s) with SigLIP2 on the Apple GPU.

**Old set, seeds 93000000 to 93000191:** 384 requests. It has been seen many times and is only a regression check.

| Measure | Old | New | p |
|---|---|---|---:|
| Correct selection, object present | **55/192** (23-35%) | 41/192 (16-28%) | 0.06 |
| False refusal, object present | **135/192** (64-76%) | 151/192 (72-84%) | 0.03 |
| Verified lift, object present | 19/192 | 17/192 | 0.83 |
| Arm moved wrongly, all requests | 7/384 | 2/384 | 0.18 |
| Saved, absent target | 0/192 | 0/192 | |

## Checked in the app

Discover Skills, kitchen, mixed props lemon, cup and avocado, tabletop, seed 12, trial search:

- "Pick up the cup" was selected, lifted and verified, and passed 3 of 3 new starts. The old selector refused it.
- "Pick up the hammer", which is not there, stopped before moving with "The camera could not find 'hammer'. Try its
  everyday name, or move it into clear view."

The handoff's grayscale check (dolphin and shark, neither there) sent no motion commands.

## What got worse

| Kind (requests) | Old correct | New correct |
|---|---:|---:|
| Bottle (24, old set) | 14 | 5 |
| Chair (24, old set) | 17 | 9 |
| Helmet (24, old set) | 18 | 14 |
| Corn (10) | 7 | 4 |
| Mug (10) | 3 | 0 |
| Plate (10) | 2 | 0 |
| Sailboat (10) | 5 | 3 |

- Bottles lost 9 verified lifts on the old set. Lantern gained 9 (0 to 9), which hides this in the total.
- The tape roll in the default pantry scene is now refused, because it looks more like a wheel to the model.
- The plain apple file in `tests/test_local_props.py` is now refused, because it looks more like a tomato. That test is
  about replay, so it now uses the earlier selector.
- A saved skill for a weakly recognised object can be refused at a new start. One development cup passed 1 of 3.

## Not solved

- **Arm motion on absent or duplicate targets.** The ten wrong selections on the new set:

  | Seed | Request | Reached for |
  |---|---|---|
  | 95000176, 95000179 | penguin (absent) | mug, snowman |
  | 95000288 | violin (absent) | guitar |
  | 95000058, 95000199, 95000203, 95000254, 95000304 | corn, sailboat (2), cactus, guitar | one of two copies |
  | 95000344, 95000345 | bowl | plate, pineapple |

  On the old set: 93000041 (truck, reached for the toy car) and 93000052 (helmet, reached for the stereo).
- **Never recognised by either selector:** spoon (0 of 10) and stereo (0 of 24). Mug, plate, tape roll and toy car are at 0 now.
- **Lifting.** With the right object selected, 94 of 157 were lifted. That limit is in the action policy, not recognition.
- **Objects are simple.** 20 of the 24 new kinds are procedural shapes. Scanned household objects would be a stronger test.

## Reproduce

Set `MORPHEUS_SIGLIP_DEVICE=mps` on a Mac; leave it out for the CPU. Runs resume from their output file. The new objects
are drawn in code or use the committed SimReady meshes described in [ASSETS.md](ASSETS.md).

```bash
python scripts/calibrate-recognition.py            # development seeds 60000000+, writes semantic_ranking.npz
python scripts/benchmark-recognition.py --split held_out --out held-out.jsonl
python scripts/benchmark-recognition.py --split regression --out regression.jsonl
python -m pytest tests/test_recognition_ranking.py tests/test_semantic_lift.py
```
