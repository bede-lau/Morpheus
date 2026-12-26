# Recognition

This is the work for [issue 29](https://github.com/bede-lau/Morpheus/issues/29): fewer false refusals on unfamiliar
objects, without more wrong reaches. Everything here is simulation. The action policy is the same in every comparison.

**Result.** On a new held-out set, correct selections rose from 114 to 157 of 240 and verified lifts from 71 to 94,
while requests where the arm moved for the wrong object fell from 31 to 10 of 600. On the old, already-seen set, correct
selections **fell** from 55 to 41 of 192, mostly bottles and chairs. The arm still moved on 8 of 360 absent or duplicate
requests, so the goal of zero is not met. Nothing was saved from any of them.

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
their encoded text, two mean crops and the three fitted numbers. It contains no model weights.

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

The held-out set has now been seen. Any later change needs a new one.
