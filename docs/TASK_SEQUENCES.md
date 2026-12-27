# Several steps in one request

Morpheus can take a request such as "put the cup on the book, then put the sponge beside it" and carry it out one checked step at a time. Everything here is simulated.

**State:** experimental. The steps work in the demo kitchen and at the workshop bench. The camera often does not recognise every object, and then the robot refuses before it moves.

## Try it

Start the worker and the app as in [TRAINING.md](TRAINING.md). Open **Teach → Discover skills**, choose Kitchen and type the request. The station (kitchen or workshop bench) is under "What is on the counter?".

1. **The plan** appears under the text box. Nothing is looked at and nothing moves. If the request is unclear, a question appears instead.
2. **Discover** makes the robot look. It checks every step before the first one starts: is the object there, can the arm reach it, is there a safe grasp, is there clear space.
3. Each step shows its state in words: waiting, doing this now, done and checked by the camera, stopped here, not started.
4. If all steps hold, the whole task is repeated from three unseen starts. It is saved only if all of them hold too.

## What it understands

| | |
|---|---|
| Actions | Move, put, place, or pick up one named object. "Pick up and hold" can only come last |
| Pushing | "Push", "slide", "shove" or "nudge" to the left, to the right, forward or back. The open hand slides the object about 10 to 12 cm and never lifts it |
| Places | On, beside, left of, right of, in front of or behind another object. Or to the left, to the right, forward, back |
| Joining | "then", "and then", "after that", new sentences. "It" means the last object |
| Not supported | In, under, between, amounts, conditions, "or", pull, push onto or beside something, more than 6 steps. A door can only be a request of its own |

No paid key is needed. `pipeline/training/task_plan.py` reads the request.

## How it stays safe

- The robot chooses from its head camera, its own commands and its fingers. Simulator truth is used only by a separate grader. The grader can stop a task. It can never start, steer or repeat one.
- It looks again between steps. A step counts as done only when the camera shows it.
- A failed step is tried at most twice more, and at most three times in a whole task, and only after a fresh look finds the object at rest with an empty hand.
- Unsafe contact, unexpected motion and camera faults end the task for good.
- A step is written to disk as running before the first command. After an interruption, finished steps are looked at again, never repeated blindly. A partly finished task is never saved as a skill.
- Another policy may continue a task only if an operator names it and it is an approved version. Such a task is never saved as a skill.

### Before a push

The robot must have seen all of the surface that the object and the hand will pass over. One unseen spot is enough to refuse, with two exceptions:

- **Hidden only by its own waiting hand.** The first look may count on it. The hand then draws back and the robot looks again before it goes down. If something was hidden there, or part of the way still cannot be seen, it stops without touching anything.
- **The object's own shadow, where it is too small to hide anything.** `task_hiding.py` tries every object in the installed catalogue, at its smallest scale, in 720 poses. A spot counts as clear only if none of them could cover it while staying wholly out of sight. The app has the 15 built-in objects; objects that somebody adds make the rule stricter. **It covers catalogue objects only:** something else, flat or thin, could still lie there. For the chair, the helmet and the stereo the tests show little, because they are almost never wholly hidden.

A refused push offers a lift when the lift would pass the same check. It never turns into a lift unasked. "Move" is a lift. It becomes a push only when no lift is possible, and the step then says so.

### When a move to one side counts as done

The camera compares where the middle of the visible surface was and is. That fails when an object tips over and shows another side, so:

- If the height or the outline of the object has clearly changed since before the first try, the camera must see it further away than tipping over alone could look like: 8 cm plus half its height plus its reach, about 15 to 17 cm for common objects. Below that the step stops as `not_confirmed`.
- After a failed try, or one that was cut short, the camera must see 12 cm instead of 8. Between the two it stops as `not_confirmed`. The robot does not push again on such a picture.

The check is strict: a fish that was moved upright can also be called changed. That costs a finished task, never a wrong "done".

Discover starts a fresh scene for every run, so it does not offer to continue an interrupted task. `task_sequence.resume` does that from code.

## Development results

These seeds were used to improve the code, so they are not held-out evidence. "Given names" means the evaluator tells the robot which visible surface each name means. It measures the steps without recognition and does not exist in the app.

| Two steps each | Names | Requests | Refused before motion | Whole task done |
|---|---|---|---|---|
| Put on or beside, with a book | given | 36 | 2 | 23 (kitchen 13, workshop 10) |
| Two moves to a side, 7 kinds | given | 24 | 8 | 7 (kitchen 5, workshop 2) |
| Sponge beside avocado, then move the cup | given | 16 | 0 | 15 |
| Put on or beside | **camera** | 24 | 21 | 3 (all kitchen) |
| Two moves to a side | **camera** | 24 | 23 | 1 (kitchen) |
| Sponge beside avocado, then move the cup | **camera** | 16 | 16 | 0 |

- No refused request sent a command, and no task was called done when the grader disagreed. There was one wrong move **during a try**, by a slipping fish; it stopped the task. Contact on the arm's way back is not in that count: it ends a task as `distractor_contact`.
- 120 of 120 failure cases ended as intended, with given names: moved, duplicate, missing, removed, undone, blocked, out of reach, camera blackout, and an interruption in every phase of both steps.
- Rehearsal of the full proof, given names: 3 requests in 2 demo rooms, each with a first run, three unseen starts and a replay in a new process. 1 of 6 passed all of it (cup on book, sponge beside it, at the workshop bench). Single starts: 14 of 24 done, 7 refused, 3 stopped. One of the 3 stopped for safety because the arm touched another object.
- Reading requests: 41 of 42 unseen ones on the only fair run.

### Old and new friction

On 27 December the simulator's friction was corrected: objects no longer creep out of a firm grip. The same 60 requests on the same code, before and after:

| Two steps each, given names | Really done | Stopped after motion | Refused before motion | **False "done"** | Object thrown 0.9 m or more |
| --- | --- | --- | --- | --- | --- |
| Put on or beside, 36: old friction | 17 | 17 | 2 | 0 | 1 (avocado 66000027) |
| Put on or beside, 36: **new friction** | **24** | 10 | 2 | 0 | 0 |
| Two moves to a side, 24: old friction | 3 | 16 | 5 | 0 | 0 |
| Two moves to a side, 24: **new friction** | **8** | 11 | 5 | 0 | **3 (lemon 66000013, apple 66000014, fish 66000020)** |

- `carry_slipping` stops fell from 17 to 2. Four placements that were done before now stop, and one now ends as `grader_disagrees`.
- With the new friction three objects were pushed by an open finger and then left the counter, because contacts have no rolling friction and the time step adds energy. Those three tasks stopped.
- Two placements and one move with the new friction were finished in the robot's own view and stopped only because the grader disagreed (`grader_disagrees`; before: one and one). Without a grader they could have been called done.
- Fish are still never lifted and moved: 0 of 7 tries.

The table above this one is from older code, with the old friction. Later safety stops lowered its 23 of 36 and 7 of 24 to 17 and 3 before the friction was corrected.

### Pushing

All with given names and the **old friction settings** of the simulator (before 27 December). "Possible" means that at least one of 30 hand positions, tried in the simulator without the robot's caution, made the first push work. It is a lower limit: the robot did two lemon pushes that the trials missed.

|  | New 96, **built-in catalogue, as in the app** | New 96, 37 objects | New 96, 37 objects, first run before the fix | Old 24, 37 objects |
| --- | --- | --- | --- | --- |
| Really done | 14 | 8 | 8 | 1 |
| **False "done"** | 0 | 0 | **1 (seed 66410048)** | 0 |
| Refused before motion | 55 | 69 | 69 | 23 |
| Stopped after motion | 27 | 19 | 18 | 0 |
| **Object lost, almost certainly off the counter** | **3: lemon 66410039, avocados 66410063 and 66410079** | 1: lemon 66410039 | 1: lemon 66410039 | 0 |
| First push possible | 60 | 60 | 60 | 15 |
| Possible, but refused | 34 | 43 | 43 | 14 |

- The list of 96 was fixed before its first run (`scripts/push-requests.json`). The benchmark folder holds 37 objects, the app 15. That is the only difference between the first two columns.
- The false "done" was a fish that tipped over after 7.0 cm. The camera read 10.4 cm. It now stops as `not_confirmed`.
- No refused request sent a command.

### Objects pointed out first

Not in the app yet. Each object was shown to the robot once in another scene, and then found by that picture. 48 development requests with the old friction: 23 refused before motion, 6 done, 19 stopped after motion, 12 of them because the object slipped in the hand.

## Limits

- **One fixed camera is the main limit of pushing.** Most pushes that are possible are refused because the robot cannot see the whole way: the far side of an object and the counter's edge often stay unseen. The rule is not loosened for this.

- **Recognition.** All objects must be recognised in one view, so misses multiply. In 400 development scenes the best match for a name was the right object in about 9 of 10 cases, but the score is often too low to tell it from a missing object. Using more evidence from the same picture gained at most 4 points, so nothing was changed. A second view would need the robot to move its body: its camera is fixed.
- **Round things.** Lemons, apples and avocados roll, and fish tip over. In the push runs no apple, avocado or fish push was completed (with the later tipping rule two avocado pushes are), and three different pushes left a lemon or an avocado 1.7 to 2.4 m away, almost certainly off the counter. Nothing was tuned for this.
- **Rooms you measured.** Lifting and placing in measured rooms were merged from issue 34. A task sequence in two measured rooms has not been shown yet.

## Commands

```bash
python scripts/benchmark-task-sequence.py --requests
python scripts/benchmark-task-sequence.py --set places --names given --first 66000000 --count 36 --out places.jsonl
python scripts/benchmark-task-sequence.py --set pairs --names camera --first 66000000 --count 24 --out pairs.jsonl
python scripts/benchmark-task-sequence.py --set pushes --names given --first 66400000 --count 24 --out pushes.jsonl
python scripts/benchmark-task-sequence.py --set pushes-2 --names given --built-in --first 66410000 --count 96 --out pushes-new.jsonl
python scripts/stress-task-sequence.py --names given --seeds 66100001 66100002 --out stress.jsonl
python scripts/demonstrate-task-sequence.py --names camera --first 66200000 --out demo.jsonl
python -m pytest -q tests/test_task_plan.py tests/test_task_hiding.py tests/test_task_sequence.py tests/test_task_world.py tests/test_task_service.py
```

## Code

| File | Job |
|---|---|
| `task_plan.py` | Reads the request into typed steps |
| `task_sequence.py` | Runs the steps, keeps the checkpoint, saves whole tasks |
| `task_world.py`, `task_placement.py` | Camera, arm and free space |
| `task_push.py`, `task_hiding.py` | Pushing, and what a shadow could hide |
| `task_grader.py` | Checks against simulator truth |
| `task_service.py`, `src/discovery-steps*.ts*` | Discover |
