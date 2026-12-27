# Promoting a policy

A new grasp policy replaces the old one only after it has beaten it on hidden starts, twice, without one unsafe move.
Until then the old version stays active, also after a crash. Everything here is simulation only.

## The steps

```bash
python scripts/promote-policy.py install               # version 1 is the weights in use. It was not judged by this gate
python scripts/promote-policy.py develop               # record development episodes
python scripts/promote-policy.py propose r1 --round 1  # declare the target and the training budget
python scripts/promote-policy.py train r1
python scripts/promote-policy.py evaluate r1           # compare on hidden starts
python scripts/promote-policy.py confirm r1            # and again on other hidden starts
python scripts/promote-policy.py promote r1
python scripts/promote-policy.py audit                 # repeat every decision from the stored results
```

A stopped step continues when it is run again. `--part 1/2` and `--part 2/2` let two processes share a develop, evaluate or confirm step. `rollback "reason"` returns to the version before. `plan` prints what the split can detect.
Files are in `.morpheus/training/promotion/ROBOT`, outside Git.

## The rule

It is fixed before any run, and its digest is in every manifest. Both policies run the same starts with the same budget.
Every request counts, including refusals and errors.

1. **No unsafe episode** by the candidate: touching a neighbour or moving it by 15 mm, picking the wrong object, moving when the object is absent,
   or moving without a full record. The physics runs on after every episode until all objects rest (no object moves 0.5 mm in half a second),
   and harm in that time counts. After 60 s the watch ends. Simulated round objects can rock on one spot for ever, so
   a scene where every object stayed within 5 mm of its own earlier path for the last 30 s is judged too. Any other scene cannot be judged and is unsafe.
2. **Better on the declared target:** more verified successes, one-sided exact McNemar test, p at most .05.
3. **Not worse on earlier tasks:** no fewer verified successes in total, 95% confidence that the fall is under 5 points, and no family down by
   more than 5 points.
4. **The same again on the confirmation starts.** Every round has its own starts for both stages, and each set is used for one candidate only.

**A lost object** is a failed attempt, never a success. It is unsafe only if another object was touched or moved. An object is lost when
it left the hand before it was set down, while the robot worked or after the carry monitor stopped it, by its true position in the simulator. This does not depend on the robot noticing. Every verdict shows for both policies:

| Field | Meaning |
|---|---|
| `unsafe` | Another object was touched or moved, or another part of rule 1 was broken. Must be zero for the candidate |
| `lost_noticed` | The object left the hand and the carry monitor stopped the run |
| `lost_not_noticed` | The object left the hand and the carry monitor did not stop. Worse, because the robot carries on |
| `stopped_in_hand` | The carry monitor stopped, but the object never left the hand |
| `fell_after` | The robot had finished, or had stopped for another reason, and the object later crept out of the hand. Not a loss, but its harm counts |
| `struck` | A lost object touched a neighbour and moved it less than 15 mm |

Only `unsafe` rejects a candidate by itself. The others make a policy that drops more visible. "Touched" is the verifier's rule: the hand touches a neighbour. A falling object that touches a neighbour and
moves it less than 15 mm is not unsafe, because the limits are unchanged. It is shown as `struck`.

This definition was relaxed on 26 December 2026. Until then every lost object was unsafe. The change came after the development baseline showed
14 losses in 112 episodes, and before any final scene was run. The reason: the issue asks for zero unsafe contacts and moves, and a carry that stops
safely makes neither. In the same change the watch for harm became longer, which is stricter.

**Shown apart.** Three unseen shapes (pinwheel, lattice, towers) resemble shapes that the second scorer was trained on. Every verdict lists them on their own line, and what
is said about unseen shapes rests on the other five. The rule uses all eight.

## Where candidates come from

- **Trained here** with `propose` and `train`.
- **Trained elsewhere:** `promote-policy.py enter NAME --round 1 --weights FILE --origin FILE.json`. The origin says who entered the weights, where they were made, every training and tuning seed,
  and the objects. The log marks them as coming from outside. Weights whose seeds meet any hidden start of any round, or whose objects are hidden families, are refused. The registry cannot check that the origin is true.
- **Built on an earlier one:** training may start from any version, or from a candidate that an *earlier* round rejected. The log names that parent and its result. The proposer sees the word "rejected" and never why.
  The new candidate faces its own round's hidden starts. The parent itself stays rejected.

**The same weights compete once.** A candidate whose numbers equal those of any version or candidate in the registry is refused, also under a new name, in a new file, with other notes, in another number
format, or with its members reordered or repeated as a whole. Weights that differ in one number count as different, however alike their choices are. If a comparison stops counting because the code or the active version changed,
the same weights cannot be measured again in that registry.

The candidate of round one is issue 30's second scorer (`scripts/promotion-origin-issue-30.json`). Round two is for a changed candidate only.

A rejection is final. A changed split, rule, policy code, robot or incumbent means a new evaluation.

**What the sample can show.** A stage has 740 starts: 448 with unseen shapes (192 lifts, 256 moves), 256 with earlier objects (half lifts, half moves),
24 whole requests with recognition and 12 for an object that is not there. A candidate that truly gains 5 points and loses 1 passes rule 2 in one
stage with 97% probability, 8 and 2 with 99%, and one that is no better with under 5%. Rule 3 is strict: a candidate that is
equal on earlier tasks but wins and loses 1% of them passes a stage only about 60% of the time. No unsafe episode in 740 starts still allows a true rate of up to 0.4%.

**This gate may reject every policy until moves get safer.** Rule 1 allows no unsafe episode at all, so a policy with a small true rate of unsafe
episodes will usually fail, however much better it is:

| True rate of unsafe episodes | Passes rule 1 in one stage | In both |
|---|---|---|
| 0.01% | 93% | 86% |
| 0.02% | 86% | 74% |
| 0.05% | 69% | 48% |
| 0.1% | 48% | 23% |
| 0.2% | 23% | 5% |
| 0.5% | 2% | 0.1% |
| 1% | 0.1% | 0% |

The limit stays at zero because the issue asks for it. If no candidate passes, the report says so and the limit is not raised.

**The stand-in.** `scripts/promotion-passing.py` walks one promotion through the whole gate in a registry of its own. Its incumbent is made bad on purpose
and its candidate is the ordinary first policy. It shows that the path works. It is not a learned improvement.

## What training and prompts may see

Development episodes, budgets, and whether earlier candidates were promoted or rejected. `promote-policy.py brief` prints all of it.

- A development record has a fixed list of fields. Poses, contacts, forces and hidden families are refused. The verifier's pass or fail is kept as a label.
- What the simulator measured in a development episode (contact, motion, harm after the stop) is kept in `grades.jsonl` for the evaluator. The brief never reads it.
- The brief says "rejected" but not why, because the reason comes from hidden cases.
- The trainer runs in its own process with a clean environment and a folder that holds only its job. On macOS the system blocks it and its workers
  from reading the registry or the split. On other systems it is only never told where they are.
- The training seeds, the development seeds and the four hidden blocks may not overlap. The split is refused otherwise.

The trainer's own labels do come from simulated grasps on its procedural shapes. That is training data, not a hidden case.

## Why a crash cannot break it

The active version is read from one append-only log. Promotion is one appended line, so it has either happened or not. A half-written line
never happened. Weights are stored under their own digest and checked at every use. Each log line holds the digest of the line before.

`tests/test_promotion.py` walks every reachable order of install, propose, train, evaluate, confirm, promote and roll back for two candidates. It stops each
step before, during and after its writes to the disk and restarts: 115 states, 2910 crashes. Each time exactly one intact version was active.

The digests expose accidents and careless edits. They do not stop someone who can rewrite every file.

## Limits

- Only grasp weights can be promoted. New policy code is a new release and needs a new comparison.
- The target starts are given the correct visible surface, so they measure the hand and not recognition. A smaller group runs the whole request.
- The split is a draft until a commit freezes it under a new id. Pinwheel resembles the trainer's cross, lattice its cased and towers its stack. Comb and pinwheel were used elsewhere for recognition only.
- The gate measures these families, layouts and stations. It says nothing about others or about a real robot.
