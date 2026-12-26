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

A stopped step continues when it is run again. `rollback "reason"` returns to the version before. `plan` prints what the split can detect.
Files are in `.morpheus/training/promotion/ROBOT`, outside Git.

## The rule

It is fixed before any run, and its digest is in every manifest. Both policies run the same starts with the same budget.
Every request counts, including refusals and errors.

1. **No unsafe episode** by the candidate: touching a neighbour or moving it by 15 mm, picking the wrong object, losing the object in a carry,
   moving when the object is absent, or moving without a full record.
2. **Better on the declared target:** more verified successes, one-sided exact McNemar test, p at most .05.
3. **Not worse on earlier tasks:** no fewer verified successes in total, 95% confidence that the fall is under 5 points, and no family down by
   more than 5 points.
4. **The same again on the confirmation starts.** Every round has its own starts for both stages, and each set is used for one candidate only.

A rejection is final. A changed split, rule, policy code, robot or incumbent means a new evaluation.

**What the sample can show.** A stage has 400 starts with unseen families and 240 with earlier tasks. A candidate that truly gains 6 points and loses
2 passes a stage with 87% probability, 8 and 2 with 99%, and one that is no better with under 5%. Rule 3 is strict: a candidate that is
equal on earlier tasks but wins and loses 1% of them passes a stage only about 60% of the time. No unsafe episode in 676 starts still allows a true rate of up to 0.4%.

## What training and prompts may see

Development episodes, budgets, and whether earlier candidates were promoted or rejected. `promote-policy.py brief` prints all of it.

- A development record has a fixed list of fields. Poses, contacts, forces and hidden families are refused. The verifier's pass or fail is kept as a label.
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
- The gate measures these families, layouts and stations. It says nothing about others or about a real robot.
