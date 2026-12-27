"""The process that trains one candidate. It is given a folder with job.json, and start.pt when it adapts saved weights.

It is started by ``promotion.isolated`` and never learns where the registry or the evaluation split is.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from . import grasp_model, train_grasp


def scenes(first, count, workers, miner, robot):
    """Labelled grasps from exactly these scene seeds. Fresh workers every few hundred scenes give back their memory."""
    found,step = [],train_grasp.PART*train_grasp.RECYCLE*workers
    for at in range(first,first+count,step):
        with ProcessPoolExecutor(workers,initializer=train_grasp._start,initargs=(robot,miner and str(miner))) as pool:
            found += [r for r in pool.map(train_grasp.examples,range(at,min(at+step,first+count))) if r is not None]
    if not found:
        raise SystemExit("These scenes gave no example.")
    return [np.concatenate(column) for column in zip(*found)]


def main(folder, workers):
    job = json.loads((folder/"job.json").read_text())
    robot,plan = job["robot"],job["training"]
    rig = train_grasp.ROBOTS[robot]().rig
    start = plan["start"] and grasp_model.load(folder/plan["start"],rig).states()
    fit = lambda data,members: train_grasp.fit(data,members=members,epochs=plan["epochs"],mirrored=rig.mirrored,start=start,seed=plan["first_seed"])
    members = 3
    data = scenes(plan["first_seed"],plan["scenes"],workers,None,robot)
    if plan["mined"]:
        # The second part labels the grasps that a first scorer, or the saved policy, likes best.
        judge = folder/"judge.pt"
        if start:
            judge = folder/plan["start"]
        else:
            grasp_model.save(*fit(data,members),judge,rig)
        more = scenes(plan["first_seed"]+plan["scenes"],plan["mined"],workers,judge,robot)
        data = [np.concatenate(pair) for pair in zip(data,more)]
    states,report = fit(data,members)
    if plan["mined"] or start:
        states = grasp_model.load(folder/("start.pt" if start else "judge.pt"),rig).states()[-3:]+states
    report = dict(report,members=len(states),examples=int(len(data[2])))
    grasp_model.save(states,report,folder/"weights.pt",rig)
    (folder/"report.json").write_text(json.dumps(report))


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
