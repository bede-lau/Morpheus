#!/usr/bin/env python3
"""Fit a robot's scorer twice on the same simulated grasps: from nothing, and starting from another robot's networks.

Simulating the grasps is the slow part. It is kept on disk in small parts, so a stopped run carries on where it was.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot",default="so101")
    parser.add_argument("--rollouts",type=int,default=76_000)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--folder",type=Path,required=True,help="Datasets and both scorers")
    parser.add_argument("--start",type=Path,help="The other robot's weights. Without it only the scorer from nothing is made")
    args = parser.parse_args()
    import numpy as np
    from pipeline.training import grasp_model, train_grasp as T

    rig = T.ROBOTS[args.robot]().rig
    second = args.rollouts//2

    def fitted(name, data, start):
        file = args.folder/f"{name}.pt"
        if not file.is_file():
            began = time.time()
            states,report = T.fit(data,mirrored=rig.mirrored,start=start)
            grasp_model.save(states,dict(report,fitting_seconds=round(time.time()-began)),file,rig)
        return file

    one,first = T.generate(args.folder/"round-1",args.rollouts-second,args.workers,T.SEEDS,None,args.robot)
    miner = fitted("scratch-1",one,None)
    two,more = T.generate(args.folder/"round-2",second,args.workers,T.SEEDS+250_000,miner,args.robot)
    both = [np.concatenate(pair) for pair in zip(one,two)]
    starts = dict(scratch=None)
    if args.start:
        starts["adapted"] = grasp_model.load(args.start).states()
    for name,start in starts.items():
        parts = fitted(f"{name}-1",one,start),fitted(f"{name}-2",both,start)
        # As in the trainer, the scorer keeps the networks of both rounds.
        states = [state for part in parts for state in grasp_model.load(part,rig).states()]
        report = dict(json.loads(parts[1].with_suffix(".json").read_text()),members=len(states),rounds=[first,more],robot=args.robot,
                      start=str(args.start.name) if start else None,recipe=T.recipe(T.ROBOTS[args.robot]()))
        grasp_model.save(states,report,args.folder/f"{name}.pt",rig)
        print(name,json.dumps(report,indent=1),flush=True)


if __name__=="__main__":
    main()
