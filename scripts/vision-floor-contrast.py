"""Sensitivity check on already aligned floor samples, separate from live camera tests."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision_floor import FloorImage, FloorWatch


def measure(seed, runs):
    rng=np.random.default_rng(seed)
    rows=[]
    for kind in ("uniform gain","shadow",8,16,24,32,48,64):
        holds=0
        for _ in range(runs):
            watch=FloorWatch([0.,0.,0.])
            rgb=rng.uniform(60,135,size=watch.points.shape).astype(np.float32)
            valid=np.ones(rgb.shape[:2],bool)
            watch.accept(FloorImage(rgb,valid))
            bright=rgb.copy()
            r=int(rng.integers(10,46))
            c=int(rng.integers(5,35))
            patch=bright[r:r+12,c:c+11]
            if kind=="shadow":
                patch*=.52
            elif kind!="uniform gain":
                patch+=kind
            image=np.clip(bright*rng.uniform(.65,1.25)+rng.normal(0,2,rgb.shape),0,255)
            holds+=int(watch.changed(FloorImage(image,valid),-.7,.95))
        rows.append(dict(change=kind,runs=runs,held=holds))
    return dict(seed=seed,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=317)
    parser.add_argument("--runs",type=int,default=100)
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/floor-contrast.json"))
    args=parser.parse_args()
    if args.runs<1:
        parser.error("Use at least one trial.")
    result=measure(args.seed,args.runs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2))
    for row in result["rows"]:
        print(row["change"],row["held"],"holds in",row["runs"],"trials")
