"""Vary the parallax of a dark patch on an aligned synthetic floor grid."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision_floor import FloorImage, FloorWatch


def measure(seed,runs):
    rows=[]
    for kind in (0,1,2,3,5,"one eye","opaque","flat floor"):
        rng=np.random.default_rng(seed)
        accepted=triggered=0
        for _ in range(runs):
            watch=FloorWatch([0.,0.,0.])
            rgb=rng.uniform(60,135,size=watch.points.shape).astype(np.float32)
            if kind=="flat floor":
                rgb.fill(105)
            valid=np.ones(rgb.shape[:2],bool)
            watch.accept(FloorImage(rgb,valid))
            r=int(rng.integers(10,40))
            c=int(rng.integers(6,24))
            def image(shift):
                patch=rgb.copy()
                if shift is not None:
                    region=patch[r:r+16,c+shift:c+shift+20]
                    if kind=="opaque":
                        region[:]=45
                    else:
                        region*=.44
                frame=patch*rng.uniform(.75,1.25)+rng.normal(0,2,rgb.shape)
                return FloorImage(np.clip(frame,0,255),valid)
            main=image(0)
            side=image(kind if isinstance(kind,int) else None if kind=="one eye" else 0)
            if watch.changed(main,-.7,.95):
                triggered+=1
                accepted+=int(watch.shadow(main,side,-.7,.95))
        rows.append(dict(shift_cm=kind,runs=runs,triggered=triggered,verified=accepted))
    return dict(seed=seed,rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=317)
    parser.add_argument("--runs",type=int,default=100)
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/shadow-sweep.json"))
    args=parser.parse_args()
    if args.runs<1:
        parser.error("Use at least one trial.")
    result=measure(args.seed,args.runs)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2))
    for row in result["rows"]:
        print(row["shift_cm"],row["triggered"],"triggered",row["verified"],"verified")
