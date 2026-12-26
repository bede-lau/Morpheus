"""Compare replayed and live range data from the same kitchen walk."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision_api import FrameHistory


def perturb(z,rng,sigma,block):
    shape=tuple(n//block for n in z.shape)
    noise=rng.normal(0,sigma,shape)
    if block!=1:
        noise=np.repeat(np.repeat(noise,block,axis=0),block,axis=1)
    return np.where((z>0)&(z<65535),np.clip(np.rint(z+noise),1,65534),z).astype(np.uint16)


def evaluate(path,seed):
    name=path.name.removesuffix('.depth.npz')
    rows=json.loads(path.with_name(name+'.json').read_text())
    with np.load(path,allow_pickle=False) as record:
        frames=record['depth'][:len(rows)]
    if len(frames)!=len(rows) or rows[-1]['state']!='passed' or any('replayedIndex' in r for r in rows):
        raise ValueError("Use a complete live walk with clean depth recorded before any added jitter")
    # Each response carries the pose of the next request.
    poses=[dict(rows[0]['pose'],fov=70)]+[r['pose'] for r in rows[:-1]]
    for block,sigma in [(1,0),(1,3),(1,6),(1,10),(1,15),(4,3)]:
        rng=np.random.default_rng(seed)
        past=[]
        recent=[]
        held=missed=compared=0
        for i,(z,pose) in enumerate(zip(frames,poses,strict=True)):
            fresh=FrameHistory.range_tiles(perturb(z,rng,sigma,block))
            previous=[old for old,p in recent if p!=pose]
            if previous:
                compared+=1
                held+=any(FrameHistory.range_repeat(old,fresh) for old in previous)
                # Replay the last changed view with independent new noise.
                j=next(j for j in range(i-1,max(-1,i-5),-1) if poses[j]!=pose)
                frozen=FrameHistory.range_tiles(perturb(frames[j],rng,sigma,block))
                missed+=not FrameHistory.range_repeat(past[j],frozen)
            past.append(fresh)
            recent=(recent+[(fresh,pose)])[-4:]
        yield dict(walk=name,seed=seed,sigmaMm=sigma,noiseBlock=block,comparisons=compared,
                   missedReplays=missed,falseHolds=held)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('walks',nargs='+',type=Path)
    parser.add_argument('--seed',type=int,default=847)
    args=parser.parse_args()
    print(json.dumps([r for p in args.walks for r in evaluate(p,args.seed)],indent=2))
