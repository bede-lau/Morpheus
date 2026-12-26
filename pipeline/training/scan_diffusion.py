"""Local conditional diffusion feasibility probe for 2D kitchen occupancy.

Train only on procedural aisles. Pass observed masks and a random seed to the
sampler. The withheld kitchen and obstruction are used only for scoring.
"""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from torch import nn

from .partial_scan import boxes_xml, completion, scenarios

HEIGHT, WIDTH, SCALE = 20, 12, 4


def synthetic(batch, rng):
    """Create independent 20 cm floor plans, random cabinets and floor clutter."""
    def draw(lo,hi):
        return torch.randint(lo,hi,(batch,1,1),generator=rng)
    x=torch.arange(WIDTH)[None,None,:]
    y=torch.arange(HEIGHT)[None,:,None]
    def cabinet():
        return torch.where(y<draw(3,18),draw(0,5),draw(0,5))
    occupied=(x<cabinet()) | (x>=WIDTH-cabinet())
    obstacle=(abs(y-draw(2,18))<=draw(0,2)) & (abs(x-draw(3,9))<=draw(0,2))
    occupied |= obstacle & (draw(0,4)<2)
    height=draw(3,12)
    start=(torch.rand((batch,1,1),generator=rng)*(HEIGHT-height+1)).long()
    visible=((y<start)|(y>=start+height)) & (torch.rand(occupied.shape,generator=rng)>.025)
    clean=occupied.float()*2-1
    return clean, clean*visible


def network():
    layers=[]
    for i,dilation in enumerate((1,2,4,2,1)):
        layers.extend([nn.Conv2d(3 if i==0 else 24,24,3,padding=dilation,dilation=dilation),nn.SiLU()])
    return nn.Sequential(*layers,nn.Conv2d(24,1,1),nn.Tanh())


def predict(model,z,condition,t):
    return model(torch.stack((z,condition,t.expand_as(z)),dim=1))[:,0]


def train_prior(steps=800,seed=173):
    # Keep the robot policy RNG independent from this offline experiment.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model=network()
    rng=torch.Generator().manual_seed(seed+1)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
    losses=[]
    for _ in range(steps):
        clean,condition=synthetic(24,rng)
        t=torch.rand((len(clean),1,1),generator=rng)
        theta=t*(math.pi/2)
        z=theta.cos()*clean+theta.sin()*torch.randn(clean.shape,generator=rng)
        estimate=predict(model,z,condition,t)
        loss=((estimate-clean).square()*(condition==0)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model.eval(),losses


@torch.inference_mode()
def sample(model,free,occupied,seed=271,count=16,steps=24):
    """DDIM reverse steps with hard conditioning at the original 5 cm scale."""
    if (free.shape!=(HEIGHT*SCALE,WIDTH*SCALE) or occupied.shape!=free.shape or
            free.dtype!=bool or occupied.dtype!=bool or np.any(free & occupied)):
        raise ValueError("Expected disjoint 80 x 48 boolean masks.")
    measured=occupied.astype(np.float32)-free.astype(np.float32)
    pooled=measured.reshape(HEIGHT,SCALE,WIDTH,SCALE).mean(axis=(1,3))
    condition=torch.from_numpy(pooled).expand(count,-1,-1)
    rng=torch.Generator().manual_seed(seed)
    z=torch.randn(condition.shape,generator=rng)
    for i in range(steps,0,-1):
        theta=i*math.pi/(2*steps)
        prev=(i-1)*math.pi/(2*steps)
        clean=predict(model,z,condition,torch.tensor(i/steps))
        clean=torch.where(condition.abs()==1,condition,clean)
        noise=(z-clean*math.cos(theta))/math.sin(theta)
        z=math.cos(prev)*clean+math.sin(prev)*noise
    proposals=(z.numpy()<0).repeat(SCALE,1).repeat(SCALE,2)
    return np.stack([completion(free,occupied,p)[0] for p in proposals])


def evaluate(model,out,seed=271):
    results=[]
    # Equal measurements must produce equal samples, even when truth differs.
    cache={}
    for xs,ys,truth,hidden,blocked,free,paths,obstruction in scenarios():
        key=(free.tobytes(),blocked.tobytes())
        missing=round(100*hidden.mean())
        if key not in cache:
            samples=sample(model,free,blocked,seed)
            cache[key]=samples
            directory=out/f"missing-{missing}"
            directory.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(directory/"proposals.npz",xs=xs,ys=ys,observedFree=free,
                                observedOccupied=blocked,proposedFree=samples)
            for index,allowed in enumerate(samples):
                xml=boxes_xml(~allowed,xs,ys)
                mj.MjModel.from_xml_string(xml)
                (directory/f"hypothesis-{index:02d}.xml").write_text(xml)
        samples=cache[key]
        for policy,allowed in (("single",samples[0]),("majority",samples.mean(axis=0)>.5),
                               ("unanimous",samples.all(axis=0)),("observed_only",free)):
            accepted=[hit for mask,hit in paths if allowed[mask].all()]
            results.append(dict(missingPercent=missing,addedObstacle=obstruction,policy=policy,
                        distinctSamples=len(np.unique(samples,axis=0)),tested=len(paths),
                        accepted=len(accepted),collisions=sum(accepted),
                        clearRejected=sum(not hit for _,hit in paths)-accepted.count(False),
                        occupiedPredictedFree=int((allowed&truth&hidden).sum()),
                        hiddenOccupiedCells=int((truth&hidden).sum()),
                        observedChanged=int(((allowed!=free)&(blocked|free)).sum())))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/scan-diffusion"))
    parser.add_argument("--steps",type=int,default=800)
    args=parser.parse_args()
    if not 1<=args.steps<=5000:
        parser.error("Choose 1 to 5000 optimization steps.")
    torch.set_num_threads(2)
    model,losses=train_prior(args.steps)
    rows=evaluate(model,args.out)
    from .scan_report import write_report
    write_report(args.out)
    summary=dict(trainingSteps=args.steps,trainingSeed=173,samplingSeed=271,syntheticBatchSize=24,
                 firstLoss=float(np.mean(losses[:50])),lastLoss=float(np.mean(losses[-50:])),
                 results=rows)
    (args.out/"results.json").write_text(json.dumps(summary,indent=2))
    for policy in ("single","majority","unanimous","observed_only"):
        group=[r for r in rows if r["policy"]==policy]
        print(policy,{k:sum(r[k] for r in group)
                      for k in ("tested","accepted","collisions","clearRejected","observedChanged")})
