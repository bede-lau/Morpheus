"""Learned grasp scoring from one visible surface.

Candidates cover position, height and wrist angle around the selected surface. A small network
scores each from height maps in the grasp frame. Training uses procedural shapes only.
"""
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np

CELL = .008
ALONG = np.arange(-.104,.056-1e-9,CELL)
ACROSS = np.arange(-.112,.112-1e-9,CELL)
SHAPE = (4,len(ALONG),len(ACROSS))
YAWS = tuple(math.remainder(i*math.pi/6,2*math.pi) for i in range(12))
FAR = -.12
OPENING = .104          # the jaw these lengths were chosen for; another hand scales them by its own opening
VERSION = 1
ROOT = Path(__file__).resolve().parents[2]/".morpheus/assets/manipulation"


def path(rig=None):
    """Weights belong to one hand. The G1 keeps the file name it had before there were others."""
    if rig is None or rig.name=="g1-supported-hand":
        return Path(os.environ.get("MORPHEUS_GRASP_MODEL",ROOT/"grasp-v1.pt"))
    return ROOT/f"grasp-{rig.name}.pt"


def unit(rig):
    """Size of a hand relative to the one the lengths below were written for."""
    return rig.opening/OPENING


def frame(points, grasp):
    """Points relative to the tool in its own frame: along the fingers, across the jaws, up."""
    x,y,z,yaw = grasp
    c,s = math.cos(yaw),math.sin(yaw)
    d = np.asarray(points)-(x,y,z)
    return np.stack((c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1],d[:,2]),axis=1)


def candidates(target, rig):
    """Rows of x, y, z, yaw. Offsets extend past the silhouette because the far side is unseen."""
    points,k = target.points,unit(rig)
    top = float(np.quantile(points[:,2],.97))
    height = top-target.support
    if len(points)<24 or height<.012*k:
        return np.empty((0,4))
    lower,upper = np.quantile(points[:,:2],(.03,.97),axis=0)
    center = (lower+upper)/2
    levels = {round(max(target.support+.017*k,min(top-.004*k,target.support+f*height)),4) for f in (.33,.5,.68)}
    if math.isfinite(rig.depth):        # a hand that reaches down over an object is stopped by its own palm
        levels = {round(max(z,top-rig.depth),4) for z in levels}
    rows = []
    for yaw in YAWS:
        along = np.array((math.cos(yaw),math.sin(yaw)))
        across = np.array((-along[1],along[0]))
        for u in (-.002,.011,.024):
            for v in (-.014,0.,.014):
                xy = center+k*u*along+k*v*across
                rows.extend((*xy,z,yaw) for z in levels)
    rows = np.array(rows)
    return rows[rig.reaches(rows)]


def clear(grasps, target, rig, *, margin=.006, climb=.16):
    """Whether the open hand, swept straight down, misses every visible point of other objects."""
    ok = np.ones(len(grasps),dtype=bool)
    if not len(target.clutter):
        return ok
    for i,g in enumerate(grasps):
        p = frame(target.clutter,g)
        for center,half in rig.hand(g[:3],g[3]):
            low,high = np.subtract(center,half)-margin,np.add(center,half)+margin
            if np.any((p[:,0]>low[0])&(p[:,0]<high[0])&(p[:,1]>low[1])&(p[:,1]<high[1])
                      &(p[:,2]>low[2])&(p[:,2]<high[2]+climb)):
                ok[i] = False
                break
    return ok


def lands(grasps, target, rig):
    """Share of the visible target that an open finger would come down on."""
    points = target.points[::max(1,len(target.points)//600)]
    result = np.zeros(len(grasps))
    for i,g in enumerate(grasps):
        p = frame(points,g)
        for center,half in rig.hand(g[:3],g[3])[1:]:
            result[i] += np.mean(np.all(np.abs(p[:,:2]-center[:2])<half[:2],axis=1)&(p[:,2]>center[2]-half[2]))
    return result


def squeezes_clear(grasps, target, rig, *, margin=.015):
    """Whether the target stays clear of other objects while closing fingers center it and turn it along them."""
    ok = np.ones(len(grasps),dtype=bool)
    if not len(target.clutter):
        return ok
    xy = target.points[:,:2]
    middle = np.median(xy,axis=0)
    near = target.clutter[np.linalg.norm(target.clutter[:,:2]-middle,axis=1)<2*np.max(np.linalg.norm(xy-middle,axis=1))+.12]
    if not len(near):
        return ok
    near = np.unique(np.round(near[:,:2]/.005),axis=0)*.005
    points = target.points[::max(1,len(target.points)//200)]
    gap = lambda p,other: np.sqrt(np.min(np.sum((p[:,None]-other[None])**2,axis=2)))
    needed = min(margin,gap(points[:,:2],near)-.002)
    values,vectors = np.linalg.eigh(np.cov(xy.T))
    long = values[1]>2*values[0]
    pad = rig.boxes[1]
    reach = pad[0][0]-pad[1][0],pad[0][0]+pad[1][0]
    for i,g in enumerate(grasps):
        p = frame(points,g)[:,:2]
        between = p[(p[:,0]>reach[0])&(p[:,0]<reach[1]),1]
        if not len(between):
            continue
        p = p-(pad[0][0],(between.min()+between.max())/2)
        c,s = math.cos(g[3]),math.sin(g[3])
        d = near-g[:2]
        other = np.stack((c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1]),axis=1)-(pad[0][0],0.)
        angle = math.remainder(math.atan2(vectors[1,1],vectors[0,1])-g[3],math.pi) if long else 0.
        for part in (0.,.5,1.) if long else (0.,):
            c,s = math.cos(-angle*part),math.sin(-angle*part)
            if gap(p@np.array(((c,s),(-s,c))),other)<needed:
                ok[i] = False
                break
    return ok


def _maps(points, grasp, *, lowest, unit=1.):
    grid = np.full((len(ALONG),len(ACROSS)),FAR,np.float32)
    bottom = np.full_like(grid,-FAR) if lowest else None
    if len(points):
        p = frame(points,grasp)/unit
        i = np.floor((p[:,0]-ALONG[0])/CELL).astype(int)
        j = np.floor((p[:,1]-ACROSS[0])/CELL).astype(int)
        keep = (i>=0)&(i<len(ALONG))&(j>=0)&(j<len(ACROSS))
        at,z = (i[keep],j[keep]),np.clip(p[keep,2],FAR,-FAR).astype(np.float32)
        np.maximum.at(grid,at,z)
        if lowest:
            np.minimum.at(bottom,at,z)
    return grid,bottom


def features(target, grasps, unit=1.):
    """Channels: target top, target bottom, target seen, clutter top, plus two heights, all relative to the hand's size."""
    maps = np.zeros((len(grasps),*SHAPE),np.float32)
    scalars = np.zeros((len(grasps),2),np.float32)
    top = float(np.quantile(target.points[:,2],.97))
    points = target.points[::max(1,len(target.points)//4000)]
    clutter = target.clutter[::max(1,len(target.clutter)//4000)]
    for i,g in enumerate(grasps):
        high,low = _maps(points,g,lowest=True,unit=unit)
        other,_ = _maps(clutter,g,lowest=False,unit=unit)
        seen = high>FAR
        maps[i] = high*10,np.where(seen,low,FAR)*10,seen,other*10
        scalars[i] = (g[2]-target.support)*10/unit,(top-target.support)*10/unit
    return maps,scalars


def network():
    import torch
    from torch import nn

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            layers,width = [],SHAPE[0]
            for out,stride in ((24,1),(32,2),(48,2),(64,2)):
                layers += [nn.Conv2d(width,out,3,stride,1),nn.BatchNorm2d(out),nn.ReLU()]
                width = out
            self.body = nn.Sequential(*layers,nn.Flatten())
            with torch.no_grad():
                size = self.body.eval()(torch.zeros(1,*SHAPE)).shape[1]
            self.head = nn.Sequential(nn.Linear(size+2,96),nn.ReLU(),nn.Dropout(.2),nn.Linear(96,1))
            self.train()

        def forward(self, maps, scalars):
            return self.head(torch.cat((self.body(maps),scalars),1))[:,0]

    return Scorer()


class GraspModel:
    def __init__(self, states, digest, unit=1.):
        import torch
        self.torch,self.digest,self.unit,self.members = torch,digest,unit,[]
        for state in states:
            net = network()
            net.load_state_dict(state)
            self.members.append(net.eval())

    def states(self):
        return [net.state_dict() for net in self.members]

    def score(self, target, grasps):
        """Mean lift probability over the ensemble, less one standard deviation."""
        if not len(grasps):
            return np.empty(0)
        maps,scalars = (self.torch.from_numpy(v) for v in features(target,grasps,self.unit))
        with self.torch.inference_mode():
            p = self.torch.stack([self.torch.sigmoid(m(maps,scalars)) for m in self.members]).numpy()
        return p.mean(axis=0)-p.std(axis=0)


class ModelMissing(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _load(filename, stamp):
    import torch
    data = Path(filename).read_bytes()
    saved = torch.load(filename,map_location="cpu",weights_only=True)
    if saved.get("version")!=VERSION:
        raise ModelMissing("Unsupported grasp model version. Retrain it.")
    return GraspModel(saved["members"],sha256(data).hexdigest(),saved.get("unit",1.))


def load(file=None, rig=None):
    file = Path(file or path(rig))
    if not file.is_file():
        raise ModelMissing("Missing grasp model. Run python -m pipeline.training.train_grasp first.")
    return _load(str(file),file.stat().st_mtime_ns)


def save(states, report, file=None, rig=None):
    import torch
    file = Path(file or path(rig))
    file.parent.mkdir(parents=True,exist_ok=True)
    temp = file.with_suffix(".tmp")
    torch.save(dict(version=VERSION,members=states,**({} if rig is None else dict(rig=rig.name,unit=unit(rig)))),temp)
    temp.replace(file)
    file.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
