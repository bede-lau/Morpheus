"""The first grasp scorer, kept whole beside its successor: which grasps it is offered, what it sees and its network.

Saved weights mean something only together with these. ``grasp_model.load`` picks this module for files of version 1, so
the policy in use keeps making the same choices until another one has earned its place.
"""
import math

import numpy as np

from .grasp_model import FAR, SHAPE, _maps, unit

VERSION = 1
YAWS = tuple(math.remainder(i*math.pi/6,2*math.pi) for i in range(12))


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
    version = VERSION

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
