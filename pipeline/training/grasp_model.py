"""Learned grasp scoring from one visible surface.

Candidates cover position, height and wrist angle around the selected surface. A small network
scores each from height maps in the grasp frame. Training uses procedural shapes only.
"""
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path

import numpy as np

CELL = .008
ALONG = np.arange(-.104,.056-1e-9,CELL)
ACROSS = np.arange(-.112,.112-1e-9,CELL)
SHAPE = (4,len(ALONG),len(ACROSS))
YAWS = tuple(math.remainder(i*math.pi/12,2*math.pi) for i in range(24))
RISES = (.2,.35,.5,.65,.8)      # grip heights as shares of the object's visible height
FAR = -.12
OPENING = .104          # the jaw these lengths were chosen for; another hand scales them by its own opening
VERSION = 2
SCALARS = 12
# The jaws are symmetric. Seen in a mirror, left and right swap and the sideways offset changes sign.
MIRROR = ((0,1,3,2,4,5,6,7,8,9,10,11),(1,1,1,1,1,1,1,1,-1,1,1,1))
OUTPUTS = 2             # still held after a carry and pushes, held through a calm carry
NEAR = (.010,.010,.006,.26)     # how far apart two grasps still count as nearly the same: m, m, m, rad
ROOT = Path(__file__).resolve().parents[2]/".morpheus/assets/manipulation"


def path(rig=None):
    """Weights belong to one hand. The G1's file can be chosen by environment variable.

    The first scorer stays in use where it is installed. A newer one replaces it only by promotion (docs/POLICY_PROMOTION.md).
    """
    if rig is None or rig.name=="g1-supported-hand":
        first = ROOT/"grasp-v1.pt"
        return Path(os.environ.get("MORPHEUS_GRASP_MODEL",first if first.is_file() else ROOT/"grasp-v2.pt"))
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


def _faces(xy):
    """Direction of a side of the smallest rectangle around the visible outline, within a quarter turn."""
    turn = np.arange(0.,math.pi/2,math.pi/90)
    c,s = np.cos(turn),np.sin(turn)
    a,b = xy@np.stack((c,s)),xy@np.stack((-s,c))
    return float(turn[np.argmin(np.ptp(a,axis=0)*np.ptp(b,axis=0))])


def candidates(target, rig):
    """Rows of x, y, z, yaw that let the open hand come down around the visible surface.

    For each wrist angle and height the hand is centred on what lies between the fingers there, at several depths of
    entry. Whatever is above the lower edge of the fingers must fit the opening. Parts below that edge may be wider.
    """
    k = unit(rig)
    points = target.points[::max(1,len(target.points)//1500)]
    if len(target.points)<24:
        return np.empty((0,4))
    top = float(np.quantile(target.points[:,2],.97))
    height = top-target.support
    if height<.012*k:
        return np.empty((0,4))
    (palm,palm_half),(pad,half) = rig.boxes[0],rig.boxes[1]
    face,back,tip = palm[0]+palm_half[0],pad[0]-half[0],pad[0]+half[0]
    levels = []
    for f in RISES:
        z = max(target.support+.017*k,min(top-.004*k,target.support+f*height))
        if math.isfinite(rig.depth):        # a hand that reaches down over an object is stopped by its own palm
            z = max(z,top-rig.depth)
        if not levels or z-levels[-1]>.003*k:
            levels.append(z)
    first = _faces(points[:,:2])
    yaws = [*YAWS,*(math.remainder(first+i*math.pi/2,2*math.pi) for i in range(4))]
    rows = []
    for yaw in yaws:
        c,s = math.cos(yaw),math.sin(yaw)
        along,across = points[:,0]*c+points[:,1]*s,points[:,1]*c-points[:,0]*s
        for z in levels:
            above = points[:,2]>z+pad[2]-half[2]
            if above.sum()<6:
                continue
            a,b = along[above],across[above]
            near,far = np.quantile(a,(.01,.99))
            deepest = (near+far)/2-pad[0]+.013*k
            if math.isinf(rig.depth):       # a palm behind the object stops the hand; one above it does not
                deepest = min(near-face-.006*k,deepest)
            for step in range(4):
                u = deepest-.014*k*step
                if u+tip<near+.012*k:
                    break
                between = b[(a>u+back-.003*k)&(a<u+tip+.003*k)]
                if len(between)<3:
                    continue
                low,high = between.min(),between.max()
                slack = (rig.opening-(high-low))/2-.002*k
                if slack<0:
                    continue
                shift = min(.010*k,slack)
                for v in ((low+high)/2+d for d in ((0.,-shift,shift) if shift>.003*k else (0.,))):
                    rows.append((u*c-v*s,u*s+v*c,z,yaw))
    rows = np.array(rows).reshape(-1,4)
    return rows[rig.reaches(rows)] if len(rows) else rows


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


def steady(grasps, scores, rig):
    """Each score averaged with those of nearly the same grasps, weighted by closeness.

    The best of a thousand scores is often a lucky one. The hand also never arrives exactly where it was sent, so a
    grasp is only as good as the ones around it.
    """
    if not len(grasps):
        return scores
    near = np.array(NEAR)*(*(unit(rig),)*3,1.)
    result = np.empty(len(grasps))
    for i,g in enumerate(grasps):
        d = grasps-g
        d[:,3] = np.remainder(d[:,3]+math.pi,2*math.pi)-math.pi
        w = np.exp(-.5*np.sum((d/near)**2,axis=1))
        result[i] = w@scores/w.sum()
    return result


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


def _grip(p, middle, rig, k):
    """Offsets of the pads from the object's middle, its width at the pads and the height of its widest part."""
    pad,half = rig.boxes[1]
    p = p[(p[:,0]>pad[0]-half[0]-.004*k)&(p[:,0]<pad[0]+half[0]+.004*k)]
    width = lambda q: float(np.ptp(q[:,1])) if len(q)>2 else 0.
    lower = width(p[(p[:,2]>pad[2]-half[2])&(p[:,2]<=pad[2])])
    upper = width(p[(p[:,2]>pad[2])&(p[:,2]<=pad[2]+half[2])])
    widest = 0.
    if len(p)>2:
        level = np.floor(p[:,2]/(.006*k)).astype(int)
        levels = np.unique(level)
        widths = np.array([width(p[level==v]) for v in levels])
        widest = (levels[widths>=.92*widths.max()].max()+.5)*.006*k
    return (middle[0]-pad[0])*10/k,middle[1]*10/k,lower*10/k,upper*10/k,widest*10/k


def features(target, grasps, rig):
    """Height maps of the target's top and bottom, where it was seen, and its surroundings, plus the fit in the hand.

    The maps have 8 mm cells, too coarse to tell a snug fit from a collision, so the gaps are also given as numbers.
    So are the offsets from the middle of the object, its width at the lower and upper half of the pads, and how far the
    widest part lies above the grip: fingers that close above the widest part of something round squeeze it out.
    Every length is relative to the hand's size.
    """
    k = unit(rig)
    maps = np.zeros((len(grasps),*SHAPE),np.float32)
    scalars = np.zeros((len(grasps),SCALARS),np.float32)
    top = float(np.quantile(target.points[:,2],.97))
    points = target.points[::max(1,len(target.points)//2500)]
    clutter = target.clutter
    if len(clutter) and len(grasps):
        # Only what some hand could reach matters.
        reach = np.linalg.norm(clutter[:,:2]-np.median(points[:,:2],axis=0),axis=1)<.30*k
        clutter = clutter[reach]
        clutter = clutter[::max(1,len(clutter)//2500)]
    pad,half = rig.boxes[1]
    back,tip,edge = pad[0]-half[0],pad[0]+half[0],rig.boxes[0][0][0]+rig.boxes[0][1][0]
    middle = (points[:,:2].min(axis=0)+points[:,:2].max(axis=0))/2
    for i,g in enumerate(grasps):
        high,low = _maps(points,g,lowest=True,unit=k)
        other,_ = _maps(clutter,g,lowest=False,unit=k)
        seen = high>FAR
        maps[i] = high*10,np.where(seen,low,FAR)*10,seen,other*10
        p = frame(points,g)
        above = p[p[:,2]>pad[2]-half[2]]
        level = above[(above[:,0]>back)&(above[:,0]<tip)&(above[:,2]<pad[2]+half[2]),1]
        left,right = (rig.opening/2-level.max(),rig.opening/2+level.min()) if len(level) else (rig.opening/2,)*2
        near = above[:,0].min() if len(above) else tip
        scalars[i] = (g[2]-target.support)*10/k,(top-target.support)*10/k,left*10/k,right*10/k,(near-edge)*10/k,\
            (tip-near)*10/k,(top-g[2])/max(top-target.support,1e-3),*_grip(p,frame([(*middle,g[2])],g)[0],rig,k)
    return maps,scalars


def network():
    import torch
    from torch import nn

    class Scorer(nn.Module):
        """The maps and the numbers each get a branch of equal width.

        Fed in beside the thousand outputs of the convolutions, the few numbers were ignored: the scorer rated every
        height on a round object alike, although nearly all of its good grips are at half height.
        """
        def __init__(self):
            super().__init__()
            self.register_buffer("mean",torch.zeros(SCALARS))       # set from the training data by fit()
            self.register_buffer("spread",torch.ones(SCALARS))
            layers,width = [],SHAPE[0]
            for out,stride in ((24,1),(32,2),(48,2),(64,2)):
                layers += [nn.Conv2d(width,out,3,stride,1),nn.BatchNorm2d(out),nn.ReLU()]
                width = out
            self.body = nn.Sequential(*layers,nn.Flatten())
            with torch.no_grad():
                size = self.body.eval()(torch.zeros(1,*SHAPE)).shape[1]
            self.look = nn.Sequential(nn.Linear(size,64),nn.ReLU(),nn.Dropout(.2))
            self.fit = nn.Sequential(nn.Linear(SCALARS,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
            self.head = nn.Sequential(nn.Linear(128,96),nn.ReLU(),nn.Dropout(.1),nn.Linear(96,OUTPUTS))
            self.train()

        def forward(self, maps, scalars):
            numbers = ((scalars-self.mean)/self.spread).clamp(-4,4)
            return self.head(torch.cat((self.look(self.body(maps)),self.fit(numbers)),1))

    return Scorer()


class GraspModel:
    version = VERSION

    def __init__(self, states, digest, rig):
        import torch
        self.torch,self.digest,self.rig,self.members = torch,digest,rig,[]
        for state in states:
            net = network()
            net.load_state_dict(state)
            self.members.append(net.eval())

    def states(self):
        return [net.state_dict() for net in self.members]

    def score(self, target, grasps):
        """Mean of the two probabilities over the ensemble, less one standard deviation. A calm hold alone is worth half."""
        if not len(grasps):
            return np.empty(0)
        maps,scalars = (self.torch.from_numpy(v) for v in features(target,grasps,self.rig))
        with self.torch.inference_mode():
            p = self.torch.stack([self.torch.sigmoid(m(maps,scalars)).mean(1) for m in self.members]).numpy()
        return p.mean(axis=0)-p.std(axis=0)


# The weights that were tested. The app accepts no other file unless MORPHEUS_GRASP_MODEL names one.
TESTED = {"g1-supported-hand":json.loads(Path(__file__).with_name("vision_assets.json").read_text())["manipulation/grasp-v2.pt"]}
FETCH = "python pipeline/training/prepare_vision.py --model manipulation"


class ModelMissing(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _load(filename, stamp, rig, expected):
    import torch
    data = Path(filename).read_bytes()
    digest = sha256(data).hexdigest()
    if expected not in (None,"legacy") and digest!=expected:
        raise _refusal("are not the tested ones",rig)
    try:
        saved = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
        version = saved["version"]
        if expected=="legacy" and version!=1:
            raise ValueError("Expected a first-generation scorer")
        trained = saved.get("rig","g1-supported-hand")
        if version==1 and saved["members"] and trained==rig.name=="g1-supported-hand":
            from . import grasp_model_v1
            return grasp_model_v1.GraspModel(saved["members"],digest,saved.get("unit",1.))
        if version==VERSION and (not saved["members"] or "rig" not in saved):
            raise ValueError("Incomplete grasp scorer")
        if version==VERSION and trained==rig.name:
            return GraspModel(saved["members"],digest,rig)
    except Exception as exc:        # torch names a damaged file in many ways
        raise _refusal("are damaged",rig) from exc
    raise _refusal("belong to an older version" if version!=VERSION else f"belong to another hand, {trained}",rig)


def _refusal(what, rig):
    """One sentence for the page. The weights load before anything moves."""
    help = f"run {FETCH}" if rig.name in TESTED else f"they are not published, and docs/ADDING_A_ROBOT.md says how to train them for {rig.name}"
    return ModelMissing(f"The robot did not move, because its grasp weights ({path(rig).name}) {what}: {help}.")


def load(file=None, rig=None):
    """Without ``file``, the weights that the app uses. Those must be the tested ones, or be chosen by MORPHEUS_GRASP_MODEL."""
    if rig is None:
        from .policy_rig import G1 as rig
    explicit = file is not None or bool(os.environ.get("MORPHEUS_GRASP_MODEL"))
    file = Path(file or path(rig))
    expected = None if explicit else TESTED.get(rig.name)
    if not explicit and file.name=="grasp-v1.pt":
        expected = "legacy"
    if not file.is_file():
        raise _refusal("are missing",rig)
    return _load(str(file),file.stat().st_mtime_ns,rig,expected)


def save(states, report, file, rig):
    import torch
    file = Path(file)
    file.parent.mkdir(parents=True,exist_ok=True)
    temp = file.with_suffix(".tmp")
    torch.save(dict(version=VERSION,members=states,rig=rig.name),temp)
    temp.replace(file)
    file.with_suffix(".json").write_text(json.dumps(report,indent=2)+"\n")
