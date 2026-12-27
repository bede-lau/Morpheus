"""Whether anything could stand unseen in an object's own shadow.

The head camera cannot see the surface close behind an object. Most of that shadow is too low or too narrow to hide
anything. Here every object of the catalogue, at the smallest scale that a scene draws, is turned and tilted and tried at
every place there. Only a spot that none of them could cover while staying wholly out of sight counts as clear.

It says nothing about things outside the catalogue: a flat or thin thing could still lie there. The caller gets yes or no
per spot, never which object.
"""
from functools import lru_cache
import math

import numpy as np

from . import local_props, semantic_scene
from .grasp_policy import _close_to
from .policy_perception import _against, without_hand

XY,Z = .005,.006                # m per cell
SCALE = .91                     # the smallest scale of semantic_scene
YAWS,TILTS = 24,24
REACH = .24                     # m around the object in which a spot can count as clear
_PAD = 34                       # cells: more than the longest object reaches from its middle
_SIDE = int(REACH/XY)+_PAD      # cells from the middle to the edge of the picture that is checked
_WIDTH = 2*(_SIDE+_PAD)+1
_LAYER = _WIDTH*_WIDTH


def _surface(name, rng, n=1500):
    """Points all over one object. Fewer points than the real thing has can only make it easier to hide."""
    item = semantic_scene.scene(1,categories=(name,))[0]
    if "asset" in item:
        if "local_mesh" in item:
            mesh = np.asarray(item["local_mesh"].triangles,dtype=float).reshape(-1,3,3)
        else:
            from .semantic_assets import visual
            mesh = np.asarray(visual(item["asset"])[0],dtype=float).reshape(-1,3,3)
        a,b,c = np.moveaxis(mesh*item["asset_scale"],1,0)
        area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
        i,(u,v) = rng.choice(len(mesh),n,p=area/area.sum()),rng.random((2,n))
        u,v = np.where(u+v>1,1-u,u)[:,None],np.where(u+v>1,1-v,v)[:,None]
        return a[i]+u*(b[i]-a[i])+v*(c[i]-a[i])
    out = []
    for part in item["parts"]:
        if part.get("invisible"):
            continue
        d,size = rng.normal(size=(300,3)),part["size"]
        if part["shape"]=="ellipsoid":
            p = d/np.linalg.norm(d,axis=1)[:,None]*size
        elif part["shape"]=="box":
            p = d/np.abs(d).max(axis=1)[:,None]*size
        else:
            wall,turn = rng.random(300)<.5,rng.random(300)*math.tau
            r = size[0]*np.where(wall,1.,np.sqrt(rng.random(300)))
            p = np.column_stack((r*np.cos(turn),r*np.sin(turn),size[1]*np.where(wall,rng.uniform(-1,1,300),np.sign(d[:,2]))))
        c,s = math.cos(part["yaw"]),math.sin(part["yaw"])
        out.append(p@np.array(((c,s,0),(-s,c,0),(0,0,1)))+part["xyz"])
    return np.concatenate(out)


def _poses(names):
    rng,poses = np.random.default_rng(5),set()
    turns = [np.eye(3),np.diag((1.,-1.,-1.)),*(np.array(m,dtype=float) for m in (
        ((0,0,1),(0,1,0),(-1,0,0)),((0,0,-1),(0,1,0),(1,0,0)),((1,0,0),(0,0,-1),(0,1,0)),((1,0,0),(0,0,1),(0,-1,0))))]
    for _ in range(TILTS):
        q = np.linalg.qr(rng.normal(size=(3,3)))[0]
        turns.append(q*np.sign(np.linalg.det(q)))
    for name in names:
        points = _surface(name,rng)*SCALE
        for turn in turns:
            for a in np.arange(YAWS)*math.tau/YAWS:
                c,s = math.cos(a),math.sin(a)
                p = points@turn.T@np.array(((c,s,0),(-s,c,0),(0,0,1)))
                p[:,:2] -= (p[:,:2].max(axis=0)+p[:,:2].min(axis=0))/2
                p[:,2] -= p[:,2].min()
                x,y = np.rint(p[:,:2]/XY).astype(int).T
                radius = int(max(np.abs(x).max(),np.abs(y).max()))
                if radius>=_PAD:
                    raise ValueError("An object of the catalogue is longer than this check allows for.")
                cells = np.unique(np.floor(p[:,2]/Z).astype(int)*_LAYER+x*_WIDTH+y+_LAYER//2)[::-1]      # from the top down
                layer,offset = cells//_LAYER,cells%_LAYER-_LAYER//2
                poses.add((radius,tuple(zip(layer.tolist(),offset.tolist())),tuple(set(offset.tolist()))))
    return tuple(poses)


@lru_cache(maxsize=2)
def _catalogue(names, _files):
    return _poses(names)


def poses():
    """Every pose as cells from the top down, and its outline. Built once, and again when local objects change."""
    names = tuple(semantic_scene.catalogue())
    return _catalogue(names,tuple(sorted(local_props.listing().items())))


def _bits(mask):
    return int.from_bytes(np.packbits(mask.ravel(),bitorder="little").tobytes(),"little")


def _shift(bits, by):
    return bits>>by if by>=0 else bits<<-by


def nothing_hides(spots, points, support, depth, camera, *, hand=None):
    """Per spot in the shadow of the object with these ``points``: could nothing of the catalogue stand over it unseen?

    ``hand`` is the robot's waiting hand, for a first look. What only the hand hides counts as seen, because a second look
    without the hand always follows. The second look itself passes no hand.
    """
    spots = np.asarray(spots,dtype=float).reshape(-1,2)
    clear = np.zeros(len(spots),bool)
    middle = np.median(points[:,:2],axis=0)
    _,_,covered,(local,seen,z,t) = _against(np.column_stack((spots,np.full(len(spots),support))),depth,camera,.010)
    front = (local*(seen/z)[:,None])@t[:3,:3].T+t[:3,3]
    ask = np.flatnonzero(covered&_close_to(front,points,.012)&np.all(np.abs(spots-middle)<REACH,axis=1))
    if not len(ask):
        return clear
    shapes = poses()
    top = max(cells[0][0] for _,cells,_ in shapes)+1
    axis = np.arange(-_SIDE,_SIDE+1)*XY
    grid = np.stack(np.meshgrid(axis+middle[0],axis+middle[1],(np.arange(top)+.5)*Z+support,indexing="ij"),axis=-1).reshape(-1,3)
    known,_,covered,(local,seen,z,t) = _against(grid,depth,camera,.004)
    if hand is not None:
        rays = np.flatnonzero(covered)
        front = (local[rays]*(seen[rays]/z[rays])[:,None])@t[:3,:3].T+t[:3,3]
        away = {p.tobytes() for p in without_hand(front,hand[0],hand[1],hand[2])}
        covered[rays[[p.tobytes() not in away for p in front]]] = False
    side = len(axis)
    hidden = np.ones((_WIDTH,_WIDTH,top),bool)              # outside the picture anything may be hidden
    inner = (covered|~known).reshape(side,side,top)
    wide = inner.copy()                                     # one cell of doubt to each side
    wide[1:] |= inner[:-1]; wide[:-1] |= inner[1:]; wide[:,1:] |= inner[:,:-1]; wide[:,:-1] |= inner[:,1:]
    hidden[_PAD:_PAD+side,_PAD:_PAD+side] = wide
    layers = [_bits(hidden[:,:,k]) for k in range(top)]
    cell = np.rint((spots[ask]-middle)/XY).astype(int)+_SIDE+_PAD
    centres,taken = {},0
    for radius,cells,outline in shapes:
        if radius not in centres:                           # only places from which it would reach one of these spots
            near = np.zeros((_WIDTH,_WIDTH),bool)
            (x0,y0),(x1,y1) = np.maximum(cell.min(axis=0)-radius,0),cell.max(axis=0)+radius+1
            near[x0:x1,y0:y1] = True
            centres[radius] = _bits(near)
        fits = centres[radius]
        for k,by in cells:
            fits &= _shift(layers[k],by)
            if not fits:
                break
        if fits:
            for by in outline:
                taken |= _shift(fits,-by)
    taken = (taken&((1<<_LAYER)-1)).to_bytes((_LAYER+7)//8,"little")
    taken = np.unpackbits(np.frombuffer(taken,np.uint8),bitorder="little")[:_LAYER].reshape(_WIDTH,_WIDTH)
    clear[ask] = taken[cell[:,0],cell[:,1]]==0
    return clear
