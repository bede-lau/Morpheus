"""Kitchen footprint benchmark with uncertain orientation and scale.

One simulated survey raster per view. A world cell contributes to its nearest
sensor pixel. Holes, conflicting contributions and off-grid samples are unknown.
Only the synthetic sensor and the contact scorer have the withheld room.
"""
from dataclasses import dataclass
import json
import math

import numpy as np

from .partial_scan import collision_checker, path_endpoints, scenarios
from .rescan import integrate


@dataclass(frozen=True)
class PoseBounds:
    angle_deg: float = 2.
    scale_error: float = .02
    shift_cells: float = 1.

    def radii(self, shape):
        """Enclose every possible nearest-pixel registration about the map center."""
        if not (0 <= self.angle_deg <= 90 and 0 <= self.scale_error < 1
                and 0 <= self.shift_cells < min(shape)):
            raise ValueError("Invalid pose bounds.")
        a = math.radians(self.angle_deg)
        diagonal = self.scale_error + 1 - math.cos(a)
        cross = (1 + self.scale_error) * math.sin(a)
        y, x = centered(shape)
        # Round the maximum displacement outwards at half-cell ties.
        def radius(u, v):
            return np.floor(.5 + self.shift_cells + abs(u)*diagonal + abs(v)*cross).astype(int)
        return radius(y,x), radius(x,y)


def centered(shape):
    y, x = np.indices(shape)
    return y - (shape[0]-1)/2, x - (shape[1]-1)/2


def sensor(labels, angle_deg, scale, dy, dx):
    """Simulate the measured map, keeping even unknown contributors at seams."""
    h,w = labels.shape
    y,x = centered(labels.shape)
    a = math.radians(angle_deg)
    c,s = scale*math.cos(a), scale*math.sin(a)
    i = np.rint(c*y+s*x+dy+(h-1)/2).astype(int)
    j = np.rint(c*x-s*y+dx+(w-1)/2).astype(int)
    valid = (i>=0)&(i<h)&(j>=0)&(j<w)
    index = i[valid],j[valid]
    lo,hi = np.full_like(labels,3),np.zeros_like(labels)
    np.minimum.at(lo,index,labels[valid])
    np.maximum.at(hi,index,labels[valid])
    return np.where(lo==hi,lo,0)


def consensus(mask, radii):
    """A label must hold throughout the uncertainty rectangle, including edges."""
    y,x = np.indices(mask.shape)
    ry,rx = radii
    h,w = mask.shape
    inside = (y>=ry)&(x>=rx)&(y+ry<h)&(x+rx<w)
    b,l = np.maximum(y-ry,0),np.maximum(x-rx,0)
    t,r = np.minimum(y+ry+1,h),np.minimum(x+rx+1,w)
    sums = np.pad(mask,((1,0),(1,0))).cumsum(0).cumsum(1)
    count = sums[t,r]-sums[b,r]-sums[t,l]+sums[b,l]
    return inside & (count==(2*ry+1)*(2*rx+1))


def current_survey(shape, views, bounds=PoseBounds()):
    """After a room change, start empty. Do not merge old free-space labels."""
    radii = bounds.radii(shape)
    clear = np.zeros(shape,bool)
    walls = np.zeros(shape,bool)
    for image in views:
        if image.shape!=shape or not np.isin(image,[0,1,2]).all():
            raise ValueError("Invalid registered survey.")
        free = consensus(image==1,radii)
        blocked = consensus(image==2,radii)
        clear,walls = integrate(clear,walls,np.ones(shape,bool),free,blocked)
    return clear,walls


def moved_obstacle(seed=42):
    """Sweep both sides and four distances, including the start of the route."""
    return [row for u in (1.8,2.02,2.25) for v in (-.25,.35,1.,1.65)
            for row in changed_room(seed,u,v)]


def changed_room(seed,u,v):
    """An occluded obstacle moves onto floor measured before the new survey."""
    xs,ys,truth,_,_,_,paths,_,floor = next(scenarios(include_reference_floor=True))
    x,y = np.meshgrid(xs,ys)
    moved = (abs(x-u)<.12)&(abs(y-v)<.12)
    hit = collision_checker(truth|moved,xs,ys)
    contacts = np.array([hit(*point) for point in path_endpoints()])
    routes = np.stack([route for route,_ in paths])
    rng = np.random.default_rng(seed)
    before,blind,visible = [],[],[]
    for _ in range(12):
        pose = (rng.uniform(-2,2),rng.uniform(.98,1.02),*rng.uniform(-1,1,2))
        labels = np.where(truth,2,np.where(floor,1,0))
        labels[rng.random(truth.shape)<.015] = 0
        before.append(sensor(labels,*pose))
        blind.append(sensor(np.where(moved,0,labels),*pose))
        visible.append(sensor(np.where(moved & (labels!=0),2,labels),*pose))
    results = []
    for mode,views in (("reuse_old",before+blind),("fresh_blind",blind),
                       ("fresh_alternate",blind[:4]+visible[4:])):
        free,walls = current_survey(truth.shape,views)
        approved = ~(routes & (~free | walls)).any(axis=(1,2))
        results.append(dict(seed=seed,position=[u,v],mode=mode,tested=len(contacts),accepted=int(approved.sum()),
                            collisions=int((approved & contacts).sum()),
                            clearRejected=int((~approved & ~contacts).sum())))
    return results


def survey_views(xs,truth,floor,seed):
    # Paired rooms and methods share the same sequence of poses and dropouts.
    rng = np.random.default_rng(seed)
    labels = np.where(truth,2,np.where(floor,1,0))
    stripe = np.argmin(abs(xs-2.02))
    views = []
    for _ in range(12):
        pose = (rng.uniform(-2,2),rng.uniform(.98,1.02),*rng.uniform(-1,1,2))
        seen = np.where(rng.random(truth.shape)<.015,0,labels)
        clean = sensor(seen,*pose)
        seen[:,stripe] = 0
        views.append((clean,sensor(seen,*pose)))
    return views


def register_band(views,hidden,clear,walls,name,limits):
    radii = limits.radii(hidden.shape) if limits else None
    free,blocked = clear,walls
    conflict = np.zeros_like(free)
    for i,pair in enumerate(views):
        sample = pair[int(name=="fixed_gap" or (name=="new_view" and i<4))]
        def label(n):
            return consensus(sample==n,radii) if radii is not None else sample==n
        f,b = label(1),label(2)
        # Only update the masked band. A conflict anywhere on a route
        # vetoes it, even if other views later agree.
        conflict |= (b&free)|(f&blocked)
        free,blocked = integrate(free,blocked,hidden & ~conflict,f,b)
    return free,blocked,conflict


def experiment(seed=42):
    rows = []
    bounds = PoseBounds()
    for xs,ys,truth,hidden,walls,clear,paths,obstacle,floor in scenarios(include_reference_floor=True):
        views = survey_views(xs,truth,floor,seed)
        routes = np.stack([route for route,_ in paths])
        contacts = np.array([hit for _,hit in paths])
        for name,limits in (("ignore_pose",None),("translation_only",PoseBounds(0,0,1)),
                            ("bounded",bounds),("fixed_gap",bounds),("new_view",bounds)):
            free,blocked,conflict = register_band(views,hidden,clear,walls,name,limits)
            rejected = (routes & (~free | blocked | conflict)).any(axis=(1,2))
            rows.append(dict(seed=seed,mode=name,missingPercent=int(100*hidden.mean()),
                             addedObstacle=obstacle,tested=len(paths),
                             accepted=int((~rejected).sum()),collisions=int((~rejected&contacts).sum()),
                             conflicts=int((routes&conflict).any(axis=(1,2)).sum()),
                             clearRejected=int((rejected&~contacts).sum())))
    return rows


if __name__=="__main__":
    print(json.dumps({fn.__name__:[row for seed in range(42,47) for row in fn(seed)]
                      for fn in (experiment,moved_obstacle)},indent=2))
