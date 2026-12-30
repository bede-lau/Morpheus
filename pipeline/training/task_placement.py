"""Put a held object on or beside another one. Grasping, carrying and recovery stay with GraspPolicy.

Destinations are camera points in the robot base frame. ``holds`` is the one definition of on, beside and to one side.
"""
from dataclasses import dataclass, replace
import math

import numpy as np

from . import grasp_model
from .grasp_policy import BACK, DIRECTIONS, GONE, MIN_SCORE, GraspPolicy
from .policy_interface import Done, Stop
from .policy_perception import visibility
from .semantic_perception import point_image

BESIDE = .10            # m of clear space between two things that are still beside each other
MOVED = .08             # m that a move to one side must cover
TIPPED = .04            # m that the visible middle of an object can shift at least when it only tips over
TALLER,FITS = .005,.80  # m of height, and share of what shows. Upright objects gave .000 and .99, tipped ones .011 and .63
LAYER = .008            # m around a height that count as that level
RISEN = .005            # m above a top that belong to what stands on it
SIDES = {"left":(0.,1.),"right":(0.,-1.),"front":(-1.,0.),"behind":(1.,0.)}
CELL = .010
OTHER_GRASPS = 8        # further grasps to try when the best one does not fit the destination


@dataclass(frozen=True)
class Destination:
    relation: str
    side: str | None = None
    points: np.ndarray | None = None        # visible surface of the reference object
    support: float = 0.                     # height of the surface that the reference rests on


def top_of(points):
    """Height of the highest level part of a surface that is large enough to stand something on."""
    z = np.asarray(points)[:,2]
    levels = np.arange(z.min(),z.max()+LAYER,LAYER/2)
    share = np.array([np.mean(np.abs(z-level)<LAYER/2) for level in levels])
    wide = np.flatnonzero(share>=max(.15,.5*share.max()))
    level = levels[wide[-1]]
    return float(np.median(z[np.abs(z-level)<LAYER/2]))


def gap(a, b):
    """Closest horizontal distance between two visible surfaces."""
    a,b = (np.unique(np.round(np.asarray(p)[:,:2]/.004),axis=0)*.004 for p in (a,b))
    return float(np.sqrt(min(np.min(np.sum((a[i:i+400,None]-b[None])**2,axis=2)) for i in range(0,len(a),400))))


def _within(spots, points, margin=0.):
    """Whether each spot lies over the outline of the points: something to every side of it."""
    d = np.asarray(points)[None,:,:2]-np.asarray(spots).reshape(-1,1,2)
    turns = [(math.cos(a),math.sin(a)) for a in np.arange(8)*math.pi/4]
    return np.all([(d@np.array(t)).max(axis=1)>=margin for t in turns],axis=0)


def _on_side(target, reference, side):
    if side is None:
        return True
    across = np.median(target[:,:2],axis=0)-np.median(reference[:,:2],axis=0)
    along = float(across@SIDES[side])
    return along>0 and along>=.7*np.linalg.norm(across)


def holds(relation, side, target, reference=None, *, start=None, support=None, reference_support=None, doubt=0.):
    """Whether visible surfaces show the relation. ``start`` is the target's position before a move to one side.
    ``doubt``: metres that what shows may have shifted without the object going anywhere, because it tipped or turned over."""
    middle = np.median(target[:,:2],axis=0)
    if relation=="direction":
        return start is not None and float((middle-np.asarray(start)[:2])@DIRECTIONS[side])>=MOVED+doubt
    if relation=="on":
        top = top_of(reference)
        return bool(np.quantile(target[:,2],.05)>top-LAYER and np.quantile(target[:,2],.05)<top+.035
                    and _within(middle,reference)[0])
    # The reference may itself stand on something, such as a cup on a tray. The target may not stand higher than it does.
    level = support is None or reference_support is None or support<reference_support+.012
    return bool(level and gap(target,reference)<=BESIDE and not _within(middle,reference)[0]
                and _on_side(target,reference,side))


def _part_fits(before, after):
    """Share of what shows now that lies on the surface seen before, after the best turn and shift on the table.

    The idea is issue 33's ``outline_fit`` (8487bb0), asked in one direction only: after a move to one side the robot's own
    hand often hides most of the object, so the old outline cannot all be there.
    """
    before,after = (p[::max(1,len(p)//250)] for p in (before,after))
    middle = np.median(before[:,:2],axis=0)
    starts = [middle,*before[::max(1,len(before)//8),:2]]
    best = 0.
    for turn in np.arange(24)*math.tau/24:
        c,s = math.cos(turn),math.sin(turn)
        turned = after@np.array(((c,s,0.),(-s,c,0.),(0.,0.,1.)))
        turned = turned-(*np.median(turned[:,:2],axis=0),0.)
        for at in starts:
            moved = turned+(*at,0.)
            for step in range(4):
                apart = np.sum((moved[:,None]-before[None])**2,axis=2)
                if step==3:
                    break
                nearest,close = apart.argmin(axis=1),apart.min(axis=1)<.02**2
                if close.sum()>5:
                    moved[:,:2] += (before[nearest[close]]-moved[close])[:,:2].mean(axis=0)
            best = max(best,float(np.mean(apart.min(axis=1)<.008**2)))
        if best>.97:
            break
    return best


def tipping_shift(before):
    """How far the visible middle of an object can shift when it tips over where it stands: half its height and its reach.

    ``before`` is what showed before the first try, measured from the support."""
    flat = before[:,:2]-np.median(before[:,:2],axis=0)
    return max(TIPPED,.5*float(before[:,2].max())+float(np.linalg.norm(flat,axis=1).max()))


def changed_shape(before, after):
    """Whether two visible surfaces, both measured from the object's support, differ clearly in height or outline."""
    return abs(float(before[:,2].max()-after[:,2].max()))>TALLER or _part_fits(before,after)<FITS


class PlacePolicy(GraspPolicy):
    """GraspPolicy with a destination that is another object. It watches that object as well as the target."""

    def __init__(self, model, destination, **options):
        super().__init__(model,place="left" if destination.relation!="direction" else destination.side,**options)
        self.destination = destination
        self.code = None

    def _replan(self):
        """The best grasp that also fits where the object is going. Without one, stop before touching anything."""
        # All alternatives here use the same camera frame. Discard scores before the next look.
        ranking = self._rank_grasps()
        stop = self._choose_grasp(ranking)
        if stop is not None or self.place is None or self.destination.relation=="hold":
            return stop
        failed,floor = self.failed,max(MIN_SCORE,.6*self.score)
        self.failed = list(failed)
        try:
            for _ in range(OTHER_GRASPS):
                if self._spot(self.target.surface) is not None:
                    return None
                centroid = np.median(self.target.points[:,:2],axis=0)
                tried = tuple(self.plan)
                self.failed.append((*(self.plan[:2]-centroid),self.plan[2]-self.target.support,self.plan[3]))
                if self._choose_grasp(ranking) is not None or self.score<floor or tuple(self.plan)==tried:
                    break
        finally:
            self.failed = failed
        return Stop("There is no clear space to put it down.","no_space")

    # Where to put it --------------------------------------------------------------------------------------------------
    def _spot(self, surface):
        d = self.destination
        if d.relation=="direction":
            return super()._spot(surface)
        middle = np.median(self.target.points[:,:2],axis=0)
        radius = np.quantile(np.linalg.norm(self.target.points[:,:2]-middle,axis=1),.97)
        return self._spot_on(middle,radius) if d.relation=="on" else self._spot_beside(surface,middle,radius)

    def _reachable(self, tools):
        return np.all((tools[:,:3]>=self.rig.low)&(tools[:,:3]<=self.rig.high),axis=1)

    def _spot_on(self, middle, radius):
        points = self.destination.points
        top = top_of(points)
        layer = points[np.abs(points[:,2]-top)<LAYER]
        center = (layer[:,:2].min(axis=0)+layer[:,:2].max(axis=0))/2
        grid = np.stack(np.meshgrid(*[np.arange(-.05,.0501,CELL)]*2),axis=-1).reshape(-1,2)
        spots = center+grid[np.argsort(np.linalg.norm(grid,axis=1),kind="stable")]
        # The middle must stand well inside the outline, or the object tips off when it is let go.
        spots = spots[_within(spots,layer,margin=min(.6*radius,.022))]
        others = self._others()
        for spot in spots:
            if np.min(np.linalg.norm(others[:,:2]-spot,axis=1),initial=9.)-radius<BACK:
                continue
            tool = np.array((*(self.plan[:2]+spot-middle),self.plan[2]+top-self.target.support,self.plan[3]))
            if self._reachable(tool[None])[0] and self._clear(tool,others):
                return tool
        return None

    def _others(self):
        """The surroundings without the reference object, except whatever stands up from its top."""
        clutter,points = self.clutter,self.destination.points
        if not len(clutter):
            return clutter
        cells = {tuple(c) for c in np.floor(points/.012).astype(int)}
        near = np.array([any((i+a,j+b,k+c) in cells for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1))
                         for i,j,k in np.floor(clutter/.012).astype(int)])
        return clutter[~near|(clutter[:,2]>top_of(points)+RISEN+LAYER)]

    def _clear(self, tool, clutter):
        return bool(grasp_model.clear(tool[None],replace(self.target,clutter=clutter),self.rig,margin=BACK)[0])

    def _spot_beside(self, surface, middle, radius):
        reference = self.destination.points
        cell = .015
        seen = {tuple(c) for c in np.floor(surface[:,:2]/cell).astype(int)}
        reach = radius+.012
        offsets = [(i,j) for i in range(-6,7) for j in range(-6,7) if math.hypot(i,j)*cell<=reach]
        around = np.median(reference[:,:2],axis=0)
        outline = np.unique(np.round(reference[:,:2]/.006),axis=0)*.006
        own = self.target.points[:,:2]-middle
        own = np.unique(np.round(own/.008),axis=0)*.008
        spots = []
        for turn in np.arange(0.,2*math.pi,math.pi/18):
            way = np.array((math.cos(turn),math.sin(turn)))
            side = self.destination.side
            if side is not None and float(way@SIDES[side])<.8:
                continue
            for far in np.arange(.05,.24,.01):
                spots.append(around+far*way)
        best = None
        for spot in spots:
            apart = float(np.sqrt(np.min(np.sum(((own+spot)[:,None]-outline[None])**2,axis=2))))
            if not BACK<=apart<=BESIDE-.02:
                continue
            if np.min(np.linalg.norm(self.clutter[:,:2]-spot,axis=1),initial=9.)-radius<BACK:
                continue
            base = np.floor(spot/cell).astype(int)
            if np.mean([(base[0]+i,base[1]+j) in seen for i,j in offsets])<.85:
                continue
            tool = np.array((*(self.plan[:2]+spot-middle),self.plan[2],self.plan[3]))
            if not self._reachable(tool[None])[0]:
                continue
            cost = apart+.2*np.linalg.norm(spot-middle)
            if (best is None or cost<best[0]) and self._clear(tool,self.clutter):
                best = cost,tool
        return None if best is None else best[1]

    # Watching the destination -----------------------------------------------------------------------------------------
    def _destination_moved(self, frame):
        if self.destination.points is None:
            return False
        present,gone,_ = visibility(self.destination.points,frame.depth,frame.calibration)
        return gone>GONE and gone>.4*present

    def _take_back(self):
        """Return the object to where it was picked up, the way it came."""
        self.code = Stop("The object that marks the destination moved.","destination_moved")
        self.goal_spot,self.returning = self.plan.copy(),True
        self._enter("carry")

    def _after_hold(self, seen, now):
        if self._destination_moved(seen.detail):
            self._take_back()
            return None
        return super()._after_hold(seen,now)

    def _carry(self, seen, now):
        if not self.returning and self._destination_moved(seen):
            self._take_back()
        return super()._carry(seen,now)

    def _lower(self, seen, now):
        if (not self.returning and self.goal_spot is not None and now.tool[2]>self.goal_spot[2]+.04
                and self._destination_moved(seen)):
            self._take_back()
            return super()._carry(seen,now)
        return super()._lower(seen,now)

    def _after_retreat(self, seen, now):
        if self.returning and self.code is not None:
            return self.code
        if self.returning or self.destination.relation!="on":
            return super()._after_retreat(seen,now)
        # Two stacked objects are one surface to the camera, so look for something new above the top.
        expected = np.median(self.target.points[:,:2],axis=0)+self.goal_spot[:2]-self.plan[:2]
        found = standing(point_image(seen.detail.depth,seen.detail.calibration)[seen.detail.depth>0],self.destination.points,expected)
        if found is not None and len(found)>=60:
            return Done()
        if not self.aside:
            self.aside = True
            self._enter("step_aside")
            return self._step_aside(seen,now)
        return Stop("The camera did not find the object where it was placed.","placement_unverified")


def standing(points, reference, expected, reach=.045):
    """Visible points of whatever stands on the reference's top near ``expected``, or None."""
    top = top_of(reference)
    near = points[(np.linalg.norm(points[:,:2]-expected,axis=1)<.09)&(points[:,2]>top+RISEN)&(points[:,2]<top+.16)]
    if len(near)<12 or np.linalg.norm(np.median(near[:,:2],axis=0)-expected)>reach:
        return None
    return near
