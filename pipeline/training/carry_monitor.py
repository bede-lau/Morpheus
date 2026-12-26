"""Watch what the hand carries, from the camera alone, and end the request when it is lost.

The executor asks the monitor about every fresh frame before the policy may act on it. A stop from here is
terminal: no further command, no retry and no saved skill. It knows the camera's calibration, the commands that
were issued and the surface perception selected. It never sees a simulator pose, an object name or a contact.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .policy_interface import Stop
from .policy_perception import seen_past, visibility
from .semantic_perception import point_image

LAG = .7                # frames by which the hand trails its command
SKIN = .007             # meters around the hand's solids that count as the hand
SKIN_COLOR = .025       # further out, only pixels of the hand's own color do
RAISED = .012           # height above the support that belongs to an object and not to the surface
ARM = .02               # rise of the closed hand that starts a carry
LEFT = .30              # share of the first in-hand picture; a loss leaves less than this
FEW = 12                # matching pixels: fewer than this show nothing
EMPTY = .65             # share of the uncovered object that the camera may see past before the hand counts as empty
SLIDE = .05             # meters an object may settle against the fingers in all
SUDDEN = .010           # and within three frames. Held objects creep by .008 at most, lost ones jumped by .013 or more
TURNED = .5             # the camera must see past less than this share for the known side to count as hidden
OTHER_SIDE = .06        # meters from the known side to the other one
BESIDE = .015           # meters from a remembered neighbour that still belong to it
CLOSE = .006            # meters between a seen point and the remembered shape that still match
CLEARER = .12           # how much better a shifted shape must match before it counts as a slide
SHIFTS = np.arange(-20,21)*.003
UNSEEN_FRAMES = 2       # frames without evidence before the carry ends
ALIKE = .20             # overlap of two color palettes that can still be the same object
PATCH = .02
PATCH_GONE = .75
LOST = {"carry_lost","carry_slipping","carry_unseen","identity_conflict","neighbour_moved"}


def in_tool_frame(points, tool, yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    d = np.asarray(points)-np.asarray(tool)
    return np.stack((c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1],d[:,2]),axis=1)


def hand_pose(commands, lag=LAG):
    """Tool position, wrist angle and jaw at the moment of the frame. The hand trails what it was told."""
    now,before = commands[-1],commands[-2] if len(commands)>1 else commands[-1]
    blend = lambda a,b: (1-lag)*np.asarray(a,float)+lag*np.asarray(b,float)
    return blend(now.tool,before.tool),float(blend(now.yaw,before.yaw)),float(blend(now.jaw,before.jaw))


def on_hand(points, jaw, rig, margin):
    """Boolean per point in the tool frame: is it on the hand's own solids, with the fingers at ``jaw``?"""
    hit = np.zeros(len(points),bool)
    for i,(center,half) in enumerate(rig.boxes):
        center = np.array(center,float)
        if i:
            center[1] -= math.copysign(jaw,center[1])
        hit |= np.all(np.abs(points-center)<np.add(half,margin),axis=1)
    return hit


def from_tool_frame(points, tool, yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    return np.stack((c*points[:,0]-s*points[:,1],s*points[:,0]+c*points[:,1],points[:,2]),axis=1)+np.asarray(tool)


def in_hand(rgb, depth, calibration, commands, support, rig, skin=None, others=None):
    """Visible points between and around the fingers that are neither hand nor surface: (tool-frame points, colors).
    ``others`` are points of the objects that stood around the target before it was touched. They do not count."""
    tool,yaw,jaw = hand_pose(commands)
    image = point_image(depth,calibration)
    use = (depth>0)&(image[...,2]>support+RAISED)
    points,colors = in_tool_frame(image[use],tool,yaw),rgb[use].astype(int)
    pads = rig.boxes[1:]
    ahead = max(c[0]+h[0] for c,h in pads)+.07
    behind = min(c[0]-h[0] for c,h in pads)-.045
    aside = max(abs(c[1])+h[1] for c,h in pads)
    near = (points[:,0]>behind)&(points[:,0]<ahead)&(np.abs(points[:,1])<aside)&(np.abs(points[:,2])<.14)
    own = on_hand(points,jaw,rig,SKIN)
    if skin is not None:
        # The object holds the fingers further apart than they were told, so their outline alone would cover part of it.
        unlike = np.abs(colors-skin).max(axis=1)
        own = own&(unlike<40)|on_hand(points,jaw,rig,SKIN_COLOR)&(unlike<14)
    keep = near&~own
    points,colors = points[keep],colors[keep]
    if others is None or not len(others) or not len(points):
        return points,colors
    others = in_tool_frame(others,tool,yaw)
    others = others[np.all((others>points.min(axis=0)-BESIDE)&(others<points.max(axis=0)+BESIDE),axis=1)]
    if len(others):
        others = _thin(others,800)
        apart = np.concatenate([np.sum((part[:,None]-others[None])**2,axis=2).min(axis=1)>BESIDE**2 for part in np.array_split(points,1+len(points)//500)])
        points,colors = points[apart],colors[apart]
    return points,colors


def hand_color(seen, rig, support):
    """The hand's own color, from a frame that shows it open and away from everything, else None."""
    if seen.commands[-1].tool[2]<support+.12:
        return None
    tool,yaw,jaw = hand_pose(seen.commands)
    points = in_tool_frame(point_image(seen.depth,seen.calibration)[seen.depth>0],tool,yaw)
    colors = seen.rgb[seen.depth>0][on_hand(points,jaw,rig,SKIN)].astype(int)
    if len(colors)<40:
        return None
    middle = np.median(colors,axis=0)
    return middle if np.mean(np.abs(colors-middle).max(axis=1)<14)>.8 else None


def _bins(colors):
    c = np.asarray(colors,float).reshape(-1,3)+1.
    total = c.sum(axis=1)
    return tuple(np.clip((np.stack((c[:,0]/total,c[:,1]/total),axis=1)-.15)/.06,0,9).astype(int).T)


def palette(colors):
    """Coarse shares of hue and brightness. Shading and a different side of the object change it little."""
    grid = np.zeros((10,10))
    np.add.at(grid,_bins(colors),1.)
    # Each share also counts half toward the neighbouring bins, so an edge between bins does not split a color.
    wide = np.pad(grid,1)
    soft = grid+.5*(wide[:-2,1:-1]+wide[2:,1:-1]+wide[1:-1,:-2]+wide[1:-1,2:])
    return soft/max(soft.sum(),1e-9)


def alike(a, b):
    return float(np.minimum(a,b).sum())


def colors_of(points, rgb, depth, calibration, margin=.012):
    """Colors of the remembered points that this frame still shows."""
    t = np.asarray(calibration["T_mount_camera"]).reshape(4,4)
    local = (np.asarray(points)-t[:3,3])@t[:3,:3]
    z = np.maximum(local[:,2],1e-6)
    u = np.rint(local[:,0]*calibration["fx"]/z+calibration["cx"]).astype(int)
    v = np.rint(local[:,1]*calibration["fy"]/z+calibration["cy"]).astype(int)
    ok = (u>=0)&(v>=0)&(u<depth.shape[1])&(v<depth.shape[0])
    ok[ok] = np.abs(depth[v[ok],u[ok]]-z[ok])<margin
    return rgb[v[ok],u[ok]]


def _matches(points, shape, reach=CLOSE):
    return np.min(np.sum((points[:,None]-shape[None])**2,axis=2),axis=1)<reach**2


def _thin(points, count):
    return points[::max(1,len(points)//count)]


class Shape:
    """The object as it first showed in the hand, and how far it has moved against the fingers since."""
    def __init__(self, points):
        self.count,self.points = len(points),points
        self.offset = np.zeros(3)

    def match(self, points, familiar):
        """(movement in the hand in meters, boolean per point that belongs to the object). ``familiar``: has its colors."""
        shape,some = _thin(self.points,400),_thin(points,150)
        self._settle(some,shape)
        still = _matches(some-self.offset,shape).mean()
        if still<.85:                       # a quick slide moves further than settling can follow
            shares = np.array([_matches(some-self.offset-(0.,0.,z),shape).mean() for z in SHIFTS])
            best = int(np.argmax(shares-1e-3*np.abs(SHIFTS)))
            if shares[best]>=still+CLEARER:
                self.offset = self.offset+(0.,0.,SHIFTS[best])
                self._settle(some,shape)
        own = _matches(points-self.offset,shape)
        if own.sum()>=FEW:                  # turning uncovers another side, which touches the known one and has its colors
            new = ~own&familiar
            new[new] = _matches(points[new]-self.offset,shape,2*CLOSE)
            if len(self.points)<4000:
                self.points = np.concatenate((self.points,points[new]-self.offset))
            own = own|new
        return float(np.linalg.norm(self.offset)),own

    def turned(self, points, familiar):
        """The known side is hidden, not gone. What shows at the same place with the object's colors is its other side."""
        middle = np.median(self.points,axis=0)+self.offset
        own = familiar&(np.linalg.norm(points-middle,axis=1)<OTHER_SIDE)
        if own.sum()>=2*FEW:
            self.count,self.points = int(own.sum()),points[own]-self.offset
        return own

    def _settle(self, some, shape):
        """Follow a small movement: the mean step from the remembered shape to the points beside it."""
        offset = self.offset.copy()
        for _ in range(4):
            moved = some-offset
            apart = np.sum((moved[:,None]-shape[None])**2,axis=2)
            nearest = np.argmin(apart,axis=1)
            close = apart[np.arange(len(some)),nearest]<(2*CLOSE)**2
            if close.sum()<max(FEW,.3*len(some)):
                return
            offset = offset+(moved[close]-shape[nearest[close]]).mean(axis=0)
        self.offset = offset


@dataclass
class CarryRecord:
    """What the camera showed while something was carried. For reports only: nothing here feeds control."""
    armed_t: float | None = None        # source time of the first carry frame
    released_t: float | None = None
    frames: int = 0                     # fresh frames checked during the carry
    last_seen_t: float | None = None    # last frame that showed the target in the hand
    last_command_t: float | None = None # frame after which the last command was issued
    stop: dict | None = None            # code, reason, t and the measurements that decided it
    least_share: float | None = None    # smallest visible part, against the first in-hand picture
    most_past: float = 0.               # largest share of the uncovered object that the camera saw past
    most_slide_m: float = 0.
    least_alike: float | None = None
    trace: list = field(default_factory=list)   # the last 40 checks

    def report(self):
        return dict(self.__dict__,trace=list(self.trace[-40:]))


class CarryMonitor:
    def __init__(self, rig):
        self.rig = rig
        self.record = CarryRecord()
        self.state = "free"         # free, gripped, carrying
        self.skin = None
        self.missing = 0            # frames in a row without evidence
        self.target = None
        self.ended = None           # the first stop. Nothing that happens later can lift or replace it
        self.t = 0.

    def reset(self, target, detail):
        """``detail`` is the frame perception's selected surface was taken from."""
        self.target = target
        self.support = target.support
        self.identity = palette(colors_of(target.points,detail.rgb,detail.depth,detail.calibration))
        self._patches(target.clutter)

    def follow(self, target, detail):
        """The policy found the target again. It must still look like what perception selected."""
        if self.ended is not None or target is self.target:
            return self.ended
        share = alike(self.identity,palette(colors_of(target.points,detail.rgb,detail.depth,detail.calibration)))
        if share<ALIKE:
            return self._stop("identity_conflict","The object at the target's place does not look like the one that was chosen. "
                              "Check what is there and ask again.",self.t,alike=share)
        self.target,self.support = target,target.support
        self._patches(target.clutter)
        return None

    def _patches(self, clutter):
        """The surroundings in 2 cm patches, so that one small neighbour is not averaged away."""
        self.clutter = clutter
        if len(clutter):
            self.patch = np.unique(np.floor(clutter[:,:2]/PATCH).astype(int),axis=0,return_inverse=True)[1].ravel()
            self.total = np.bincount(self.patch)
        self.settled = None         # patches this camera stream could already see past before anything was touched

    def _neighbour_gone(self, seen):
        if not len(self.clutter):
            return False
        gone = seen_past(self.clutter,seen.depth,seen.calibration,margin=.015)
        share = np.bincount(self.patch,weights=gone)/self.total
        now = (share>PATCH_GONE)&(self.total>=20)
        if self.settled is None:
            self.settled,self.gone_for = share>.3,np.zeros(len(now),int)
        self.gone_for = np.where(now&~self.settled,self.gone_for+1,0)
        return bool(np.any(self.gone_for>=2))

    def _stop(self, code, reason, t, **measured):
        self.record.stop = dict(code=code,reason=reason,t=t,**{k:None if v is None else round(float(v),4) for k,v in measured.items()})
        self.ended = Stop(reason,code)
        return self.ended

    def commanded(self, t):
        self.record.last_command_t = t

    def wants_detail(self, commands):
        """Small objects cover only a handful of pixels in the tracking picture, so a closed hand is watched in full."""
        return commands[-1].jaw>.5*self.rig.jaw_max

    def observe(self, seen):
        """A terminal ``Stop`` or None. Call it for every fresh frame before the policy sees that frame.

        ``seen`` is the tracking frame, or the full-resolution one of the same instant when ``wants_detail``."""
        if self.ended is not None:
            return self.ended
        now,self.t = seen.commands[-1],seen.t
        closed = now.jaw>.5*self.rig.jaw_max
        if self.state=="free":
            if not closed:
                self._learn_skin(seen)
                if self.settled is None:
                    self._neighbour_gone(seen)
                return None
            self.state,self.base,self.squeeze = "gripped",now.tool[2],now.jaw
        self.squeeze = max(self.squeeze,now.jaw)
        rise = now.tool[2]-self.base
        if now.jaw<self.squeeze-.004:       # the fingers open: set down, or never lifted
            if self.state=="carrying":
                self.record.released_t = seen.t
            self.state = "free" if not closed else self.state
            return None
        if self.state=="gripped":
            if rise<=ARM:
                return None
            self.state,self.reference,self.missing = "carrying",None,0
            self.record.armed_t = seen.t
        return self._check(seen,rise)

    def _learn_skin(self, seen):
        if self.skin is None:
            self.skin = hand_color(seen,self.rig,self.support)

    def _past(self, seen):
        """Of the remembered object that nothing covers, the share that the camera now sees past."""
        tool,yaw,_ = hand_pose(seen.commands)
        points = from_tool_frame(_thin(self.reference.points,600)+self.reference.offset,tool,yaw)
        present,gone,_ = visibility(points,seen.depth,seen.calibration,margin=.015)
        return gone/(present+gone) if present+gone>.05 else 0.

    def _check(self, seen, rise):
        record = self.record
        record.frames += 1
        if self._neighbour_gone(seen):
            return self._stop("neighbour_moved","Another object moved while the target was carried. Check the surface, then ask again.",seen.t)
        points,colors = in_hand(seen.rgb,seen.depth,seen.calibration,seen.commands,self.support,self.rig,self.skin,self.target.clutter)
        slide = sudden = 0.
        if len(points) and self.reference is not None:
            familiar = self.identity[_bins(colors)]>.03
            slide,own = self.reference.match(points,familiar)
            if own.sum()<FEW and self._past(seen)<TURNED:
                own = self.reference.turned(points,familiar)
            points,colors = points[own],colors[own]
            self.path = [*self.path[-3:],slide]
            sudden = slide-self.path[0]         # away from the first grip only: the surface pushes a settled object back
        count = len(points)
        share = None if self.reference is None else count/self.reference.count
        # The hand can come to cover the object. Seeing past the place where it should be is what shows a loss.
        past = 0. if self.reference is None else self._past(seen)
        gone = past>EMPTY and (share is None or share<LEFT)
        shown = count>=FEW and not gone
        match = alike(self.identity,palette(colors)) if count>=FEW else None
        record.trace.append((round(float(seen.t),3),count,round(slide,4),None if match is None else round(match,3),round(past,3)))
        del record.trace[:-40]
        measured = dict(share=share,past=past,slide_m=slide,sudden_m=sudden,alike=match,rise_m=rise)
        if not shown:
            self.missing += 1
            if self.missing<UNSEEN_FRAMES and not gone:
                return None
            if self.reference is None or past>.5:
                return self._stop("carry_lost","The object left the hand. It may lie somewhere else now. Check the surface, then ask again.",seen.t,**measured)
            return self._stop("carry_unseen","The camera could no longer see the object in the hand, so the robot stopped. "
                              "Clear the view, check the hand, then ask again.",seen.t,**measured)
        self.missing = 0
        if match<ALIKE:
            return self._stop("identity_conflict","What the hand holds does not look like the object that was chosen. "
                              "Check what it picked up before asking again.",seen.t,**measured)
        if self.reference is None:
            self.reference,self.path = Shape(points),[0.]
            share = 1.
        elif slide>=SLIDE or sudden>=SUDDEN:
            return self._stop("carry_slipping","The object was sliding out of the fingers, so the robot stopped. Take it from the hand or "
                              "clear the surface below, then ask again.",seen.t,**measured)
        record.last_seen_t = seen.t
        record.least_share = share if record.least_share is None else min(share,record.least_share)
        record.most_past = max(record.most_past,past)
        record.most_slide_m = max(record.most_slide_m,abs(slide))
        record.least_alike = match if record.least_alike is None else min(match,record.least_alike)
        return None
