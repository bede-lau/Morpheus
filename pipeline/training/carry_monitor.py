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

SKIN = .007             # meters around the hand's solids that count as the hand
SKIN_COLOR = .025       # further out, only pixels of the hand's own color do
RAISED = .012           # height above the support that belongs to an object and not to the surface
ARM = .02               # rise of the closed hand that starts a carry
LEFT = .30              # share of the first in-hand picture; a loss leaves less than this
FEW = 12                # matching pixels: fewer than this show nothing
EMPTY = .65             # share of the uncovered object that the camera may see past before the hand counts as empty
SLIDE = .05             # meters an object may settle against the fingers in all
SUDDEN = .010           # and within three frames. Held objects creep by .008 at most, lost ones jumped by .013 or more
BESIDE = .015           # meters from a remembered neighbour that still belong to it
CLOSE = .006            # meters between a seen point and the remembered shape that still match
CLEARER = .12           # how much better a shifted shape must match before it counts as a slide
SHIFTS = np.arange(-20,21)*.003
UNSEEN_FRAMES = 2       # frames without evidence before the carry ends
ALIKE = .20             # overlap of two color palettes that can still be the same object
TALLER = .005           # meters by which the height of the same object differs between two looks from the same camera
TALLER_THERE = .010     # and between the open fingers, where a nudge can tip it a little
ELSEWHERE = .35         # share of a surface that the other picture sees past when they do not show the same thing
NEAR = .10              # height of the tool above the surface at which its fingers can touch the object
FITS = .60              # share of the outline that still fits after the best turn and shift
PATCH = .02
PATCH_GONE = .75
LOST = {"carry_lost","carry_slipping","carry_unseen","identity_conflict","neighbour_moved"}


def in_tool_frame(points, tool, yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    d = np.asarray(points)-np.asarray(tool)
    return np.stack((c*d[:,0]+s*d[:,1],-s*d[:,0]+c*d[:,1],d[:,2]),axis=1)


def hand_pose(commands, rig):
    """Tool position, wrist angle and jaw at the moment of the frame. The hand trails what it was told."""
    lag = rig.trail
    now,before = commands[-1],commands[-2] if len(commands)>1 else commands[-1]
    blend = lambda a,b: (1-lag)*np.asarray(a,float)+lag*np.asarray(b,float)
    return blend(now.tool,before.tool),float(blend(now.yaw,before.yaw)),float(blend(now.jaw,before.jaw))


def from_tool_frame(points, tool, yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    return np.stack((c*points[:,0]-s*points[:,1],s*points[:,0]+c*points[:,1],points[:,2]),axis=1)+np.asarray(tool)


def in_hand(rgb, depth, calibration, commands, support, rig, skin=None, others=None):
    """Visible points between and around the fingers that are neither hand nor surface: (tool-frame points, colors).
    ``others`` are points of the objects that stood around the target before it was touched. They do not count."""
    tool,yaw,jaw = hand_pose(commands,rig)
    image = point_image(depth,calibration)
    use = (depth>0)&(image[...,2]>support+RAISED)
    points,colors = in_tool_frame(image[use],tool,yaw),rgb[use].astype(int)
    pads = rig.boxes[1:]
    ahead = max(c[0]+h[0] for c,h in pads)+.07
    behind = min(c[0]-h[0] for c,h in pads)-.045
    aside = max(abs(c[1])+h[1] for c,h in pads)
    near = (points[:,0]>behind)&(points[:,0]<ahead)&(np.abs(points[:,1])<aside)&(np.abs(points[:,2])<.14)
    own = rig.on_hand(points,tool,yaw,jaw,SKIN)
    if skin is not None:
        # The object holds the fingers further apart than they were told, so their outline alone would cover part of it.
        unlike = np.abs(colors-skin).max(axis=1)
        own = own&(unlike<40)|rig.on_hand(points,tool,yaw,jaw,SKIN_COLOR)&(unlike<14)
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
    tool,yaw,jaw = hand_pose(seen.commands,rig)
    points = in_tool_frame(point_image(seen.depth,seen.calibration)[seen.depth>0],tool,yaw)
    colors = seen.rgb[seen.depth>0][rig.on_hand(points,tool,yaw,jaw,SKIN)].astype(int)
    if len(colors)<40:
        return None
    middle = np.median(colors,axis=0)
    return middle if np.mean(np.abs(colors-middle).max(axis=1)<14)>.8 else None


def palette(colors):
    """Coarse shares of hue and brightness. Shading and a different side of the object change it little."""
    c = np.asarray(colors,float).reshape(-1,3)+1.
    total = c.sum(axis=1)
    index = np.clip((np.stack((c[:,0]/total,c[:,1]/total),axis=1)-.15)/.06,0,9).astype(int)
    grid = np.zeros((10,10))
    np.add.at(grid,tuple(index.T),1.)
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


def outline_fit(before, after, turns=24, both=True):
    """Share of one visible surface that lies on the other after the best turn on the table and the best shift.
    ``both`` asks it in both directions, so a small object does not pass as part of a large one."""
    before,after = _thin(np.asarray(before,float),250),_thin(np.asarray(after,float),250)
    if turns>1:
        before,after = (p-(*np.median(p[:,:2],axis=0),0.) for p in (before,after))
    best = 0.
    for turn in np.arange(turns)*2*math.pi/turns:
        moved = from_tool_frame(before,(0.,0.,0.),turn)
        for step in range(4):
            apart = np.sum((moved[:,None]-after[None])**2,axis=2)
            if step==3:
                break
            nearest,close = np.argmin(apart,axis=0),apart.min(axis=0)<.02**2
            if close.sum()>10:
                moved[:,:2] += (after[close]-moved[nearest[close]])[:,:2].mean(axis=0)
        near = apart<.008**2
        share = near.any(axis=0).mean()
        best = max(best,float(min(share,near.any(axis=1).mean()) if both else share))
    return best


def _matches(points, shape):
    return np.min(np.sum((points[:,None]-shape[None])**2,axis=2),axis=1)<CLOSE**2


def _thin(points, count):
    return points[::max(1,len(points)//count)]


class Shape:
    """The object as it first showed in the hand, and how far it has moved against the fingers since."""
    def __init__(self, points):
        self.count,self.points = len(points),points
        self.low,self.high = points.min(axis=0)-.01,points.max(axis=0)+.01
        self.offset = np.zeros(3)

    def match(self, points):
        """(movement in the hand in meters, boolean per point that belongs to the object)."""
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
        if own.mean()>.9:
            self._grow(points-self.offset,own)
        return float(np.linalg.norm(self.offset)),own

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

    def _grow(self, points, own):
        """Turning past the camera uncovers a little more of the object, never something outside its first outline."""
        new = points[~own&np.all((points>self.low)&(points<self.high),axis=1)]
        if len(new) and len(self.points)<4000:
            self.points = np.concatenate((self.points,new))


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
        self.handled = False        # the hand has reached or gripped the object since it was chosen
        self.outline = target.points-(0.,0.,target.support)     # as it was chosen, however often it is found again
        self.chosen = detail        # the hand can hide part of the object here, so the next look completes the outline
        self._patches(target.clutter)

    def follow(self, target, detail, commands=None, action=None):
        """Called after every full picture. An object that the policy found again, and the one between the open fingers
        just before they close, must still have the color and the shape of what perception selected."""
        if self.ended is not None:
            return self.ended
        if target is self.target and not self._closing(commands,action):
            # The open hand is down at the object and draws back again: a finger may have tipped or turned it.
            self.handled |= commands is not None and self.state=="free" and commands[-1].tool[2]<self.support+NEAR
            return None
        limit = TALLER
        if target is self.target:
            points,colors = in_hand(detail.rgb,detail.depth,detail.calibration,commands,self.support,self.rig,self.skin,target.clutter)
            if len(points)<60:          # the hand hides it. The carry checks look again as soon as it is lifted
                return None
            tool,yaw,_ = hand_pose(commands,self.rig)
            points = from_tool_frame(points,tool,yaw)-(0.,0.,self.support)
            now = target.points-(0.,0.,self.support)
            share,taller = alike(self.identity,palette(colors)),max(0.,float(np.quantile(points[:,2],.97)-now[:,2].max()))
            fit,limit = outline_fit(now,points,turns=1,both=False),TALLER_THERE
        else:
            points = target.points-(0.,0.,target.support)
            share = alike(self.identity,palette(colors_of(target.points,detail.rgb,detail.depth,detail.calibration)))
            taller = abs(float(np.quantile(points[:,2],.97)-np.quantile(self.outline[:,2],.97)))
            if self.handled or self.chosen is not None and self._same_place(target,detail):
                # Its shape can have changed by the hand's own doing. Color and the neighbours' places still count.
                taller,fit,self.outline = 0.,1.,points
            else:
                fit = outline_fit(self.outline,points)
            self.chosen = None
        if share<ALIKE or taller>limit or fit<FITS:
            return self._stop("identity_conflict","The object at the target's place does not look like the one that was chosen. "
                              "It may have tipped over or been exchanged. Check what is there, then ask again.",self.t,alike=share,taller_m=taller,fit=fit)
        if target is not self.target:
            self.target,self.support = target,target.support
            self._patches(target.clutter)
        return None

    def _closing(self, commands, action):
        """Whether the open fingers are about to close on what stands between them."""
        return (commands is not None and self.state=="free" and getattr(action,"jaw",0.)>0. and commands[-1].jaw<.001)

    def _same_place(self, target, detail):
        """Whether two pictures agree on the object wherever both could see. What the hand covered in one does not count."""
        views = [visibility(points,view.depth,view.calibration,margin=.012)[:2]
                 for points,view in ((target.points,self.chosen),(self.target.points,detail))]
        return max(present for present,_ in views)>.3 and all(gone<=ELSEWHERE*(present+gone) for present,gone in views)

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
            self.state,self.base,self.squeeze,self.handled = "gripped",now.tool[2],now.jaw,True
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
        tool,yaw,_ = hand_pose(seen.commands,self.rig)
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
            slide,own = self.reference.match(points)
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
            return self._stop("identity_conflict","What shows in the hand does not look like the object that was chosen. "
                              "Check the hand and the surface, then ask again.",seen.t,**measured)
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
