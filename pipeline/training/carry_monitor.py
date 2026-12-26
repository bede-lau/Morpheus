"""Watch what the hand carries, from the camera alone, and end the request when it is lost.

The executor asks the monitor about every fresh frame before the policy may act on it. A stop from here is
terminal: no further command, no retry and no saved skill. It knows the camera's calibration, the commands that
were issued and the surface perception selected. It never sees a simulator pose, an object name or a contact.
"""
from dataclasses import dataclass, field
import math

import numpy as np

from .policy_interface import Stop
from .policy_perception import seen_past
from .semantic_perception import point_image

LAG = .7                # frames by which the hand trails its command
SKIN = .007             # meters around the hand's solids that count as the hand
SKIN_COLOR = .025       # further out, only pixels of the hand's own color do
RAISED = .012           # height above the support that belongs to an object and not to the surface
ARM = .02               # rise of the closed hand that starts a carry
FEW = 5                 # pixels: fewer than this show nothing
LEFT = .35              # share of the first in-hand picture that must remain
SLIDE = .018            # meters an object may shift against the fingers
UNSEEN_FRAMES = 2       # frames without evidence before the carry ends
ALIKE = .35             # overlap of two color palettes that can still be the same object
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


def in_hand(rgb, depth, calibration, commands, support, rig, skin=None):
    """Visible points between and around the fingers that are neither hand nor surface: (tool-frame points, colors)."""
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
        own |= on_hand(points,jaw,rig,SKIN_COLOR)&(np.abs(colors-skin).max(axis=1)<14)
    keep = near&~own
    return points[keep],colors[keep]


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


@dataclass
class CarryRecord:
    """What the camera showed while something was carried. For reports only: nothing here feeds control."""
    armed_t: float | None = None        # source time of the first carry frame
    released_t: float | None = None
    frames: int = 0                     # fresh frames checked during the carry
    last_seen_t: float | None = None    # last frame that showed the target in the hand
    last_command_t: float | None = None # frame after which the last command was issued
    stop: dict | None = None            # code, reason, t and the measurements that decided it
    least_share: float | None = None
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
        self.target = None

    def reset(self, target, detail):
        """``detail`` is the frame perception's selected surface was taken from."""
        self.target = target
        self.support = target.support
        self.identity = palette(colors_of(target.points,detail.rgb,detail.depth,detail.calibration))
        self._patches(target.clutter)

    def follow(self, target, detail):
        """The policy found the target again. It must still look like what perception selected."""
        if target is self.target:
            return None
        share = alike(self.identity,palette(colors_of(target.points,detail.rgb,detail.depth,detail.calibration)))
        if share<ALIKE:
            return self._stop("identity_conflict","The object at the target's place does not look like the one that was chosen. "
                              "Check what is there and ask again.",detail.t if hasattr(detail,"t") else self.t,alike=share)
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
        return Stop(reason,code)

    def commanded(self, t):
        self.record.last_command_t = t

    def wants_detail(self, commands):
        """Small objects cover only a handful of pixels in the tracking picture, so a closed hand is watched in full."""
        return commands[-1].jaw>.5*self.rig.jaw_max

    def observe(self, seen):
        """A terminal ``Stop`` or None. Call it for every fresh frame before the policy sees that frame.

        ``seen`` is the tracking frame, or the full-resolution one of the same instant when ``wants_detail``."""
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
        """The hand's own color, from frames that show it open and away from everything."""
        if self.skin is not None or seen.commands[-1].tool[2]<self.support+.12:
            return
        tool,yaw,jaw = hand_pose(seen.commands)
        points = in_tool_frame(point_image(seen.depth,seen.calibration)[seen.depth>0],tool,yaw)
        colors = seen.rgb[seen.depth>0][on_hand(points,jaw,self.rig,SKIN)].astype(int)
        if len(colors)>=40:
            middle = np.median(colors,axis=0)
            if np.mean(np.abs(colors-middle).max(axis=1)<14)>.8:
                self.skin = middle

    def _check(self, seen, rise):
        record = self.record
        record.frames += 1
        if self._neighbour_gone(seen):
            return self._stop("neighbour_moved","Another object moved while the target was carried. Check the surface, then ask again.",seen.t)
        points,colors = in_hand(seen.rgb,seen.depth,seen.calibration,seen.commands,self.support,self.rig,self.skin)
        count = len(points)
        middle = np.median(points,axis=0) if count else None
        share = None if self.reference is None else count/self.reference[0]
        shown = count>=FEW and (share is None or share>=LEFT)
        slide = 0. if self.reference is None or middle is None else float(np.linalg.norm(middle-self.reference[1]))
        match = alike(self.identity,palette(colors)) if count>=FEW else None
        record.trace.append((round(seen.t,3),count,round(slide,4),None if match is None else round(match,3)))
        del record.trace[:-40]
        measured = dict(share=share,slide_m=slide,alike=match,rise_m=rise)
        if not shown:
            self.missing += 1
            if self.missing<UNSEEN_FRAMES:
                return None
            return self._stop("carry_lost","The object left the hand. It may lie somewhere else now. Check the surface, then ask again.",seen.t,**measured)
        self.missing = 0
        if match<ALIKE:
            return self._stop("identity_conflict","What the hand holds does not look like the object that was chosen. "
                              "Check what it picked up before asking again.",seen.t,**measured)
        if self.reference is None:
            self.reference = count,middle
            share = 1.
        elif rise>ARM and slide>SLIDE:
            return self._stop("carry_slipping","The object was sliding out of the fingers, so the robot stopped. Take it from the hand or "
                              "clear the surface below, then ask again.",seen.t,**measured)
        record.last_seen_t = seen.t
        record.least_share = share if record.least_share is None else min(share,record.least_share)
        record.most_slide_m = max(record.most_slide_m,slide)
        record.least_alike = match if record.least_alike is None else min(match,record.least_alike)
        return None
