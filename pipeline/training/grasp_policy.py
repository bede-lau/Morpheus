"""Closed-loop pick, hold and place from camera frames, with visual recovery.

A learned scorer picks the grasp. The controller then watches the scene while it moves: it re-aims when
the target shifts and lifts each grip a little before trusting it. A grip that is loose there is set back, masked
and replaced by another. Once the object has left its place, losing it ends the request.
"""
from dataclasses import replace
import math

import numpy as np

from . import grasp_model, grasp_model_v1
from .carry_monitor import hand_color, hand_pose, in_hand
from .policy_interface import Done, Episode, Look, Setpoint, Stop
from .policy_perception import clusters, make_target, seen_past, visibility, without_hand
from .semantic_perception import discover_candidates, point_image

VERSION = 4
ATTEMPTS = 4
MIN_SCORE = .08
GONE = .22              # share of the remembered surface the camera now sees past
OWN_MARGIN = .04        # tracking error allowed when recognizing the robot's own hand
COVERED_FRAMES = 60
CHECK_RISE = .075
MASK = .020
HOLD_FRAMES = 16
UNSEEN = .016           # how far the back of a neighbour can reach past its visible points
LANDS = .02             # share of the visible target under a finger that counts as landing on it
TEST_RISE = .015        # height of the test lift: an object that falls from here stays where it is
CLIMB = .015            # an object squeezed this far up the fingers is not held firmly
STAYED = .008           # an object that follows the test lift by this much less was left behind or is slipping
CREEP = .009            # an object that sank this far in the fingers by the end of the hold may still slip out
PASSES = .02            # room beside a neighbour that such an object keeps on its way
HELD_PIXELS = 24        # fewer pixels than this in the full-resolution picture show nothing
NEIGHBOUR_GONE = .6     # share of a patch of the surroundings the camera now sees past
REST = 8                # frames for a released object to settle before the hand leaves
GENTLE = .006           # meters per frame while a finger may meet the object
SET_DOWN = .002         # height of the object's base above the surface when the fingers open
TURN_STEP = .04         # rad per frame while something is held
DIRECTIONS = {"left":(0.,1.),"right":(0.,-1.),"forward":(1.,0.),"back":(-1.,0.)}
BACK = .032             # furthest that the back of any development object reached past its visible points
PLACE_MIN,PLACE_GOOD,PLACE_MAX = .10,.12,.34


def _axis(points):
    xy = points[:,:2]-points[:,:2].mean(axis=0)
    values,vectors = np.linalg.eigh(xy.T@xy)
    return math.atan2(vectors[1,1],vectors[0,1]),float(values[1]/max(values[0],1e-12))


def _close_to(points, cloud, radius):
    """Boolean per point: is any cloud point within ``radius``? Grid hash, no tree needed."""
    if not len(points) or not len(cloud):
        return np.zeros(len(points),bool)
    cells = {tuple(c) for c in np.floor(np.asarray(cloud)/radius).astype(int)}
    keys = np.floor(np.asarray(points)/radius).astype(int)
    around = [(i,j,k) for i in (-1,0,1) for j in (-1,0,1) for k in (-1,0,1)]
    return np.fromiter((any((a+i,b+j,c+k) in cells for i,j,k in around) for a,b,c in keys),bool,len(keys))


class GraspPolicy:
    def __init__(self, model, *, place=None, prior=None, attempts=ATTEMPTS):
        if place is not None and place not in DIRECTIONS:
            raise ValueError("Unknown placement direction.")
        self.model,self.place,self.prior,self.attempts = model,place,prior,attempts
        self.episode = Episode()

    # Planning -----------------------------------------------------------------
    def reset(self, target, rig):
        self.rig,self.target = rig,target
        self.origin = np.median(target.points[:,:2],axis=0)
        self.clutter = target.clutter
        self.failed = []
        self.count = 0
        self.knocked = False
        self.last = None
        self.unseen = 0
        self.still = 0
        self.plan = None
        self.goal_spot = self.landing = None
        self.aside = False
        self.rested = 0
        self.creeping = False
        self.pending = None
        self.verdict = None
        self.skin = None
        self._withdraw_for("first",rig.home[2])

    def _replan(self):
        return self._choose_grasp(self._rank_grasps())

    def _rank_grasps(self):
        """Score the grasps once for this observation, before excluding failed attempts."""
        # Each scorer is only right about the kind of grasps it learned from, so the first one keeps its own.
        first = getattr(self.model,"version",None)==grasp_model_v1.VERSION
        rows = (grasp_model_v1 if first else grasp_model).candidates(self.target,self.rig)
        for safe in (grasp_model.clear,grasp_model.squeezes_clear)[:1+first]:
            rows = rows[safe(rows,self.target,self.rig,margin=UNSEEN)] if len(rows) else rows
        if not len(rows):
            return Stop("No collision-free grasp was found on the visible surface.","no_grasp")
        scores = self.model.score(self.target,rows)
        if not np.isfinite(scores).all():
            return Stop("The grasp model returned invalid scores.","no_grasp")
        if not first:
            scores = grasp_model.steady(rows,scores,self.rig)
        room = .05*grasp_model.clear(rows,self.target,self.rig,margin=.030)
        # The far side is unseen. A grip above the middle slides off anything that narrows toward the top.
        top = np.quantile(self.target.points[:,2],.97)
        high = np.maximum(0.,(rows[:,2]-self.target.support)/max(top-self.target.support,.01)-.45)
        ranked = scores+room+self._familiarity(rows)-.4*high
        # A finger that comes down on the object tips it. It then hangs loosely and can fall far from here.
        ranked -= .3*self._touches_palm(rows)+.3*(grasp_model.lands(rows,self.target,self.rig)>LANDS)
        return rows, scores, ranked, first

    def _choose_grasp(self, ranking):
        if isinstance(ranking, Stop):
            return ranking
        rows, scores, ranked, first = ranking
        centroid = np.median(self.target.points[:,:2],axis=0)
        radius = MASK
        while self.failed:
            keep = np.ones(len(rows),bool)
            for x,y,z,yaw in self.failed:
                turn = np.abs((rows[:,3]-yaw+math.pi)%(2*math.pi)-math.pi)
                keep &= ~((np.linalg.norm(rows[:,:2]-centroid-(x,y),axis=1)<radius)
                          &(np.abs(rows[:,2]-self.target.support-z)<radius*.6)&(turn<.6))
            if keep.any() or radius<.004:
                ranked = np.where(keep,ranked,-1.) if keep.any() else ranked
                break
            radius /= 2
        # Checking the target's own path while it is squeezed is slow, so only the grasps that would be chosen are checked.
        # The first scorer has far fewer grasps, all checked above.
        for best in [int(np.argmax(ranked))] if first else np.argsort(-ranked):
            if scores[best]<MIN_SCORE:
                return Stop("No grasp on the visible surface is likely to hold.","no_grasp")
            if first or grasp_model.squeezes_clear(rows[best:best+1],self.target,self.rig,margin=UNSEEN)[0]:
                break
        else:
            return Stop("No collision-free grasp was found on the visible surface.","no_grasp")
        self.plan = rows[best].copy()
        self.plan[3] = self.rig.wind(self.plan)
        self.score = float(scores[best])
        tops = [self.target.points[:,2].max()]+([self.clutter[:,2].max()] if len(self.clutter) else [])
        self.travel = float(min(self.rig.high[2],max(max(tops)+.045,self.plan[2]+.10)))
        self.phase,self.wait = "travel",0
        self.last = None
        return None

    def _touches_palm(self, rows):
        """Whether the visible object would rest against the palm. A hold must come from the fingers alone."""
        points = self.target.points[::max(1,len(self.target.points)//600)]
        result = np.zeros(len(rows))
        for i,row in enumerate(rows):
            center,half = self.rig.hand(row[:3],row[3])[0]
            p = grasp_model.frame(points,row)
            if math.isfinite(self.rig.depth):       # the palm is above the object, not behind it
                result[i] = np.any(np.all(np.abs(p[:,:2]-center[:2])<half[:2],axis=1)&(p[:,2]>center[2]-half[2]-.006))
                continue
            edge = center[0]+half[0]+.006
            result[i] = np.any((p[:,0]<edge)&(p[:,0]>center[0]-half[0])&(np.abs(p[:,1])<half[1])&(p[:,2]>-half[2]-.004))
        return result

    def _familiarity(self, rows):
        """A saved skill leans toward the grasp that worked before. It cannot rescue an unlikely one."""
        if self.prior is None:
            return 0.
        points = self.target.points
        top = np.quantile(points[:,2],.97)
        axis,ratio = _axis(points)
        rise = (rows[:,2]-self.target.support)/max(top-self.target.support,.01)
        near = np.exp(-((rise-self.prior["rise"])/.2)**2)
        if ratio>2. and self.prior["elongation"]>2.:
            turn = np.abs(np.sin(rows[:,3]-axis-self.prior["yaw"]))
            near = near*np.exp(-(turn/.5)**2)
        return .08*near

    def memory(self):
        """The grasp that worked, relative to the object's visible shape."""
        points = self.target.points
        top = np.quantile(points[:,2],.97)
        axis,ratio = _axis(points)
        return dict(rise=float((self.plan[2]-self.target.support)/max(top-self.target.support,.01)),
                    yaw=float(math.remainder(self.plan[3]-axis,math.pi)),elongation=float(min(ratio,1e6)))

    # Seeing -------------------------------------------------------------------
    def _live(self, seen, now):
        """Low-resolution centroid of the loose surface near the last sighting, or None when nothing shows."""
        image = point_image(seen.depth,seen.calibration)
        points = image[(seen.depth>0)&(image[...,2]>self.target.support+.012)&(image[...,2]<self.target.support+.20)]
        center = np.median(self.target.points[:,:2],axis=0)
        points = points[np.linalg.norm(points[:,:2]-center,axis=1)<.20]
        points = without_hand(points,now.tool,now.yaw,self.rig)
        points = points[~_close_to(points,self.clutter,.014)]
        return points.mean(axis=0)[:2] if len(points)>=5 else None

    def _watch(self, seen, now):
        """Say whether the target is still in place, has moved, or is covered by something other than the hand."""
        body = self.target.points[self.target.points[:,2]>self.target.support+.012]
        present,gone,cover = visibility(body if len(body)>=20 else self.target.points,seen.depth,seen.calibration)
        if gone>GONE and gone>.4*present:
            return "moved"
        if present+gone<.15 and len(cover):
            if len(without_hand(cover,now.tool,now.yaw,self.rig,margin=OWN_MARGIN))>.5*len(cover):
                return "covered"
        return "there"

    def _find(self, detail, now, reach=.20):
        """The object on the surface that was not part of the original surroundings."""
        loose = []
        for candidate,points in clusters(detail.rgb,detail.depth,detail.calibration,self.rig,now.tool,now.yaw):
            # The moving arm uncovers more of a neighbour. Touching what was already seen marks it as one.
            known = np.mean(_close_to(points,self.clutter,.010)&~_close_to(points,self.target.points,.012))
            near = np.linalg.norm(np.median(points[:,:2],axis=0)-self.origin)<reach
            if known<.12 and near and len(points)>=60:
                loose.append((len(points),candidate,points))
        return loose

    def _retarget(self, detail, now):
        """Re-acquire the same object. Two possible matches is a reason to stop, not to guess."""
        if self._displaced(detail)>NEIGHBOUR_GONE:
            return Stop("A neighbouring object moved.","neighbour_moved")
        loose = self._find(detail,now,.35)
        if not loose:
            return Stop("The target left the camera's view.","target_lost")
        size = len(self.target.points)
        likely = [item for item in loose if .2*size<len(item[2])<5.*size]
        if len(likely)>1:
            center = np.median(self.target.points[:,:2],axis=0)
            likely.sort(key=lambda item:np.linalg.norm(np.median(item[2][:,:2],axis=0)-center))
            gaps = [np.linalg.norm(np.median(item[2][:,:2],axis=0)-center) for item in likely[:2]]
            if gaps[1]-gaps[0]<.04:
                return Stop("Two objects could be the target after it moved.","target_ambiguous")
        if not likely:
            return Stop("The target could not be recognized after it moved.","target_lost")
        self._adopt(likely[0][1],detail,now)
        return self._replan()

    def _adopt(self, candidate, detail, now):
        self.target = make_target(candidate.grasp_cloud,candidate.estimate.pos_base,detail.depth,detail.calibration,
                                  self.rig,now.tool,now.yaw)
        self.origin = np.median(self.target.points[:,:2],axis=0)
        self.clutter = self.target.clutter

    def _displaced(self, detail):
        """Largest share of any 2 cm patch of the surroundings that the camera now sees past."""
        if not len(self.clutter):
            return 0.
        gone = seen_past(self.clutter,detail.depth,detail.calibration,margin=.015)
        patch = np.unique(np.floor(self.clutter[:,:2]/.02).astype(int),axis=0,return_inverse=True)[1].ravel()
        total = np.bincount(patch)
        return float(np.max((np.bincount(patch,weights=gone)/total)[total>=20],initial=0.))

    # Acting -------------------------------------------------------------------
    def _to(self, x, y, z, yaw, jaw, phase):
        return Setpoint((float(x),float(y),float(z)),float(yaw),float(jaw),phase)

    def _there(self, now, x, y, z, yaw=None):
        return (np.linalg.norm(np.subtract(now.tool,(x,y,z)))<.003
                and (yaw is None or abs(now.yaw-yaw)<.02))

    def _enter(self, phase):
        self.phase,self.wait = phase,0

    def _look(self, purpose):
        self.pending = purpose
        return Look()

    def act(self, seen):
        if self.verdict is not None:
            return self.verdict
        now = seen.commands[-1]
        if self.skin is None:
            view = seen.detail or seen
            self.skin = hand_color(replace(seen,rgb=view.rgb,depth=view.depth,calibration=view.calibration),self.rig,self.target.support)
        if self.pending is not None and seen.detail is not None:
            purpose,self.pending = self.pending,None
            outcome = getattr(self,"_after_"+purpose)(seen,now)
            if outcome is not None:
                return outcome
        return getattr(self,"_"+self.phase)(seen,now)

    def _withdraw_for(self, purpose, height):
        """The hand hides whatever lies behind it, so every picture that a plan rests on is taken with it drawn back."""
        self.purpose,self.clear_height = purpose,height
        self.low = None
        self._enter("withdraw")

    def _withdraw(self, seen, now):
        if self.purpose=="release":         # after any failed grasp a round object may lean on a finger: pulling away fast sets it rolling
            self.low = now.tool[2] if self.low is None else self.low
            if now.tool[2]<min(self.low+.05,self.clear_height)-.001:
                return self._to(*now.tool[:2],min(now.tool[2]+.003,self.clear_height),now.yaw,0.,"travel")
            if now.tool[2]>=self.clear_height-.004:
                return self._look("clearance")
        return self._draw_back(seen,now)

    def _after_clearance(self, seen, now):
        """An open finger can still hook the object. Check before sweeping sideways."""
        held = self._between(seen)
        if held is not None and held[1]+held[2]>np.max(self.target.points[:,2])+TEST_RISE:
            return Stop("The object may still be caught on the open hand. Stopped before moving sideways.","release_uncertain")
        self._enter("draw_back")

    def _draw_back(self, seen, now):
        x,y = self.rig.aside(now.tool)
        if not self._there(now,x,y,self.clear_height):
            up = now.tool[2]<self.clear_height-.004
            return self._to(*(now.tool[:2] if up else (x,y)),self.clear_height,now.yaw,0.,"travel")
        if self.purpose!="first":
            return self._look(self.purpose)
        # Nothing has been touched yet. Wait for whatever covers or moves the target.
        waiting = self._settle(seen,now)
        return self._look("first") if waiting is None else waiting

    def _after_first(self, seen, now):
        found = discover_candidates(seen.detail.rgb,seen.detail.depth,seen.detail.calibration)
        shares = [np.mean(_close_to(self.target.points,c.grasp_cloud[0],.012)) for c in found]
        if not shares or max(shares)<.5:
            return Stop("The target left the camera's view.","target_lost")
        self._adopt(found[int(np.argmax(shares))],seen.detail,now)
        return self._replan()

    def _settle(self, seen, now):
        """Wait while something covers the target or it moves. None once it is in place and in view."""
        state = self._watch(seen,now)
        if state=="covered":
            self.unseen += 1
            if self.unseen>=COVERED_FRAMES:
                return Stop("Something kept covering the target.","target_covered")
            return self._to(*now.tool,now.yaw,now.jaw,"wait")
        if state=="moved":
            # Wait for it to come to rest, then look again in full resolution.
            live = self._live(seen,now)
            self.unseen += 1
            resting = live is not None and self.last is not None and np.linalg.norm(live-self.last)<.004
            self.still = self.still+1 if resting else 0
            self.last = live
            if self.still>=3 or self.unseen>=COVERED_FRAMES:
                self.still = self.unseen = 0
                self._withdraw_for("moved",now.tool[2])
                return self._withdraw(seen,now)
            return self._to(*now.tool,now.yaw,now.jaw,"wait")
        self.unseen = 0
        return None

    def _travel(self, seen, now):
        x,y,z,yaw = self.plan
        waiting = self._settle(seen,now)
        if waiting is not None:
            return waiting
        if now.jaw>.001 or now.tool[2]<self.travel-.004 and np.linalg.norm(np.subtract(now.tool[:2],(x,y)))>.01:
            return self._to(now.tool[0],now.tool[1],self.travel,now.yaw,0.,"raise")
        if not self._there(now,x,y,self.travel,yaw):
            return self._to(x,y,self.travel,yaw,0.,"travel")
        self._enter("descend")
        self.count += 1
        self.episode.attempts.append(dict(grasp=[float(v) for v in self.plan],score=self.score,t=seen.t))
        return self._descend(seen,now)

    def _after_moved(self, seen, now):
        before = np.median(self.target.points[:,:2],axis=0)
        outcome = self._retarget(seen.detail,now)
        if outcome is not None:
            return outcome
        shift = float(np.linalg.norm(np.median(self.target.points[:,:2],axis=0)-before))
        self.episode.recoveries.append(dict(kind="target_moved",shift=shift,t=seen.t))
        self.unseen = 0
        return None

    def _descend(self, seen, now):
        x,y,z,yaw = self.plan
        if not self._there(now,x,y,z,yaw):
            # Slow from just above the object: at full speed a finger flips a thin one into its neighbour.
            above = max(z,float(np.max(self.target.points[:,2]))+.03)
            slow = max(z,now.tool[2]-GENTLE) if now.tool[2]<=above+.001 else above
            return self._to(x,y,slow,yaw,0.,"descend")
        return self._look("open_hand")

    def _between(self, seen):
        """Middle and top of what shows between the fingers, in the tool frame, and the tool's height. None when too little shows."""
        view = seen.detail
        points,_ = in_hand(view.rgb,view.depth,view.calibration,seen.commands,self.target.support,self.rig,self.skin,self.target.clutter)
        return None if len(points)<HELD_PIXELS else (np.median(points,axis=0),float(np.quantile(points[:,2],.95)),float(hand_pose(seen.commands,self.rig)[0][2]))

    def _after_open_hand(self, seen, now):
        """A finger can knock the object on the way down. Closing on it then sweeps it into whatever stands beside it."""
        view = seen.detail
        here,gone,_ = visibility(self.target.points,view.depth,view.calibration,margin=.012)
        if gone>GONE*(here+gone):
            self._failed("knocked",0.,seen.t)
            if self.knocked or self.count>=self.attempts:       # each further try can push it into whatever stands beside it
                return Stop("The hand pushed the object instead of closing around it. Turn or move the object, then ask again.","knocked")
            self.knocked = True
            self._withdraw_for("release",self.travel)
            return None
        self.before = self._between(seen)
        self._enter("close")
        return None

    def _close(self, seen, now):
        self.wait += 1
        if self.wait<=13:
            return self._to(*now.tool,now.yaw,self.rig.jaw_max,"grasp")
        return self._look("closed")

    def _after_closed(self, seen, now):
        self.closed = self._between(seen)
        if self.closed is None:
            return self._loosen("missed",seen)
        if self._climbed(self.closed)>CLIMB:
            return self._loosen("loose",seen)
        self._enter("test")
        return None

    def _test(self, seen, now):
        """Raise the object just off the surface. A bad grip shows here, where nothing can fall or roll far."""
        x,y,z,yaw = self.plan
        if not self._there(now,x,y,z+TEST_RISE):
            return self._gentle(now,x,y,z+TEST_RISE,yaw,"grasp",.005)
        self.wait += 1
        if self.wait<=3:
            return self._to(*now.tool,now.yaw,self.rig.jaw_max,"grasp")
        return self._look("test")

    def _after_test(self, seen, now):
        held = self._between(seen)
        # The top edge is compared: raising an object also uncovers its lower part, which moves the middle of what shows.
        if held is None or held[1]-self.closed[1]<-STAYED:
            return self._loosen("missed",seen)
        if np.linalg.norm(held[0][:2]-self.closed[0][:2])>CLIMB or self._climbed(held)>CLIMB:
            return self._loosen("loose",seen)
        self.held = held
        self._enter("lift")
        return None

    def _climbed(self, held):
        """How far the object has moved up the fingers since before they closed."""
        squeezed = 0. if self.before is None else self.closed[1]+self.closed[2]-self.before[1]-self.before[2]    # the hand sinks as it closes
        return squeezed+held[1]-self.closed[1]

    def _loosen(self, kind, seen):
        """The object is still where it was. Put it back, then try another grasp."""
        self._failed(kind,0.,seen.t)
        self._enter("lower_loose")
        return None

    def _gentle(self, now, x, y, z, yaw, phase, step=.012):
        """Carry slowly: the pads hold by friction alone."""
        delta = np.subtract((x,y,z),now.tool)
        delta *= min(1.,step/max(np.linalg.norm(delta),1e-9))
        yaw = now.yaw+min(TURN_STEP,max(-TURN_STEP,yaw-now.yaw)) if abs(yaw-now.yaw)>TURN_STEP else yaw
        return self._to(*np.add(now.tool,delta),yaw,self.rig.jaw_max,phase)

    def _lift(self, seen, now):
        x,y,z,yaw = self.plan
        if now.tool[2]<z+CHECK_RISE-.003:
            return self._gentle(now,x,y,z+CHECK_RISE,yaw,"lift")
        return self._look("lift")

    def _after_lift(self, seen, now):
        return self._judge(seen,now,"raise_held")

    def _lower_loose(self, seen, now):
        x,y,z,yaw = self.plan
        if now.tool[2]>z+.003:
            return self._gentle(now,x,y,z,yaw,"lower")
        if now.jaw>.001:
            self.wait += 1
            return self._to(*now.tool,now.yaw,max(0.,now.jaw-.0008),"lower")     # slowly all the way, or it is flicked
        self._enter("release")
        return self._release(seen,now)

    def _raise_held(self, seen, now):
        x,y,z,yaw = self.plan
        if now.tool[2]<z+self.rig.rise-.003:
            return self._gentle(now,x,y,z+self.rig.rise,yaw,"lift")
        self._enter("hold")
        return self._hold(seen,now)

    def _hold(self, seen, now):
        self.wait += 1
        if self.wait<HOLD_FRAMES:
            return self._to(*now.tool,now.yaw,self.rig.jaw_max,"hold")
        return self._look("hold")

    def _after_hold(self, seen, now):
        outcome = self._judge(seen,now,"finish")
        if outcome is not None or self.phase!="finish":
            return outcome
        if self.place is None:
            return Done()
        # Lifting the object uncovers the surface it was hiding.
        image = point_image(seen.detail.depth,seen.detail.calibration)[seen.detail.depth>0]
        fresh = image[np.abs(image[:,2]-self.target.support)<.008][::7]
        held = self._between(seen)
        sank = 0. if held is None else self.held[1]-held[1]
        self.creeping = sank>=CREEP
        if self.creeping:
            self.episode.recoveries.append(dict(kind="creeping",shift=float(sank),t=seen.t))
        self.goal_spot = self._spot(np.concatenate((self.target.surface,fresh)))
        self.returning = self.goal_spot is None
        if self.returning:      # straight down again, the way it came up
            self.goal_spot = self.plan.copy()
            self.landing = np.median(self.target.points[:,:2],axis=0)
        self.shift = None
        self._enter("lower" if self.returning else "carry")
        return None

    def _judge(self, seen, now, following):
        """Held unless the camera shows the object back on the surface."""
        # A dropped object can roll, but it starts from under the hand.
        self.origin = np.asarray(now.tool[:2])
        loose = self._find(seen.detail,now)
        size = len(self.target.points)
        left = [item for item in loose if len(item[2])>.2*size]
        if not left:
            self._enter(following)
            return None
        # It has left its place, so where it is and what else it touched are unknown. Trying again is for a new request.
        points = left[0][2]
        shift = np.linalg.norm(np.median(points[:,:2],axis=0)-np.median(self.target.points[:,:2],axis=0))
        self._failed("slipped",shift,seen.t)
        return Stop("The object slipped out of the hand. Check the surface, then ask again.","carry_lost")

    def _failed(self, kind, shift, t):
        self.episode.recoveries.append(dict(kind=kind,shift=float(shift),t=t))
        self.episode.attempts[-1]["outcome"] = kind
        centroid = np.median(self.target.points[:,:2],axis=0)
        self.failed.append((*(self.plan[:2]-centroid),self.plan[2]-self.target.support,self.plan[3]))

    def _release(self, seen, now):
        self.wait += 1
        if now.jaw>.001 or self.wait<12:
            return self._to(*now.tool,now.yaw,0.,"release")
        if self.count>=self.attempts:
            return Stop("No grip held the object firmly, so it was left in its place.","loose")
        self._withdraw_for("release",self.travel)
        return self._withdraw(seen,now)

    def _after_release(self, seen, now):
        return self._retarget(seen.detail,now)

    # Placing ------------------------------------------------------------------
    def _spot(self, surface):
        """Nearest visible patch of surface that fits the object and the open hand."""
        points = self.target.points
        centroid = np.median(points[:,:2],axis=0)
        radius = np.quantile(np.linalg.norm(points[:,:2]-centroid,axis=1),.97)
        reach = radius+.022
        cell = .015
        seen = {tuple(c) for c in np.floor(surface[:,:2]/cell).astype(int)}
        offsets = [(i,j) for i in range(-6,7) for j in range(-6,7) if math.hypot(i,j)*cell<=reach]
        for turn in (0.,*self.rig.turns):
            best = self._spot_turned(turn,centroid,radius,seen,cell,offsets)
            if best is not None:
                self.landing = best[2]
                return best[1]
        return None

    def _spot_turned(self, turn, centroid, radius, seen, cell, offsets):
        dx,dy = DIRECTIONS[self.place]
        c,s = math.cos(turn),math.sin(turn)
        # The hand keeps its place on the object, so it moves around the object's middle as both turn.
        arm = self.plan[:2]-centroid
        arm = np.array((c*arm[0]-s*arm[1],s*arm[0]+c*arm[1])) if turn else arm
        best = None
        for step in np.arange(PLACE_MIN,PLACE_MAX,.015):
            for side in np.arange(-.12,.121,.02):
                move = np.array((dx*step-dy*side,dy*step+dx*side))
                spot = centroid+move
                room = np.min(np.linalg.norm(self.clutter[:,:2]-spot,axis=1),initial=9.)-radius
                if room<BACK:
                    continue
                base = np.floor(spot/cell).astype(int)
                if np.mean([(base[0]+i,base[1]+j) in seen for i,j in offsets])<.85:
                    continue
                tool = np.array((*(centroid+arm+move if turn else self.plan[:2]+move),self.plan[2],self.plan[3]+turn))
                if abs(self.rig.wind(tool)-tool[3])>1e-6:       # the wrist would have to pass its end stop on the way
                    continue
                if not self.rig.reaches(tool[None])[0]:
                    continue
                if not grasp_model.clear(tool[None],self.target,self.rig,margin=BACK)[0]:
                    continue
                if self.creeping and self._passes_over(centroid,move,radius):
                    continue
                cost = step+.6*abs(side)+4*max(0.,PLACE_GOOD-step)     # a little further is safer than just enough
                cost += self.rig.detour(self.plan,tool)
                if best is None or cost<best[0]:
                    best = cost,tool,spot
        return best

    def _passes_over(self, start, way, radius):
        """Whether an object that slipped out on the way could land on a neighbour."""
        d = self.clutter[:,:2]-start
        length = np.linalg.norm(way)
        along = d@way/length
        aside = np.linalg.norm(d-np.clip(along,0.,length)[:,None]*way/length,axis=1)
        return bool(np.any((along>.01)&(aside<radius+PASSES)))

    def _highest_on_the_way(self):
        """Top of the surroundings that the carried object or the hand passes over."""
        start,way = self.plan[:2],self.goal_spot[:2]-self.plan[:2]
        d = self.clutter[:,:2]-start
        along = np.clip(d@way/max(way@way,1e-9),0.,1.)
        near = np.linalg.norm(d-along[:,None]*way,axis=1)<.15
        return float(np.max(self.clutter[near,2],initial=self.target.support))

    def _carry(self, seen, now):
        x,y,_,yaw = self.goal_spot
        # The object hangs below the hand and can sag, so it needs the room above whatever it passes.
        hang = self.plan[2]-self.target.support
        height = float(min(self.rig.high[2],max(self.travel+.02,self.plan[2]+self.rig.rise,self._highest_on_the_way()+hang+.045)))
        if now.tool[2]<height-.003 and np.linalg.norm(np.subtract(now.tool[:2],(x,y)))>.01:
            return self._gentle(now,now.tool[0],now.tool[1],height,yaw,"carry")
        if not self._there(now,x,y,height,yaw):
            return self._gentle(now,x,y,height,yaw,"carry",.014)
        self._enter("lower")
        return self._lower(seen,now)

    def _after_approach(self, seen, now):
        """The object can shift in the fingers on the way. Its base should arrive, not the hand's old height."""
        held = self._between(seen)
        if held is not None:
            self.shift = float(np.clip(self._climbed(held),-.02,CLIMB))
        return None

    def _lower(self, seen, now):
        x,y,z,yaw = self.goal_spot
        if self.shift is None:
            if self._there(now,x,y,max(z+.05,self.rig.low[2])) or now.tool[2]<z+.05:
                self.shift = 0.
                return self._look("approach")
            return self._gentle(now,x,y,z+.05,yaw,"place",.007)
        floor = self.target.support+self.rig.boxes[1][1][2]+.002
        z = max(z+SET_DOWN-self.shift,floor)
        if not self._there(now,x,y,z):
            return self._gentle(now,x,y,z,yaw,"place",.007)
        self._enter("open")
        return self._open(seen,now)

    def _ease(self, now):
        """Part the fingers slowly at first, so that the object settles instead of being flicked."""
        return max(0.,now.jaw-(.0008 if self.wait<=16 else .005))

    def _open(self, seen, now):
        self.wait += 1
        if now.jaw>.001:
            return self._to(*now.tool,now.yaw,self._ease(now),"place")
        self.rested += 1
        if self.rested<=REST:
            return self._to(*now.tool,now.yaw,0.,"place")
        self._enter("retreat")
        return self._retreat(seen,now)

    def _retreat(self, seen, now):
        x,y,_,yaw = self.goal_spot
        if now.tool[2]<self.travel-.004:
            # A round object leans on a finger. Pulling away fast sets it rolling.
            height = now.tool[2]+(.003 if now.tool[2]<self.goal_spot[2]+.05 else .03)
            return self._to(x,y,min(height,self.travel),yaw,0.,"retreat")
        self.wait += 1
        if self.wait<20:
            return self._to(*now.tool,now.yaw,0.,"retreat")
        return self._look("retreat")

    def _after_retreat(self, seen, now):
        expected = self.landing
        if expected is None:
            # Pushes and object-relative placements translate without turning the wrist.
            moved = self.goal_spot[:2]-self.plan[:2]
            expected = np.median(self.target.points[:,:2],axis=0)+moved
        self.origin = expected
        if self.returning and self.creeping:
            return Stop("The object was slipping in the fingers and the way to that side passes over something else, so it was put back. "
                        "Clear the way or choose another side, then ask again.","no_space")
        if self.returning:
            return Stop("No clear space was visible on that side, so the object was lowered instead of moved.","no_space")
        if any(np.linalg.norm(np.median(points[:,:2],axis=0)-expected)<.045 for _,_,points in self._find(seen.detail,now)):
            return Done()
        if not self.aside:
            self.aside = True
            self._enter("step_aside")
            return self._step_aside(seen,now)
        return Stop("The camera did not find the object where it was placed.","placement_unverified")

    def _step_aside(self, seen, now):
        """The hand can hide what it just put down. Go back the way it came, open, then look once more."""
        x,y,_,yaw = self.plan
        height = min(self.rig.high[2],max(self.travel+.02,self.plan[2]+self.rig.rise))
        if not self._there(now,x,y,height):
            goal = (x,y,height) if now.tool[2]>=height-.003 else (now.tool[0],now.tool[1],height)
            delta = np.subtract(goal,now.tool)
            delta *= min(1.,.02/max(np.linalg.norm(delta),1e-9))
            return self._to(*np.add(now.tool,delta),yaw,0.,"retreat")
        return self._look("step_aside")

    def _after_step_aside(self, seen, now):
        return self._after_retreat(seen,now)
