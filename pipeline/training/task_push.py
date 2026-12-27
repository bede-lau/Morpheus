"""Push an object to one side with the open hand around it.

The fingers come down beside the object, as for a grasp, but never close and never lift. A finger or the palm then
slides it along the surface, and the other finger keeps something round from rolling away sideways.
"""
import math

import numpy as np

from . import grasp_model
from .grasp_policy import BACK, DIRECTIONS, LANDS, NEIGHBOUR_GONE, UNSEEN, GraspPolicy
from .policy_interface import Stop
from .task_hiding import nothing_hides

FURTHEST,NEAREST = .125,.100    # m to push. A move to one side counts from task_placement.MOVED
STEP = .004                     # m per frame
LOOK_EVERY = .03                # m between looks at the surroundings
SETTLE = 10                     # frames at rest before the hand leaves
BACK_OFF = .008                 # m the hand moves away from the object before it rises
BESIDE = .020                   # m kept clear on both sides of the object's way
REACH = (-.030,-.020,-.010,0.,.011,.024)     # m that the hand is ahead of the object's middle
SEEN = .012                     # m from a spot to the nearest point of surface that the camera saw
LEVEL = .010                    # m between the object's base and the open surface around it


class PushPolicy(GraspPolicy):
    def __init__(self, model, side, **options):
        super().__init__(model,place=side,**options)
        self.way = np.array(DIRECTIONS[side])
        self.returning = False
        self.view = None                # the depth picture behind the target: (depth, calibration, waiting hand or None)
        self.tried = []

    def _adopt(self, candidate, detail, now):
        self.view = detail.depth,detail.calibration,None
        return super()._adopt(candidate,detail,now)

    # Planning ---------------------------------------------------------------------------------------------------------
    def _replan(self):
        target,rig = self.target,self.rig
        surface = target.surface
        self.shadow = False             # whether the object's own shadow has been checked for this picture
        self.sweep = None               # spots around it where the camera saw no surface, for this picture
        if len(surface) and abs(float(np.median(surface[:,2]))-target.support)>LEVEL:
            return Stop("It stands on something else, so a push could make it fall.","no_grasp")
        rows = self._rows()
        if len(rows):
            along = np.cos(rows[:,3])*self.way[0]+np.sin(rows[:,3])*self.way[1]
            rows = rows[along>-.01]             # the open side of the hand never leads away from the object
            rows = rows[grasp_model.lands(rows,target,rig)<=LANDS] if len(rows) else rows
            rows = rows[[tuple(r) not in self.tried for r in rows]] if len(rows) else rows
        if not len(rows):
            return Stop("The open hand does not fit around it.","no_grasp")
        rows = rows[grasp_model.clear(rows,target,rig,margin=UNSEEN)]
        if not len(rows):
            return Stop("Something stands too close for the hand to reach around it.","no_grasp")
        middle = np.median(target.points[:,:2],axis=0)
        turn = np.cos(rows[:,3])*self.way[0]+np.sin(rows[:,3])*self.way[1]
        # Square to a finger or the palm first, then centred in the hand.
        cost = 1.-np.maximum(turn,np.sqrt(np.maximum(0.,1.-turn**2)))+4.*np.linalg.norm(rows[:,:2]-middle,axis=1)
        hidden = False
        for distance in np.arange(FURTHEST,NEAREST-1e-9,-.0125):
            if not self._way_clear(middle,distance):
                continue
            for i in np.argsort(cost,kind="stable"):
                slack = self._slack(rows[i])
                steps = np.arange(0.,distance+slack+BACK,.015)
                path = np.array([(*(rows[i][:2]+s*self.way),*rows[i][2:]) for s in steps])
                end = rows[i][:2]+(distance+slack)*self.way
                if (np.all(end>=rig.low[:2]) and np.all(end<=rig.high[:2])
                        and np.all(grasp_model.clear(path,target,rig,margin=UNSEEN))):
                    if not self._all_seen(middle,path[steps<=distance+slack+.015]):
                        hidden = True
                        continue
                    self.plan,self.distance,self.slack,self.score = rows[i],float(distance),slack,1.
                    tops = [target.points[:,2].max()]+([self.clutter[:,2].max()] if len(self.clutter) else [])
                    self.travel = float(min(rig.high[2],max(max(tops)+.045,self.plan[2]+.10)))
                    self.phase,self.wait,self.last = "travel",0,None
                    self.goal_spot = self._spot(None)
                    return None
        return Stop("I cannot see all of the surface that a push would pass. Try another side, or move what stands around it." if hidden
                    else "There is no clear way to push it to that side.","no_space")

    def _rows(self):
        """Open hands around the object, low on it. Most stay back from its far side, which the camera cannot see."""
        points,rig = self.target.points,self.rig
        if len(points)<24 or np.quantile(points[:,2],.97)-self.target.support<.012:
            return np.empty((0,4))
        middle = np.mean(np.quantile(points[:,:2],(.03,.97),axis=0),axis=0)
        z,rows = max(self.target.support+.017,rig.low[2]),[]
        for yaw in grasp_model.YAWS:
            along = np.array((math.cos(yaw),math.sin(yaw)))
            for u in REACH:
                for v in (-.014,0.,.014):
                    rows.append((*(middle+u*along+v*np.array((-along[1],along[0]))),z,yaw))
        rows = np.array(rows)
        return rows[np.all((rows[:,:3]>=rig.low)&(rows[:,:3]<=rig.high),axis=1)]

    def _spot(self, surface):
        """The hand's place once the object has arrived, as if the hand had started against it."""
        return np.array((*(self.plan[:2]+self.distance*self.way),*self.plan[2:]))

    def _slack(self, row):
        """How far the hand moves before it meets the object."""
        c,s = math.cos(row[3]),math.sin(row[3])
        ahead,across = c*self.way[0]+s*self.way[1],-s*self.way[0]+c*self.way[1]
        p = grasp_model.frame(self.target.points,row)
        palm,finger = self.rig.boxes[0],self.rig.boxes[1]
        gaps = []
        if ahead>.1:
            gaps.append((np.quantile(p[:,0],.02)-palm[0][0]-palm[1][0])/ahead)
        if abs(across)>.1:
            trailing = np.quantile(p[:,1]*np.sign(across),.02)
            gaps.append((trailing+finger[0][1]-finger[1][1])/abs(across))
        return float(np.clip(min(gaps),0.,.07))

    def _way_clear(self, middle, distance):
        """Nothing that the camera saw stands on or beside the object's way."""
        points = self.target.points[:,:2]
        radius = np.quantile(np.linalg.norm(points-middle,axis=1),.97)
        d = self.clutter[:,:2]-middle
        along = np.clip(d@self.way,0.,distance)
        if len(d) and (np.min(np.linalg.norm(d-along[:,None]*self.way,axis=1))-radius<BESIDE
                       or np.min(np.linalg.norm(d-distance*self.way,axis=1))-radius<BACK):
            return False
        return True

    def _all_seen(self, middle, path):
        """Whether the camera saw the surface everywhere that the object or the hand will pass, except below the object.

        What it did not see could hide something, so one unseen spot on the way is enough to say no. The one exception is
        the object's own shadow where it is too small to hide anything of the catalogue (task_hiding).
        """
        if self.sweep is None:
            low,high = np.array(self.rig.low[:2])-.12,np.array(self.rig.high[:2])+.12
            grid = np.stack(np.meshgrid(*(np.arange(a,b,.012) for a,b in zip(low,high))),axis=-1).reshape(-1,2)
            near = np.linalg.norm(grid-middle,axis=1)<.40
            grid,surface = grid[near],self.target.surface[:,:2]
            seen = np.zeros(len(grid),bool)
            for i in range(0,len(grid),500):
                part = grid[i:i+500]
                if len(surface):
                    seen[i:i+500] = np.min(np.sum((part[:,None]-surface[None])**2,axis=2),axis=1)<SEEN**2
            points = self.target.points[:,:2]
            self.radius = float(np.quantile(np.linalg.norm(points-middle,axis=1),.97))
            self.sweep = grid[~seen&(np.linalg.norm(grid-middle,axis=1)>self.radius+SEEN)]
        spots = self.sweep
        if not self._crossed(spots,middle,path).any():
            return True
        if self.view is None or self.shadow:
            return False
        depth,calibration,hand = self.view
        self.shadow = True              # asked once for this picture
        self.sweep = spots = spots[~nothing_hides(spots,self.target.points,self.target.support,depth,calibration,hand=hand)]
        return not self._crossed(spots,middle,path).any()

    def _crossed(self, spots, middle, path):
        """The spots that the object or the hand passes over."""
        d = spots-middle
        far = float((path[-1][:2]-path[0][:2])@self.way)
        hit = np.linalg.norm(d-np.clip(d@self.way,0.,far)[:,None]*self.way,axis=1)<self.radius+.005
        flat = np.column_stack((spots,np.zeros(len(spots))))
        for row in path:
            p = grasp_model.frame(flat,(row[0],row[1],0.,row[3]))
            for c,h in self.rig.boxes:
                hit |= np.all(np.abs(p[:,:2]-c[:2])<np.add(h[:2],.005),axis=1)
        return hit

    # Acting -----------------------------------------------------------------------------------------------------------
    def _after_open_hand(self, seen, now):
        self.tried.append(tuple(self.plan))
        stop = super()._after_open_hand(seen,now)       # a finger may have knocked it on the way down
        if self.phase=="close":
            self.done = self.checked = 0.
            self._enter("push")
        return stop

    def _push(self, seen, now):
        x,y = self.plan[:2]
        self.done = float((np.asarray(now.tool[:2])-(x,y))@self.way)
        total = self.distance+self.slack
        if self.done-self.checked>=LOOK_EVERY and self.done<total-.002:
            self.checked = self.done
            return self._look("push")
        if self.done<total-.002:
            to = min(total,self.done+STEP)
            return self._to(x+to*self.way[0],y+to*self.way[1],self.plan[2],self.plan[3],0.,"push")
        self.wait += 1
        if self.wait<SETTLE:
            return self._to(*now.tool,now.yaw,0.,"push")
        self._enter("back_off")
        return self._look("push")

    def _after_push(self, seen, now):
        if self._displaced(seen.detail)>NEIGHBOUR_GONE:
            return Stop("Another object moved while the target was pushed. Check the surface, then ask again.","neighbour_moved")
        return None

    def _back_off(self, seen, now):
        p = grasp_model.frame(self.target.points,self.plan)
        room = self.rig.opening-float(np.ptp(np.quantile(p[:,1],(.02,.98))))
        away = min(BACK_OFF,max(0.,room/2))
        x,y = self.plan[:2]+(self.distance+self.slack-away)*self.way
        if not self._there(now,x,y,self.plan[2]) and self.wait<8:
            self.wait += 1
            return self._to(x,y,self.plan[2],self.plan[3],0.,"push")
        self.left = x,y
        self._enter("leave")
        return self._leave(seen,now)

    def _leave(self, seen, now):
        if now.tool[2]<self.travel-.004:
            height = now.tool[2]+(.003 if now.tool[2]<self.plan[2]+.05 else .03)
            return self._to(*self.left,min(height,self.travel),self.plan[3],0.,"retreat")
        self.wait += 1
        if self.wait<20:
            return self._to(*now.tool,now.yaw,0.,"retreat")
        return self._look("retreat")
