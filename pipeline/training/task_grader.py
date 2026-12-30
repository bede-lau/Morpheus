"""Grade a task from simulator truth. It can end a run or refuse to save it. It never starts, steers or repeats one."""
import mujoco as mj
import numpy as np

from .grasp_policy import DIRECTIONS
from .kitchen_manipulation_physics import HEIGHT, HOLD
from .semantic_evaluator import LiftTelemetry
from .semantic_request import identity_parts
from .task_placement import BESIDE, MOVED, SIDES
from .vision_manipulation import LANDING_SPEED, NEIGHBOUR_MOTION, FixtureWatch, _carry


def _world(direction):
    """The robot faces -x in the world, so its forward and left are the world's -x and -y."""
    return -np.asarray(direction,dtype=float)


class TaskGrader:
    def __init__(self, bench, items, *, landmarks=None):
        self.bench,self.items = bench,items
        self.landmarks = landmarks or {}
        self.watch = FixtureWatch()
        self.record = None
        self.meddled = []           # (sample, prop, shift) of everything a test moved during this motion
        self.released = None        # the prop that was let go last. It may still be rolling when the arm goes home
        self.firsts = {}            # true position of each step's target before its first try

    def index(self, name):
        """The one prop with this name, else None."""
        wanted = identity_parts(name)[0]
        categories = [identity_parts(i["category"])[0] for i in self.items]
        found = [i for i,c in enumerate(categories) if c==wanted] or [i for i,c in enumerate(categories) if wanted[-len(c):]==c]
        return found[0] if len(found)==1 else None

    def begin(self, data):
        self.record,self.at,self.meddled = LiftTelemetry(self.bench,data),0,[]
        self.watch.hit = None

    def tick(self, data):
        self.record.sample(data,self.at)
        self.watch(self.bench,data,None)
        self.at += 1

    def someone_moved(self, i, shift):
        """A test moved prop ``i`` by hand. That is not the arm's doing, so it does not count against the arm."""
        if self.record is not None:
            self.meddled.append((len(self.record.samples),i,np.asarray(shift,dtype=float)))

    def disturbed(self, allowed=None, park=False):
        """What the arm touched or moved, apart from the one object it was asked to move.

        On the way home nothing may be touched. An object that rolls on by itself after its release was not moved by the arm.
        """
        poses = np.array([s[1] for s in self.record.samples]) if self.record.samples else self.record.starts[None]
        for n,i,shift in self.meddled:
            poses[n:,i] -= shift
        motion = np.linalg.norm(poses-self.record.starts,axis=2).max(axis=0)
        touched = {i for s in self.record.samples for i,row in s[3].items() if row[3]}
        others = [i for i in range(len(self.items)) if i!=allowed and not (park and i==self.released)]
        return dict(touched=sorted(touched-{allowed}),motion=float(max(motion[others],default=0.)))

    def _contacts(self, data, a, b):
        parts = self.bench.parts
        a,b = ({int(g) for g in parts[self.bench.props[i]]} if isinstance(i,(int,np.integer)) and i>=0 else self.bench.supports for i in (a,b))
        return any((x in a and y in b) or (x in b and y in a) for x,y in data.contact.geom)

    def _gap(self, data, a, geoms):
        """Horizontal distance between collision shapes seen from above."""
        best = 9.
        for x in self.bench.parts[self.bench.props[a]]:
            for y in geoms:
                ends = np.zeros(6)
                if mj.mj_geomDistance(self.bench.model,data,int(x),int(y),1.,ends)<1.:
                    best = min(best,float(np.linalg.norm(ends[:2]-ends[3:5])))
        return best

    def true(self, step, data):
        """Whether the step's relation really holds now."""
        i = self.index(step.target)
        if i is None or step.to is None:
            return False
        at = data.xpos[self.bench.props[i]]
        if step.to.relation=="direction":
            first = self.firsts.get(step.id)
            return first is not None and float((at-first)[:2]@_world(DIRECTIONS[step.to.side]))>=MOVED
        if step.to.reference in self.landmarks:
            rows = self.landmarks[step.to.reference]
            if len(rows)!=1:
                return False
            geom = self.bench.model.geom(rows[0]).id
            own = self.bench.parts[self.bench.props[i]]
            touches = any((a in own and b==geom) or (b in own and a==geom) for a,b in data.contact.geom)
            if step.to.relation=="on":
                other = set(self.bench.supports) - {geom}
                elsewhere = any((a in own and b in other) or (b in own and a in other) for a,b in data.contact.geom)
                return bool(touches and not elsewhere and at[2]>data.geom_xpos[geom,2])
            across = (at-data.geom_xpos[geom])[:2]
            side = step.to.side
            facing = side is None or float(across@_world(SIDES[side]))>=.6*np.linalg.norm(across)
            return bool(self._gap(data,i,(geom,))<=BESIDE+.01 and not touches and self._contacts(data,i,-1) and facing)
        j = self.index(step.to.reference)
        if j is None:
            return False
        other = data.xpos[self.bench.props[j]]
        if step.to.relation=="on":
            return self._contacts(data,i,j) and not self._contacts(data,i,-1) and self._contacts(data,j,-1)
        across = (at-other)[:2]
        side = step.to.side
        facing = side is None or float(across@_world(SIDES[side]))>=.6*np.linalg.norm(across)
        return bool(self._gap(data,i,self.bench.parts[self.bench.props[j]])<=BESIDE+.01 and not self._contacts(data,i,j) and self._contacts(data,i,-1) and facing)

    def grade(self, step, data):
        """(ok, code, evidence) for the motion since ``begin``."""
        i = self.released = self.index(step.target)
        around = self.disturbed(i)
        moved = np.linalg.norm(data.xpos[list(self.bench.props)]-self.record.starts,axis=1)
        evidence = dict(target=i,touched=around["touched"],other_motion_m=around["motion"],moved_m=moved.round(4).tolist())
        if around["touched"] or around["motion"]>=NEIGHBOUR_MOTION:
            wrong = i is None or bool(around["touched"]) and moved[i]<.005
            code = "wrong_identity" if wrong else "distractor_contact" if around["touched"] else "distractor_motion"
            return False,code,evidence
        if i is None:
            return False,"unverified_target",evidence
        if self.watch.hit is not None:
            return False,"fixture_contact",dict(evidence,fixture_contact=self.watch.hit)
        samples = self.record.samples
        if not samples:
            return False,None,evidence
        path = np.array([s[1][i] for s in samples])
        rows = [s[3].get(i,(0.,0.,False,False)) for s in samples]
        start,dt = self.record.starts[i],self.bench.dt
        tail = max(1,round(.25/dt))
        along = path[-1]-start
        carry = _carry(path,start,rows,along[:2]/max(np.linalg.norm(along[:2]),1e-9),dt)
        evidence.update(carry,lift_height_max=float((path[:,2]-start[2]).max()),
                        settle_m=float(np.linalg.norm(np.ptp(path[-tail:],axis=0))))
        if step.to is None:
            held = rows[-round(HOLD/dt):]
            ok = bool(path[-1,2]-start[2]>=HEIGHT and all(min(r[:2])>=1. and not r[2] for r in held))
            return ok,None if ok else "slip",evidence
        # The rise that _carry asks for is measured from where the object stood, so a lower landing does not count as a drop.
        carried = bool(evidence["lift_height_max"]>=HEIGHT and carry["carry_hold_s"]+1e-9>=HOLD
                       and carry["landing_speed_mps"] is not None and carry["landing_speed_mps"]<LANDING_SPEED)
        relation = self.true(step,data)
        released = not any(r[3] for r in rows[-tail:])
        if step.action=="push":
            # Pushed means: the hand touched it, it never left the surface, and it lies still on it without the hand.
            pushed = bool(any(r[3] for r in rows) and evidence["lift_height_max"]<HEIGHT/2 and self._contacts(data,i,-1))
            evidence.update(pushed=pushed,relation=relation,released=released)
            ok = pushed and relation and released and evidence["settle_m"]<.003
            return ok,None if ok else "push_unverified" if relation else "push_short",evidence
        evidence.update(carried=carried,relation=relation,released=released)
        ok = carried and relation and released and evidence["settle_m"]<.003
        return ok,None if ok else "carry_unverified" if relation else "place_short",evidence

    def finished(self, plan, data):
        """Every step whose objects no later step moved must hold at the end."""
        rows = []
        for n,step in enumerate(plan.steps):
            later = {s.target for s in plan.steps[n+1:]}
            rows.append(True if step.to is None or later&set(step.names()) else self.true(step,data))
        return rows
