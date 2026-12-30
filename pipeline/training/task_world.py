"""The simulated G1 station as a task world: one continuous scene, one camera, no resets between steps.

Every decision here rests on camera depth, the robot's own commands and its finger positions. ``grader`` is the only
object that reads simulator truth. Its answer can stop a task, and nothing here uses it to choose an action.
"""
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from . import grasp_model, semantic_lift, semantic_model, semantic_owl, semantic_ranking, task_demo_room, task_placement as places, task_primitives
from .discovery_physics import Cancelled, poll
from .grasp_policy import VERSION, _close_to
from .kitchen_manipulation_physics import BASE, ROOT_Z, ManipulationBench, station as place_of
from .policy_interface import InvalidObservation, Setpoint, Stop, Target, check_frame, limit
from .policy_perception import _against, make_target, visibility, without_hand
from .policy_rig import G1, command, rig, to_base
from .policy_runner import _Eyes, _issued, run_episode
from .semantic_perception import LABEL, SelectionError, SemanticTracker, calibrated_candidates
from .sensor_integrity import integrity_reason
from .task_grader import TaskGrader
from .task_push import PushPolicy
from .task_sequence import NEVER_RESUMED, REASONS, Fault, Outcome, Seen
from .vision_camera import HeadCamera, merge_backdrops, mount
from .vision_perception import WORK_VOLUMES, Estimate
from .vision_policy import Blind
from .vision_verifier import CameraRun

TASK_POLICY = 1
STAYED = (.60,.15)          # share of a remembered surface still there, and share the camera now sees past
UNDER = (.20,.05)           # the same, for a surface that something stands on: less shows, so what shows must fit better
SAME_SURFACE = .85         # overlap both ways before a fresh surface replaces a watched one. A stack is seen as one surface
SAME_VIEW = .90             # likeness to the remembered picture that a restart asks for on top of that
KEEP_POINTS = 400
REPLAY_GAP = .2             # s between the frames of a replay
PARK_HEIGHT = .30
_STATE = mj.mjtState.mjSTATE_INTEGRATION


class _Bench(ManipulationBench):
    """The usual bench, except that the scene is set up once and then goes on."""
    live = None

    def reset(self):
        if self.live is None:
            self.live = super().reset()[0]
        return self.live,np.array((*self.home,0.,0.))


class _Chosen(SemanticTracker):
    """Follows the surface that the last look settled on. Names were matched there, not here."""
    # Follow the same calibrated surface even after recognition hands off to tracking.
    _discover = staticmethod(calibrated_candidates)

    def __init__(self, camera, points, name):
        super().__init__(camera,name,None,{},None,None,None)
        self.points = points

    def recognize(self, rgb, depth, time, camera):
        if self.selection is not None or self.error is not None:
            return
        found = self._discover(rgb,depth,camera)
        shares = [float(np.mean(_close_to(self.points,c.grasp_cloud[0],.012))) for c in found]
        if not shares or max(shares)<.5:
            self.error = SelectionError("The object is no longer where it was seen.",status="target_lost",query=self.query)
            return
        pick = found[int(np.argmax(shares))]
        self.selection = dict(status="selected",query=self.query,branch="task")
        self.selected_views,self.grasp_cloud = (pick.crop,*pick.context),pick.grasp_cloud
        self.estimates[LABEL] = pick.estimate


class _Located(SemanticTracker):
    """All the usual checks on one name, with the choice already made for every name together."""
    located = None

    def _select_calibrated(self, candidates, rgb, depth, camera, closer=None):
        selected,evidence = self.located
        if selected is None:
            raise SelectionError(semantic_ranking.explain(self.query,evidence["status"],evidence),**evidence)
        # The caller compares its own list of the same picture, so give it its own entry back.
        return next(c for c in candidates if c.estimate.pos_base==selected.estimate.pos_base),evidence


def behind_hand(depth, camera, support, hand):
    """Spots on the work surface that only the robot's own waiting hand hides. Something could stand there unseen, so a
    plan may count on them, but the policy looks again with the hand drawn back before it touches anything."""
    x,y = (np.arange(G1.low[i],G1.high[i]+.12*i,.012) for i in (0,1))
    spots = np.stack(np.meshgrid(x,y),axis=-1).reshape(-1,2)
    spots = np.column_stack((spots,np.full(len(spots),support)))
    _,_,covered,(local,seen,z,t) = _against(spots,depth,camera,.010)
    rays = np.flatnonzero(covered)
    front = (local[rays]*(seen[rays]/z[rays])[:,None])@t[:3,:3].T+t[:3,3]
    away = {p.tobytes() for p in without_hand(front,hand.tool,hand.yaw,G1)}
    return spots[rays[[p.tobytes() not in away for p in front]]] if len(rays) else spots[:0]


class _Blank:
    """A tracker for driving the empty hand home: nothing to follow, but every frame is still checked."""
    labels = (LABEL,)

    def __init__(self, camera):
        self.selection,self.error,self.first_seen,self.missing = {},None,{},{LABEL:0}
        self.estimates = {LABEL:Estimate(LABEL)}

    def update(self, rgb, depth, time):
        return ()


class SimulatedWorld:
    def __init__(self, items, *, station="kitchen", room=None, hook=None, disturb=None, check=None, memory=None, progress=None, record=False):
        self.items,self.info = items,place_of(dict(station=station))
        measured = self.info if hasattr(self.info,"add_to") else None       # a room that somebody measured (issue 34)
        self.measured = dict(room=measured) if measured else {}
        self.room = room or (measured.room if measured else dict(id=station,revision="built-in-1"))
        self.frames,self.recording,self.backdrops = [],record,[]       # for a replay, and where the pictures came from
        self.on_frame = None
        self.hook,self.disturb,self.stop_check,self.progress = hook,disturb,check,progress
        self.memory = memory or {}          # name -> grasp and picture from a saved task, and pictures that a person pointed out
        self.pending,self.located = [],{}   # names to find in this look, and what was found for them together
        self.recognized = {}                # name -> how it was first told apart: by name, or by a picture that a person pointed out
        self.pose = None if self.info.camera is None else mount(*self.info.camera)
        self.bench = _Bench([dict(type="lift")],dict(semantic_objects=items,object={},hinge={},station=station),wrist_yaw=True)
        self.data,_ = self.bench.reset()
        self.sensor = measured.sensor(self.bench) if measured else HeadCamera(
            self.bench.model,kitchen=self.info.kitchen,manipulating=True,visuals=self.bench.visuals,scale=4,pose=self.pose)
        self.camera = dict(self.sensor.calibration,work_volume=measured.work_volume if measured else WORK_VOLUMES["manipulation"],pixel_scale=self.sensor.pixel_scale)
        self.model = grasp_model.load()
        self.primitives = self.room.get("id") == task_demo_room.NAME or getattr(measured,"primitive_sequence",False)
        self.landmarks = measured.landmarks if self.primitives else {}
        self.grader = TaskGrader(self.bench,items,landmarks=self.landmarks)
        self.commands = self.step = 0
        self.last = None            # time of the last detailed frame
        self.mine = {}              # surfaces that this process has watched without a break
        self.expected = {}          # where the arm just put something
        self.matched = {}           # name -> whether the name or a picture of its model found it
        self.learned = {}           # grasps that worked, for a saved task
        self.attempts = []
        self.pushes = set()         # moves that the last check could only plan as a push
        self.holding = None         # the step whose object is meant to stay in the hand

    provenance = property(lambda self:dict(task=TASK_POLICY,policy=VERSION,grasp_model=self.model.digest,rig=G1.name,
                                           recognition="rgbd-primitives-1" if self.primitives else semantic_model.REVISION,selector=semantic_ranking.digest()))

    # The room across processes ---------------------------------------------------------------------------------------
    def snapshot(self, path):
        """The physical state of the room. This is the world going on by itself, not part of what the robot remembers."""
        state = np.empty(mj.mj_stateSize(self.bench.model,_STATE))
        mj.mj_getState(self.bench.model,self.data,state,_STATE)
        np.savez(path,state=state,firsts=json.dumps({k:list(v) for k,v in self.grader.firsts.items()}))

    def restore(self, path):
        with np.load(path,allow_pickle=False) as saved:
            mj.mj_setState(self.bench.model,self.data,saved["state"],_STATE)
            self.grader.firsts = {int(k):np.array(v) for k,v in json.loads(str(saved["firsts"])).items()}
        mj.mj_forward(self.bench.model,self.data)

    # The robot's own body --------------------------------------------------------------------------------------------
    def commanded(self):
        """The setpoint that the actuators hold now."""
        x,y,z,jaw,*rest = self.data.ctrl[self.bench.ctrl]
        return Setpoint(tuple(map(float,to_base(np.add((x,y,z),(*BASE,ROOT_Z))))),float(rest[-1]),float(jaw))

    def _wait(self, seconds):
        for _ in range(round(seconds/self.bench.dt)):
            if self.disturb is not None:
                self.disturb(self.bench,self.data,"wait")
            mj.mj_step(self.bench.model,self.data)
            self.step += 1
            self._keep("wait")
        mj.mj_forward(self.bench.model,self.data)

    def _keep(self, phase):
        """A frame for the replay, a few times a second."""
        now = float(self.data.time)
        if self.recording and (not self.frames or now-self.frames[-1]["time"]>=REPLAY_GAP):
            self.frames.append(self.bench.frame(self.data,self.step,max(self.step,1),phase,now))
            if self.on_frame is not None:
                self.on_frame(self.frames[-1])

    def backdrop(self):
        """What stood behind the objects in every picture that the robot used."""
        return merge_backdrops([*self.backdrops,self.sensor.backdrop_provenance()])

    def hand_empty(self):
        """Closed fingers that stopped short of where they were sent have something between them."""
        now = self.commanded()
        if now.jaw<=.001:
            return True
        self._wait(.2)
        fingers = self.data.qpos[self.bench.q[3:5]]
        return bool(now.jaw>=.9*G1.jaw_max and np.min(fingers)>now.jaw-.002)

    # Looking ---------------------------------------------------------------------------------------------------------
    def _frame(self):
        actual = self.sensor.capture(self.data,step=self.step,phase="look")
        frame = actual if self.hook is None else self.hook(actual)
        if frame is None:
            frame = replace(actual,rgb=np.zeros_like(actual.rgb),depth=np.zeros_like(actual.depth))
        try:
            check_frame(frame.rgb,frame.depth,frame.t,shape=actual.depth.shape,previous_t=self.last,now=actual.t,
                        limits=(self.camera["depth_min"],self.camera["depth_max"]))
        except InvalidObservation as exc:
            raise Fault(exc.code,str(exc)) from exc
        reason = integrity_reason(frame.rgb,frame.depth,self.camera)
        if reason is not None:
            raise Fault("blind",reason)
        self.last = float(frame.t)
        return frame

    def _still(self):
        """A picture of a room at rest: two looks a tenth of a second apart that agree."""
        self._wait(.1)
        before = self._frame()
        for _ in range(25):
            self._wait(.1)
            now = self._frame()
            both = (before.depth>0)&(now.depth>0)
            if np.count_nonzero(np.abs(before.depth-now.depth)[both]>.004)<=40:
                return now
            before = now
        raise Fault("target_moved","Something in view kept moving.")

    def _closer(self, first):
        """The same view at the same moment with twice the detail, or None if that picture is no good. The arm does not move."""
        sensor = self.sensor.closer()
        frame = sensor.capture(self.data,step=self.step,phase="look")
        self.backdrops.append(sensor.backdrop_provenance())
        camera = dict(sensor.calibration,work_volume=self.camera["work_volume"],pixel_scale=sensor.pixel_scale)
        try:
            check_frame(frame.rgb,frame.depth,first.t,shape=(camera["height"],camera["width"]),previous_t=None,now=first.t,
                        limits=(camera["depth_min"],camera["depth_max"]))
        except InvalidObservation:
            return None
        return None if integrity_reason(frame.rgb,frame.depth,camera) is not None else (frame.rgb,frame.depth,camera)

    def _view(self, points, rgb):
        """An encoding of the picture around a surface, to know it again after a restart."""
        t = np.asarray(self.camera["T_mount_camera"]).reshape(4,4)
        local = (points-t[:3,3])@t[:3,:3]
        u = local[:,0]*self.camera["fx"]/local[:,2]+self.camera["cx"]
        v = local[:,1]*self.camera["fy"]/local[:,2]+self.camera["cy"]
        side = max(24,int(1.3*max(np.ptp(u),np.ptp(v))))
        x = int(np.clip((u.min()+u.max()-side)/2,0,rgb.shape[1]-side))
        y = int(np.clip((v.min()+v.max()-side)/2,0,rgb.shape[0]-side))
        return self._embed(np.ascontiguousarray(rgb[y:y+side,x:x+side]))

    def _embed(self, crop):
        return semantic_model.load().embed([crop])[0].tolist()

    def _name(self, name, frame, found):
        """Match a name to a single visible RGB-D proposal, or refuse."""
        if self.primitives:
            spec = task_primitives.description(name)
            if spec is not None:
                cloud,status = task_primitives.select(spec,found)
            elif self.room.get("id") == task_demo_room.NAME:
                cloud,status = task_demo_room.landmark(name,found)
            else:
                return None,"absent",f'No visual description for "{name}" in this room.'
            if cloud is not None:
                self.matched[name] = "rgbd_description"
            return cloud,status,None
        model = semantic_model.load()
        supports = lambda views,query,bare: semantic_lift._supports_description(
            views,query,bare,model=model,confirmer=semantic_owl.load())
        if name not in self.located:
            shown = {n:m["shown"] for n,m in self.memory.items() if m.get("shown")}
            find = partial(semantic_ranking.locate,found,[*self.pending,name],frame.rgb,frame.depth,self.camera,model,examples=shown,
                           albums={n:self.measured["room"].album(n) for n in (*self.pending,name)} if self.measured and not self.primitives else None)
            self.located = find()
            closer = self._closer(frame) if any(e.get("look_again") for _,e in self.located.values()) else None
            if closer is not None:
                self.located = find(closer=closer)
            self.located = {n:(c,{k:v for k,v in e.items() if k!="look_again"}) for n,(c,e) in self.located.items()}
        tracker = _Located(self.camera,name,model.score,{},None,model.embed,
                                  (self.memory.get(name) or {}).get("view"),supports)
        tracker.located = self.located[name]
        tracker.recognize(frame.rgb,frame.depth,frame.t,self.camera)
        if tracker.error is not None:
            status = tracker.error.evidence.get("status","absent")
            return None,status if status in REASONS else "absent",str(tracker.error)
        points = tracker.grasp_cloud[0]
        for other,(own,_) in self.mine.items():
            if other!=name and other not in self.pending and np.mean(_close_to(points,own,.006))>.5:
                return None,"same_object",f'What looks like the "{name}" is the "{other}".'
        self.matched[name] = self.located[name][1].get("matched_by")
        self.recognized.setdefault(name,self.located[name][1].get("branch"))
        return tracker.grasp_cloud,"seen",None

    def observe(self, names, known):
        frame = self._still()
        found = calibrated_candidates(frame.rgb,frame.depth,self.camera)
        image = places.point_image(frame.depth,self.camera)[frame.depth>0]
        objects = {}
        again = {name:self._again(name,known.get(name),frame,found,image) for name in names
                 if name not in self.landmarks and (not self.primitives or name in self.expected or name in self.learned)}
        self.pending,self.located = [n for n in names if n not in self.landmarks and again.get(n) is None],{}
        for name in names:
            cloud = again.get(name)
            status,reason = "seen",None
            if name in self.landmarks:
                goals = self.landmarks[name]
                cloud = task_primitives.surface(goals[0],image,self.info.counter-.848) if len(goals)==1 else None
                status = "seen" if cloud is not None else "ambiguous" if len(goals)>1 else "absent"
                self.matched[name] = "calibrated_landmark"
            elif cloud is None:
                cloud,status,reason = self._name(name,frame,found)
            if cloud is None:
                self.mine.pop(name,None)
                objects[name] = dict(status=status,reason=reason)
                continue
            points,support = np.asarray(cloud[0]),float(cloud[1])
            self.mine[name] = points,support
            objects[name] = dict(status="seen",position=[float(v) for v in np.median(points,axis=0)],support=support,
                                 size=len(points),points=np.round(points[::max(1,len(points)//KEEP_POINTS)],4).tolist(),
                                 view=self._identity_view(points,frame),matched_by=self.matched.get(name))
        self.expected.clear()
        return Seen(float(frame.t),objects,(frame,found))

    def _identity_view(self, points, frame):
        if self.primitives:
            return task_primitives.view(points,frame.rgb,frame.depth,self.camera)
        return self._view(points,frame.rgb)

    def _again(self, name, known, frame, found, image):
        """The same object as before, without asking for its name again. None if there is any doubt."""
        if name in self.expected:
            return self._arrived(found,image,*self.expected[name])
        watched = name in self.mine
        if not watched and not (known and known["points"]):
            return None
        points,support = self.mine[name] if watched else (np.array(known["points"],dtype=float),float(known["support"]))
        present,gone,cover = visibility(points,frame.depth,self.camera)
        # Something put on top hides a surface without moving it. Something passing in front does not stand on it.
        under = len(cover)>0 and np.mean(places._within(cover[::max(1,len(cover)//200),:2],points,-.01))>.5
        if not under and present<STAYED[0] or gone>STAYED[1]:
            return None
        if under and present<STAYED[0]:
            return None if present<UNDER[0] or gone>UNDER[1] else (points,support)
        cloud,size = (points,support),len(points) if watched else known["size"]     # a checkpoint keeps a thinned surface
        for c in found:             # refresh it, unless the camera now sees it joined to something else
            own = np.asarray(c.grasp_cloud[0])
            if (len(own)<=1.25*size
                    and min(np.mean(_close_to(points,own,.012)),np.mean(_close_to(own,points,.012)))>=SAME_SURFACE):
                cloud = own,float(c.grasp_cloud[1])
        if not watched:             # nobody watched during a restart, so it must also look the same
            if float(np.dot(self._identity_view(cloud[0],frame),known["view"]))<SAME_VIEW:
                return None
        return cloud

    def _arrived(self, found, image, points, support, reference):
        """What now stands where the arm let go, if it is about the right size."""
        middle = np.median(points[:,:2],axis=0)
        if reference is not None:
            above = places.standing(image,reference,middle)
            return None if above is None or len(above)<.3*len(points) else (above,support)
        near = [c for c in found if np.linalg.norm(np.median(c.grasp_cloud[0][:,:2],axis=0)-middle)<.045
                and .3*len(points)<len(c.grasp_cloud[0])<3.*len(points)]
        return near[0].grasp_cloud if len(near)==1 else None

    # Checking a plan before any motion --------------------------------------------------------------------------------
    def _destination(self, step, surfaces):
        to = step.to
        points,support = surfaces[to.reference] if to.reference else (None,0.)
        return places.Destination(to.relation,to.side,points,support)

    def _surfaces(self, seen):
        return {n:self.mine[n] for n,o in seen.objects.items() if o["status"]=="seen" and n in self.mine}

    def preflight(self, plan, seen, done):
        """Plan every remaining step on this picture, moving the surfaces along as if each one had worked."""
        frame,found = seen.detail
        surfaces = self._surfaces(seen)
        home = Setpoint(rig(self.bench).home,0.,0.)
        for step in plan.steps:
            if step.id in done:
                continue
            if step.target in self.landmarks:
                return "no_grasp",f'The "{step.target}" is a fixed landmark.'
            points,support = surfaces[step.target]
            whole = [c for c in found if np.mean(_close_to(points,c.grasp_cloud[0],.012))>=.5]
            if step.target in {s.target for s in plan.steps if s.id<step.id and s.id not in done}:
                whole = None                    # it will have been moved by then
            if whole is not None and (not whole or len(whole[0].grasp_cloud[0])>1.6*len(points)):
                return "no_grasp",f'The "{step.target}" touches or stands on something, so I cannot grasp it alone.'
            if whole and whole[0].large:
                return "no_grasp",f'The "{step.target}" is too large or too near for the robot to move.'
            target = make_target((points,support),tuple(np.median(points,axis=0)),frame.depth,self.camera,G1,home.tool)
            # Everything that was planned to move is drawn where it will be, not where it is.
            clutter = target.clutter
            for name,(new,_) in surfaces.items():
                old = self.mine[name][0]
                if name!=step.target and new is not old:
                    clutter = np.concatenate((clutter[~_close_to(clutter,old,.010)],new))
            if self.mine[step.target][0] is not points:
                clutter = clutter[~_close_to(clutter,self.mine[step.target][0],.010)]
            target = replace(target,clutter=clutter,surface=np.concatenate((target.surface,behind_hand(frame.depth,self.camera,support,home))))
            low,high = np.subtract(G1.low,.02),np.add(G1.high,.02)
            if np.any(np.median(points,axis=0)[:2]<low[:2]) or np.any(np.median(points,axis=0)[:2]>high[:2]):
                return "unreachable",f'The "{step.target}" is out of reach.'
            policy = self._policy(step,surfaces)
            policy.reset(target,rig(self.bench))
            if step.action=="push" and self.mine[step.target][0] is points:
                policy.view = frame.depth,self.camera,(home.tool,home.yaw,rig(self.bench))
            stop = policy._replan()
            spot = None if stop is not None or step.to is None else policy._spot(target.surface)
            self.pushes.discard(step.id)
            if spot is None and step.action=="move" and step.to.relation=="direction":
                # A lift is the normal way to move something. Only where none is possible does the same move become a push.
                other = self._policy(replace(step,action="push"),surfaces)
                other.reset(target,G1)
                if self.mine[step.target][0] is points:
                    other.view = frame.depth,self.camera,(home.tool,home.yaw,G1)
                if other._replan() is None:
                    policy,stop,spot = other,None,other._spot(target.surface)
                    self.pushes.add(step.id)
            if stop is not None and stop.code!="no_space" and step.action!="push":
                return "no_grasp",f'"{step.target}": {stop.reason}'
            if step.to is None:
                continue
            if spot is None:
                if step.action=="push":
                    side = step.to.side if step.to.side in ("forward","back") else "to the "+step.to.side
                    other = f' I can lift it instead. Say: move the {step.target} {side}.' if self._could_lift(step,target,surfaces) else ""
                    return stop.code,f'"{step.target}": {stop.reason}{other}'
                where = step.to.reference
                if where and np.any(np.median(surfaces[where][0],axis=0)[:2]>high[:2]):
                    return "unreachable",f'The "{where}" is out of reach.'
                return "no_space",f'There is no clear space for the "{step.target}" '+(
                    f'{step.to.relation} the "{where}".' if where else "on that side.")
            surfaces[step.target] = points+np.array((*(spot[:2]-policy.plan[:2]),spot[2]-policy.plan[2])),support+spot[2]-policy.plan[2]
        return None

    def _could_lift(self, step, target, surfaces):
        """Whether the same move would pass this check by lifting. It is only offered: a push never turns into a lift unasked."""
        policy = self._policy(replace(step,action="move"),surfaces)
        policy.reset(target,G1)
        return policy._replan() is None and policy._spot(target.surface) is not None

    def holds(self, step, seen, start, doubt=0.):
        if step.to is None:
            return self.holding==step.id and not self.hand_empty()
        surfaces = self._surfaces(seen)
        if any(n not in surfaces for n in step.names()):
            return None
        points,support = surfaces[step.target]
        reference = surfaces.get(step.to.reference,(None,None))
        return places.holds(step.to.relation,step.to.side,points,reference[0],start=start,support=support,doubt=doubt,
                            reference_support=reference[1])

    def changed(self, step, seen, shape):
        """0 if the target shows the height and outline that it had before its first try. Otherwise the metres that it may
        seem to have moved by tipping over alone, or infinity when nothing was kept to compare with."""
        points,support = self.mine[step.target]
        if not shape:
            return np.inf
        shape = np.array(shape)
        return places.tipping_shift(shape) if places.changed_shape(shape,points-(0.,0.,support)) else 0.

    # Acting ----------------------------------------------------------------------------------------------------------
    def _policy(self, step, surfaces):
        if step.action=="push":
            return PushPolicy(self.model,step.to.side)
        prior = (self.memory.get(step.target) or {}).get("grasp")
        destination = places.Destination("hold") if step.to is None else self._destination(step,surfaces)
        policy = places.PlacePolicy(self.model,destination,prior=prior)
        if step.to is None:
            policy.place = None
        return policy

    def _count(self):
        self.commands += 1

    def _each(self, bench, data, phase):
        self.grader.tick(data)
        self._keep(phase)
        if self.disturb is not None:
            self.disturb(bench,data,phase)

    def act(self, step, seen):
        if step.id in self.pushes:
            step = replace(step,action="push")      # carried out and graded as a push, and reported as one
        surfaces = self._surfaces(seen)
        points,support = surfaces[step.target]
        policy = self._policy(step,surfaces)
        camera = CameraRun(self.bench.model,(LABEL,),"task",self.hook,scene="manipulation",visuals=self.bench.visuals,
                           tracker=partial(_Chosen,points=points,name=step.target),recognition_sensor=self.sensor,
                           pose=self.pose,backdrop=self.info.kitchen,**self.measured)
        before = self.commands
        index = self.grader.index(step.target)
        if index is not None:
            self.grader.firsts.setdefault(step.id,self.data.xpos[self.bench.props[index]].copy())
        self.grader.begin(self.data)
        progress = None if self.progress is None else lambda phase,attempt:self.progress(step,phase)
        stop = None
        try:
            stop = run_episode(self.bench,policy,camera,rig(self.bench),check=self.stop_check,on_control_step=self._count,disturb=self._each,
                               on_phase=progress)["stop"]
        except Cancelled:
            stop = Stop("Stopped by you.","cancelled")
        except SelectionError as exc:
            stop = Stop(str(exc),"target_lost")
        except Blind as exc:
            stop = Stop(str(exc),"blind")
        self.backdrops.append(camera.backdrop_provenance())
        commands = self.commands-before
        ok,code,evidence = self.grader.grade(step,self.data)
        evidence = dict(evidence,**self.bench.materials)
        planned = dict(planned_m=policy.distance,slack_m=policy.slack) if step.action=="push" and policy.plan is not None else {}
        self.attempts.append(dict(step=step.id,how="pushed" if step.action=="push" else "lifted",**planned,stop=stop and stop.code,verdict=code,ok=ok,commands=commands,evidence=evidence,
                                  tries=len(policy.episode.attempts),recoveries=policy.episode.recoveries))
        if commands and code in NEVER_RESUMED and (stop is None or stop.code not in NEVER_RESUMED):
            return Outcome(False,code,REASONS[code]+" The arm touched or moved something else.",commands,evidence)
        if stop is not None:
            return Outcome(False,stop.code,stop.reason,commands,evidence)
        if not ok:
            return Outcome(False,"grader_disagrees","The arm finished, but the check in simulation did not confirm the move.",commands,evidence)
        self.learned[step.target] = dict(grasp=(self.learned.get(step.target) or {}).get("grasp") if step.action=="push" else policy.memory(),view=seen.objects[step.target]["view"])
        for name,kept in self.memory.items():       # a saved task has to know a pointed-out object again
            if kept.get("shown"):
                self.learned.setdefault(name,{})["shown"] = kept["shown"]
        if step.to is None:
            self.holding = step.id
            return Outcome(True,None,None,commands,evidence)
        shift = np.array((*(policy.goal_spot[:2]-policy.plan[:2]),policy.goal_spot[2]-policy.plan[2]))
        self.expected[step.target] = (policy.target.points+shift,support+float(shift[2]),
                                      surfaces[step.to.reference][0] if step.to.relation=="on" else None)
        return Outcome(True,None,None,commands,evidence)

    def park(self):
        """Raise the empty hand and draw it back so that it hides nothing."""
        now = self.commanded()
        home = Setpoint(tuple(rig(self.bench).home),0.,0.,"park")
        near = lambda a,b:np.linalg.norm(np.subtract(a.tool,b.tool))<.002 and abs(a.yaw-b.yaw)<.01 and a.jaw<=.001
        if near(now,home):
            return Outcome(True,None,None,0)
        camera = CameraRun(self.bench.model,(LABEL,),"park",self.hook,scene="manipulation",visuals=self.bench.visuals,
                           tracker=_Blank,recognition_sensor=None,pose=self.pose,backdrop=self.info.kitchen,**self.measured)
        eyes = _Eyes(camera,G1)
        commands,before,step = [now],self.commands,0
        height = float(min(G1.high[2],max(PARK_HEIGHT,now.tool[2])))
        ticks = self.bench.frame_steps
        self.grader.begin(self.data)
        try:
            self._wait(.05)
            camera.capture(self.data,[_issued(now)],0)
            eyes.start()
            for _ in range(400):
                poll(self.stop_check)
                if near(now,home):
                    break
                x,y,z = now.tool
                if now.jaw>.001:
                    goal = Setpoint((x,y,z),now.yaw,0.,"park")
                elif np.linalg.norm(np.subtract((x,y),home.tool[:2]))>.01:
                    goal = Setpoint((x,y,height) if z<height-.01 else (*home.tool[:2],height),now.yaw,0.,"park")
                else:
                    goal = home
                following = limit(G1,now,goal,ticks*self.bench.dt)
                start,finish = command(now),command(following)
                for i in range(1,ticks+1):
                    self.data.ctrl[self.bench.ctrl] = self.bench.signals(start+(finish-start)*(i/ticks))
                    self._count()
                    self._each(self.bench,self.data,"park")
                    mj.mj_step(self.bench.model,self.data)
                    step += 1
                mj.mj_forward(self.bench.model,self.data)
                now = following
                commands.append(now)
                eyes.frame(self.data,commands,step)
        except InvalidObservation as exc:
            return Outcome(False,exc.code,str(exc),self.commands-before)
        except Blind as exc:
            return Outcome(False,"blind",str(exc),self.commands-before)
        except Cancelled:
            return Outcome(False,"cancelled","Stopped by you.",self.commands-before)
        self.backdrops.append(camera.backdrop_provenance())
        around = self.grader.disturbed(park=True)
        used = self.commands-before
        if around["touched"] or around["motion"]>=.015:
            code = "distractor_contact" if around["touched"] else "distractor_motion"
            return Outcome(False,code,REASONS[code]+" The arm touched something on its way back.",used,around)
        return Outcome(True,None,None,used) if near(now,home) else Outcome(False,"timeout","The arm did not get back.",used)
