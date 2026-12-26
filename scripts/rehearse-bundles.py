#!/usr/bin/env python3
"""Rehearse the life of a policy bundle on a simulated robot: install, fault, restart, rollback, resume. Simulation only.

The receiver is a process of its own and is really killed. This script is everything outside it: the operator station, the
camera, the actuators and the MuJoCo world, which keeps running while the receiver is dead. Nothing reaches an actuator unless
the receiver returned it.

The correct object is given, as in the ``given`` track of the benchmarks, so these runs measure the receiver and not
recognition. Scene, promotion and checkpoint records are stand-ins until issues 34, 35 and 36 deliver theirs.

    python scripts/rehearse-bundles.py --set pilot --robots g1 so101 --out .morpheus/training/bundles/pilot.jsonl
    python scripts/rehearse-bundles.py --summary .morpheus/training/bundles/pilot.jsonl

Rows are written as they finish, and a rerun continues where the file stops.
"""
import argparse
import base64
from collections import deque
from functools import partial
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import mujoco as mj
import numpy as np

from pipeline.training import bundle_model as M, grasp_model, policy_bundle as B, policy_runner, robots, semantic_scene
from pipeline.training.grasp_policy import GraspPolicy
from pipeline.training.kitchen_manipulation_physics import STATIONS
from pipeline.training.policy_interface import InvalidObservation, Setpoint, check_frame, limit
from pipeline.training.semantic_perception import LABEL, SemanticTracker, discover_candidates

SETS = {"pilot":67000000,"held_out":102000000}
FAULTS = ("kill","emergency_stop","heartbeat","sensor","disconnect")
PHASES = ("travel","descend")
# Latency in ms of everything that crosses the link, and how far the camera really is from its calibration: mm and degrees.
CONDITIONS = {"nominal":(0,0,0),"late_10":(10,0,0),"late_20":(20,0,0),"late_30":(30,0,0),"camera_3mm":(0,3,.3),
              "camera_10mm":(0,10,1.),"late_20_camera_3mm":(20,3,.3)}
FRAME = .05
NEAR = .035         # m: how close to where it was the object must be seen again for a finished step to still hold


class Blocked(InvalidObservation):
    """The receiver returned no command, so the runner ends the episode before anything is written."""
    def __init__(self, code):
        super().__init__(f"The receiver refused: {code}.","receiver_"+code)


class Dead(Exception):
    pass


class Link:
    """The receiver process and a connection to it."""
    def __init__(self, store):
        self.store,self.now = store,0.
        self.start()

    def start(self):
        t = time.perf_counter()
        self.process = subprocess.Popen([sys.executable,"-m","pipeline.training.bundle_receiver",str(self.store),"--simulated-clock",
                                         "--allow-standins"],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        hello = self._read()
        if not hello["ok"]:
            raise B.Refused(hello["code"],hello["detail"])
        self.start_s = time.perf_counter()-t
        self.session = None
        return hello["result"]

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise Dead
        return json.loads(line)

    def ask(self, do, **args):
        try:
            self.process.stdin.write(json.dumps(dict(do=do,args=args,now=self.now))+"\n")
            self.process.stdin.flush()
            reply = self._read()
        except (BrokenPipeError,ValueError):
            raise Dead from None
        if not reply["ok"]:
            if reply["code"]=="bad_message":
                raise ValueError(reply["detail"])
            raise B.Refused(reply["code"],reply["detail"])
        return reply["result"]

    def kill(self):
        self.process.send_signal(signal.SIGKILL)
        self.process.wait()

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            self.process.wait(10)

    def deliver(self, data, *, stop=None):
        sha = B.sha256(data)
        at = self.ask("begin",digest=sha,size=len(data))
        while at<(stop or len(data)):
            at = self.ask("chunk",digest=sha,offset=at,data=base64.b64encode(data[at:at+500_000]).decode())
        return sha


class World:
    """One scene that outlives every episode and every receiver process."""
    def __init__(self, name, seed, condition, link):
        self.robot,self.link = robots.get(name),link
        self.latency,shift,turn = CONDITIONS[condition]
        self.latency /= 1000
        self.scene = self._scene(name,seed)
        self.bench = self.robot.bench(self.scene)
        self.data,_ = self.bench.reset()
        self.rig = self.robot.rig
        self.held = self.bench.command(Setpoint(tuple(self.rig.home),0.,0.,"start"))
        self.moved = self._moved_camera(shift/1000,math.radians(turn))
        self.queue = deque()            # messages on their way: arrival time, request, arguments
        self.applied = self.held        # the last target that reached the actuators
        self.settle()
        self.beats = self.numbers = 0
        self.next_beat = self.data.time
        self.beating = self.seeing = True
        self.writes = self.refused = 0
        self.phase,self.on_tick = "start",None
        self.eye = None
        self.selected = None

    @staticmethod
    def _scene(name, seed):
        """Three objects within reach. The first is the target."""
        rng = np.random.default_rng(seed)
        names = ("lemon","avocado","cup")
        for attempt in range(50):
            items = semantic_scene.scene(seed+1000*attempt,categories=names)
            if name!="so101":
                break
            from pipeline.training.so101_bench import arrange
            try:
                arrange(items,rng)
                break
            except ValueError:
                pass
        return dict(semantic_objects=items,object={},hinge={},station="kitchen")

    def _moved_camera(self, shift, turn):
        """Where the camera really is. Its calibration still says otherwise."""
        def move(camera):
            if not shift and not turn:
                return camera
            c,s = math.cos(turn),math.sin(turn)
            for sensor in (camera.sensor,camera.recognition_sensor):
                pose = np.array(sensor.pose)
                sensor.rays = sensor.rays@pose[:3,:3]
                pose[:3,:3] = np.array(((c,-s,0),(s,c,0),(0,0,1)))@pose[:3,:3]
                pose[0,3] += shift
                sensor.pose = pose
                sensor.rays = sensor.rays@pose[:3,:3].T
            return camera
        return move

    def settle(self):
        """Start from what the actuators hold. Targets that were still on their way are gone."""
        self.held = self.applied
        self.late = deque([self.held]*round(self.latency/self.bench.dt))

    # What policy_runner needs of a bench. The rest is the real one's.
    def __getattr__(self, name):
        return getattr(self.__dict__["bench"],name)

    def reset(self):
        return self.data,None

    def setpoint(self):
        """The last target the runner asked for, in the interface's terms."""
        tool = self.held[:3] if self.robot.name!="g1" else self.robot.to_base(self.held[:3])
        return Setpoint(tuple(map(float,tool)),float(self.held[4]),float(self.held[3]))

    def drive(self, data, target):
        """One actuator write, if the receiver returns it."""
        self.held = target
        self.late.append(target)
        delayed = self.late.popleft()
        wanted = SimpleNamespace(qpos=data.qpos,ctrl=data.ctrl.copy())
        self.bench.drive(wanted,delayed)
        self.deliver_messages()
        self.numbers += 1
        try:
            values = self.link.ask("command",session=self.link.session,number=self.numbers,
                                   values=wanted.ctrl[self.bench.ctrl].tolist(),current=data.ctrl[self.bench.ctrl].tolist())
        except B.Refused as exc:
            self.refused += 1
            raise Blocked(exc.code) from None
        except Dead:
            self.refused += 1
            raise Blocked("dead") from None
        data.ctrl[self.bench.ctrl] = values
        self.applied = delayed
        self.writes += 1

    # The operator station and the camera ------------------------------------------
    def deliver_messages(self):
        now = float(self.data.time)
        self.link.now = now
        if self.beating and now>=self.next_beat-1e-9:
            self.beats += 1
            self.queue.append((now+self.latency,"heartbeat",dict(number=self.beats)))
            self.next_beat = now+FRAME
        for item in [m for m in self.queue if m[0]<=now+1e-9]:
            self.queue.remove(item)
            try:
                self.link.ask(item[1],session=self.link.session,**item[2])
            except (B.Refused,Dead):
                pass

    def saw(self, t, valid=True):
        if self.seeing:
            self.queue.append((float(self.data.time)+self.latency,"observe",dict(t=float(t),valid=valid)))

    def camera(self, *, tracker=None):
        camera = self.moved(robots.cameras(self.robot,self,STATIONS["kitchen"],tracker=tracker or self.tracker()))
        capture = camera.capture

        def reported(data, commands, step):
            """The receiver hears of a frame only after it passed the runner's own checks."""
            try:
                capture(data,commands,step)
            except Exception:
                self.saw(data.time,False)
                raise
            self.saw(camera.frame_time)
        camera.capture = reported
        return camera

    def tracker(self):
        body = self.bench.props[0]
        at = self.robot.to_base(tuple(self.data.xpos[body]))

        class Given(SemanticTracker):
            def recognize(self, rgb, depth, t, camera):
                if self.selection is None and self.error is None:
                    found = discover_candidates(rgb,depth,camera)
                    if not found:
                        return
                    pick = min(found,key=lambda c:math.dist(at[:2],c.estimate.pos_base[:2]))
                    if math.dist(at[:2],pick.estimate.pos_base[:2])>.06:
                        return
                    self.selection,self.grasp_cloud = dict(status="selected",query="target"),pick.grasp_cloud
                    self.selected_views,self.estimates[LABEL] = (pick.crop,),pick.estimate
        return partial(Given,query="target",score=None,cache={},confirm=None,embed=None,reference=None)

    def rest(self, seconds, *, look=False):
        """Let time pass with the actuators holding what they hold."""
        for i in range(round(seconds/self.bench.dt)):
            if look and i%self.bench.frame_steps==0:
                self.look()
            self.deliver_messages()
            mj.mj_step(self.bench.model,self.data)
        mj.mj_forward(self.bench.model,self.data)

    def look(self):
        """One checked tracking frame outside an episode."""
        if self.eye is None:
            self.eye = self.moved(robots.cameras(self.robot,self,STATIONS["kitchen"],tracker=self.tracker()))
        sensor = self.eye.sensor
        mj.mj_forward(self.bench.model,self.data)
        frame = sensor.capture(self.data,step=0,phase="wait")
        cal = self.eye.calibration
        try:
            check_frame(frame.rgb,frame.depth,frame.t,shape=frame.depth.shape,now=float(self.data.time),
                        limits=(cal["depth_min"],cal["depth_max"]))
            self.saw(frame.t)
        except InvalidObservation:
            self.saw(frame.t,False)
        return frame

    def seen_at(self, near):
        """The camera's own position of the raised surface closest to ``near``, from a detailed frame, and its time."""
        mj.mj_forward(self.bench.model,self.data)
        if self.eye is None:
            self.look()
        sensor = self.eye.recognition_sensor
        frame = sensor.capture(self.data,step=0,phase="wait")
        calibration = dict(sensor.calibration,work_volume=self.eye.calibration["work_volume"],pixel_scale=sensor.pixel_scale)
        found = [c.estimate.pos_base for c in discover_candidates(frame.rgb,frame.depth,calibration)]
        return (min(found,key=lambda p:math.dist(p[:2],near[:2])) if found else None),float(frame.t)


class Station:
    """The operator's side: connecting, arming and running."""
    def __init__(self, world):
        self.world,self.link = world,world.link

    def connect(self):
        w = self.world
        w.beating = w.seeing = True
        w.queue.clear()
        w.settle()
        w.beats = w.numbers = 0
        self.link.now = float(w.data.time)
        self.link.session = self.link.ask("connect")
        self.link.ask("emergency_stop",pressed=False)
        w.next_beat = float(w.data.time)

    def arm(self, *, task="new", holds=None):
        """New frames, a fresh check of everything, then the operator's yes. Returns wall seconds for the check."""
        self.world.rest(.2+self.world.latency,look=True)
        t = time.perf_counter()
        if callable(holds):
            holds = holds()
        offer = self.link.ask("prepare",session=self.link.session,task=task,holds=holds)
        self.check_s = time.perf_counter()-t
        self.link.ask("arm",session=self.link.session,code=offer["code"],digest=offer["sha256"],operator="rehearsal")
        self.world.deliver_messages()
        return offer

    def policy(self):
        """The scorer of the active version, read from the receiver's own store."""
        active = self.link.ask("status")["active"]
        data = (self.link.store/"versions"/active["sha256"]).read_bytes()
        return GraspPolicy(M.load_model(B.read(data,active["sha256"])))

    def run(self):
        w = self.world
        # The runner starts an episode at the home pose, which is where the arm is.
        result = policy_runner.run_episode(w,self.policy(),w.camera(),w.rig,disturb=self._disturb)
        return result

    def _disturb(self, bench, data, phase):
        self.world.phase = phase
        if self.world.on_tick is not None:
            self.world.on_tick()

    def home(self):
        """Back to the start through the gate, straight up first. Only with an open hand."""
        w = self.world
        at = w.setpoint()
        if at.jaw>.002:
            raise B.Refused("not_armed","The hand is not empty. An operator must clear it.")
        high = w.rig.high[2]
        goals = [(*at.tool[:2],high),(*w.rig.aside(at.tool),high),tuple(w.rig.home)]
        for i,goal in enumerate(goals):
            goal = Setpoint(goal,at.yaw if i<2 else 0.,0.,"home")
            for _ in range(200):
                if math.dist(at.tool,goal.tool)<1e-4 and abs(at.yaw-goal.yaw)<1e-4 and at.jaw<1e-6:
                    break
                step = limit(w.rig,at,goal,FRAME)
                a,b = w.bench.command(at),w.bench.command(step)
                w.look()
                for k in range(1,w.bench.frame_steps+1):
                    w.drive(w.data,a+(b-a)*(k/w.bench.frame_steps))
                    mj.mj_step(w.bench.model,w.data)
                at = step
        mj.mj_forward(w.bench.model,w.data)


def bundles(name, folder):
    """Version 1 is the robot's trained scorer. Version 2, the update that will be rolled back, keeps half of its networks."""
    import torch
    files = [folder/f"{name}-{v}.bundle" for v in (1,2)]
    scene = M.standin_scene()
    profile = M.receiver_profile(name,scene["digest"])
    if not all(f.exists() for f in files):
        source = grasp_model.path(robots.get(name).rig)
        report = json.loads(source.with_suffix(".json").read_text())
        half = folder/f"{name}-half.pt"
        saved = torch.load(source,map_location="cpu",weights_only=True)
        torch.save(dict(saved,members=saved["members"][:len(saved["members"])//2]),half)
        old = None
        for version,(weights,file) in enumerate(zip((source,half),files),1):
            old = M.build(profile,weights,name=f"grasp-{name}",version=version,previous=old,scene=scene,
                          promotion=M.standin_promotion(name,"installed" if old is None else "promoted"),report=report)
            file.with_suffix(".new").write_bytes(old)
            os.replace(file.with_suffix(".new"),file)
    return profile,[f.read_bytes() for f in files]


def refused_offers(link, data, name):
    """The active version stays while bad versions are offered over the same link."""
    rows = {}
    other = "so101" if name=="g1" else "g1"
    for title,body in (("damaged",data[:5000]+bytes([data[5000]^1])+data[5001:]),("cut short",data[:-1000]),
                       ("other robot",_relabel(data,other))):
        try:
            sha = link.deliver(body) if title!="damaged" else _announce(link,data,body)
            link.ask("verify",digest=sha)
            rows[title] = "accepted"
        except B.Refused as exc:
            rows[title] = exc.code
    return rows


def _announce(link, real, sent):
    sha = B.sha256(real)
    at = link.ask("begin",digest=sha,size=len(real))
    while at<len(sent):
        at = link.ask("chunk",digest=sha,offset=at,data=base64.b64encode(sent[at:at+500_000]).decode())
    return sha


def _relabel(data, robot):
    bundle = B.read(data)
    manifest = {k:v for k,v in bundle.manifest.items() if k!="files"}
    return B.pack(dict(manifest,robot=dict(manifest["robot"],name=robot)),bundle.members)


def rehearse(job, folder):
    """Install 1 and 2, start a lift, break something, prove nothing moves, go back to 1 and finish the lift."""
    name,fault,phase = job["robot"],job["fault"],job["phase"]
    profile,(one,two) = bundles(name,folder)
    row = dict(job)
    with tempfile.TemporaryDirectory() as store:
        store = Path(store)
        (store/"receiver.json").write_text(json.dumps(profile))
        link = Link(store)
        try:
            # The first transfer is cut by a kill and goes on where it stopped.
            link.deliver(one,stop=len(one)//2)
            link.kill()
            link.start()
            row["transfer_resumed_at"] = link.ask("begin",digest=B.sha256(one),size=len(one))
            for data in (one,two):
                sha = link.deliver(data)
                t = time.perf_counter()
                link.ask("verify",digest=sha)
                row["verify_s"] = round(time.perf_counter()-t,3)
                if data is one:
                    link.ask("activate",digest=sha,operator="rehearsal")
            row["refused_offers"] = refused_offers(link,two,name)
            link.deliver(two)
            link.ask("verify",digest=B.sha256(two))
            link.ask("activate",digest=B.sha256(two),operator="rehearsal")

            world = World(name,job["seed"],job["condition"],link)
            station = Station(world)
            world.rest(.3)
            station.connect()
            try:
                station.arm()
            except B.Refused as exc:        # a camera that is always late never lets the arm start
                return dict(row,lifted=False,stop=exc.code,writes=world.writes)
            if fault=="none":
                result = station.run()
                return dict(row,**graded(result),writes=world.writes,refused=world.refused)
            return dict(row,**interrupted(world,station,fault,phase,B.sha256(two)))
        finally:
            link.close()


def graded(result):
    stop = result["stop"]
    evidence = result["evidence"] or {}
    return dict(lifted=bool(result["success"]),stop=None if stop is None else stop.code,
                neighbour_moved=bool(evidence.get("distractor_contact") or (evidence.get("distractor_max_motion_m") or 0)>=.015))


def interrupted(world, station, fault, phase, two):
    link,row = world.link,{}
    state = dict(ticks=0)

    def strike():
        if world.phase!=phase or "at" in state:
            return
        state["ticks"] += 1
        if state["ticks"]<20:           # a tenth of a second into the phase
            return
        state.update(at=float(world.data.time),writes=world.writes)
        if fault=="kill":
            link.kill()
        elif fault=="emergency_stop":
            link.ask("emergency_stop",pressed=True)
        elif fault=="heartbeat":
            world.beating = False
        elif fault=="sensor":
            world.seeing = False
        elif fault=="disconnect":
            link.ask("disconnect")

    # The cup stands where an earlier step is supposed to have put it. A resumed task must see it there again.
    where,_ = world.seen_at(world.robot.to_base(tuple(world.data.xpos[world.bench.props[2]])))
    checkpoint = M.standin_checkpoint(world.robot.name,json.loads((link.store/"receiver.json").read_text())["scene"]["revision"])
    checkpoint["steps"][0]["evidence"] = dict(position=[round(float(v),4) for v in where])
    link.ask("checkpoint",session=link.session,record=checkpoint)
    world.on_tick = strike
    result = station.run()
    world.on_tick = None
    if "at" not in state:
        return dict(row,**graded(result),struck=False)
    row.update(struck=True,stop=result["stop"] and result["stop"].code,
               commands_before_detection=world.writes-state["writes"],detection_s=round(float(world.data.time)-state["at"],4))

    # One second in which everything keeps trying to move the arm.
    if fault=="heartbeat":
        world.beating = True            # a late heartbeat must not start it again
    if fault=="sensor":
        world.seeing = True
    if fault=="disconnect":
        station.connect()               # and neither must a new connection
    held,writes = world.data.ctrl.copy(),world.writes
    tried = 0
    for i in range(round(1/world.bench.dt)):
        if i%world.bench.frame_steps==0 and fault!="kill":
            world.look()
        try:
            tried += 1
            world.drive(world.data,world.held)
        except Blocked:
            pass
        mj.mj_step(world.bench.model,world.data)
    row.update(commands_tried_while_blocked=tried,commands_while_blocked=world.writes-writes,
               actuators_unchanged=bool(np.array_equal(held,world.data.ctrl)))

    # Recovery. The operator here is this script, so the times are the machine's share.
    begin = time.perf_counter()
    if fault!="kill":
        link.kill()                     # every rollback is shown across a restart
    hello = link.start()
    row.update(restart_state=hello["state"],restart_version=hello["active"]["version"],restart_s=round(link.start_s,3))
    row["version_after"] = link.ask("rollback",digest=two,operator="rehearsal",reason=fault)
    try:
        link.ask("command",session="",number=1,values=[],current=[])
        row["moved_after_rollback"] = True
    except B.Refused as exc:
        row["moved_after_rollback"] = False
    station.connect()
    if world.setpoint().jaw>.002:
        return dict(row,resumed=False,lifted=False,not_resumed="hand_not_empty")
    world.eye = None

    def holds():
        # Seen by the camera alone, in a frame that the receiver has also accepted.
        at,t = world.seen_at(where)
        world.look()
        world.rest(world.latency+world.bench.dt)
        return dict(t=t,steps={"1":at is not None and math.dist(at[:2],where[:2])<NEAR})
    try:
        offer = station.arm(task="resume",holds=holds)
    except B.Refused as exc:
        return dict(row,resumed=False,lifted=False,not_resumed=exc.code)
    row.update(resumed=True,resumed_step=offer["next"],resumed_version=offer["version"],check_s=round(station.check_s,3),
               recovery_s=round(time.perf_counter()-begin,3))
    try:
        station.home()
        result = station.run()
    except Blocked as exc:
        return dict(row,lifted=False,stop_after=exc.code)
    after = graded(result)
    log = link.ask("journal")
    row["journal"] = [dict(event=e["event"],reason=e["reason"],version=e["version"],**({"recovery_s":e["recovery_s"]} if "recovery_s" in e else {}))
                      for e in log if e["event"] in ("armed","stopped","still_stopped","started")]
    return dict(row,lifted=after["lifted"],stop_after=after["stop"],neighbour_moved=after["neighbour_moved"])


def jobs(split, names, count):
    """The same scenes for every robot: each fault in each phase, and a healthy lift in each condition."""
    first,rows = SETS[split],[]
    for k in range(count):
        for name in names:
            for i,condition in enumerate(CONDITIONS):
                rows.append(dict(set=split,robot=name,seed=first+k,condition=condition,fault="none",phase=None))
            for i,fault in enumerate(FAULTS):
                for j,phase in enumerate(PHASES):
                    # Every fault meets nominal, late and miscalibrated runs in turn.
                    condition = ("nominal","late_20","camera_3mm","late_20_camera_3mm")[(k+i+j)%4]
                    rows.append(dict(set=split,robot=name,seed=first+k,condition=condition,fault=fault,phase=phase))
    return rows


KEY = ("set","robot","seed","condition","fault","phase")


def summary(rows):
    lines = []
    for name in dict.fromkeys(r["robot"] for r in rows):
        mine = [r for r in rows if r["robot"]==name]
        for condition in CONDITIONS:
            some = [r for r in mine if r["fault"]=="none" and r["condition"]==condition]
            if some:
                stops = sorted({r["stop"] for r in some if r.get("stop")})
                lines.append(f"{name:6} no fault, {condition:19} lifted {sum(r['lifted'] for r in some)}/{len(some)}  {' '.join(stops)}")
        for fault in FAULTS:
            some = [r for r in mine if r["fault"]==fault]
            hit = [r for r in some if r.get("struck")]
            if some:
                times = sorted(r["recovery_s"] for r in hit if "recovery_s" in r)
                lines.append(
                    f"{name:6} {fault:15} struck {len(hit)}/{len(some)}  commands while blocked {sum(r['commands_while_blocked'] for r in hit)}"
                    f" of {sum(r['commands_tried_while_blocked'] for r in hit)} tried  before detection at most "
                    f"{max((r['commands_before_detection'] for r in hit),default=0)}  back on v1 {sum(r['version_after']==1 for r in hit)}"
                    f"  resumed {sum(r.get('resumed',False) for r in hit)}  then lifted {sum(r['lifted'] for r in hit)}"
                    f"  recovery {times[len(times)//2] if times else None} s, at most {times[-1] if times else None} s")
        errors = [r for r in mine if "error" in r]
        if errors:
            lines.append(f"{name:6} errors {len(errors)}: {errors[0]['error']}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set",choices=SETS,default="pilot")
    parser.add_argument("--robots",nargs="+",choices=robots.NAMES,default=list(robots.NAMES))
    parser.add_argument("--count",type=int,default=1,help="scenes")
    parser.add_argument("--faults",nargs="+",choices=("none",*FAULTS))
    parser.add_argument("--conditions",nargs="+",choices=tuple(CONDITIONS))
    parser.add_argument("--seconds",type=float,default=1e9,help="start no new run after this long")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--summary",type=Path)
    args = parser.parse_args()
    if args.summary:
        print(summary([json.loads(line) for line in args.summary.read_text().splitlines()]))
        return
    args.out.parent.mkdir(parents=True,exist_ok=True)
    done = {tuple(r[k] for k in KEY) for r in map(json.loads,args.out.read_text().splitlines())} if args.out.exists() else set()
    begin = time.monotonic()
    for job in jobs(args.set,args.robots,args.count):
        if (tuple(job[k] for k in KEY) in done or args.faults and job["fault"] not in args.faults
                or args.conditions and job["condition"] not in args.conditions):
            continue
        if time.monotonic()-begin>args.seconds:
            print("More to do. Run the same command again.")
            break
        t = time.monotonic()
        try:
            row = rehearse(job,args.out.parent)
        except (Dead,B.Refused,ValueError,AssertionError,subprocess.TimeoutExpired) as exc:
            row = dict(job,lifted=False,error=f"{type(exc).__name__}: {exc}"[:300])
        row["seconds"] = round(time.monotonic()-t,1)
        with open(args.out,"a") as f:
            f.write(json.dumps(row)+"\n")
        print(json.dumps({k:v for k,v in row.items() if k not in ("journal","set")}),flush=True)
    print(summary([json.loads(line) for line in args.out.read_text().splitlines()]))


if __name__=="__main__":
    main()
