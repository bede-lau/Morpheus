"""Run a manipulation policy in one continuous episode and grade it separately.

The policy sees calibrated camera frames, its own commands and a perception target. Grading uses the
qualification telemetry after the episode ends. A frame that cannot be trusted ends the episode before
another actuator command is written.
"""
from dataclasses import replace

import mujoco as mj
import numpy as np

from .carry_monitor import CarryMonitor
from .discovery_physics import poll
from .kitchen_manipulation_physics import BASE, HEIGHT, HOLD, PAD_FORCE, TARGET_MEASUREMENTS
from .policy_interface import (
    Detail, Done, InvalidObservation, Look, PolicyInput, Setpoint, Stop, check_frame, limit,
)
from .policy_perception import make_target
from .policy_rig import command
from .semantic_evaluator import LiftTelemetry
from .semantic_perception import LABEL, SelectionError
from .sensor_integrity import integrity_reason
from .vision_policy import Blind, Command

MAX_SECONDS = 32.
MAX_LOOKS = 40
AFTERMATH = 1.      # seconds graded after a stop, with every actuator left as it was
SETTLED = 1e-5      # meters: a picture that was still changing by more than this does not stop at once by itself


def _issued(setpoint):
    return Command(tuple(setpoint.tool),setpoint.jaw,wrist_yaw=setpoint.yaw)


def _in_view(setpoint, rig, calibration, margin=8):
    """Whether part of the hand should show in the picture, from the command and the camera's calibration alone.

    ``margin`` is in pixels. The boxes are a little larger than the hand, so their edge can show before it does."""
    grid = np.stack(np.meshgrid(*[(-1.,0.,1.)]*3),axis=-1).reshape(-1,3)
    points = np.concatenate([np.add(center,grid*half) for center,half in rig.boxes])
    c,s = np.cos(setpoint.yaw),np.sin(setpoint.yaw)
    points = points@np.array(((c,s,0.),(-s,c,0.),(0.,0.,1.)))+setpoint.tool
    pose = np.asarray(calibration["T_mount_camera"]).reshape(4,4)
    x,y,z = ((points-pose[:3,3])@pose[:3,:3]).T
    front = z>calibration["depth_min"]
    z = np.where(front,z,1.)
    u,v = x*calibration["fx"]/z+calibration["cx"],y*calibration["fy"]/z+calibration["cy"]
    return bool(np.any(front&(u>=margin)&(u<calibration["width"]-margin)&(v>=margin)&(v<calibration["height"]-margin)))


class _Eyes:
    """Camera access that validates every source frame, on both streams, before the policy could act on it."""
    def __init__(self, camera, rig):
        self.camera,self.rig = camera,rig
        self.live = False       # a camera may only be dark before control starts
        self.moves = 0          # commands so far that moved the hand where the camera should see it
        self.grips = False
        self.streams = {}       # last frame of each stream: source time, executor time, moves, change and pixels
        self.t = None
        camera.guard = self.check

    def check(self, frame, actual):
        shape = actual.depth.shape
        cal = self.camera.calibration
        last = self.streams.get(shape)
        if last is not None and actual.t<=last[1]:
            last = None         # two frames of the same instant may match
        check_frame(frame.rgb,frame.depth,frame.t,shape=shape,previous_t=None if last is None else last[0],
                    now=actual.t,limits=(cal["depth_min"],cal["depth_max"]),dark=not self.live)
        if np.any(frame.depth) and np.all(frame.rgb==frame.rgb[0,0]):
            raise InvalidObservation("Camera color is blank.")
        change = 0. if last is None else float(np.max(np.abs(last[5]-frame.depth)))
        # A stream can freeze while its clock runs. A moving hand changes any picture it is in. What a still hand
        # holds creeps and comes to rest gradually.
        if (last is not None and change==0. and np.array_equal(last[4],frame.rgb)
                and (self.moves>last[2] or self.grips and last[3]>SETTLED)):
            raise InvalidObservation("Camera image is frozen.","stale_observation")
        self.streams[shape] = float(frame.t),actual.t,self.moves,change,frame.rgb.copy(),frame.depth.copy()

    def frame(self, data, commands, step):
        before,now = commands[-2:]
        self.moves += ((now.tool,now.yaw,now.jaw)!=(before.tool,before.yaw,before.jaw)
                       and any(_in_view(at,self.rig,self.camera.calibration) for at in (before,now)))
        self.grips = now.jaw>0.
        self.camera.capture(data,[_issued(c) for c in commands[-6:]],step)
        return self._current()

    def start(self):
        """The first frame, delivered at the pose it was taken from, starts control."""
        self.live = True
        seen = self._current()
        check_frame(seen.rgb,seen.depth,self.t,shape=seen.depth.shape)

    def _current(self):
        seen = self.camera.current
        self.t = self.streams[seen.depth.shape][0]
        return seen

    def detail(self, data, step):
        sensor = self.camera.recognition_sensor
        rgb,depth = self.camera._policy_pixels(sensor.capture(data,step=step,phase=self.camera.phase))
        reason = integrity_reason(rgb,depth,sensor.calibration)
        if reason is not None:
            raise InvalidObservation(reason,"blind")
        return Detail(rgb,depth,dict(sensor.calibration,work_volume=self.camera.calibration["work_volume"],
                                     pixel_scale=sensor.pixel_scale))


def run_episode(bench, policy, camera, rig, *, record=False, check=None, on_control_step=None, disturb=None,
                on_phase=None, max_seconds=MAX_SECONDS):
    """Return the result shape ManipulationBench.execute uses, plus the policy's own episode record."""
    poll(check)
    bench.selected = None
    data,_ = bench.reset()
    current = Setpoint(tuple(rig.home),0.,0.,"start")
    commands = [current]
    eyes = _Eyes(camera,rig)
    frames,frame_steps = [],[]
    step = 0
    commanded = 0
    stop = None
    telemetry = target = monitor = None
    ticks = bench.frame_steps
    invalid = False
    finished = False

    def keep():
        if record:
            frames.append(bench.frame(data,step,max(step,1),current.phase,data.time))
            frame_steps.append(step)

    try:
        camera.capture(data,[_issued(current)],0)
        camera.require(LABEL)
        # A camera that starts dark may recover. The arm stays still while it waits.
        while camera.tracker.selection is None and camera.waiting() and camera.tracker.error is None:
            poll(check)
            for _ in range(ticks):
                mj.mj_step(bench.model,data)
                step += 1
            mj.mj_forward(bench.model,data)
            camera.capture(data,[_issued(current)],step)
        if camera.tracker.error is not None:
            raise camera.tracker.error
        camera.require(None)
        estimate = camera.tracker.estimates[LABEL]
        if estimate.pos_base is None:
            raise SelectionError("No camera-selected object to act on.",status="absent")
        eyes.start()
        first = eyes.detail(data,step)
        cloud = camera.tracker.grasp_cloud
        if cloud is None:
            raise InvalidObservation("The selected object has no visible surface.","no_surface")
        target = make_target(cloud,estimate.pos_base,first.depth,first.calibration,rig,current.tool)
        telemetry = LiftTelemetry(bench,data)
        policy.reset(target,rig)
        monitor = CarryMonitor(rig)
        monitor.reset(target,first)
        keep()
        seen,detail,view,looks = camera.current,None,None,0
        limit_steps = round(max_seconds/bench.dt)
        while step<limit_steps:
            poll(check)
            live = camera.tracker.estimates[LABEL]
            observation = PolicyInput(eyes.t,seen.rgb,seen.depth,camera.calibration,tuple(commands[-6:]),
                                      live.pos_base if live.state=="tracked" else None,detail)
            if detail is None:
                view = eyes.detail(data,step) if monitor.wants_detail(commands) else None
                stop = monitor.observe(observation if view is None else
                                       replace(observation,rgb=view.rgb,depth=view.depth,calibration=view.calibration))
                if stop is not None:
                    break
            # Without evidence of the carried object the arm waits one frame. The monitor ends the run on the next.
            action = current if detail is None and monitor.missing else policy.act(observation)
            if detail is not None:
                stop = monitor.follow(getattr(policy,"target",target),detail,commands,action)
                if stop is not None:
                    break
            detail = None
            if isinstance(action,Done):
                finished = True
                break
            if isinstance(action,Stop):
                stop = action
                break
            if isinstance(action,Look):
                looks += 1
                if looks>MAX_LOOKS:
                    stop = Stop("The policy asked for too many camera frames.","look_budget")
                    break
                detail = eyes.detail(data,step) if view is None else view
                continue
            following = limit(rig,current,action,ticks*bench.dt)
            monitor.commanded(eyes.t)
            start,finish = command(current),command(following)
            for i in range(1,ticks+1):
                data.ctrl[bench.ctrl] = bench.signals(start+(finish-start)*(i/ticks))
                commanded += 1
                if on_control_step is not None:
                    on_control_step()
                if disturb is not None:
                    disturb(bench,data,current.phase)
                mj.mj_step(bench.model,data)
                step += 1
                if data.warning.number.any() or not np.isfinite(data.qpos).all():
                    invalid = True
                    break
                mj.mj_forward(bench.model,data)
                telemetry.sample(data,step)
            current = following
            if on_phase is not None and current.phase!=commands[-1].phase:
                on_phase(current.phase,len(policy.episode.attempts))
            commands.append(current)
            keep()
            if invalid:
                break
            seen = eyes.frame(data,commands,step)
    except InvalidObservation as exc:
        stop = Stop(str(exc),exc.code)
        camera.blind = str(exc)
    except Blind as exc:
        stop = Stop(str(exc),"blind")
        camera.blind = str(exc)
    if stop is None and not finished:
        stop = Stop("Physics became unstable." if invalid else "The policy ran out of time.",
                    "unstable" if invalid else "timeout")
    if stop is not None and commanded and telemetry is not None and not invalid:
        # What was dropped is still falling or rolling. Its harm counts, although no command follows the stop.
        for after in range(1,round(AFTERMATH/bench.dt)+1):
            mj.mj_step(bench.model,data)
            if data.warning.number.any() or not np.isfinite(data.qpos).all():
                break
            mj.mj_forward(bench.model,data)
            telemetry.sample(data,step+after)
    return _grade(bench,telemetry,target,stop,invalid=invalid,frames=frames,frame_steps=frame_steps,
                  step=step,commanded=commanded,policy=policy,
                  carry=None if monitor is None else monitor.record.report())


def _grade(bench, telemetry, target, stop, *, invalid, frames, frame_steps, step, commanded, policy, carry=None):
    evidence = dict(bench.materials,object=bench.variation["object"],hinge=bench.variation["hinge"])
    base = dict(success=False,score=-99.,steps=step,frames=frames,commanded=commanded,stop=stop,lift_hold=None,
                episode=policy.episode,telemetry=telemetry,carry=carry)
    if telemetry is None or not telemetry.samples:
        return dict(base,frames=[],evidence=None)
    graded = telemetry.evaluate(np.asarray(target.position),BASE,height=HEIGHT,pad_force=PAD_FORCE)
    if graded is None:
        return dict(base,evidence=dict(evidence,**dict.fromkeys(TARGET_MEASUREMENTS),association_unverified=True))
    dt = bench.dt
    index = graded["selected"]
    bench.selected = bench.props[index]
    forces = np.array(graded["best_interval"] or [[0.,0.]])
    for item,at in zip(frames,frame_steps,strict=True):
        primary = item["objects"][index]
        item.update(selected_object=primary["name"],bowl=primary["pos"],quat=primary["quat"],
                    phase=graded["phases"].get(at,"control"),progress=at/max(1,step))
    evidence.update(
        lift_height_max=graded["max_lift"],lift_sustained_s=graded["lift_best"]*dt,
        lift_terminal_hold_s=graded["lift_ticks"]*dt,bilateral_contact_s=graded["bilateral_ticks"]*dt,
        unsupported_s=graded["unsupported_ticks"]*dt,
        finger_force={s:dict(min=float(forces[:,i].min()),mean=float(forces[:,i].mean())) for i,s in enumerate(("left","right"))},
        object_final_pos=telemetry.samples[-1][1][index].tolist(),selected_object=f"prop_{index}",
        selected_fixture_category=bench.variation["semantic_objects"][index]["category"],
        distractor_max_motion_m=graded["motion"],distractor_contact=bool(graded["distractor_contact"]))
    clean = not invalid and not graded["distractor_contact"] and graded["motion"]<.015
    success = clean and stop is None and graded["lift_ticks"]*dt+1e-9>=HOLD
    score = -10. if not clean else 3*graded["max_lift"]+2*min(.5,graded["lift_best"]*dt)
    return dict(base,success=bool(success),score=float(score),evidence=evidence,selected=index,
                lift_hold=graded["lift_ticks"]*dt)
