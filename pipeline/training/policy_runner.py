"""Run a manipulation policy in one continuous episode and grade it separately.

The policy sees calibrated camera frames, its own commands and a perception target. Grading uses the
qualification telemetry after the episode ends. A frame that cannot be trusted ends the episode before
another actuator command is written.
"""
import mujoco as mj
import numpy as np

from .discovery_physics import poll
from .kitchen_manipulation_physics import BASE, HEIGHT, HOLD, PAD_FORCE, TARGET_MEASUREMENTS
from .policy_interface import (
    Detail, Done, InvalidObservation, Look, PolicyInput, Setpoint, Stop, check_frame, limit,
)
from .policy_perception import make_target
from .policy_rig import command
from .semantic_evaluator import LiftTelemetry
from .semantic_perception import LABEL, SelectionError
from .vision_policy import Blind, Command

MAX_SECONDS = 32.
MAX_LOOKS = 40
FROZEN_TRAVEL = .09


def _issued(setpoint):
    return Command(tuple(setpoint.tool),setpoint.jaw,wrist_yaw=setpoint.yaw)


class _Eyes:
    """Camera access that validates every frame the policy could act on."""
    def __init__(self, camera, bench):
        self.camera,self.bench = camera,bench
        cal = camera.calibration
        self.shape = cal["height"],cal["width"]
        self.t = None
        self.last = self.anchor = None

    def frame(self, data, commands, step):
        self.camera.capture(data,[_issued(c) for c in commands[-6:]],step)
        seen = self.camera.current
        t = float(self.camera.frame_time if getattr(self.camera,"frame_time",None) is not None else data.time)
        check_frame(seen.rgb,seen.depth,t,shape=self.shape,previous_t=self.t)
        self.t = t
        # A stream can freeze while its clock runs. The moving hand must change the picture.
        tool = np.asarray(commands[-1].tool)
        same = self.last is not None and np.array_equal(self.last[0],seen.depth) and np.array_equal(self.last[1],seen.rgb)
        if not same:
            self.anchor = tool
        elif np.linalg.norm(tool-self.anchor)>FROZEN_TRAVEL:
            raise InvalidObservation("Camera image is frozen.","stale_observation")
        self.last = seen.depth,seen.rgb
        return seen

    def detail(self, data, step):
        sensor = self.camera.recognition_sensor
        rgb,depth = self.camera._policy_pixels(sensor.capture(data,step=step,phase=self.camera.phase))
        check_frame(rgb,depth,float(data.time),shape=(sensor.height,sensor.width))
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
    eyes = _Eyes(camera,bench)
    frames,frame_steps = [],[]
    step = 0
    commanded = 0
    stop = None
    telemetry = target = None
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
        eyes.t = float(data.time)-1e-9
        first = eyes.detail(data,step)
        cloud = camera.tracker.grasp_cloud
        if cloud is None:
            raise InvalidObservation("The selected object has no visible surface.","no_surface")
        target = make_target(cloud,estimate.pos_base,first.depth,first.calibration,rig,current.tool)
        # The first frame, delivered at the pose it was taken from, starts control.
        check_frame(camera.current.rgb,camera.current.depth,float(data.time),shape=eyes.shape)
        telemetry = LiftTelemetry(bench,data)
        policy.reset(target,rig)
        keep()
        seen,detail,looks = camera.current,None,0
        limit_steps = round(max_seconds/bench.dt)
        while step<limit_steps:
            poll(check)
            live = camera.tracker.estimates[LABEL]
            observation = PolicyInput(float(data.time),seen.rgb,seen.depth,camera.calibration,tuple(commands[-6:]),
                                      live.pos_base if live.state=="tracked" else None,detail)
            action = policy.act(observation)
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
                detail = eyes.detail(data,step)
                continue
            following = limit(rig,current,action,ticks*bench.dt)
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
    if stop is None and not finished:
        stop = Stop("Physics became unstable." if invalid else "The policy ran out of time.",
                    "unstable" if invalid else "timeout")
    return _grade(bench,telemetry,target,stop,invalid=invalid,frames=frames,frame_steps=frame_steps,
                  step=step,commanded=commanded,policy=policy)


def _grade(bench, telemetry, target, stop, *, invalid, frames, frame_steps, step, commanded, policy):
    evidence = dict(object=bench.variation["object"],hinge=bench.variation["hinge"])
    base = dict(success=False,score=-99.,steps=step,frames=frames,commanded=commanded,stop=stop,lift_hold=None,
                episode=policy.episode,telemetry=telemetry)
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
