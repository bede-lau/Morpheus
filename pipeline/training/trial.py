"""Continuous full-body execution. Only physical measurements advance the plan."""
from __future__ import annotations

import math
from collections import deque
import numpy as np
import torch

from .physics import DT, World
from .plan import WAITS, legacy_steps, validate
from .health import Monitor, Fault
from .steering import Route


def stable(samples, arm):
    """Bound the whole hold, including oscillation between similar endpoints."""
    a = np.asarray(samples)
    if len(a) < 2 or not np.isfinite(a).all():
        return False
    extent = np.linalg.norm(np.ptp(a, axis=0))
    drift = np.linalg.norm(a[-5:].mean(0) - a[:5].mean(0))
    return bool(extent <= (.009 if arm else .078) and drift <= (.007 if arm else .047))


class Trial:
    def __init__(self, world: World, actor, program, task, seed):
        rng = np.random.default_rng(seed)
        self.w, self.actor = world, actor
        self.monitor = Monitor(world.robot)
        self.read_sample = self.monitor.simulated
        self.arm = world.robot == "stretch"
        self.room = world.room
        self.scan = not self.arm and getattr(self.room, "kind", None) == "scan"
        self.route = None
        self.replan_at = None
        self.steps = tuple(task) if self.room and not self.arm else validate(world.robot, world.prop, legacy_steps(task))
        if self.room and not self.arm:
            self.room.validate(" ".join(self.steps),self.steps)
        self.task = task
        self.scale, self.extension = 1., 0.
        self.status, self.reason = "running", ""
        self.observation = None
        self.edits, self.completed, self.replans = [], [], []
        self.distance = program.distance + rng.uniform(-.012 if self.arm else -.08, .012 if self.arm else .08)
        world.reset(self.distance, rng.uniform(-.002, .002) if self.arm else rng.uniform(-.065, .065),
                    0 if self.arm else rng.uniform(-.07, .07))
        if self.room and not self.arm and not self.scan:
            world.d.qpos[0] = rng.uniform(-.04,.04)
        self.start = world.obj.copy()
        self.elapsed = self.step_start = 0.
        self.recover_until = 0.
        self.visited = False
        self.offset = 0.
        self.marker = self.start[:2].copy()
        self._activate()
        self.initial = self.goal.copy()

    def _activate(self):
        self.index = len(self.completed)
        self.action = self.steps[self.index]
        self.step_start = self.elapsed
        self.hold = deque(maxlen=int(self.action[4:])*50 if self.action in WAITS else 25)
        if self.action not in WAITS:
            self.destination = self.action
        self._target()
        self.timeout = 21.
        if self.scan:
            # Allow for turns and the slower intervention, with a hard upper bound.
            self.timeout = min(180., 12. + 7. * self.remaining_distance() + 2. * len(self.route.points))
            self.stall_retried = False
        returning = (self.destination == "home" if self.scan
                     else self.goal[0] < self.w.d.qpos[0]-.1 and not self.arm)
        self.phase = "return" if returning else "outbound"

    def _target(self):
        if self.arm:
            self.goal = self.start[:2] - [0, int(self.destination[4:])/100 + self.offset]
        elif self.scan:
            self.goal = np.asarray(self.room.goals[self.destination], dtype=float)
            self.route = Route(self.room, self.point(), self.destination)
            self.progress_at = self.elapsed
            self.progress_distance = self.remaining_distance()
        elif self.room:
            self.goal = np.array([self.room.targets[self.destination]-self.offset if self.destination!="home" else 0.,0.])
        else:
            fraction = {"approach":1., "home":0., "halfway":.5}[self.destination]
            self.goal = (self.marker - [.55+self.offset, 0.])*fraction
        self.error = float(np.linalg.norm(self.point()-self.goal))

    def point(self):
        return (self.w.obj if self.arm else self.w.d.qpos)[:2]

    def remaining_distance(self):
        return self.route.distance(self.point()) if self.scan else self.error

    def _check_progress(self):
        remaining = self.remaining_distance()
        if remaining < self.progress_distance - .025 or (self.route.final and remaining <= .145):
            self.progress_distance = remaining
            self.progress_at = self.elapsed
        elif self.elapsed - self.progress_at > 4.:
            # One fresh route per step. Never drop the clearance margin to get
            # unstuck, and never mistake a deliberate destination hold for a stall.
            if self.stall_retried:
                raise ValueError("No safe progress after replanning. Choose a wider route or move the stop.")
            self.stall_retried = True
            self.replan("no progress")

    def replan(self, cause):
        before = self.goal.tolist()
        self._target()
        self.hold.clear()
        self.replans.append(dict(step=self.index+1, time=round(self.elapsed,2), cause=cause,
                                 before=before, target=self.goal.tolist(), from_xy=self.point().tolist()))

    def change(self, op, direction=1):
        if self.status != "running":
            raise ValueError("This trial has ended.")
        if op == "nudge":
            if self.w.impulse:
                raise ValueError("Wait for the current nudge to finish.")
            self.w.nudge(direction)
            if self.scan:
                self.replan_at = self.elapsed + .6
            if self.w.robot == "g1":
                # Let the walking controller regain its footing before turning
                # into the disturbance. A second impulse restarts this window.
                self.recover_until = self.elapsed + .6
        elif op in ("slower", "normal"):
            self.scale = .60 if op == "slower" else 1.
        elif op == "farther":
            if self.room and not self.arm:
                raise ValueError("Stops are tied to the room map. Try a speed change.")
            if self.phase == "return" or self.offset or self.action in WAITS:
                raise ValueError("Cannot change this target during a return, hold or second adjustment.")
            self.offset = .035 if self.arm else .15
        else:
            raise ValueError("Unknown intervention.")
        self.edits.append(op)
        try:
            self.replan(op)
        except ValueError as exc:
            if not self.scan:
                raise
            # A nudge may already be armed. Never execute it on a stale path.
            self.status, self.reason = "failed", str(exc)
            self._stop()

    def _stop(self):
        self.w.d.ctrl.fill(0)
        self.w.d.xfrc_applied.fill(0)
        self.w.command.fill(0)
        self.w.impulse = 0

    def tick(self, *, allow_step=None):
        w, d = self.w, self.w.d
        if self.status != "running":
            return
        try:
            try:
                sample = self.read_sample(d.time)
            except Exception:
                self.monitor.trip("Controller signal failed")
            self.monitor.check(sample, d.time, consume=allow_step is None)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                self.monitor.trip("Invalid joint telemetry")
            if not self.arm and np.linalg.norm(w.obj[:2]-self.marker) > .025:
                if not .95 <= w.obj[0] <= 2.25 or abs(w.obj[1]) > .20:
                    raise ValueError("The moved object is outside the tested corridor.")
                self.marker = w.obj[:2].copy()
                self.replan("object moved")
            delta = self.goal - self.point()
            yaw = math.atan2(d.xmat[1,3], d.xmat[1,0])
            features = [-delta[1], 0., 0.] if self.arm else [*delta, yaw]
            if self.scan:
                if not self.room.clear(self.point(), self.route.points[self.route.index]):
                    self.replan("path obstructed")
                features = self.route.features(self.point(), yaw)
            self.observation = list(map(float, features))
            with torch.inference_mode():
                action = self.actor(torch.tensor(features, dtype=torch.float32)).numpy()
            if action.shape != ((1,) if self.arm else (2,)) or not np.isfinite(action).all():
                self.monitor.trip("Invalid policy output")
            action = np.clip(action,-1,1)
            if allow_step is not None:
                if not allow_step():
                    return False
                self.monitor.consume(sample)
            if self.scan:
                previous = self.point().copy()
                speed, turn, lateral = self.route.commands(w.robot, previous, yaw, action, self.scale)
                if d.time < .8:
                    w.step()
                elif self.elapsed < self.recover_until:
                    w.step(speed)
                else:
                    w.step(speed, turn, lateral=lateral)
                if not self.room.clear(previous, self.point()):
                    raise ValueError("The robot left the measured safe area.")
            elif d.time < .8:
                w.step()
            elif self.arm:
                # A one-way slide cannot pull back after overshoot. Limit each
                # extension using the measured remaining travel, then hold.
                remaining = -float(delta[1])
                speed = max(0., float(action[0])) * .078 * self.scale
                self.extension += min(speed, max(0., (remaining-.003)*2.6)) * DT
                w.step(extension=self.extension)
            else:
                speed = (.35 if w.robot == "g1" else .44)*float(action[0])*self.scale
                if w.robot == "go2" and self.phase == "return":
                    speed = min(0., speed) - .255 if delta[0] < -.045 else 0.
                # Compensate G1's measured left/right tracking bias on the flat test lane.
                lateral = float(np.clip(1.6*delta[1]+.028, -.16, .16)) if w.robot == "g1" else 0.
                if self.elapsed < self.recover_until:
                    w.step(speed)
                else:
                    w.step(speed, .80*float(action[1]), lateral=lateral)
            self.elapsed = d.time
            if self.scan:
                # Credit corner progress to the transition that reached it.
                # PPO observation-only probes must never consume a waypoint.
                if self.replan_at is not None and self.elapsed >= self.replan_at:
                    self.replan_at = None
                    self.replan("post-nudge pose")
                self.route.advance(self.point())
                self._check_progress()
            if not self.arm and w.touched:
                raise ValueError("The robot collided with the object.")
            if self.arm and d.xmat[w.object_id, 8] < .88:
                raise ValueError("The bowl tipped.")
            if self.elapsed - self.step_start > self.timeout:
                raise ValueError("Step timed out before stable completion.")
            self._score()
        except Fault as exc:
            self.status, self.reason = "fault", str(exc)
        except ValueError as exc:
            self.status, self.reason = "failed", str(exc)
        except Exception as exc:
            self.status, self.reason = "fault", f"Controller stopped ({type(exc).__name__})"
        finally:
            if self.status != "running":
                self._stop()

    def _score(self):
        point = self.point()
        self.error = float(np.linalg.norm(point - self.goal))
        if (self.error > (.014 if self.arm else .145) or (self.arm and not self.w.touched) or self.w.impulse
                or (self.scan and (not self.route.final or self.replan_at is not None
                                   or not self.room.clear(point, self.goal)))):
            self.hold.clear()
            return
        self.hold.append(point.copy())
        if len(self.hold) < self.hold.maxlen or not stable(self.hold, self.arm):
            return
        self.visited = True
        self.completed.append(dict(step=self.index+1, action=self.action, time=round(self.elapsed,2),
            error=round(self.error,5), goal=self.goal.tolist(), actual=point.tolist(),
            hold=len(self.hold)*DT, contact=self.w.touched))
        if self.room:
            self.completed[-1].update(roomXY=self.room.xy(self.w.d.qpos),goalXY=self.room.xy(self.goal),
                                      measuredXY=self.room.xy(point),destination=self.destination)
        if len(self.completed) == len(self.steps):
            self.status, self.reason = "passed", "All ordered steps verified."
        else:
            self._activate()

    def report(self):
        return dict(status=self.status, reason=self.reason, seconds=round(self.elapsed,2),
                    error=round(self.error,4), contact=self.w.touched, phase=self.phase,
                    interventions=self.edits.copy(), visited=self.visited, completed=self.completed.copy(),
                    step=self.index+1, action=self.action, observation=self.observation, replans=self.replans.copy())

    def frame(self):
        if not np.isfinite(self.w.d.qpos).all() or not math.isfinite(self.w.d.time):
            return None
        spatial = {}
        if self.room:
            spatial = dict(xy=self.room.xy(self.w.d.qpos),targetXY=self.room.xy(self.goal),destination=self.destination)
            if self.scan:
                spatial["path"] = [p.tolist() for p in self.route.remaining(self.point())]
        return {**self.w.frame(), **self.report(), **spatial, "goal": self.goal.tolist(), "start": self.start.tolist()}


def _sweep_evidence(room, trace, elapsed, check):
    """Replay measured control-tick positions, independent of the commanded path."""
    ticks = len(trace) - 1
    valid = ticks > 0 and math.isclose(elapsed, ticks * DT, abs_tol=1e-6)
    traveled, checked = 0., 0
    for i, (a, b) in enumerate(zip(trace, trace[1:])):
        if i % 100 == 0:
            check()
        distance = math.dist(a, b)
        # 2 m/s is well above these walkers' command limits. A discontinuous
        # pose update must not qualify, even if the straight chord is clear.
        if not math.isfinite(distance) or distance > 2. * DT or not room.clear(a, b):
            valid = False
            break
        traveled += distance
        checked += 1
    return dict(sweptTicks=checked, traveledM=round(traveled, 5), sweepClear=bool(valid))


def evaluate(world, actor, program, task, seed, condition, check=lambda: None, preview=None):
    trial = Trial(world, actor, program, task, seed)
    trace = [trial.point().copy()] if trial.scan else None
    tick = 0
    while trial.status == "running":
        if tick % 10 == 0:
            check()
            if preview:
                preview(trial.frame())
        if tick == 90 and condition in ("physical", "combined"):
            trial.change("nudge", 1 if seed % 2 else -1)
        if tick == 110 and condition in ("text", "combined"):
            trial.change("slower")
        trial.tick()
        if trace is not None:
            trace.append(trial.point().copy())
        tick += 1
    expected = {"physical":["nudge"], "text":["slower"], "combined":["nudge","slower"], "clean":[]}[condition]
    if trial.status == "passed" and trial.edits != expected:
        trial.status, trial.reason = "failed", "The trial missed an intervention."
    evidence = {}
    if trace is not None:
        evidence = _sweep_evidence(trial.room, trace, trial.elapsed, check)
        if trial.status == "passed" and not evidence["sweepClear"]:
            trial.status, trial.reason = "failed", "Independent route clearance verification failed."
    return dict(seed=seed, condition=condition, **trial.report(), **evidence)
