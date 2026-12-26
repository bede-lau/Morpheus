"""Bounded CPU PPO on the same native physics used for trial verification."""
from __future__ import annotations

from copy import deepcopy
import math


_MAX_UPDATES = 4
_ROLLOUT_TICKS = 1024
_EVAL_TRIALS = 2
_EPOCHS = 3
_STD = .12
_GAMMA = .98
_LAMBDA = .95


def _evaluate(trial_type, world, actor, program, steps, seed, limit, check):
    check()
    trial = trial_type(world, actor, program, steps, seed)
    ticks = 0
    while trial.status == "running" and ticks < limit:
        check()
        trial.tick()
        if trial.status == "fault":
            raise ValueError(f"Native evaluation stopped on a controller fault: {trial.reason}")
        ticks += 1
    error = float(trial.error)
    return dict(seed=seed, status="truncated" if trial.status == "running" else trial.status,
                reason=trial.reason, completed=len(trial.completed), ticks=ticks,
                error=round(error, 5) if math.isfinite(error) else None)


def _regressed(before, after):
    def rank(row):
        if row["status"] == "failed" and row["reason"] == "Step timed out before stable completion.":
            return 2
        return {"fault": 0, "failed": 1, "truncated": 3, "passed": 4}[row["status"]]

    old_rank, new_rank = rank(before), rank(after)
    if new_rank < old_rank or after["completed"] < before["completed"]:
        return True
    if new_rank != old_rank or after["completed"] != before["completed"]:
        return False
    if after["status"] == "passed":
        return after["ticks"] > before["ticks"]
    return before["error"] is not None and (after["error"] is None or after["error"] > before["error"])


class _Diverged(Exception):
    pass


class _PPO:
    def __init__(self, torch, np, trial_type, dt, world, actor, program, steps, seeds, generator, check):
        self.torch, self.np = torch, np
        self.trial_type, self.dt = trial_type, dt
        self.world, self.actor, self.program, self.steps = world, actor, program, steps
        self.seeds, self.generator, self.check = seeds, generator, check
        self.trial = None
        self.sample = None
        self.explore = False
        nn = torch.nn
        width = max(8, min(64, program.width))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(generator.initial_seed())
            self.value = nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, 1))
        self.optimizer = torch.optim.Adam([
            {"params": actor.parameters(), "lr": program.lr},
            {"params": self.value.parameters(), "lr": .003},
        ])

    def _policy(self, obs):
        mean = self.actor(obs)
        if not self.explore:
            return mean
        torch = self.torch
        action = mean + _STD * torch.randn(mean.shape, dtype=mean.dtype, generator=self.generator)
        log_prob = torch.distributions.Normal(mean, _STD, validate_args=False).log_prob(action).sum()
        self.sample = obs, action, log_prob
        return action

    def collect(self, limit, preview=None):
        samples = []
        trial = self.trial
        sampled_trial = None
        for tick in range(limit):
            self.check()
            if trial is None or trial.status != "running":
                trial = self.trial_type(self.world, self._policy, self.program, self.steps,
                                        int(self.seeds.integers(0, 2**32)))
            self.explore = self.world.d.time >= .8
            self.sample = None
            goal = trial.goal.copy()
            scan = getattr(trial,"scan",False)
            error = trial.remaining_distance() if scan else float(self.np.linalg.norm(trial.point() - goal))
            completed = len(trial.completed)
            trial.tick()
            if trial.status == "fault":
                raise ValueError(f"Native training stopped on a controller fault: {trial.reason}")
            if preview and tick % 50 == 0 and trial.status=="running":
                preview(trial.frame())
            if self.sample is None:
                if trial.status != "running" and trial is sampled_trial:
                    samples[-1] = (*samples[-1][:3], -1., True)
                continue
            obs, action, log_prob = self.sample
            remaining = float(self.np.linalg.norm(trial.point() - goal))
            if scan and len(trial.completed)==completed:
                remaining = trial.remaining_distance()
            done = trial.status != "running"
            if not (math.isfinite(error) and math.isfinite(remaining)):
                raise _Diverged
            if trial.status == "failed":
                reward = -1.
            else:
                effort = float(action.clamp(-1, 1).square().mean())
                settled = remaining <= (.014 if trial.arm else .145) and len(trial.hold) > 0
                terms = dict(progress=error - remaining, distance=remaining * self.dt,
                             effort=effort * self.dt, settled=float(settled) * self.dt)
                reward = len(trial.completed) - completed
                reward += sum(terms[key] * weight for key, weight in self.program.rewards.items())
            samples.append((obs, action, log_prob, reward, done))
            sampled_trial = trial
        self.trial = trial
        bootstrap = None
        if samples and trial.status == "running" and not samples[-1][-1]:
            self.check()
            self.explore = False
            # Trial computes its next observation but does not consume a sample or step physics.
            if trial.tick(allow_step=lambda: False) is False:
                bootstrap = trial.observation
            elif trial.status == "fault":
                raise ValueError(f"Native training stopped on a controller fault: {trial.reason}")
        return samples, bootstrap

    def update(self, samples, bootstrap):
        torch = self.torch
        obs, actions, old = (torch.stack(items) for items in zip(*(row[:3] for row in samples)))
        if not (obs.isfinite().all() and actions.isfinite().all() and old.isfinite().all()):
            raise _Diverged
        with torch.no_grad():
            values = self.value(obs).flatten()
            next_value = 0. if bootstrap is None else float(self.value(torch.tensor(bootstrap, dtype=obs.dtype)))
            advantage, gae = [], 0.
            for (_, _, _, reward, done), value in zip(reversed(samples), reversed(values.tolist())):
                mask = float(not done)
                gae = reward + _GAMMA * mask * (next_value + _LAMBDA * gae) - value
                advantage.append(gae)
                next_value = value
            advantage = obs.new_tensor(advantage[::-1])
            returns = advantage + values
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-6)
        for _ in range(_EPOCHS):
            self.check()
            log_prob = torch.distributions.Normal(self.actor(obs), _STD, validate_args=False).log_prob(actions).sum(-1)
            ratio = (log_prob - old).clamp(-20, 20).exp()
            policy = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()
            value = (self.value(obs).flatten() - returns).square().mean()
            loss = policy + .5 * value
            if not torch.isfinite(loss):
                raise _Diverged
            self.optimizer.zero_grad()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                [*self.actor.parameters(), *self.value.parameters()], .5)
            if not torch.isfinite(grad):
                raise _Diverged
            self.optimizer.step()


def refine(world, actor, program, steps, seed, log, check, *, preview=None):
    """Refine a CPU actor in native Trial; accept only non-regressing paired evaluations."""
    import numpy as np
    import torch

    from .physics import DT
    from .plan import MAX_STEPS, legacy_steps
    from .trial import Trial

    check()
    # Room trials use their own destination names, including strings inside the task tuple.
    steps = tuple(steps) if world.room and world.robot != "stretch" else legacy_steps(steps)
    if not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"Use between 1 and {MAX_STEPS} explicit steps.")
    limit = len(steps) * (math.ceil((180 if getattr(world.room,"kind",None)=="scan" else 21) / DT) + 2)
    updates = min(_MAX_UPDATES, max(0, program.updates))
    streams = np.random.SeedSequence(seed).spawn(3)
    train_seeds, eval_seeds = (np.random.default_rng(stream) for stream in streams[:2])
    generator = torch.Generator().manual_seed(int(streams[2].generate_state(1, dtype=np.uint64)[0]))
    seeds = [int(s) for s in eval_seeds.integers(0, 2**32, size=_EVAL_TRIALS)]
    metrics = dict(robot=world.robot, requested_updates=int(program.updates), updates=0,
                   training_ticks=0, samples=0, evaluation_tick_limit=limit,
                   baseline=[], candidate=[], accepted=False, reason="disabled", regressed_seeds=[])
    threads = torch.get_num_threads()
    try:
        if threads != 1:
            torch.set_num_threads(1)
        candidate = deepcopy(actor).cpu().eval()
        metrics["baseline"] = [_evaluate(Trial, world, candidate, program, steps, s, limit, check) for s in seeds]
        log("Native PPO baseline: " + ", ".join(row["status"] for row in metrics["baseline"]))
        if not updates:
            return actor, metrics
        ppo = _PPO(torch, np, Trial, DT, world, candidate, program, steps, train_seeds, generator, check)
        try:
            for iteration in range(updates):
                samples, bootstrap = ppo.collect(_ROLLOUT_TICKS,preview)
                metrics["training_ticks"] += _ROLLOUT_TICKS
                metrics["samples"] += len(samples)
                if samples:
                    ppo.update(samples, bootstrap)
                    metrics["updates"] += 1
                log(f"Native PPO {iteration + 1}/{updates}: {len(samples)} active transitions.")
        except _Diverged:
            metrics["reason"] = "diverged"
            log("Native PPO rolled back: non-finite training update.")
            return actor, metrics
        if not metrics["updates"]:
            metrics["reason"] = "no_active_transitions"
            return actor, metrics
        metrics["candidate"] = [_evaluate(Trial, world, candidate, program, steps, s, limit, check) for s in seeds]
        metrics["regressed_seeds"] = [old["seed"] for old, new in zip(metrics["baseline"], metrics["candidate"])
                                      if _regressed(old, new)]
        if metrics["regressed_seeds"]:
            metrics["reason"] = "regressed"
            log("Native PPO rolled back: paired trial evaluation regressed.")
            return actor, metrics
        metrics.update(accepted=True, reason="accepted")
        log("Native PPO retained after paired trial evaluation.")
        return candidate, metrics
    finally:
        if threads != 1:
            torch.set_num_threads(threads)
