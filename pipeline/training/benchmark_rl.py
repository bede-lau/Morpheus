"""Offline paired policy comparisons. This module never selects a production policy."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from . import so101_ppo
from .learning import Program, teacher, train
from .physics import World
from .trial import evaluate

PLANS = {"g1": ["bowl", "wait1", "sink"],
         "go2": ["cup", "bowl", "wait1", "plate", "home"],
         "stretch": ["push6", "wait1", "push12"]}
CONDITIONS = ("clean", "physical", "text", "combined")


def trials(count):
    """Each policy sees the same starts under every intervention, including both nudge signs."""
    if count < 1:
        raise ValueError("Need at least one holdout start.")
    return [(seed, condition) for seed in range(410_000, 410_000 + count)
            for condition in CONDITIONS]


def kitchen(robot, count=3):
    from .kitchen import Kitchen
    from .server import verified

    cases = trials(count)
    steps = PLANS[robot]
    room = Kitchen(robot)
    program = Program(.56 if room.arm else 1.55, .6, .05, 32, 6, .0003,
                      dict(progress=6, distance=-.2, effort=-.02, settled=.3))
    world = World(robot, "bowl" if room.arm else "kitchen", room=room)
    # Exclude one-time optimizer initialization from the timing of the first student.
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    for name in ("teacher", "imitation", "imitation_ppo"):
        start = perf_counter()
        if name == "teacher":
            def actor(x):
                return teacher(x.unsqueeze(0), room.arm)[0]
        else:
            cfg = replace(program, updates=0) if name == "imitation" else program
            actor = train(robot, cfg, 7, lambda _: None, lambda: None, steps=steps,
                          targets=room.targets)
        trained = perf_counter()
        rows = []
        for seed, condition in cases:
            row = evaluate(world, actor, program, steps, seed, condition)
            row["verified"] = verified(row, steps, condition)
            rows.append(row)
        elapsed = perf_counter() - trained
        yield dict(robot=robot, policy=name, steps=steps, trainSeed=None if name == "teacher" else 7,
                   trainingSeconds=round(trained - start, 4), evaluationSeconds=round(elapsed, 4),
                   passed=sum(r["verified"] for r in rows), trials=len(rows),
                   meanSimSeconds=round(mean(r["seconds"] for r in rows), 4),
                   meanFinalErrorM=round(mean(r["error"] for r in rows), 5), results=rows)


def arm_environment():
    """Use the production SO-101 table and its three scalar decisions, one episode per seed."""
    import gymnasium as gym

    class Arm(gym.Env):
        action_space = gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32)
        observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float32)

        def __init__(self):
            self.table = so101_ppo.Table()
            self.episodes = 0
            self.phase = 3

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.phase = 0
            return self.table.reset(self.episodes), {}

        def step(self, action):
            if self.phase >= 3:
                raise RuntimeError("Reset before starting another trial.")
            if not self.action_space.contains(action):
                raise ValueError("Invalid arm action.")
            obs, reward = self.table.step(self.phase, action[0])
            self.phase += 1
            done = self.phase == 3
            if done:
                self.episodes += 1
            return obs, reward, done, False, {}

    return Arm()


def arm_score(rows):
    return (sum(r["placed"] for r in rows), sum(r["lifted"] for r in rows),
            -mean(r["error"] for r in rows))


def off_policy(name, updates, seed, table):
    """Train with identical starts and select checkpoints on the same probes as PPO."""
    from sb3_contrib import TQC
    from stable_baselines3 import TD3
    from stable_baselines3.common.noise import NormalActionNoise

    env = arm_environment()
    cls = {"td3": TD3, "tqc": TQC}[name]
    options = {}
    if name == "td3":
        options["action_noise"] = NormalActionNoise(np.zeros(1), .2 * np.ones(1))
    model = cls("MlpPolicy", env, seed=seed, device="cpu", learning_rate=.001,
                policy_kwargs=dict(net_arch=[48, 48]), gamma=.85, batch_size=64,
                train_freq=1, gradient_steps=1, learning_starts=144, buffer_size=10_000,
                **options)

    def evaluate_arm(seeds):
        rows = []
        for case in seeds:
            obs = table.reset(case)
            for phase in range(3):
                action, _ = model.predict(obs, deterministic=True)
                obs, _ = table.step(phase, action[0])
            rows.append(table.result())
        return rows

    best = None
    for update in range(updates + 1):
        if update:
            model.learn(3 * so101_ppo.BATCH, reset_num_timesteps=False)
            if env.episodes != update * so101_ppo.BATCH or env.phase != 0:
                raise RuntimeError("Mismatch in training episode budget.")
        score = arm_score(evaluate_arm(so101_ppo.PROBES))
        if best is None or score > best[0]:
            best = score, update, deepcopy(model.policy.state_dict())
    model.policy.load_state_dict(best[2])
    return best[1], evaluate_arm(so101_ppo.HOLDOUT)


def arm(updates=40, seed=17):
    if not 1 <= updates <= so101_ppo.UPDATES:
        raise ValueError("SO-101 budget must be 1 to 40 updates.")
    # Preload optional packages before timing. Keep them out of the runtime dependency set.
    import sb3_contrib
    import stable_baselines3
    table = so101_ppo.Table()
    for name in ("ppo", "td3", "tqc"):
        start = perf_counter()
        if name == "ppo":
            _, selected, _, rows = so101_ppo.train(lambda *_: None, lambda: None, seed,
                                                   updates, table=table)
        else:
            selected, rows = off_policy(name, updates, seed, table)
        placed, lifted, neg_error = arm_score(rows)
        yield dict(robot="so101", policy=name, trainSeed=seed,
                   sb3=stable_baselines3.__version__, contrib=sb3_contrib.__version__,
                   endToEndSeconds=round(perf_counter() - start, 4),
                   episodes=updates * so101_ppo.BATCH, selectedAfter=selected * so101_ppo.BATCH,
                   passed=placed, lifted=lifted, trials=len(rows),
                   meanFinalErrorM=round(-neg_error, 5), results=rows)
