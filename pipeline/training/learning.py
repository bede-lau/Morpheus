"""A tiny CPU student trained by imitation and clipped PPO on randomized batches."""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import nn
from torch.distributions import Normal


@dataclass(frozen=True)
class Program:
    distance: float
    friction: float
    spread: float
    width: int
    updates: int
    lr: float
    rewards: dict[str, float]


def network(width, outputs):
    return nn.Sequential(nn.Linear(3, width), nn.Tanh(), nn.Linear(width, width),
                         nn.Tanh(), nn.Linear(width, outputs))


def teacher(state, arm):
    x, y, yaw = state.unbind(-1)
    if arm:
        return (x * 20).clamp(0, 1)[:, None]
    steering = 2.7 * y * torch.sign(x) - 1.8 * yaw
    return torch.stack((x * 3.6, steering), -1).clamp(-1, 1)


def train(robot, program, seed, log, check, *, steps=(), failed=(), targets=None):
    """Reward never defines acceptance. The full-body verifier owns that decision."""
    torch.manual_seed(seed)
    arm = robot == "stretch"
    dims = 1 if arm else 2
    actor, value = network(program.width, dims), network(program.width, 1)
    opt = torch.optim.Adam(actor.parameters(), lr=.009)
    state = torch.rand(3072, 3) * 2 - 1
    state[:, 1:] *= .32
    if arm:
        state[:, 0] *= .32
        state[:, 1:] = 0
    state[:1024, 0] *= .18
    # Sample the requested transitions. On a retry oversample the actual
    # measured failure states, never the new verification seeds.
    starts = []
    position = 0.
    for step in steps:
        if step.startswith("wait"):
            starts.append(0.)
        else:
            target = int(step[4:])/100 if arm else targets[step] if targets else {"approach":1., "halfway":.5, "home":0.}[step]*(program.distance-.55)
            starts.append(target-position)
            position = target
    if starts:
        state[:512,0] = torch.tensor(starts)[torch.randint(len(starts),(512,))] + .025*torch.randn(512)
        log(f"Practicing {len(starts)} requested transitions in the training batch.")
    problems = [row["observation"] for row in failed if row.get("observation") is not None]
    if problems:
        state[512:1024] = torch.tensor(problems)[torch.randint(len(problems),(512,))] + .012*torch.randn(512,3)
        log(f"Practicing {len(problems)} failed transitions with 512 nearby examples.")
    labels = teacher(state, arm)
    with torch.no_grad():
        initial = float((actor(state) - labels).square().mean())
    for epoch in range(200):
        if epoch % 20 == 0:
            check()
        idx = torch.randint(len(state), (384,))
        loss = (actor(state[idx]) - labels[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = float((actor(state) - labels).square().mean())
    log(f"Student learned from 3,072 examples. Mean squared error {initial:.4f} → {final:.4f}.")
    optimizer = torch.optim.Adam([{"params": actor.parameters(), "lr": program.lr},
                                  {"params": value.parameters(), "lr": .003}])
    # A reduced model makes PPO cheap. Validate on native actuators after training.
    for iteration in range(program.updates):
        check()
        n = 96
        s = torch.zeros(n, 3)
        s[:, 0] = (program.distance - (.48 if arm else .53)) * (.8 + .4*torch.rand(n))
        if arm:
            s[:, 0] = .17 + .06*torch.rand(n)
        else:
            if robot == "go2":
                s[::2, 0] *= -1
            s[:, 1:] = program.spread * torch.randn(n, 2)
        if starts:
            s[:32,0] = torch.tensor(starts)[torch.randint(len(starts),(32,))]
        if problems:
            s[32:64] = torch.tensor(problems)[torch.randint(len(problems),(32,))] + .01*torch.randn(32,3)
        samples = []
        totals = {key: 0. for key in program.rewards}
        with torch.no_grad():
            for t in range(36):
                dist = Normal(actor(s), .12)
                a = dist.sample()
                u = a.clamp(-1, 1)
                nxt = s.clone()
                if arm:
                    nxt[:, 0] -= .012*u[:, 0].clamp_min(0)
                else:
                    stride = (.05 if robot == "g1" else .065) * u[:, 0]
                    nxt[:, 0] -= stride*s[:, 2].cos()
                    nxt[:, 1] -= stride*s[:, 2].sin()
                    nxt[:, 2] += .105*u[:, 1]
                if t == 11:
                    nxt[:, 0 if arm else 1] += (.012 if arm else program.spread)*torch.randn(n)
                error = nxt[:, :2].norm(dim=1)
                terms = dict(progress=s[:, :2].norm(dim=1)-error, distance=error,
                             effort=u.square().mean(1), settled=((error < (.018 if arm else .10))
                             & (u[:, 0].abs() < .32)).float())
                reward = torch.zeros(n)
                for key, weight in program.rewards.items():
                    contribution = terms[key] * weight
                    totals[key] += float(contribution.mean())
                    reward += contribution
                samples.append((s, a, dist.log_prob(a).sum(1), reward, value(s).flatten()))
                s = nxt
            vnext = value(s).flatten()
            gae = torch.zeros(n)
            advantages = []
            for _, _, _, reward, v in reversed(samples):
                gae = reward + .98*vnext - v + .98*.95*gae
                advantages.append(gae)
                vnext = v
            obs, actions, old, _, values = [torch.cat(items) for items in zip(*samples)]
            adv = torch.cat(advantages[::-1])
            returns = adv + values
            adv = (adv-adv.mean()) / (adv.std()+1e-6)
        for _ in range(3):
            ratio = (Normal(actor(obs), .12).log_prob(actions).sum(1)-old).exp()
            surrogate = torch.minimum(ratio*adv, ratio.clamp(.8, 1.2)*adv)
            critic = (value(obs).flatten()-returns).square().mean()
            loss = -surrogate.mean() + .5*critic
            if not torch.isfinite(loss):
                raise ValueError("Training diverged. Try a new run.")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), .5)
            nn.utils.clip_grad_norm_(value.parameters(), 1.)
            optimizer.step()
        log(f"PPO {iteration+1}/{program.updates} · " + " · ".join(f"{k} {v:.2f}" for k,v in totals.items()))
    return actor.eval()
