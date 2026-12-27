"""Clipped PPO over three sequential motor primitives in the native simulator."""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .so101 import Table

BATCH = 48
UPDATES = 40
PROBES = range(100_000, 100_008)
HOLDOUT = range(200_000, 200_024)


def network():
    net = nn.Sequential(nn.Linear(9,48),nn.Tanh(),nn.Linear(48,48),nn.Tanh(),nn.Linear(48,3))
    nn.init.orthogonal_(net[-1].weight, gain=.05)
    nn.init.zeros_(net[-1].bias)
    return net


@torch.no_grad()
def rollout(table, actor, seed, capture=False, noise=None):
    obs = table.reset(seed, capture)
    states, actions, rewards = [], [], []
    for phase in range(3):
        states.append(obs)
        mu = actor(torch.from_numpy(obs))[phase].item()
        action = mu + (float(noise[phase]) if noise is not None else 0.)
        actions.append(action)
        obs, reward = table.step(phase, action)
        rewards.append(reward)
    return states,actions,rewards


def evaluate(table, actor, seeds, check):
    rows=[]
    for seed in seeds:
        check()
        rollout(table,actor,seed)
        rows.append(table.result())
    return rows


def train(report, check, seed=17, updates=UPDATES, *, table=None, initial=None, batcher=None):
    """Share the PPO objective, seeds and native test split across physics backends."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if table is None:
        table = Table()
    actor,critic = network(),network()
    if initial is not None:
        actor.load_state_dict(initial, strict=True)
        if not all(torch.isfinite(p).all() for p in actor.parameters()):
            raise ValueError("Initial policy contains non-finite weights.")
    evaluator = actor
    if batcher is not None:
        evaluator = copy.deepcopy(actor).cpu().eval()
        actor.to(batcher.device)
        critic.to(batcher.device)
    opt = torch.optim.Adam([dict(params=actor.parameters(),lr=.003),
                            dict(params=critic.parameters(),lr=.006)])
    best = None
    history=[]
    for update in range(updates+1):
        check()
        if update:
            # Anneal exploration, keeping independent Gaussian actions for each phase.
            sigma = .34 * (.22 ** ((update-1)/updates))
            start = (update - 1) * BATCH
            noise = rng.normal(0, sigma, (BATCH, 3))
            if batcher is None:
                data=[]
                for i in range(BATCH):
                    check()
                    data.append(rollout(table,actor,start+i,noise=noise[i]))
                x,action,reward = (torch.tensor(np.array(v),dtype=torch.float32) for v in zip(*data))
            else:
                x, action, reward = batcher.collect(actor, start, noise, check)
            returns=reward.clone()
            for k in (1,0):
                returns[:,k]+=.85*returns[:,k+1]
            def heads(net):
                return net(x).diagonal(dim1=1,dim2=2)
            with torch.no_grad():
                old=Normal(heads(actor),sigma).log_prob(action)
                advantage=returns-heads(critic)
                advantage=(advantage-advantage.mean(0))/(advantage.std(0)+1e-6)
            for _ in range(5):
                logp=Normal(heads(actor),sigma).log_prob(action)
                ratio=(logp-old).exp()
                loss=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
                value_loss=(returns-heads(critic)).square().mean()
                opt.zero_grad()
                (loss+.5*value_loss).backward()
                nn.utils.clip_grad_norm_(actor.parameters(),.5)
                nn.utils.clip_grad_norm_(critic.parameters(),1.)
                opt.step()
        # Never select or grade a checkpoint using the accelerator's training reward.
        if batcher is not None:
            evaluator.load_state_dict(actor.state_dict())
        rows=evaluate(table,evaluator,PROBES,check)
        placed=sum(r["placed"] for r in rows)
        lifted=sum(r["lifted"] for r in rows)
        error=float(np.mean([r["error"] for r in rows]))
        score=(placed,lifted,-error)
        if best is None or score>best[0]:
            best=(score,update,copy.deepcopy(evaluator.state_dict()))
        point=dict(update=update,episodes=update*BATCH,placed=placed,lifted=lifted,
                   trials=len(rows),meanError=round(error,5),
                   reward=round(reward.sum(1).mean().item(),3) if update else None)
        history.append(point)
        # Keep the same visible probe throughout training for a fair before/after.
        rollout(table,evaluator,PROBES.start,capture=True)
        report(point,dict(**table.result(),frames=table.frames,update=update))
    evaluator.load_state_dict(best[2])
    rows=evaluate(table,evaluator,HOLDOUT,check)
    return evaluator,best[1],history,rows
