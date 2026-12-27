"""GPU training rollouts for the native SO-101 tabletop and reviewed desks.

Only physics collection differs from so101_ppo. Native MuJoCo owns the reset
distribution, sensor model, displayed probes, checkpoint choice and holdouts.
The optional CUDA modules are never imported by the local CPU worker.
"""
from __future__ import annotations

import itertools
import math

import mujoco as mj
import numpy as np
import torch

from . import so101_ppo as ppo
from .so101 import HALF, HIGH, LOW, RADIUS, Table


def _contact_flags(geom, world, valid, kinds, cube, count):
    """Reduce the unsorted, global contact list to four flags per world.

    Unused slots may contain stale or uninitialized ids. Ignore them before
    indexing. Only a cube contact counts as a jaw or bowl contact.
    """
    world = torch.where(valid, world, 0).long()
    a, b = torch.where(valid[:, None], geom, 0).long().unbind(1)
    other = torch.where(a == cube, b, a)
    flags = kinds[other] & ((a == cube) | (b == cube))[:, None]
    flags[:, 3] = valid & (kinds[a, 3] | kinds[b, 3])
    any_contact = torch.zeros((count, 4), dtype=torch.int32, device=geom.device)
    return any_contact.index_add_(0, world, flags.int()).bool().unbind(1)


def _desk_inside(corners, quat, offset, z, radius):
    """Match the native desk test using the current geom's wxyz orientation."""
    vec = quat[:, None, 1:].expand(-1, 8, -1)
    points = corners.expand_as(vec)
    t = 2 * torch.linalg.cross(vec, points)
    rotated = points + quat[:, None, :1] * t + torch.linalg.cross(vec, t)
    radial = torch.linalg.vector_norm(rotated[:, :, :2] + offset[:, None], dim=-1)
    bottom = z + rotated[:, :, 2].amin(1)
    return (radial.amax(1) < radius - .006) & ((bottom - .006).abs() < .003)


class WarpBatch:
    """One MJWarp model, one state per start and a shared four-tick CUDA graph."""

    def __init__(self, table, wp, mw):
        self.table, self.wp, self.mw = table, wp, mw
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.n = ppo.BATCH
        self.cube = table.cube
        self.tip = table.m.geom("fixed_jaw_sph_tip2").id
        self.m = mw.put_model(table.m, batch_sizes={"geom_friction": self.n})
        self.d = mw.make_data(table.m, nworld=self.n, nconmax=40, njmax=192)
        self.q, self.v, self.ctrl = map(wp.to_torch, (self.d.qpos, self.d.qvel, self.d.ctrl))
        self.bowl = wp.to_torch(self.d.mocap_pos)[:, 0]
        self.friction = wp.to_torch(self.m.geom_friction)[:, :, 0]
        self.camera = getattr(table, "camera_mode", False)
        self.geom_xpos = wp.to_torch(self.d.geom_xpos)
        self.geom_xquat = wp.to_torch(self.d.geom_xquat)
        self.geom = wp.to_torch(self.d.contact.geom)
        self.world = wp.to_torch(self.d.contact.worldid)
        self.nacon = wp.to_torch(self.d.nacon)
        self.overflow = wp.to_torch(self.d.overflow)
        # MJWarp latches overflows across all substeps until reset_data().
        # An ordinary finite solver iteration cap isn't a lost constraint.
        flags = mw.OverflowType
        self.caps = int(flags.ITERATIONS | flags.LS_ITERATIONS)
        self.fatal = int(flags.ALL) & ~self.caps
        # Device printf bypasses Python stdout redirection and corrupts JSONL.
        # Inspect flags directly and include capped-world counts in telemetry.
        self.m.opt.warn_overflow = 0
        self.capped_worlds = 0
        self.slots = torch.arange(self.d.naconmax, device=self.device)
        jaw_a, jaw_b = sorted(table.jaws)
        bodies = table.m.geom_bodyid
        ids = np.arange(table.m.ngeom)
        kinds = np.stack((bodies == jaw_a, bodies == jaw_b, ids == table.bottom,
                          np.isin(ids, list(getattr(table, "obstacles", ())))), axis=1)
        self.kinds = torch.as_tensor(kinds, device=self.device)
        self.low, self.high = self.tensor(LOW), self.tensor(HIGH)
        self.drop_offset = getattr(table, "drop", -.95) + .95
        if hasattr(table, "half"):
            signs = np.array(list(itertools.product((-1, 1), repeat=3)))
            self.corners = self.tensor(signs * table.half)
            self.radius = float(table.m.geom_size[table.bottom, 0])
        self.graph = None

    def tensor(self, a):
        return torch.as_tensor(a, device=self.device, dtype=torch.float32)

    def reset(self, start):
        # Reuse native seeds and per-world desk friction rather than replacing
        # the user's collision scene with the generic cube exercise.
        self.start = start
        states, qpos, bowl, friction, failed = [], [], [], [], []
        for seed in range(start, start + self.n):
            states.append(self.table.reset(seed))
            failed.append(self.camera and self.table.failure is not None)
            qpos.append(self.table.d.qpos.copy())
            bowl.append(self.table.d.mocap_pos[0].copy())
            friction.append(self.table.m.geom_friction[:, 0].copy())
        self.mw.reset_data(self.m, self.d)
        self.q.copy_(self.tensor(np.stack(qpos)))
        self.ctrl.copy_(self.q[:, :6])
        self.bowl.copy_(self.tensor(np.stack(bowl)))
        self.friction.copy_(self.tensor(np.stack(friction)))
        self.failed = np.array(failed, dtype=bool)
        self.inactive = torch.as_tensor(self.failed, device=self.device)
        self.grasped = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.lifted = torch.zeros_like(self.grasped)
        self.collision = torch.zeros_like(self.grasped)
        self.held = torch.zeros_like(self.grasped, dtype=torch.int32)
        self.settled = torch.zeros_like(self.held)
        if self.graph is None:
            # First dispatch compiles the model-specific kernels. It is never
            # counted as experience and must not alter the first episode.
            self.mw.step(self.m, self.d)
            with self.wp.ScopedCapture() as capture:
                for _ in range(4):
                    self.mw.step(self.m, self.d)
            self.graph = capture.graph
            return self.reset(start)
        return self.tensor(np.stack(states))

    def observe(self, phase):
        # Two phase boundaries per batch. A native readback here lets sensor
        # adapters use exactly the same camera estimator as the verifier.
        states = []
        q, v = self.q.cpu().numpy(), self.v.cpu().numpy()
        for i in range(self.n):
            if self.failed[i]:
                states.append(np.zeros(9, dtype=np.float32))
                continue
            self.table.reset(self.start + i)
            self.table.d.qpos[:] = q[i]
            self.table.d.qvel[:] = v[i]
            mj.mj_forward(self.table.m, self.table.d)
            states.append(self.table.observe(phase))
            self.failed[i] = self.camera and self.table.failure is not None
        self.inactive = torch.as_tensor(self.failed, device=self.device)
        return self.tensor(np.stack(states))

    def error(self):
        return torch.linalg.vector_norm(self.q[:, 6:8] - self.bowl[:, :2], dim=1)

    def measure(self, stage):
        a, b, bottom, obstacle = _contact_flags(
            self.geom, self.world, self.slots < self.nacon[0], self.kinds, self.cube, self.n)
        self.collision |= obstacle
        if stage == 0:
            return
        self.grasped |= a & b
        z = self.q[:, 8]
        self.held = torch.where(a & b & (z > self.table.rest_z + .032), self.held + 1, 0)
        self.lifted |= self.held >= 5
        if stage == 5:
            if hasattr(self, "corners"):
                inside = _desk_inside(self.corners, self.geom_xquat[:, self.cube],
                                      self.q[:, 6:8] - self.bowl[:, :2], z, self.radius)
            else:
                inside = (self.error() + math.sqrt(3)*HALF < RADIUS) & (z > .021) & (z < .027)
            still = ((torch.linalg.vector_norm(self.v[:, 6:9], dim=1) < .025)
                     & (torch.linalg.vector_norm(self.v[:, 9:], dim=1) < .45))
            stable = bottom & ~(a | b) & inside & still
            self.settled = torch.where(stable, self.settled + 1, 0)

    def move(self, stage, target, ticks):
        start = self.ctrl.clone()
        delta = target - start
        if self.camera:
            # Latch a lost observation for this episode and hold its controls.
            delta = torch.where(self.inactive[:, None], 0., delta)
        for tick in range(4, ticks + 1, 4):
            t = min(tick / (.83 * ticks), 1.)
            self.ctrl.copy_(start + delta * (t*t*(3-2*t)))
            self.wp.capture_launch(self.graph)
            self.measure(stage)

    @torch.no_grad()
    def collect(self, actor, start, noise, check):
        states, actions, rewards = [], [], []
        noise = self.tensor(noise)
        obs = self.reset(start)
        for phase in range(3):
            check()
            if phase:
                obs = self.observe(phase)
                if self.camera:
                    rewards[-1] = torch.where(self.inactive, -1., rewards[-1])
            states.append(obs)
            action = actor(obs)[:, phase] + noise[:, phase]
            actions.append(action)
            a = action.clamp(-1, 1)
            # Mirror Table.step, including interpolation, release and settling.
            if phase == 0:
                low = self.low.repeat(self.n, 1)
                low[:, 0] = .21*a
                self.move(0, low, 132)
                gap = self.geom_xpos[:, self.tip, 1] - self.q[:, 7]
                reward = 1 - ((gap + .026).abs() / .014).clamp(max=2)
            elif phase == 1:
                low[:, 5] = .32 + .19*a
                self.move(1, low, 88)
                high = self.high.repeat(self.n, 1)
                high[:, 0], high[:, 5] = low[:, 0], low[:, 5]
                self.move(2, high, 148)
                height = ((self.q[:, 8] - self.table.rest_z)/.05).clamp(0, 1)
                reward = .4*self.grasped + 1.5*self.lifted + height
            else:
                high[:, 0] = -1.09 + .48*a + self.drop_offset
                self.move(3, high, 184)
                error = self.error()
                high[:, 5] = 1.10
                self.move(4, high, 88)
                self.move(5, high, 100)
                success = self.grasped & self.lifted & (self.settled >= 15) & ~self.collision
                reward = torch.where(self.lifted, 1.5 - 25*error, 0.) + 3.*success
            rewards.append(torch.where(self.inactive, -1., reward) if self.camera else reward)
        errors = self.overflow & self.fatal
        if errors.any():
            raise RuntimeError(f"MJWarp simulation overflow flags: {errors.unique().tolist()}")
        self.capped_worlds = int(torch.count_nonzero(self.overflow & self.caps))
        result = tuple(torch.stack(values, 1) for values in (states, actions, rewards))
        if not all(t.isfinite().all() for t in (*result, self.q, self.v)):
            raise RuntimeError("Non-finite SO-101 rollout in MJWarp.")
        return result


def train(report, check, seed=17, updates=ppo.UPDATES, *, table=None, initial=None):
    if not torch.cuda.is_available():
        raise RuntimeError("MuJoCo Warp training requires an NVIDIA CUDA GPU. Choose local CPU.")
    try:
        import mujoco_warp as mw
        import warp as wp
    except ImportError as exc:
        raise RuntimeError("Install requirements-warp.txt for NVIDIA GPU training.") from exc
    check()
    wp.config.quiet = True
    wp.init()
    # Torch tensor views alias MJWarp's allocations. Use a shared, non-default
    # CUDA stream so graph replay and PyTorch reads/writes are ordered.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        if table is None:
            table = Table()
        batcher = WarpBatch(table, wp, mw)

        def progress(point, clip):
            point["solverLimitedWorlds"] = batcher.capped_worlds
            report(point, clip)

        return ppo.train(progress, check, seed, updates, table=table, initial=initial, batcher=batcher)
