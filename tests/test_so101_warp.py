"""Device-independent contract checks and an opt-in real CUDA smoke test."""
import importlib.util

import numpy as np
import pytest
import torch

from pipeline.training import so101_ppo as ppo
from pipeline.training import so101_warp as warp
from pipeline.training.prepare import ASSETS


def test_no_cuda_does_not_silently_train_on_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        warp.train(None, None)


def test_contacts_are_isolated_even_when_slots_are_stale():
    # 0 and 1 = jaws, 2 = bowl floor, 3 = obstacle, 4 = object, 5 = desk
    kinds = torch.eye(6, 4, dtype=torch.bool)
    geom = torch.tensor([[0, 4], [5, 1], [4, 2], [4, 1], [5, 3], [1, 4], [99, -5]])
    world = torch.tensor([1, 0, 0, 1, 2, 1, 99])
    flags = warp._contact_flags(geom, world, torch.arange(7) < 6, kinds, cube=4, count=3)
    assert torch.stack(flags, dim=1).tolist() == [
        [False, False, True, False],
        [True, True, False, False],
        [False, False, False, True],
    ]


def test_rotated_desk_object_must_fit_wholly_inside_the_rim():
    corners = torch.cartesian_prod(*[torch.tensor([-a, a]) for a in (.022, .008, .016)])
    c = 2 ** -.5
    q = torch.tensor([[1., 0, 0, 0], [c, 0, 0, c], [c, 0, 0, c]])
    offsets = torch.tensor([[.025, 0.]]).repeat(3, 1)
    z = torch.tensor([.022, .022, .04])
    assert warp._desk_inside(corners, q, offsets, z, .05).tolist() == [False, True, False]


def test_batched_training_starts_from_imported_weights_and_scores_natively(monkeypatch):
    # Keep collection and optimizer real. Mock evaluation only to isolate the
    # reset, selection and held-out data flow without requiring robot assets.
    initial = ppo.network().state_dict()
    seeds_seen = []

    class Batch:
        device = "cpu"

        def collect(self, actor, start, noise, check):
            assert start == 0
            assert noise.shape == (ppo.BATCH, 3)
            for name, value in actor.state_dict().items():
                torch.testing.assert_close(value, initial[name])
            return (torch.ones(ppo.BATCH, 3, 9), torch.from_numpy(noise).float(),
                    torch.zeros(ppo.BATCH, 3))

    class Table:
        frames = ()

        def result(self):
            return {"placed": False, "lifted": False, "error": 0.1}

    def evaluate(table, actor, seeds, check):
        seeds_seen.append(list(seeds))
        return [table.result() for _ in seeds]

    monkeypatch.setattr(ppo, "evaluate", evaluate)
    monkeypatch.setattr(ppo, "rollout", lambda *args, **kwargs: None)
    actor, best, history, rows = ppo.train(
        lambda *_: None, lambda: None, updates=1, table=Table(), initial=initial, batcher=Batch())
    assert seeds_seen == [list(ppo.PROBES), list(ppo.PROBES), list(ppo.HOLDOUT)]
    assert best == 0 and len(rows) == 24 and history[-1]["episodes"] == 48
    for name, value in actor.state_dict().items():
        torch.testing.assert_close(value, initial[name])
    initial["0.weight"][0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        ppo.train(None, None, table=Table(), initial=initial)


cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("mujoco_warp")
         and (ASSETS / "so101/so101.xml").is_file()),
    reason="requires local CUDA, Warp and SO-101 meshes",
)


@cuda
def test_gpu_known_grasp_and_open_jaw_negative_controls_share_one_batch():
    import mujoco_warp as mw
    import warp as wp

    wp.init()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        batch = warp.WarpBatch(ppo.Table(), wp, mw)
        # Feed known actions as the noise term of an identically zero policy.
        actor = ppo.network().cuda()
        for param in actor.parameters():
            torch.nn.init.zeros_(param)
        moves = []
        for i in range(batch.n):
            rng = np.random.default_rng(i)
            pick = rng.uniform(-.14, .14)
            drop = rng.uniform(-1.34, -.84)
            moves.append((pick / .21, 1. if i % 2 else -.7, (drop + 1.09) / .48))
        _, _, reward = batch.collect(actor, 0, np.array(moves), lambda: None)
        assert not batch.lifted[1::2].any()
        assert (reward[1::2, 2] == 0).all()
        assert batch.lifted[::2].all()
        assert (batch.settled[::2] >= 15).float().mean() >= .9


@cuda
def test_actual_warp_rollout_and_native_holdout():
    actor, _, history, rows = warp.train(lambda *_: None, lambda: None, updates=1)
    assert len(history) == 2 and np.isfinite(history[1]["reward"])
    assert 0 <= history[1]["solverLimitedWorlds"] <= ppo.BATCH
    assert [row["seed"] for row in rows] == list(ppo.HOLDOUT)
    assert all(p.device.type == "cpu" and torch.isfinite(p).all() for p in actor.parameters())
