"""Exercise the SO-101 against physical contacts, including a failed open-jaw control."""
import json

import numpy as np
import pytest
import torch

from pipeline.training import server, so101, so101_ppo
from pipeline.training.prepare import ASSETS

native = pytest.mark.skipif(not (ASSETS / "so101/so101.xml").is_file(),
                            reason="Install the SO-101 with pipeline.training.prepare --so101")


def test_requests_do_not_silently_discard_extra_steps():
    for text in [so101.EXAMPLE, "Pick up a cube and place it in a bowl",
                 "Please pick the cube up, then put it into the bowl.",
                 "Picking up a cube and placing it in a bowl", "Pick and place the orange cube into the blue bowl"]:
        assert so101.accepts(text), text
    for text in ["Don't pick up the cube and place it in the bowl", "Pick up two cubes",
                 "Put a spoon in a cup", so101.EXAMPLE+" Then wash the table."]:
        assert not so101.accepts(text)


def test_unsupported_so101_request_is_saved_without_model_calls(tmp_path,monkeypatch):
    monkeypatch.setattr(server,"RUNS",tmp_path)
    job=server.ArmJob("Open a drawer")
    job.run(job.train)
    saved=json.loads((job.folder/"report.json").read_text())
    assert saved["status"]=="refine" and not saved["qualified"] and saved["calls"]==0
    assert not saved["arm"]["history"]


@native
def test_open_jaw_cannot_pass_and_known_grasp_can():
    w=so101.Table()
    assert w.m.neq==0
    for grip in [1.,-.7]:
        seed=17
        w.reset(seed,True)
        rng=np.random.default_rng(seed)
        pick=rng.uniform(-.14,.14)
        drop=rng.uniform(-1.34,-.84)
        for stage,action in enumerate([pick/.21,grip,(drop+1.09)/.48]):
            w.step(stage,action)
        result=w.result()
        assert result["placed"]==(grip<0)
        if grip<0:
            assert result["lifted"] and result["settledMs"]>=300
            assert result["height"]>.032 and result["error"]<.024
        else:
            assert not result["lifted"]
        assert np.isfinite(w.frames).all()


@native
def test_short_ppo_run_improves_on_untrained_policy():
    torch.set_num_threads(1)
    actor,best,history,rows=so101_ppo.train(lambda *_:None,lambda:None,updates=8)
    assert best>0
    assert history[best]["placed"]>history[0]["placed"]
    assert sum(r["placed"] for r in rows)>=12
    assert {r["seed"] for r in rows}.isdisjoint(so101_ppo.PROBES)
    assert all(torch.isfinite(p).all() for p in actor.parameters())
