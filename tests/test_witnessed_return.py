"""An immediate memory write requires additional pre-gap surface evidence."""

from copy import deepcopy

import numpy as np
import pytest

from pipeline.training.instance_memory import (
    RECOVERY_COST,
    REID_COST,
    InstanceMemory,
    appearance,
)
from pipeline.training.return_reservations import ReturnReservations, VerifiedReturns


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "unverified",
        "mismatch",
        "no_features",
        "stale",
        "live_veto",
        "rival_track",
        "rival_owner",
        "weak_prior",
        "replacement",
    ],
)
def test_witnessed_return_is_exact_reciprocal_and_current(fault):
    old = [0, 0, 64, 64]
    new = [80, 0, 144, 64]
    rng = np.random.default_rng(100)
    source = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    source[:, :, 0] //= 2
    rgb = np.zeros((64, 160, 3), np.uint8)
    rgb[:, :64] = source
    memory = InstanceMemory()
    for stamp in (0.1, 0.2, 0.3):
        memory.update(rgb, stamp, [{"id": 14, "box": old}], verified_local=True)
    memory.update(rgb, 0.35, [], verified_local=True)
    owner = memory.instances[0]
    rgb[:, :64] = 0
    rgb[:, 80:144] = np.roll(source, 6, axis=1)
    rgb[:, 80:144, 0] += 75
    cost = owner.cost(appearance(rgb, new))
    assert REID_COST < cost < RECOVERY_COST
    incoming = [{"id": 17, "box": new}]
    claim = [81, 0, 144, 64] if fault == "mismatch" else new
    matches = VerifiedReturns([(owner.identity, claim)])
    if fault == "unverified":
        matches = list(matches)
    elif fault == "no_features":
        owner.features = None
    elif fault == "weak_prior":
        owner.views[-2]["contrast"] = 0
    elif fault == "rival_track":
        rgb[:, :64] = rgb[:, 80:144]
        incoming.append({"id": 18, "box": old})
    elif fault == "rival_owner":
        competitor = deepcopy(owner)
        competitor.identity = 8
        competitor.local = 20
        memory.instances.append(competitor)
    elif fault == "replacement":
        rgb[:, 80:144] = rng.integers(0, 256, source.shape, dtype=np.uint8)
        rgb[:, 80:144, 0] //= 2
        rgb[:, 80:144, 0] += 75
    plan = ReturnReservations()
    stamp = 1.5 if fault == "stale" else 0.55
    tracks = memory.update(
        rgb,
        stamp,
        incoming,
        verified_local=True,
        accepts=lambda *args: fault != "live_veto",
        returns=(plan, matches, {}),
    )
    if fault is None:
        assert tracks == [{"id": owner.identity, "box": new}]
        assert owner.seen == stamp and owner.observations == 4 and owner.local == 17
        assert not plan.pending
    else:
        assert owner.seen == 0.3 and owner.observations == 3 and owner.box == old
        assert owner.identity not in {t["id"] for t in tracks}
