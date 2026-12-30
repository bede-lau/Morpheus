"""The cached feature belongs to the exposure encoded, including tentative jobs."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.training.fast_embedding import CropRanking, FastEmbedding
from pipeline.training.instance_memory import InstanceMemory, appearance, distance
from pipeline.training.open_vocabulary import OpenVocabulary
from pipeline.training.temporal_names import TemporalNames

BOX = [12, 12, 36, 36]


def frame(index):
    y, x = np.indices((64, 64))
    gray = np.where((x // 4 + y // 4) % 2, 80, 20).astype("uint8") + index * 50
    return np.repeat(gray[..., None], 3, axis=2)


class Encoder(FastEmbedding):
    def __init__(self, direct):
        self.calls = []
        self.source = SimpleNamespace(
            text=lambda _: np.eye(4)[:2] if direct else np.eye(4)[2:]
        )

    def __call__(self, crops):
        self.calls.append(int(crops[0].mean()))
        return np.array([np.eye(4)[int(c.mean() >= 135)] for c in crops])


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("reuse", [False, True])
def test_tentative_feature_does_not_follow_gradual_drift(queued, direct, defer, reuse):
    encoder = Encoder(direct)
    bank = OpenVocabulary(encoder, ["shoe", "mug"])
    gallery = SimpleNamespace(
        match=lambda f: (bank.labels[f.argmax()], 0.99, 0.25),
        confirm=lambda label, f: (label, f.argmax()),
    )
    ranking = CropRanking(encoder, bank, visual_memory=gallery)
    temporal = TemporalNames(gallery)
    memory = InstanceMemory()
    a, b, c = (appearance(frame(i), BOX) for i in range(3))
    assert max(distance(a, b), distance(b, c)) < 0.12 < distance(a, c)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(5):
            rgb, stamp = frame(min(i, 2)), i / 30
            rows = memory.update(
                rgb,
                stamp,
                [{"id": 4, "box": BOX}],
                verified_local=True,
                fast_confirmation=True,
            )
            tentative = [
                x for x in memory.instances if x.seen == stamp and x.observations == 1
            ]
            ranking.annotate(
                rgb,
                rows,
                tentative,
                pool=pool if queued else None,
                defer=defer and i == 2,
                observations={
                    x.identity: x for x in memory.instances if x.seen == stamp
                }
                if reuse
                else None,
            )
            temporal.update(ranking, memory.instances, rows, stamp, rgb)
            if i == 0:
                assert not rows and (ranking._tentative is not None) == queued
                rgb.fill(0)  # the producer may reuse its frame immediately
            elif i == 1:
                assert encoder.calls == [50]
                assert rows[0]["name"] == ("shoe" if direct else None)
            elif i == 2 and defer:
                assert rows[0]["name"] is None
                assert not ranking.visible and not ranking.decisions
                assert not ranking.memory_matches
                with pytest.raises(ValueError):
                    temporal.confirm(1, stamp, "mug")
            else:
                assert rows[0].get("name") != "shoe"
                if i == 4:
                    assert rows[0]["name"] == "mug"
                    assert temporal.confirm(1, stamp, "mug") == ("mug", 1)
    assert encoder.calls == [50, 150]


@pytest.mark.parametrize(
    "fault", ["partial", "identity_disputed", "vocabulary_conflict", "duplicate"]
)
def test_direct_ranking_abstains_on_weak_or_duplicated_ids(fault):
    encoder = Encoder(True)
    ranking = CropRanking(encoder, OpenVocabulary(encoder, ["shoe", "mug"]))
    rows = [{"id": 1, "box": BOX}]
    ranking.annotate(frame(0), rows)
    assert rows[0]["name"] == "shoe"
    rows[0].update(
        memory_evidence={"score": 1}, validated=True, label_status="validated_instance"
    )
    if fault == "duplicate":
        rows.append({"id": 1, "box": [38, 38, 62, 62]})
    else:
        rows[0][fault] = True
    ranking.annotate(frame(1), rows)
    assert all(row["name"] is None and row["candidates"] == [] for row in rows)
    assert not {"memory_evidence", "validated", "label_status"} & rows[0].keys()
    assert not ranking.visible and not ranking.decisions
    assert encoder.calls == [50]


def test_group_embedding_reuse_invalidates_old_votes_and_binds_current_pixels():
    encoder = Encoder(True)
    encoder.cached = lambda crop: np.eye(4)[int(crop.mean() >= 135)]
    ranking = CropRanking(encoder, OpenVocabulary(encoder, ["shoe", "mug"]))
    rows = [{"id": 1, "box": BOX}]
    ranking.annotate(frame(0), rows, group=True)
    assert rows[0]["name"] == "shoe"
    ranking.annotate(frame(2), rows, group=True)
    assert rows[0]["name"] == "mug" and not encoder.calls
    ranking.clear()
    assert not ranking.anchors and not ranking.visible and not ranking.decisions


def test_stale_batch_abstains_on_first_confirmation():
    encoder = Encoder(True)
    ranking = CropRanking(encoder, OpenVocabulary(encoder, ["shoe", "mug"]))
    rows = [{"id": 1, "box": BOX}]
    with ThreadPoolExecutor(max_workers=1) as pool:
        ranking.annotate(
            frame(0), [], [SimpleNamespace(identity=1, box=BOX)], pool=pool
        )
        ranking.annotate(frame(2), rows, pool=pool)
        assert rows[0]["name"] is None and not ranking.decisions
        assert not ranking.visible and not ranking.anchors
        ranking.annotate(frame(2), rows, pool=pool)
    assert rows[0]["name"] == "mug" and encoder.calls == [50, 150]
