from threading import Event

import numpy as np
import pytest

from pipeline.training.room_mapper import RoomMapper
from pipeline.training.tiled_proposals import tiled


def test_clipped_objects_do_not_starve_zoom():
    image = np.random.default_rng(22).integers(0, 256, (160, 160, 3), np.uint8)
    rows = [{"box": (0, y, 10, y + 10)} for y in range(0, 100, 15)]
    rows.append({"box": (70, 40, 90, 60)})
    with RoomMapper(":memory:", "sample", proposer=lambda _: rows) as worker:
        requests = worker.submit(image, stamp=1).result()["requests"]
        assert len(requests) == 4
        assert requests[0]["action"] == "closer_view"
        assert requests[1]["action"] == "change_view"


def test_tiles_map_and_deduplicate():
    im = np.zeros((200, 200, 3), np.uint8)
    im[96:104, 96:104] = 200

    def proposer(tile):
        y, x = np.where(tile[..., 0] == 200)
        return [{"box": (x.min(), y.min(), x.max() + 1, y.max() + 1), "score": 0.9}]

    assert tiled(proposer)(im) == [{"box": (96, 96, 104, 104), "score": 0.9}]
    assert tiled(lambda _: [])(im) == []


def test_no_queue_or_borrowed_frame(tmp_path):
    gate = Event()
    arrived = Event()

    def proposer(image):
        arrived.set()
        assert gate.wait(3)
        assert image.max() == 200
        return [{"box": (1, 2, 25, 30)}]

    rgb = np.full((40, 40, 3), 200, np.uint8)
    with RoomMapper(tmp_path / "m", "sample", proposer=proposer) as worker:
        job = worker.submit(rgb, stamp=1)
        assert arrived.wait(3)
        rgb[:] = 0
        assert worker.submit(rgb, stamp=2) is None
        gate.set()
        assert job.result()["requests"][0]["action"] == "closer_view"
    with pytest.raises(RuntimeError):
        worker.submit(rgb, stamp=3)


def test_320_named_candidates_never_promoted_to_trusted_records():
    class Bank:
        labels = ("block", "glass")

        def encoder(self, crops):
            assert len(crops) <= 24
            return [np.array([crop.mean()]) for crop in crops]

        def assess(self, vector):
            return {"name": "block", "similarity": 0.2, "margin": 0.1}

    image = np.random.default_rng(40).integers(0, 250, (320, 400, 3), dtype=np.uint8)

    def props(_):
        return [
            {"box": (x + 1, y + 1, x + 19, y + 19)}
            for x in range(0, 400, 20)
            for y in range(0, 320, 20)
        ]

    with RoomMapper(":memory:", "r", proposer=props, vocabulary=Bank()) as worker:
        for i in range(3):
            result = worker.submit(image + (i // 2), stamp=i).result()
            assert len(result["objects"]) == 320
            assert all(r["name"] is None for r in result["objects"])
            assert sum("suggested_name" in r for r in result["detections"]) == (
                320 if i == 2 else 0
            )
