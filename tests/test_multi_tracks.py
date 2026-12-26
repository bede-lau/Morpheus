from pipeline.training.multi_tracks import Tracks

DT = 0.06
POS_TOL = 0.1


def _by_id(result, track_id):
    for track in result:
        if track["id"] == track_id:
            return track
    return None


def _nearest(result, x, y):
    """The reported track closest to (x, y), or None if nothing is nearby."""
    best, best_d = None, None
    for track in result:
        d = abs(track["x"] - x) + abs(track["y"] - y)
        if best is None or d < best_d:
            best, best_d = track, d
    if best is not None and best_d > POS_TOL:
        return None
    return best


def _run(tracker, detections, frames):
    """Repeat the same detections for a number of frames; return the last output."""
    result = []
    for _ in range(frames):
        result = tracker.update([tuple(d) for d in detections])
    return result


def test_identity_survives_reordered_observations():
    tracker = Tracks()
    left = (-1.0, 0.0, 0.2, 0.5)
    right = (1.0, 0.0, 0.2, 0.5)

    result = _run(tracker, [left, right], frames=5)
    assert len(result) == 2
    left_id = _nearest(result, -1.0, 0.0)["id"]
    right_id = _nearest(result, 1.0, 0.0)["id"]
    assert left_id != right_id

    result = _run(tracker, [right, left], frames=5)
    assert len(result) == 2
    assert {_by_id(result, left_id)["x"], _by_id(result, right_id)["x"]} == {-1.0, 1.0}
    assert abs(_by_id(result, left_id)["x"] - (-1.0)) < POS_TOL
    assert abs(_by_id(result, right_id)["x"] - 1.0) < POS_TOL


def test_identity_survives_brief_occlusion_while_passing():
    tracker = Tracks()
    speed, start = 1.0, 0.8

    def east(frame):
        return (-start + speed * DT * frame, 0.0, 0.2, 0.5)

    def west(frame):
        return (start - speed * DT * frame, 0.5, 0.2, 0.5)

    result = []
    east_id = west_id = None
    for frame in range(22):
        detections = [west(frame)]
        if frame not in (5, 6, 7):  # eastbound track occluded for three frames
            detections.append(east(frame))
        result = tracker.update(detections)
        if frame == 4:
            east_id = _nearest(result, east(4)[0], 0.0)["id"]
            west_id = _nearest(result, west(4)[0], west(4)[1])["id"]
            assert east_id != west_id

    # Follow through the crossing so a left-to-right sort cannot pass.
    assert west(21)[0] < 0 < east(21)[0]
    assert len(result) == 2
    east_track = _by_id(result, east_id)
    west_track = _by_id(result, west_id)
    assert east_track is not None and west_track is not None
    assert abs(east_track["x"] - east(21)[0]) < POS_TOL
    assert abs(east_track["vx"] - speed) < 0.2
    assert abs(west_track["x"] - west(21)[0]) < POS_TOL
    assert abs(west_track["vx"] + speed) < 0.2
    assert east_track["missed"] == 0
    assert east_track["hits"] >= 8


def test_track_expires_after_12_misses_and_new_track_gets_new_id():
    tracker = Tracks()
    old = (0.0, 0.0, 0.2, 0.5)

    result = _run(tracker, [old], frames=5)
    old_id = _nearest(result, 0.0, 0.0)["id"]

    result = _run(tracker, [], frames=10)
    expired = _by_id(result, old_id)
    assert expired is not None
    assert expired["missed"] == 10

    result = _run(tracker, [], frames=2)
    assert _by_id(result, old_id) is None

    result = _run(tracker, [(3.0, 0.0, 0.2, 0.5)], frames=5)
    assert len(result) == 1
    new = _nearest(result, 3.0, 0.0)
    assert new is not None
    assert new["id"] != old_id
    assert new["missed"] == 0
    assert new["hits"] >= 1
