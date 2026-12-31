"""Replay strict inspection truth with camera frames, not model or private data."""

import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from survey_fixture import exposure

api = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/benchmark-preview-inventory.py")
)
env = api["run"].__globals__


def _capture(t, pose=None, donor=False):
    frame = exposure(t, pose, colour=115 if donor else 0)
    mask = frame["rgb"][..., 0] > 90
    y, x = np.nonzero(mask)
    boxes = [[int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)]] + [
        None
    ] * 319
    bounds = {0: [[-0.16, -0.14, 0.08], [0.16, 0.14, 0.08]]}
    return frame, boxes, bounds, np.where(mask, 0, -1)


def _render(draw, pieces, t, *, owner_maps, camera, sensor_k, robot_detail):
    assert robot_detail
    frame, boxes, bounds, pixels = _capture(
        t, camera if isinstance(camera, np.ndarray) else None, pieces == "donor"
    )
    owner_maps[t] = pixels
    return frame, boxes, bounds


def _run(monkeypatch, path):
    monkeypatch.setitem(
        env["bench"]["survey"]["sub"],
        "make_scene",
        lambda *_: ("before", "after", set()),
    )
    monkeypatch.setitem(env["control"], "fixtures", lambda *_: (None, "donor"))
    monkeypatch.setitem(env["scene"], "render", _render)
    return api["run"](None, [], np.eye(3), 9, path, follow_requests=True)


def test_restart_query_and_held_out_control_follow_identical_poses(
    monkeypatch, tmp_path
):
    views = []

    class Queries(api["PersistentPreview"]):
        def __call__(self, sequence, frame):
            report = super().__call__(sequence, frame)
            stamp = frame["stamp"]
            if stamp >= 7:
                donor = frame["rgb"][..., 1].max() > 200
                views.append((stamp, donor, frame["world_from_camera"].copy()))
                requested = frame["world_from_camera"].copy()
                requested[0, 3] += -0.002 if donor else 0.005
                report["inspection_pose"] = requested
            return report

    monkeypatch.setitem(env, "PersistentPreview", Queries)
    report = _run(monkeypatch, tmp_path)
    assert report["passed"]
    assert report["first_shifted"] == report["persistent"] == 1
    assert report["measured_retained"] == 1
    assert report["follow_ups"] == 3
    assert report["reuse_by_exposure"] == [0] * 4
    assert len(views) == 8
    for i, (left, right) in enumerate(zip(views[::2], views[1::2], strict=True)):
        assert left[:2] == (i + 7, False) and right[:2] == (i + 7, True)
        np.testing.assert_array_equal(left[2], right[2])
        assert left[2][0, 3] == pytest.approx(views[0][2][0, 3] + i * 0.005)
    restored = api["PersistentPreview"](
        tmp_path / "preview.sqlite", "room", history=True, revisit=True
    )
    snap = restored.inventory()
    assert snap["live"] is False and snap["stamp"] == 10
    (record,) = snap["records"]
    assert not record["current"] and record["last_seen"] == 10
    assert record["measurement"]["stamp"] == 6


def _report(tmp_path):
    writer = api["PersistentPreview"](tmp_path / "pair.sqlite", "room", history=True)
    report = writer(0, exposure())
    return report, writer.inventory()


@pytest.mark.parametrize(
    "fault",
    [
        "history",
        "stamp",
        "missing_digest",
        "invalid_digest",
        "position",
        "duplicate",
        "unexpected",
        "missing_key",
        "id_bool",
        "unknown",
        "stale_record",
    ],
)
def test_malformed_or_uncommitted_query_cannot_publish(tmp_path, fault):
    report, snapshot = _report(tmp_path)
    (entry,) = snapshot["records"]
    if fault == "history":
        snapshot["live"] = False
    elif fault == "stamp":
        snapshot["stamp"] = 1
    elif fault == "missing_digest":
        snapshot["reference_digest"] = None
    elif fault == "invalid_digest":
        snapshot["reference_digest"] = "unverified"
    elif fault == "position":
        entry["position"][0] += 0.001
    elif fault == "duplicate":
        snapshot["records"].append(deepcopy(entry))
    elif fault == "unexpected":
        snapshot["records"].append(dict(entry, preview_id=2))
    elif fault == "missing_key":
        snapshot["records"].clear()
    elif fault == "id_bool":
        entry["preview_id"] = True
    elif fault == "unknown":
        entry["preview_id"] = 4
    else:
        entry["last_seen"] = -1
    with pytest.raises(ValueError):
        api["published"](report, snapshot)


def _sequence(tmp_path):
    report, snapshot = _report(tmp_path)
    original = api["published"](report, snapshot)
    samples = [_capture(t) for t in range(8)]
    observations = [deepcopy(original) for _ in samples]
    return samples, observations, report, snapshot


@pytest.mark.parametrize("evidence", ["box", "ray", "both"])
def test_unassigned_competitor_still_vetoes_ambiguous_ownership(tmp_path, evidence):
    samples, observations, report, snapshot = _sequence(tmp_path)
    duplicate = dict(report["regions"][0], preview_id=None)
    if evidence == "box":
        duplicate["position"] = None
    if evidence == "ray":
        duplicate["box"] = [0, 0, 1, 1]
    report["regions"].append(duplicate)
    observations[-1] = api["published"](report, snapshot)
    result, _, verified = api["grade"](samples, observations, set())
    assert result["persistent"] == 0 and not verified[-1]


@pytest.mark.parametrize(
    "fault", ["changed", "background", "transfer", "unknown", "duplicate", "hidden"]
)
def test_wrong_claims_or_unscored_candidates_do_not_pass(tmp_path, fault):
    samples, observations, _, _ = _sequence(tmp_path)
    changed = set()
    row = observations[4]["detections"][0]
    if fault == "changed":
        changed.add(0)
    elif fault == "background":
        samples[4][-1].fill(-1)
    elif fault == "transfer":
        samples[4][-1].fill(1)
    elif fault == "unknown":
        row["id"] = row["preview_id"] = 19
    elif fault == "duplicate":
        observations[4]["detections"].append(deepcopy(row))
    else:
        samples[-1][0]["depth"].fill(0)
    results, bad, stamps = api["grade"](samples, observations, changed)
    if fault == "hidden":
        assert not results["persistent"] and not stamps[-1]
    else:
        assert (19 if fault == "unknown" else 1) in bad


@pytest.mark.parametrize(
    "fault", ["payload", "source", "negative", "future", "boolean", "wrong_bounds"]
)
def test_historical_measurement_requires_exact_source_claim(
    monkeypatch, tmp_path, fault
):
    class Fabricated(api["PersistentPreview"]):
        def inventory(self):
            state = super().inventory()
            if state["stamp"] == 7 and state["records"][0]["last_seen"] == 7:
                measurement = state["records"][0]["measurement"]
                if fault == "payload":
                    measurement["span_m"][0] += 0.05
                elif fault != "wrong_bounds":
                    measurement["stamp"] = {
                        "source": 5,
                        "negative": -1,
                        "future": 99,
                        "boolean": True,
                    }[fault]
            return state

    if fault == "wrong_bounds":
        original_render = _render

        def shifted_bounds(*args, **kwargs):
            image, boxes, bounds = original_render(*args, **kwargs)
            if (
                kwargs["camera"] is not None
                and isinstance(kwargs["camera"], np.ndarray)
                and kwargs["camera"][2, 3] < 0.98
            ):
                bounds[0][0][0] += 0.1
            return image, boxes, bounds

        monkeypatch.setitem(globals(), "_render", shifted_bounds)
    monkeypatch.setitem(env, "PersistentPreview", Fabricated)
    try:
        report = _run(monkeypatch, tmp_path)
    except ValueError:
        return
    assert not report["passed"] and report["measured_retained"] == 0


@pytest.mark.parametrize(
    "fault", ["source", "payload", "future", "negative", "boolean"]
)
def test_coherently_forged_history_still_requires_a_measured_exposure(
    monkeypatch, tmp_path, fault
):
    # Both the fresh camera report and the inventory, including the reopened
    # read-only snapshot, agree on the forgery. The earlier exposure does not.
    def change(measurement):
        if fault == "payload":
            measurement["span_m"][0] += 0.02
        else:
            measurement["stamp"] = {
                "source": 5,
                "future": 8,
                "negative": -1,
                "boolean": True,
            }[fault]

    class Forged(api["PersistentPreview"]):
        def __call__(self, seq, frame):
            report = super().__call__(seq, frame)
            if report["stamp"] == 7:
                for row in report["regions"]:
                    if row["preview_id"] is not None:
                        change(row["remembered_surface"])
            return report

        def inventory(self):
            snap = super().inventory()
            if snap["stamp"] == 7 and snap["records"][0]["last_seen"] == 7:
                change(snap["records"][0]["measurement"])
            return snap

    monkeypatch.setitem(env, "PersistentPreview", Forged)
    report = _run(monkeypatch, tmp_path)
    assert not report["passed"]
    assert report["wrong_or_unverified_ids"] == [1]
    assert not report["largest_axis_errors_mm"]


@pytest.mark.parametrize("fault", ["split_measurement", "identity_transfer"])
def test_identity_and_historical_surface_problems_both_block_replay(
    monkeypatch, tmp_path, fault
):
    class Split(api["PersistentPreview"]):
        def __call__(self, seq, frame):
            result = super().__call__(seq, frame)
            if frame["stamp"] == 6 and fault == "split_measurement":
                # Two rays with the same owner, only one full match. The
                # anonymous sliver cannot certify the span of the entire item.
                (region,) = result["regions"]
                fragment = dict(region, preview_id=None, box=[0, 0, 2, 3])
                result["regions"].append(fragment)
            return result

    original_render = _render

    def render(*args, **kwargs):
        image, boxes, bounds = original_render(*args, **kwargs)
        if fault == "identity_transfer" and args[2] == 3:
            kwargs["owner_maps"][3].fill(1)
        return image, boxes, bounds

    monkeypatch.setitem(globals(), "_render", render)
    monkeypatch.setitem(env, "PersistentPreview", Split)
    result = _run(monkeypatch, tmp_path)
    assert not result["passed"] and result["wrong_or_unverified_ids"] == [1]
    assert result["measured_retained"] == 0
    assert result["identity_error_ids"] == ([1] if fault == "identity_transfer" else [])
    assert result["unverified_measurement_ids"] == (
        [1] if fault == "split_measurement" else []
    )
