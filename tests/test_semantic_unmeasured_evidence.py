import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from pipeline.training import semantic_lift as lift
from pipeline.training.discovery_service import DiscoveryJobs


@pytest.mark.parametrize("association_unverified", [True, False])
def test_qualification_and_service_preserve_only_measured_evidence(
        association_unverified, monkeypatch, capsys, tmp_path):
    measurements = dict.fromkeys(lift.TARGET_MEASUREMENTS, 0.)
    measurements.update(lift_height_max=.24, lift_terminal_hold_s=.8,
                        lift_sustained_s=.8, bilateral_contact_s=.9, unsupported_s=.8,
                        finger_force={side: dict(min=8., mean=9.) for side in ("left", "right")},
                        distractor_contact=False)
    evidence = dict(measurements, association_unverified=association_unverified, door_angle_max_deg=0.)
    nominal = dict(success=True, frames=[], evidence=evidence, mode="frozen",
                   camera_backdrop=dict(status="registered_scan", registered_kitchen=True))
    monkeypatch.setattr(lift, "load_skill", lambda *_: None)
    monkeypatch.setattr(lift, "nominal_lift", lambda *a, **k: (dict(segments=[]), nominal, "frozen_replay"))
    revalidations = []

    def revalidate(*args, **kwargs):
        revalidations.append(True)
        return dict(passed=3, total=3, registered_kitchen_passed=3)

    monkeypatch.setattr(lift, "revalidate", revalidate)
    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/qualify-semantic-lift.py"))
    assert cli["main"](["--query", "apple"]) == int(association_unverified)
    case = json.loads(capsys.readouterr().out)["cases"][0]
    assert case["passed"] is case["success"] is (not association_unverified)
    job = DiscoveryJobs(tmp_path)
    ident = "a" * 24
    result = dict(id=ident, status="failed")
    job._semantic(dict(task="Pick up apple", seed=6, layout="tabletop", progress={}),
                  result, check=lambda: True, active_clock=lambda: 0., set_progress=lambda _: None)
    job._archive(result, {})
    saved = json.loads((tmp_path / (ident + ".json")).read_text())
    expected = dict.fromkeys(measurements) if association_unverified else measurements
    for payload in (case, saved):
        assert payload["evidence"]["association_unverified"] is association_unverified
        assert {k: payload["evidence"][k] for k in measurements} == expected
        assert payload["failure_code"] == ("unverified_target" if association_unverified else None)
    assert saved["status"] == ("failed" if association_unverified else "passed")
    assert len(revalidations) == (0 if association_unverified else 2)
    assert all(evidence[k] == value for k, value in measurements.items())


def test_explicitly_unknown_measurements_cannot_qualify():
    result = dict(success=True, evidence={"lift_height_max": None})
    assert not lift.qualification_evidence(result, seed=0)["success"]


def test_trial_rejects_unassociated_motion_before_the_hold_gate(monkeypatch):
    tracker = SimpleNamespace(selection=None, selected_views=())
    camera = SimpleNamespace(tracker=tracker, current=None, integrity_failed=False, depth_lost=False,
                             scan_failure=None, payload=lambda: {"perception": {"blind": False}})
    monkeypatch.setattr(lift, "CameraRun", lambda *args, **kwargs: camera)
    bench = SimpleNamespace(model=None, visuals=None, execute=lambda *args, **kwargs: dict(
        success=True, score=1., frames=[], lift_hold=.8,
        evidence={"association_unverified": True, "lift_height_max": 0.}))
    result, _, _ = lift._trial(bench, ["grip"], tracker=tracker, phase="reuse",
                               check=None, frame_hook=None, record=False,
                               recognition_sensor=None, initial_recognition=None)
    assert not result["success"]
    assert result["failure_code"] == "unverified_target"
    assert result["lift_hold"] is result["evidence"]["lift_height_max"] is None
