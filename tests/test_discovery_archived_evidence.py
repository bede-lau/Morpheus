import json
from copy import deepcopy

import pytest

from pipeline.training.discovery_service import DiscoveryJobs
from pipeline.training.semantic_lift import TARGET_MEASUREMENTS


IDENT = "a" * 24
PLACEHOLDERS = dict.fromkeys(TARGET_MEASUREMENTS, 0.)
PLACEHOLDERS.update(distractor_contact=False,
                    finger_force={side: dict(min=0., mean=0.) for side in ("left", "right")})


@pytest.mark.parametrize("marker", ["flag", "failure_code"])
def test_archived_unverified_evidence_is_normalized_without_rewriting(tmp_path, marker):
    record = dict(id=IDENT, kind="semantic-lift", status="failed", lift_hold=0.,
                  evidence=dict(PLACEHOLDERS, request_verified=True))
    if marker=="flag":
        record["evidence"]["association_unverified"] = True
    else:
        record["failure_code"] = "unverified_target"
    path = tmp_path / (IDENT + ".json")
    path.write_text(json.dumps(record, indent=2))
    original = path.read_bytes()

    response = DiscoveryJobs(tmp_path).read(IDENT)

    assert response == dict(record, lift_hold=None, evidence=dict(
        dict.fromkeys(TARGET_MEASUREMENTS), association_unverified=True, request_verified=True))
    assert path.read_bytes() == original


@pytest.mark.parametrize("archived", [True, False])
def test_read_normalizes_held_failures_but_keeps_measured_cases(tmp_path, archived):
    code_only = dict(pose_seed=907, success=False, failure_code="unverified_target")
    flag_only = dict(pose_seed=908, success=False, evidence=dict(
        PLACEHOLDERS, association_unverified=True))
    measured_failure = dict(pose_seed=909, success=False, failure_code="grasp_miss",
                            evidence=dict(PLACEHOLDERS, association_unverified=False))
    verified_success = dict(pose_seed=910, success=True, failure_code=None,
                            evidence=dict(PLACEHOLDERS, lift_height_max=.24,
                                          lift_terminal_hold_s=.8))
    held = dict(passed=1, total=4, cases=[code_only, flag_only, measured_failure, verified_success])
    record = dict(id=IDENT, kind="semantic-lift", status="failed", failure_code="held_starts_failed",
                  evidence=verified_success["evidence"], revalidation=held)
    jobs = DiscoveryJobs(tmp_path)
    path = tmp_path / (IDENT + ".json")
    original = deepcopy(record)
    if archived:
        path.write_text(json.dumps(record, indent=2))
        raw = path.read_bytes()
    else:
        jobs.current = record

    response = jobs.read(IDENT)

    unknown = dict(dict.fromkeys(TARGET_MEASUREMENTS), association_unverified=True)
    assert response == dict(
        record, revalidation=dict(held, cases=[dict(code_only, evidence=unknown),
                                               dict(flag_only, evidence=unknown),
                                               measured_failure, verified_success]))
    assert record == original
    if archived:
        assert path.read_bytes() == raw


@pytest.mark.parametrize("status,code,height", [("failed", "grasp_miss", 0.), ("passed", None, .24)])
def test_archived_measured_snapshot_is_unchanged(tmp_path, status, code, height):
    record = dict(id=IDENT, kind="semantic-lift", status=status, failure_code=code,
                  evidence=dict(PLACEHOLDERS, lift_height_max=height))
    path = tmp_path / (IDENT + ".json")
    path.write_text(json.dumps(record))
    assert DiscoveryJobs(tmp_path).read(IDENT) == record
