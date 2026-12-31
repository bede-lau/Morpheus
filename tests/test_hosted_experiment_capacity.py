"""Publication failures must not spend a hosted campaign's retention slot."""

from types import SimpleNamespace

import pytest
import test_hosted_experiment_lifecycle as lifecycle

from pipeline import experiments
from pipeline import hosted_experiments as hosted

request_api = lifecycle.request_api
KEY = "5" * 32


def fill_campaigns(root, scope):
    # Use the real limits. At the global cap the oldest report belongs to
    # another visitor, so a failed launch must not destroy their receipt.
    count = hosted.MAX_PER_OWNER if scope == "owner" else hosted.MAX_CAMPAIGNS
    jobs = []
    for index in range(1, count + 1):
        visitor = lifecycle.OWNER if scope == "owner" else f"{index:064x}"
        jobs.append(lifecycle._stored(root, visitor, index))
    experiments.write(jobs[0] / (".request-" + "1" * 32), "old-request")
    return jobs


@pytest.mark.parametrize("scope", ["owner", "global"])
@pytest.mark.parametrize("filename", ["config.json", ".request-" + KEY, "state.json"])
def test_failed_publication_keeps_reports_and_releases_slot(
    request_api, tmp_path, monkeypatch, scope, filename
):
    jobs = fill_campaigns(tmp_path, scope)
    base = tmp_path / "experiments"
    previous = {p: p.read_bytes() for p in jobs[0].iterdir()}
    monkeypatch.setattr(
        hosted.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30)
    )
    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    body = dict(lifecycle._config(), clientRequestId=KEY)
    write = experiments.write

    def fail(path, *args, **kwargs):
        if path.name == filename:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.with_suffix(".tmp").write_bytes(b"partial")
            raise OSError("injected publication failure")
        return write(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(experiments, "write", fail)
        request_api(body=body, status=503)

    assert set(base.glob("*/*")) == set(jobs)
    assert {p: p.read_bytes() for p in jobs[0].iterdir()} == previous
    assert (
        request_api("/requests/" + "1" * 32, owner=jobs[0].parent.name)["id"]
        == jobs[0].name
    )
    request_api("/requests/" + KEY, status=404)

    reply = request_api(body=body)
    lifecycle._wait_for_worker()
    assert request_api("/requests/" + KEY) == {"id": reply["id"], "status": "completed"}
    assert set(base.glob("*/*")) == {*jobs[1:], base / lifecycle.OWNER / reply["id"]}


def test_low_space_still_reclaims_storage_before_config_write(
    request_api, tmp_path, monkeypatch
):
    oldest = lifecycle._stored(tmp_path, lifecycle.OTHER, 1)
    keep = lifecycle._stored(tmp_path, lifecycle.OWNER, 2)
    required = hosted.MAX_BYTES + hosted.RESERVE_BYTES
    monkeypatch.setattr(
        hosted.shutil,
        "disk_usage",
        lambda _: SimpleNamespace(free=required - int(oldest.exists())),
    )
    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    write = experiments.write

    def observe(path, *args, **kwargs):
        if path.name == "config.json":
            assert not oldest.exists() and keep.exists()
        return write(path, *args, **kwargs)

    monkeypatch.setattr(experiments, "write", observe)
    reply = request_api(body=lifecycle._config())
    lifecycle._wait_for_worker()
    assert request_api("/" + reply["id"])["status"] == "completed" and keep.exists()


def test_cleanup_failure_does_not_overfill_cap_or_launch_trials(
    request_api, tmp_path, monkeypatch
):
    jobs = fill_campaigns(tmp_path, "owner")
    monkeypatch.setattr(
        hosted.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**30)
    )
    calls = []

    def evaluate(*args):
        calls.append(args)
        return lifecycle._trial(*args)

    def refuse(job):
        assert job == jobs[0]
        # A lookup racing publication must never return a receipt for a
        # campaign that may still be rolled back.
        request_api("/requests/" + KEY, status=404)
        raise OSError("cannot delete old report")

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    body = dict(lifecycle._config(), clientRequestId=KEY)
    with monkeypatch.context() as failure:
        failure.setattr(hosted.HostedStore, "_evict", staticmethod(refuse))
        request_api(body=body, status=503)
    lifecycle._wait_for_worker()
    assert not calls and set((tmp_path / "experiments").glob("*/*")) == set(jobs)
    request_api("/requests/" + KEY, status=404)
    job = request_api(body=body)
    lifecycle._wait_for_worker()
    assert request_api("/" + job["id"])["status"] == "completed"
    assert len(calls) == 2
