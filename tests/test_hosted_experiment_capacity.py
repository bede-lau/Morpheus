"""Publication failures must not spend a hosted campaign's retention slot."""

import multiprocessing
import os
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


def _interrupt_publication(root, phase):
    from pathlib import Path

    with pytest.MonkeyPatch.context() as patch:
        submit = lifecycle._client(root, patch)
        replace = Path.replace

        def stop(path, target):
            if target.name == phase:
                os._exit(33)
            result = replace(path, target)
            if phase == "published" and target.name == "state.json":
                os._exit(33)
            return result

        patch.setattr(Path, "replace", stop)

        unlink = os.unlink

        def interrupt_cleanup(path, *args, **kwargs):
            result = unlink(path, *args, **kwargs)
            if Path(path).name == ".hosted":
                os._exit(33)
            return result

        if phase in ("count", "expiry", "space"):
            patch.setattr(os, "unlink", interrupt_cleanup)
        if phase == "space":
            patch.setattr(
                hosted.shutil,
                "disk_usage",
                lambda _: SimpleNamespace(
                    free=hosted.MAX_BYTES + hosted.RESERVE_BYTES - 1
                ),
            )
        submit(body=dict(lifecycle._config(), clientRequestId=KEY))


def _crash(tmp_path, phase):
    process = multiprocessing.get_context("spawn").Process(
        target=_interrupt_publication, args=(tmp_path, phase)
    )
    process.start()
    process.join(timeout=10)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)
    assert process.exitcode == 33


@pytest.mark.parametrize("scope", ["owner", "global"])
@pytest.mark.parametrize("phase", ["config.json", "state.json", "published"])
def test_death_at_publication_boundary_preserves_capacity(
    request_api, tmp_path, monkeypatch, scope, phase
):
    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    # Leave one slot for the launch. The unrelated directory below also
    # counts toward the global cap, despite not being managed by this adapter.
    count = hosted.MAX_PER_OWNER - 1 if scope == "owner" else hosted.MAX_CAMPAIGNS - 2
    old = []
    for index in range(1, count + 1):
        visitor = lifecycle.OWNER if scope == "owner" else f"{index:064x}"
        old.append(lifecycle._stored(tmp_path, visitor, index, "cancelled"))
    unrelated = tmp_path / "experiments" / lifecycle.OTHER / ("9" * 32) / "config.tmp"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_bytes(b"unmanaged")
    _crash(tmp_path, phase)
    body = dict(lifecycle._config(), clientRequestId=KEY)
    if phase == "published":
        receipt = request_api("/requests/" + KEY)
        assert receipt["status"] == "interrupted"
        request_api(body=lifecycle._config(), status=503)
        assert request_api(body=body) == receipt
        request_api("/" + receipt["id"] + "/resume", body={})
    else:
        request_api("/requests/" + KEY, status=404)
        receipt = request_api(body=body)
    lifecycle._wait_for_worker()
    assert request_api("/requests/" + KEY) == {
        "id": receipt["id"],
        "status": "completed",
    }
    base = tmp_path / "experiments"
    assert set(base.glob("*/*")) == {
        *old,
        unrelated.parent,
        base / lifecycle.OWNER / receipt["id"],
    }
    assert not (base / ".publishing").exists()
    assert unrelated.read_bytes() == b"unmanaged"


@pytest.mark.parametrize(
    "record", ["scenario-0000.json", "trial-0000-cup-stretch.json"]
)
def test_publication_marker_cannot_discard_saved_work(
    request_api, tmp_path, monkeypatch, record
):
    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    base = tmp_path / "experiments"
    job = base / lifecycle.OTHER / ("1" * 32)
    job.mkdir(parents=True)
    (job / ".hosted").touch()
    (job / record).write_bytes(b"saved work")
    (base / ".publishing").write_text(f"{job.parent.name}/{job.name}")
    request_api(body=lifecycle._config())
    lifecycle._wait_for_worker()
    assert (job / record).read_bytes() == b"saved work"


@pytest.mark.parametrize("full", [False, True])
def test_after_publication_death_reclaim_owner_excess_before_global_reports(
    request_api, tmp_path, monkeypatch, full
):
    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    base = tmp_path / "experiments"
    # A crash after state publication can leave the original report beside
    # its intended replacement. Two unrelated reports are older than both.
    owned = [
        lifecycle._stored(
            tmp_path, lifecycle.OWNER, 100 + i, "cancelled" if i else "completed"
        )
        for i in range(hosted.MAX_PER_OWNER)
    ]
    count = hosted.MAX_CAMPAIGNS - len(owned) if full else 2
    others = [
        lifecycle._stored(
            tmp_path, f"{i:064x}", i, "completed" if i <= 2 else "cancelled"
        )
        for i in range(1, count + 1)
    ]
    _crash(tmp_path, "published")
    receipt = request_api("/requests/" + KEY)
    assert receipt["status"] == "interrupted"

    def no_space(*args, **kwargs):
        raise OSError("Interrupted replacement")

    with monkeypatch.context() as failure:
        failure.setattr(experiments, "write", no_space)
        request_api(body=lifecycle._config(), owner=lifecycle.OTHER, status=503)
    assert all(job.exists() for job in owned + others)
    request_api(body=lifecycle._config(), owner=lifecycle.OTHER)
    lifecycle._wait_for_worker()
    assert request_api("/requests/" + KEY) == receipt
    assert not owned[0].exists() and all(job.exists() for job in owned[1:])
    assert others[0].exists() is not full
    assert all(job.exists() for job in others[1:])
    assert len(list((base / lifecycle.OWNER).iterdir())) == hosted.MAX_PER_OWNER
    assert len(list(base.glob("*/*"))) == min(
        hosted.MAX_CAMPAIGNS, len(owned) + count + 1
    )


def test_failed_excess_cleanup_preserves_at_cap_requester(
    request_api, tmp_path, monkeypatch
):
    from pathlib import Path

    jobs = fill_campaigns(tmp_path, "owner")
    excess = [
        lifecycle._stored(tmp_path, lifecycle.OTHER, 100 + i)
        for i in range(hosted.MAX_PER_OWNER + 1)
    ]
    rename = Path.rename

    def fail_recovery(path, dest):
        if path in excess:
            raise PermissionError("Recovery blocked")
        return rename(path, dest)

    monkeypatch.setattr(Path, "rename", fail_recovery)
    request_api(body=lifecycle._config(), status=503)
    lifecycle._wait_for_worker()
    assert set((tmp_path / "experiments").glob("*/*")) == set(jobs + excess)
    assert request_api("/requests/" + "1" * 32)["id"] == jobs[0].name


@pytest.mark.parametrize("mode", ["count", "expiry", "space"])
def test_process_death_while_deleting_cannot_strand_a_slot(
    request_api, tmp_path, monkeypatch, mode
):
    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    jobs = [
        lifecycle._stored(
            tmp_path, lifecycle.OWNER, index, "cancelled" if index else "completed"
        )
        for index in range(hosted.MAX_PER_OWNER)
    ]
    if mode == "expiry":
        os.utime(jobs[0], (1, 1))
    _crash(tmp_path, mode)
    if mode == "count":
        # Count-only eviction waits for the replacement's initial state.
        receipt = request_api("/requests/" + KEY)
        assert receipt["status"] == "interrupted"
        request_api("/" + receipt["id"] + "/resume", body={})
        lifecycle._wait_for_worker()
        assert request_api("/requests/" + KEY)["status"] == "completed"
    else:
        request_api("/requests/" + KEY, status=404)
    reply = request_api(body=lifecycle._config())
    lifecycle._wait_for_worker()
    assert request_api("/" + reply["id"])["status"] == "completed"
    assert set(jobs[0].parent.iterdir()) == {*jobs[1:], jobs[0].parent / reply["id"]}
    assert not list((tmp_path / "experiments").glob(".retiring-*"))


@pytest.mark.parametrize("phase", ["rename", "purge"])
def test_retirement_failure_observes_the_publication_boundary(
    request_api, tmp_path, monkeypatch, phase
):
    from pathlib import Path

    monkeypatch.setattr(experiments, "evaluate", lifecycle._trial)
    jobs = fill_campaigns(tmp_path, "owner")
    base = tmp_path / "experiments"
    prior = "/requests/" + "1" * 32
    retired = base / f".retiring-{lifecycle.OWNER}-{jobs[0].name}"
    body = dict(lifecycle._config(), clientRequestId=KEY)
    rename = Path.rename
    remove = hosted.shutil.rmtree

    def refuse_rename(path, dest):
        if path == jobs[0]:
            raise PermissionError("Not retired")
        return rename(path, dest)

    def refuse_purge(path, *args, **kwargs):
        if Path(path) == retired:
            raise PermissionError("Retry cleanup later")
        return remove(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        if phase == "rename":
            failure.setattr(Path, "rename", refuse_rename)
            request_api(body=body, status=503)
            lifecycle._wait_for_worker()
            assert request_api(prior)["id"] == jobs[0].name
            request_api("/requests/" + KEY, status=404)
            assert not retired.exists() and all(job.exists() for job in jobs)
        else:
            failure.setattr(hosted.shutil, "rmtree", refuse_purge)
            reply = request_api(body=body)
            lifecycle._wait_for_worker()
            assert retired.is_dir() and not jobs[0].exists()
            request_api(prior, status=404)
            assert request_api("/requests/" + KEY)["id"] == reply["id"]
            # A persistent fault must not displace another report on each
            # retry, or prevent an unrelated launch with room to spare.
            request_api(body=lifecycle._config(), status=503)
            request_api(body=lifecycle._config(), owner=lifecycle.OTHER)
            lifecycle._wait_for_worker()
            assert list(base.glob(".retiring-*")) == [retired]
    if phase == "rename":
        request_api(body=body)
    else:
        request_api(body=lifecycle._config(), owner=lifecycle.OTHER)
    lifecycle._wait_for_worker()
    assert request_api("/requests/" + KEY)["status"] == "completed"
    assert not retired.exists() and all(job.exists() for job in jobs[1:])
