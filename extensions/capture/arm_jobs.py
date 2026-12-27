"""One isolated training worker, with atomically published practice episodes."""

import asyncio
import os
import secrets
import signal
import sys
from contextlib import suppress

from pipeline.training import compute
from . import store as db
from .arm import plan

CPU_TIMEOUT = 300


async def shutdown(process, output, cancel):
    """Let compute.stream unwind, then terminate the isolated process tree."""
    cancel.touch()
    for force in (False, True):
        if (await asyncio.wait({output}, timeout=8))[0]:
            return
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif process.returncode is None:
                process.kill()
    await output


class ArmJobs:
    def __init__(self):
        self.active = None
        self.task = None

    def status(self, key):
        folder = db.directory(key)
        if not (folder / "arm.json").is_file():
            return None
        state = db.read(folder / "arm.json")
        if state["config"]["revision"] != db.current(folder)["revision"]:
            return None
        # The child publishes its last frame before the subprocess has exited.
        # Hold the live controls until a new job can actually acquire the slot.
        if self.active == (key, state["job"]):
            state["status"] = "training"
        elif state["status"] == "training":
            state["status"] = "interrupted"
        return state

    def start(self, data):
        key = data["id"]
        folder = db.directory(key)
        db.check_revision(folder, data["revision"])
        if self.active:
            raise ValueError("An SO-101 run is active. Stop it or wait for completion.")
        setup = compute.options(data.get("setup"))
        initial = data.get("initial")
        if initial is not None:
            compute.weights(initial, setup["sensor"])
            initial = {k: initial[k] for k in ("format", "sensor", "weights")}
        config = plan(
            db.current(folder), data["target"], data.get("bowl"), data["instruction"], data["mass"]
        )
        job = secrets.token_hex(10)
        state = {"job": job, "config": config, "status": "training", "history": [],
                 "setup": setup, "imported": initial is not None}
        if initial is not None:
            db.save(folder / ("initial-" + job), initial)
        db.save(folder / "arm.json", state)
        self.active = (key, job)
        self.stopping = asyncio.Event()
        timeout = CPU_TIMEOUT if setup["device"] == "cpu" else compute.LIMIT + 150
        self.task = asyncio.create_task(self.monitor(folder, timeout))
        return state

    def stop(self, key, job):
        if self.active != (key, job):
            raise ValueError("This run has already ended.")
        (db.directory(key) / ("cancel-" + job)).touch()
        self.stopping.set()
        return {"stopping": True}

    async def monitor(self, folder, timeout):
        _key, job = self.active
        cancel = folder / ("cancel-" + job)
        stopped = asyncio.create_task(self.stopping.wait())
        output = None
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "extensions.capture.worker",
                "arm",
                str(folder),
                cwd=db.ROOT,
                stderr=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.DEVNULL,
                start_new_session=os.name == "posix",
            )
            output = asyncio.create_task(process.communicate())
            done, _ = await asyncio.wait({output, stopped}, timeout=timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if output not in done:
                await shutdown(process, output, cancel)
                # Publication may have completed between Stop and process exit.
                final = db.read(folder / "arm.json")
                if process.returncode == 0 and final.get("job") == job and final.get("status") == "complete":
                    return
                if not done:
                    raise TimeoutError("Training timed out.")
                raise InterruptedError("Training stopped.")
            _, errors = output.result()
            if process.returncode:
                raise ValueError(
                    errors.decode(errors="replace").strip().splitlines()[-1][:300]
                    if errors
                    else "Worker stopped."
                )
        except (ValueError, OSError, TimeoutError) as exc:
            state = db.read(folder / "arm.json")
            state.update(status="cancelled" if self.stopping.is_set() else "failed",
                         error=str(exc) or "Training timed out.")
            db.save(folder / "arm.json", state)
        finally:
            stopped.cancel()
            if output is not None and not output.done():
                await shutdown(process, output, cancel)
            (folder / ("initial-" + job)).unlink(missing_ok=True)
            cancel.unlink(missing_ok=True)
            self.active = None

    async def close(self):
        if self.active and self.task and not self.task.done():
            self.stop(*self.active)
            await asyncio.gather(self.task, return_exceptions=True)


def train_arm(folder):
    import torch

    from pipeline.training import so101_ppo as ppo

    torch.set_num_threads(1)
    file = folder / "arm.json"
    state = db.read(file)
    cfg = state["config"]
    setup = state["setup"]
    cancel = folder / ("cancel-" + state["job"])

    def check():
        if cancel.exists():
            raise InterruptedError

    def report(point, episode):
        check()
        db.check_revision(folder, cfg["revision"])
        state["history"].append(point)
        if not point["update"]:
            state["before"] = episode
        state["episode"] = episode
        db.save(file, state)

    def notify(event):
        check()
        state.update(event)
        db.save(file, state)

    try:
        check()
        initial = db.read(folder / ("initial-" + state["job"])) if state["imported"] else None
        actor, best, _, rows = compute.train(report, check, setup, desk=cfg, initial=initial,
                                             notify=notify)
        check()
        db.check_revision(folder, cfg["revision"])
        table = compute.table_for(setup["sensor"], desk=cfg)
        ppo.rollout(table, actor, ppo.PROBES.start, capture=True)
        selected = {**table.result(), "frames": table.frames, "update": best}
        check()
        db.check_revision(folder, cfg["revision"])
        db.save(folder / "so101.json", compute.policy(actor, setup["sensor"]))
        torch.save(
            {"actor": actor.state_dict(), "config": cfg, "selected": best, "job": state["job"],
             "sensor": setup["sensor"]},
            folder / "so101.tmp",
        )
        (folder / "so101.tmp").replace(folder / "so101.pt")
        state.update(status="complete", episode=selected, selected=best, tests=rows)
    except InterruptedError:
        state["status"] = "cancelled"
    db.save(file, state)
