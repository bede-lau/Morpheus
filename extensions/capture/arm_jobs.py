"""One isolated CPU worker, with atomically published practice episodes."""

import asyncio
import secrets
import sys

from . import store as db
from .arm import plan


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
        if state["status"] == "training" and self.active != (key, state["job"]):
            state["status"] = "interrupted"
        return state

    def start(self, data):
        key = data["id"]
        folder = db.directory(key)
        db.check_revision(folder, data["revision"])
        if self.active:
            raise ValueError("An SO-101 run is active. Stop it or wait for completion.")
        config = plan(
            db.current(folder), data["target"], data.get("bowl"), data["instruction"], data["mass"]
        )
        job = secrets.token_hex(10)
        state = {"job": job, "config": config, "status": "training", "history": []}
        db.save(folder / "arm.json", state)
        self.active = (key, job)
        self.task = asyncio.create_task(self.monitor(folder))
        return state

    def stop(self, key, job):
        if self.active != (key, job):
            raise ValueError("This run has already ended.")
        (db.directory(key) / ("cancel-" + job)).touch()
        return {"stopping": True}

    async def monitor(self, folder):
        _key, job = self.active
        cancel = folder / ("cancel-" + job)
        process = None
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
            )
            _, errors = await asyncio.wait_for(process.communicate(), 300)
            if process.returncode:
                raise ValueError(
                    errors.decode(errors="replace").strip().splitlines()[-1][:300]
                    if errors
                    else "Worker stopped."
                )
        except (ValueError, OSError, TimeoutError) as exc:
            state = db.read(folder / "arm.json")
            state.update(status="failed", error=str(exc) or "Training timed out.")
            db.save(folder / "arm.json", state)
        finally:
            if process and process.returncode is None:
                process.kill()
                await process.wait()
            cancel.unlink(missing_ok=True)
            self.active = None

    async def close(self):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


def train_arm(folder):
    import torch

    from pipeline.training import so101_ppo as ppo

    from .arm import make_table

    torch.set_num_threads(1)
    file = folder / "arm.json"
    state = db.read(file)
    cfg = state["config"]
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

    try:
        check()
        table = make_table(cfg)
        actor, best, _, rows = ppo.train(report, check, table=table)
        check()
        db.check_revision(folder, cfg["revision"])
        ppo.rollout(table, actor, ppo.PROBES.start, capture=True)
        selected = {**table.result(), "frames": table.frames, "update": best}
        torch.save(
            {"actor": actor.state_dict(), "config": cfg, "selected": best, "job": state["job"]},
            folder / "so101.tmp",
        )
        (folder / "so101.tmp").replace(folder / "so101.pt")
        state.update(status="complete", episode=selected, selected=best, tests=rows)
    except InterruptedError:
        state["status"] = "cancelled"
    db.save(file, state)
