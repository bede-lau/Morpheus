"""One offline G1 Chore in the dedicated MuJoCo 4.1 interpreter."""

import asyncio
import json
import os
import signal
import sys
from pathlib import Path

from . import discovery_service, task_demo_room, task_service

ROOM = task_demo_room.NAME
TASK = task_demo_room.PROMPT


def describe():
    """Use the local planner and work cell, with no model inference or motion."""
    initial = task_service.new_run(
        TASK, seed=0, layout=None, props=None, prop_revision=None, station=None
    )
    initial.update(
        room=ROOM, task=TASK, status="refine", paused=False, robot="g1",
        layout="room", station="room", frames=[],
    )
    return discovery_service.public_room(ROOM), task_service.preview(TASK), initial


async def run(work, parent):
    # Hard ceiling for an orphan even if a native simulator call stalls.
    signal.alarm(500)
    jobs = discovery_service.DiscoveryJobs(work)
    started = jobs.launch(ROOM, TASK, controller="steps", robot="g1")
    ident = started["id"]
    previous = None
    while True:
        if os.getppid() != parent:
            # No supervisor remains to publish the result or enforce the deadline.
            os._exit(1)
        if jobs.active:
            jobs.pause(ident, (work.parent / "pause").exists())
            await asyncio.wait([jobs.task], timeout=0.25)
        done = not jobs.active
        if done:
            await jobs.task
        snapshot = jobs.read(ident)
        # Only the supervisor may promote a completed run or its saved skill.
        if (done or snapshot["status"] == "refine") and snapshot != previous:
            temp = work / "progress.tmp"
            # Bind this checkpoint to the public job even if the supervisor exits first.
            public = dict(snapshot, id=work.parent.name)
            temp.write_text(json.dumps(public, allow_nan=False, separators=(",", ":")))
            temp.replace(work / "progress.json")
            previous = snapshot
        if done:
            return


if __name__ == "__main__":
    if sys.argv[1:] == ["describe"]:
        print(json.dumps(describe(), allow_nan=False))
    else:
        asyncio.run(run(Path(sys.argv[1]), int(sys.argv[2])))
