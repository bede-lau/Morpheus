"""Offline regression sweep against a saved Morpheus policy, without OpenAI calls."""
import argparse
import json
from pathlib import Path

import torch

from .learning import Program, network
from .physics import World
from .kitchen import Kitchen
from .trial import Trial


def sweep(path, count, seed):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    program = Program(**checkpoint["program"])
    contract = checkpoint["contract"]
    robot = contract["robot"]
    actor = network(program.width, 1 if robot == "stretch" else 2)
    actor.load_state_dict(checkpoint["state"])
    actor.eval()
    room = Kitchen(robot) if contract.get("room")=="kitchen" else None
    world = World(robot, contract["object"], program.friction, room=room)
    for i in range(count):
        trial = Trial(world, actor, program, contract.get("steps",contract["task"]), seed+i)
        tick = 0
        while trial.status == "running":
            if tick == 60 + (i % 10)*5:
                trial.change("nudge", 1 if i % 2 else -1)
            if tick == 85:
                trial.change("slower")
            if tick == 108:
                trial.change("normal" if room and not room.arm else "farther")
            trial.tick()
            tick += 1
        yield dict(run=path.parent.name, robot=robot, seed=seed+i, **trial.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=81010)
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("--count must be between 1 and 100")
    torch.set_num_threads(1)
    rows = [row for path in args.checkpoints for row in sweep(path, args.count, args.seed)]
    print(json.dumps(rows, indent=2))
    raise SystemExit(int(any(row["status"] != "passed" or len(row["interventions"]) != 3 for row in rows)))
