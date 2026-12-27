"""Grade exported SO-101 JSON on independent native tabletop starts."""
import argparse
import json
from pathlib import Path

import torch

from . import compute, so101_ppo as ppo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--start", type=int, default=900000)
    parser.add_argument("--trials", type=int, default=256)
    args = parser.parse_args()
    if args.start < 300000 or not 1 <= args.trials <= 10000:
        parser.error("Use a start seed >= 300000 and between 1 and 10000 trials.")
    torch.set_num_threads(1)
    data = json.loads(args.policy.read_text())
    sensor = data.get("sensor")
    if sensor not in ("state", "camera"):
        parser.error("Expected an SO-101 state or camera policy.")
    actor = ppo.network()
    actor.load_state_dict(compute.weights(data, sensor))
    rows = ppo.evaluate(compute.table_for(sensor), actor,
                        range(args.start, args.start+args.trials), lambda: None)
    print(json.dumps(dict(environment="tabletop", sensor=sensor, start=args.start,
                          trials=len(rows), lifted=sum(r["lifted"] for r in rows),
                          placed=sum(r["placed"] for r in rows),
                          meanErrorMm=1000*sum(r["error"] for r in rows)/len(rows),
                          missed=[r["seed"] for r in rows if not r["placed"]])))


if __name__ == "__main__":
    main()
