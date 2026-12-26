"""Replay qualified scan policies on deterministic unseen starts. Run from the repo root."""
import argparse
import json
import re
import sys
from pathlib import Path

import mujoco
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.environment import Environment
from pipeline.training.learning import network, Program
from pipeline.training.physics import World
from pipeline.training.preflight import preflight
from pipeline.training.server import RUNS, verified
from pipeline.training.trial import evaluate


class OffsetWorld(World):
    """Perturb initial placement before control, preserving goals and geometry."""
    offset=(0.,0.)

    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self.d.qpos[:2]+=self.offset
        mujoco.mj_forward(self.m,self.d)


def verify_run(ident, count, offset):
    if not re.fullmatch(r"[a-f0-9]{24}",ident):
        raise ValueError("Expected a local run ID.")
    folder=RUNS/ident
    report=json.loads((folder/"report.json").read_text())
    room=Environment(report["robot"],json.loads((folder/"environment.json").read_text()))
    if room.kind!="scan" or room.revision!=report["contract"]["mapRevision"] or not report["qualified"]:
        raise ValueError("Expected a qualified scan policy and its matching map.")
    checkpoint=report["attempts"][-1]["checkpoint"]
    if not re.fullmatch(r"policy-[12]\.pt",checkpoint):
        raise ValueError("Unexpected policy file.")
    data=torch.load(folder/checkpoint,weights_only=True,map_location="cpu")
    if data["contract"]!=report["contract"]:
        raise ValueError("Run and policy contracts disagree.")
    program=Program(**data["program"])
    actor=network(program.width,2)
    actor.load_state_dict(data["state"])
    actor.eval()
    world=OffsetWorld(room.robot,"route",program.friction,room=room)
    steps=report["contract"]["steps"]
    preflight(world,program,steps)
    rows=[]
    for k in range(count):
        for j,condition in enumerate(("clean","physical","text","combined")):
            # Separate from random qualification starts (<4,010,000) and live starts (<6,000,000).
            seed=8100000+5*k+j
            if offset:
                world.offset=(.02*(-1)**(j+k),.02*(-1)**(j//2+k))
            result=evaluate(world,actor,program,steps,seed,condition)
            result["startOffset"]=world.offset
            result["verified"]=verified(result,steps,condition,room)
            rows.append(result)
    out=RUNS/"browser"/"scans"
    out.mkdir(exist_ok=True,parents=True)
    suffix="-offset.json" if offset else "-heldout.json"
    (out/(ident+suffix)).write_text(json.dumps(rows,allow_nan=False,indent=2))
    print(ident,room.robot,room.name,sum(r["verified"] for r in rows),"/",len(rows),
          "passed, worst terminal error",max(r["error"] for r in rows),flush=True)
    return all(r["verified"] for r in rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ids",nargs="+")
    parser.add_argument("--rounds",type=int,choices=range(1,11),default=2)
    parser.add_argument("--offset",action="store_true",help="Shift both starting coordinates by ±2 cm.")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if not all([verify_run(i,args.rounds,args.offset) for i in args.ids]):
        raise SystemExit(1)
