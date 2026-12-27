#!/usr/bin/env python3
"""STAND-IN, NOT A LEARNED IMPROVEMENT: walk one promotion through the whole gate in the simulator, to show that the path works.

The incumbent here is made bad on purpose: its scorer is turned round, so it likes the grasps that slip. The candidate is the ordinary
first policy. So the "gain" is only the damage undone. The registry, split and small rule are its own, on development seeds, and nothing
here can become an official version. The safety limit is the official one: zero unsafe moves by the candidate, in both stages.
Its recorded run of 27 December used the kitchen physics from before rolling friction (8c51ddc).
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training import promotion as P, promotion_run as R  # noqa: E402

LABEL = "STAND-IN, not a learned improvement"
PLACES = dict(track="given",repeats=16,layouts=["tabletop","pantry"],stations=["kitchen","workshop"])
SIDES = ("right","left","forward","back")
# The targets were picked because the turned-round scorer is known to fail on them. An improvement could not be claimed from this.
SPLIT = dict(
    id="passing-stand-in-1",training=dict(first=65_500_000,last=65_999_999),development=dict(first=65_000_000,last=65_199_999,families=["sponge"]),
    rounds=[dict(evaluation=65_390_000,confirmation=65_395_000)],
    cases=[dict(PLACES,role="target",scenes=[["cup","sponge","lemon"],["tape roll","bottle","sponge"]]),
           dict(PLACES,role="earlier",scenes=[["bottle","sponge","lemon"],["water bottle","sponge","bottle"],["sponge","bottle","lemon"]]),
           dict(PLACES,role="earlier",moves=[SIDES[(i+j)%4] for i in range(4) for j in range(4)],scenes=[["water bottle","sponge","bottle"]])])
RULE = P.Rule(least_target=32,least_earlier=64)


def main():
    from pipeline.training import grasp_model
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(".morpheus/training/promotion/passing-stand-in"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--limit",type=int)
    parser.add_argument("--check",action="store_true",help="Only read the registry, as a fresh process would after a restart")
    args = parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    r = P.Registry(args.root,split=SPLIT,revisions=R.revisions(),robot="g1",rig="g1-supported-hand",numbers=R.numbers,rule=RULE)
    state = lambda: r.status()["candidates"]["stand-in"]["state"]
    if not args.check:
        if not r.status()["versions"]:
            r.install(R.backwards(grasp_model.path(),args.root/"worsened.pt"))
        if "stand-in" not in r.status()["candidates"]:
            r.propose("stand-in",round=1,target="target",why=LABEL,training=dict(start=None,first_seed=65_500_000,scenes=1,mined=0,epochs=1,seconds=1))
        if state()=="proposed":
            file = args.root/"stand-in.pt"
            torch.save(dict(torch.load(grasp_model.path(),weights_only=True),note=LABEL),file)
            r.trained("stand-in",file,dict(seconds=0.,examples=0))
        for stage,states in (("evaluation",("trained","evaluation")),("confirmation",("passed","confirmation"))):
            if state() in states:
                R.run_stage(r,"stand-in",stage,workers=args.workers,limit=args.limit)
        if state()=="confirmed":
            r.promote("stand-in")
        return subprocess.call([sys.executable,__file__,"--root",str(args.root),"--check"])
    print(json.dumps(dict(label=LABEL,state=state(),versions=r.status()["versions"],active=r.active(),
                          weights_intact=P.file_digest(r.weights())==r.active()["weights"],audit=r.audit(),
                          verdicts=[e["verdict"] for e in r.entries() if e["event"]=="judged"]),indent=1,default=str))
    return 0


if __name__=="__main__":
    sys.exit(main())
