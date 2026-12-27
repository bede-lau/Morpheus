#!/usr/bin/env python3
"""Show in the simulator that the gate turns down an unsafe and a regressing candidate, and that the incumbent survives.

Both candidates are bad on purpose and labelled so. ``unsafe`` picks the grasps whose path meets a neighbour. ``worse`` has its
scorer turned round, so it likes the grasps that slip. The scenes are development seeds with their own small split and rule.
That rule has too few starts to promote anything under the official one, so nothing here can become a version.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training import promotion as P, promotion_run as R  # noqa: E402

SPLIT = dict(
    id="rejections-1",training=dict(first=65_500_000,last=65_999_999),development=dict(first=65_000_000,last=65_199_999,families=["cup","sponge"]),
    rounds=[dict(evaluation=65_300_000,confirmation=65_310_000),dict(evaluation=65_320_000,confirmation=65_330_000)],
    cases=[dict(role="crowded",track="given",repeats=8,layouts=["huddle"],stations=["kitchen","workshop"],
                scenes=[["fish","cup","sponge"],["apple","sponge","cup"],["lemon","cup","sponge"],["water bottle","sponge","cup"]]),
           dict(role="earlier",track="given",repeats=8,layouts=["tabletop","pantry"],stations=["kitchen","workshop"],
                scenes=[["bottle","cup","sponge"],["tape roll","sponge","cup"],["avocado","cup","sponge"],["cup","sponge","bottle"]])])
RULE = P.Rule(least_target=32,least_earlier=32)
PLAN = dict(unsafe=(1,"aims-at-neighbours","DELIBERATELY BAD: aims at neighbours"),worse=(2,None,"DELIBERATELY BAD: prefers the grasps that slip"))


def registry(root):
    # The unsafe candidate is the incumbent with a sabotaged clearance check, so its weights are a labelled copy. Only here a copy may compete.
    return P.Registry(root,split=SPLIT,revisions=R.revisions(),robot="g1",rig="g1-supported-hand",numbers=P.file_digest,rule=RULE)


def labelled(source, target):
    import torch
    torch.save(dict(torch.load(source,weights_only=True),note="deliberately bad"),target)
    return target


def main():
    from pipeline.training import grasp_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(".morpheus/training/promotion/rejections"))
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--only",nargs="*",choices=tuple(PLAN),default=tuple(PLAN),help="Two processes can each run one candidate")
    parser.add_argument("--check",action="store_true",help="Only read the registry, as a fresh process would after a restart")
    args = parser.parse_args()
    r = registry(args.root)
    if not args.check:
        if not r.status()["versions"]:
            r.install(grasp_model.path())
        for name in args.only:
            number,sabotage,why = PLAN[name]
            if name not in r.status()["candidates"]:
                r.propose(name,round=number,target="crowded",why=why,training=dict(start=None,first_seed=65_500_000,scenes=1,mined=0,epochs=1,seconds=1))
            state = r.status()["candidates"][name]["state"]
            if state=="proposed":
                file = args.root/f"{name}.pt"
                (labelled if name=="unsafe" else R.backwards)(r.weights(),file)
                r.trained(name,file,dict(seconds=0.,examples=0))
            if state in ("proposed","trained","evaluation"):
                R.run_stage(r,name,"evaluation",workers=args.workers,sabotage=sabotage)
        return subprocess.call([sys.executable,__file__,"--root",str(args.root),"--check"])
    entries = {e["candidate"]:e for e in r.entries() if e["event"]=="judged"}
    print(json.dumps(dict(active=r.active(),weights_intact=P.file_digest(r.weights())==r.active()["weights"],audit=r.audit(),
                          verdicts={k:{f:e["verdict"][f] for f in ("passed","reasons","target","earlier","unsafe","unsafe_cases","all","families")}
                                    for k,e in entries.items()}),indent=1))
    for name in entries:
        try:
            r.promote(name)
            print("ERROR: promoted",name)
            return 1
        except P.Refused as exc:
            print(f"promote {name}: refused ({exc.code}) {exc}")


if __name__=="__main__":
    sys.exit(main())
