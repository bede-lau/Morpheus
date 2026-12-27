#!/usr/bin/env python3
"""Improve one robot's grasp policy in bounded rounds, and replace it only when a candidate has earned it. Simulation only.

  promote-policy.py install                         keep the current weights as version 1
  promote-policy.py develop                         record development episodes of the active version
  promote-policy.py brief                           everything a proposer may see
  promote-policy.py propose r1 --round 1            declare the target and the training budget
  promote-policy.py train r1                        train it in a separate, restricted process
  promote-policy.py evaluate r1                     compare it with the active version on hidden starts
  promote-policy.py confirm r1                      again on other hidden starts
  promote-policy.py promote r1                      make it the active version
  promote-policy.py rollback "reason"               return to the version before
  promote-policy.py status | audit | record | plan
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))

from pipeline.training import promotion as P, promotion_run as R, promotion_stats as S  # noqa: E402


def plan(split, rule):
    """What the split can and cannot detect, before anything runs."""
    count = {}
    for case in P.cases(split,1,"evaluation"):
        count[case["role"]] = count.get(case["role"],0)+1
    print(f"Starts per stage: {count}. Two policies, two stages, {len(split['rounds'])} rounds.")
    n = count.get("unseen",0)
    for gain,loss in ((.05,.01),(.08,.02),(.10,.02),(.12,.04),(.03,.03)):
        p = S.chance(n,gain,loss,lambda g,l:S.better(g,l)<=rule.alpha)
        print(f"  target: gains {gain:.0%}, loses {loss:.0%}: passes one stage {p:.0%}, both {p*p:.0%}")
    n = count.get("earlier",0)
    for gain,loss in ((0,0),(.01,.01),(.03,.01),(0,.03),(0,.05)):
        p = S.chance(n,gain,loss,lambda g,l:P.keeps(g,l,n,rule))
        print(f"  earlier tasks: gains {gain:.0%}, loses {loss:.0%}: passes one stage {p:.0%}")
    total = sum(count.values())
    print(f"  no unsafe episode in {total} starts still allows a true rate up to {S.none_in(total):.1%}")


def suggest(brief, number=1, usable=lambda sha:True):
    """A fixed rule in place of a language model: adapt the active version, else the last candidate that an earlier round rejected,
    else start afresh."""
    used = [t["training"]["first_seed"]+t["training"]["scenes"]+t["training"]["mined"] for t in brief["tried"] if t["training"]]
    saved = [brief["incumbent"],*(t["weights"] for t in reversed(brief["tried"]) if t["result"]=="rejected" and t["round"]<number)]
    start = next((s for s in saved if usable(s)),None)
    first = max(used,default=brief["training_seeds"]["first"])
    weak = sorted(brief["development"],key=lambda k:brief["development"][k]["verified"]/brief["development"][k]["episodes"])[:3]
    return dict(start=start,first_seed=first,scenes=2000,mined=2000,epochs=10,seconds=14400),"Weakest in development: "+(", ".join(weak) or "nothing recorded")


def part(text):
    which,_,count = text.partition("/")
    if not which.isdigit() or not count.isdigit() or not 1<=int(which)<=int(count):
        raise argparse.ArgumentTypeError("Write it as 1/2 or 2/2.")
    return int(which)-1,int(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step",choices=("install","develop","brief","enter","propose","train","evaluate","confirm","promote","rollback","status","audit","record","plan"))
    parser.add_argument("name",nargs="?",help="Candidate name, or the reason for a rollback")
    parser.add_argument("--robot",default="g1")
    parser.add_argument("--split",type=Path,default=HERE/"promotion-split.json")
    parser.add_argument("--root",type=Path,help="Registry folder, by default .morpheus/training/promotion/ROBOT")
    parser.add_argument("--weights",type=Path,help="Weights to install, by default the ones in use, or to enter")
    parser.add_argument("--origin",type=Path,help="For enter: JSON file with by, source, training and tuning seeds, and objects")
    parser.add_argument("--round",type=int,default=1)
    parser.add_argument("--target",default="unseen")
    parser.add_argument("--training",type=json.loads,default={},help="JSON that changes parts of the suggested training run")
    parser.add_argument("--why")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--part",type=part,help="I/N, for example 1/2 and 2/2: several processes share one develop, evaluate or confirm step")
    parser.add_argument("--limit",type=int,help="Run only so many episodes now. The stage is judged when all are done")
    args = parser.parse_args()
    split = R.read_split(args.split)
    if args.step=="plan":
        P.check_split(split)
        return plan(split,P.RULE)
    from pipeline.training import grasp_model, robots
    rig = robots.get(args.robot).rig
    registry = P.Registry(args.root or HERE.parent/".morpheus/training/promotion"/args.robot,split=split,revisions=R.revisions(args.robot),
                          robot=args.robot,rig=rig.name,numbers=R.numbers)
    show = lambda value: print(json.dumps(value,indent=1))
    if args.step=="install":
        file = args.weights or grasp_model.path(rig)
        R.compatible(file,args.robot)
        show(registry.install(file))
    elif args.step=="develop":
        R.develop(registry,R.share(R.development_cases(split)[:args.limit],args.part),workers=args.workers)
    elif args.step=="brief":
        print(P.prompt(registry.brief()))
    elif args.step=="enter":
        if not args.weights or not args.origin:
            parser.error("enter needs --weights and --origin")
        R.compatible(args.weights,args.robot)
        show(registry.enter(args.name,args.weights,round=args.round,target=args.target,origin=json.loads(args.origin.read_text()),
                            why=args.why or "Trained outside this registry"))
    elif args.step=="propose":
        def usable(sha):
            try:
                R.compatible(registry._intact(sha),args.robot,adapt=True)
                return True
            except P.Refused:
                return False
        training,why = suggest(registry.brief(),args.round,usable)
        show(registry.propose(args.name,round=args.round,target=args.target,training={**training,**args.training},why=args.why or why))
    elif args.step=="train":
        show(R.train(registry,args.name,split_file=args.split.resolve(),workers=args.workers))
    elif args.step in ("evaluate","confirm"):
        stage = dict(evaluate="evaluation",confirm="confirmation")[args.step]
        show(R.run_stage(registry,args.name,stage,workers=args.workers,limit=args.limit,part=args.part) or "No verdict from this process: rows are still missing, or another process has judged. See status.")
    elif args.step=="promote":
        show(registry.promote(args.name))
    elif args.step=="rollback":
        show(registry.rollback(args.name or "no reason given"))
    elif args.step=="record":
        show(registry.record())
    else:
        found = getattr(registry,args.step)()
        show(found)
        if found.get("problems"):
            return 1


if __name__=="__main__":
    try:
        sys.exit(main())
    except P.Refused as exc:
        sys.exit(f"Refused ({exc.code}): {exc}")
