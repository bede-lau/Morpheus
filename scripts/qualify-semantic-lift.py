#!/usr/bin/env python3
"""Run real RGB-D recognition and physical lift qualification without an HTTP worker."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","2")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from pipeline.training import local_props, semantic_lift, semantic_model, semantic_scene
from pipeline.training.semantic_request import UnsupportedRequest


def grayscale(frame):
    gray = np.rint(frame.rgb.mean(axis=2)).astype(np.uint8)
    return replace(frame,rgb=np.repeat(gray[...,None],3,axis=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=[0])
    parser.add_argument("--query",action="append",help="Object description or complete lift prompt")
    parser.add_argument("--layout",choices=semantic_lift.LAYOUTS,default="tabletop")
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--held-out-categories",nargs=3,metavar="CATEGORY")
    choices.add_argument("--props",nargs="+",metavar="ASSET_ID",help="Distinct IDs from --list-props")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--list-props",action="store_true",help="List available asset IDs and labels")
    action.add_argument("--preview",type=Path,metavar="DIR",help="Write first-person RGB and depth preview PNGs")
    parser.add_argument("--prop-revision",metavar="original|improved|SHA256",
                        help="Select the color revision for listed local props")
    parser.add_argument("--skill-library",type=Path,help="Replay a cached skill or save after three verified held starts")
    parser.add_argument("--grayscale",action="store_true")
    negative = parser.add_mutually_exclusive_group()
    negative.add_argument("--absent",action="store_true",help="Require every query to be rejected as absent before motion")
    negative.add_argument("--reject",action="store_true",help="Require a safe rejection before motion (including unsupported scope)")
    parser.add_argument("--held-starts",type=int,default=3,metavar="N")
    parser.add_argument("--json",type=Path,help="Also write the JSON report to this file")
    args = parser.parse_args(argv)
    if args.list_props:
        labels = local_props.listing()
        for name in semantic_scene.catalogue():
            print(f"{name}\t{labels.get(name,name)}")
        return 0
    props = args.props if args.props is not None else args.held_out_categories
    revision = {}
    if args.prop_revision is not None:
        try:
            props = semantic_scene.validate_categories(props)
            semantic_scene.validate_revision(props,args.prop_revision)
        except ValueError as exc:
            parser.error(str(exc))
        revision["prop_revision"] = args.prop_revision
    if not all(0<=seed<2**32 for seed in args.seeds) or not 0<=args.held_starts<=100:
        parser.error("Expected unsigned 32-bit seeds and 0–100 held starts.")
    if args.preview is not None:
        if len(args.seeds)!=1:
            parser.error("--preview requires one scene seed.")
        try:
            images,_,_ = semantic_lift.preview(args.seeds[0],layout=args.layout,categories=props,**revision)
            args.preview.mkdir(parents=True,exist_ok=True)
            for name,body in images.items():
                (args.preview/(name+".png")).write_bytes(body)
        except (OSError,ValueError) as exc:
            parser.exit(1,f"{exc}\n")
        return 0
    if not args.query:
        parser.error("--query is required for lift qualification.")
    hook = grayscale if args.grayscale else None
    cases = []
    for seed in args.seeds:
        for query in args.query:
            task = query if query.lower().startswith(("pick up ","lift ")) else "Pick up "+query
            counter = semantic_lift.ControlCounter()
            try:
                scene = dict(seed=seed,layout=args.layout,categories=props,**revision)
                if args.skill_library is not None:
                    scene["skill_library"] = args.skill_library
                skill = (semantic_lift.load_skill(args.skill_library,task)
                         if args.skill_library is not None and not (args.absent or args.reject or args.grayscale)
                         else None)
                skill,run,source = semantic_lift.nominal_lift(
                    task,scene,skill,new_discovery=True,frame_hook=hook,recognition_only=args.reject,
                    control_counter=counter)
                case = semantic_lift.qualification_evidence(run,seed=seed)
                case["source"] = source
                case["nominal_commanded_control_steps"] = counter.steps
                if args.absent:
                    case["passed"] = case["failure_code"]=="absent" and counter.steps==0
                elif args.reject:
                    case["passed"] = counter.steps==0 and case["failure_code"] in ("absent","ambiguous")
                elif case["success"]:
                    held_scene = dict(scene,prop_revision=run["prop_revisions"]) if run.get("prop_revisions") else scene
                    held = semantic_lift.revalidate(skill,scene=held_scene,starts=args.held_starts,frame_hook=hook,
                                                   control_counter=counter)
                    case.update(held_starts=held,passed=held["passed"]==held["total"])
                    if (args.skill_library is not None and not args.grayscale and source in ("search","rediscovery")
                            and held["passed"]==held["total"]==3):
                        semantic_lift.save_skill(args.skill_library,skill,control_counter=counter)
                else:
                    case["passed"] = False
            except UnsupportedRequest as exc:
                case = dict(seed=seed,passed=args.reject and counter.steps==0,failure_code="unsupported",reason=str(exc))
            except semantic_scene.PropRevisionError as exc:
                case = dict(seed=seed,passed=False,failure_code="prop_revision_mismatch",reason=str(exc))
            except (ValueError,semantic_model.ModelUnavailable) as exc:
                case = dict(seed=seed,passed=False,failure_code="configuration",reason=str(exc))
            cases.append(dict(case,task=task,commanded_control_steps=counter.steps,no_motion=counter.steps==0))
    report = dict(layout=args.layout,categories=props,grayscale=args.grayscale,
                  expect_absent=args.absent,expect_rejection=args.reject,
                  passed=sum(case["passed"] for case in cases),total=len(cases),cases=cases,
                  commanded_control_steps=sum(case["commanded_control_steps"] for case in cases))
    output = json.dumps(report,indent=2,allow_nan=False)
    if args.json:
        args.json.write_text(output+"\n")
    print(output)
    return int(report["passed"]!=report["total"])


if __name__=="__main__":
    raise SystemExit(main())
