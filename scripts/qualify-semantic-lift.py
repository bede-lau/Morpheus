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


def intervention(kind, gray, counter):
    if kind is None:
        return grayscale if gray else None

    def hook(frame):
        if kind=="blackout-initial" or kind=="blackout-mid" and counter.steps>=50:
            return None
        if gray:
            frame = grayscale(frame)
        if kind=="shift":
            offset = max(1,frame.depth.shape[1]//8)
            rgb,depth = np.zeros_like(frame.rgb),np.zeros_like(frame.depth)
            rgb[:,offset:],depth[:,offset:] = frame.rgb[:,:-offset],frame.depth[:,:-offset]
            return replace(frame,rgb=rgb,depth=depth)
        if kind=="occlusion":
            rgb,depth = frame.rgb.copy(),frame.depth.copy()
            width = depth.shape[1]
            rgb[:,width//4:3*width//4] = 0
            depth[:,width//4:3*width//4] = 0
            return replace(frame,rgb=rgb,depth=depth)
        return frame

    return hook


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
    parser.add_argument("--warm-read-only",action="store_true",help="Audit a saved skill without updating its library")
    parser.add_argument("--sample-free",action="store_true",
                        help="Allow unregistered camera tooling without saving skills")
    parser.add_argument("--grayscale",action="store_true")
    parser.add_argument("--intervention",choices=("blackout-initial","blackout-mid","shift","occlusion"),
                        help="Warm RGB-D intervention; mid-run blackout starts after 50 commanded steps")
    negative = parser.add_mutually_exclusive_group()
    negative.add_argument("--absent",action="store_true",help="Require every query to be rejected as absent before motion")
    negative.add_argument("--reject",action="store_true",help="Require a safe rejection before motion (including unsupported scope)")
    parser.add_argument("--held-starts",type=int,default=3,metavar="N")
    parser.add_argument("--json",type=Path,help="Also write the JSON report to this file")
    args = parser.parse_args(argv)
    if args.intervention and not args.warm_read_only:
        parser.error("--intervention requires --warm-read-only.")
    if args.warm_read_only:
        if args.skill_library is None or args.absent or args.reject or args.preview or args.list_props:
            parser.error("--warm-read-only requires --skill-library and lift qualification.")
    if args.json is not None and args.skill_library is not None and (
            args.json.resolve()==args.skill_library.resolve() or
            (args.json.exists() and args.skill_library.exists() and args.json.samefile(args.skill_library))):
        parser.error("The report cannot overwrite the skill library.")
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
    cases = []
    for seed in args.seeds:
        for query in args.query:
            task = query if query.lower().startswith(("pick up ","lift ")) else "Pick up "+query
            counter = semantic_lift.ControlCounter()
            hook = intervention(args.intervention,args.grayscale,counter)
            audit = [] if args.warm_read_only else None
            options = {"camera_audit":audit} if audit is not None else {}
            options["require_registered_kitchen"] = not args.sample_free
            try:
                scene = dict(seed=seed,layout=args.layout,categories=props,**revision)
                if args.skill_library is not None:
                    scene["skill_library"] = args.skill_library
                skill = (semantic_lift.load_skill(args.skill_library,task)
                         if args.skill_library is not None and (args.warm_read_only or
                             not (args.absent or args.reject or args.grayscale))
                         else None)
                if args.warm_read_only and skill is None:
                    raise ValueError("No matching saved skill in the read-only library.")
                skill,run,source = semantic_lift.nominal_lift(
                    task,scene,skill,new_discovery=True,frame_hook=hook,recognition_only=args.reject,
                    control_counter=counter,**options)
                case = semantic_lift.qualification_evidence(run,seed=seed)
                case["source"] = source
                case["nominal_commanded_control_steps"] = counter.steps
                if args.absent:
                    case["passed"] = case["failure_code"]=="absent" and counter.steps==0
                elif args.reject:
                    case["passed"] = counter.steps==0 and case["failure_code"] in ("absent","ambiguous")
                elif case["registered_kitchen_success"] or (args.sample_free and case["success"]):
                    held_scene = dict(scene,prop_revision=run["prop_revisions"]) if run.get("prop_revisions") else scene
                    held = semantic_lift.revalidate(skill,scene=held_scene,starts=args.held_starts,frame_hook=hook,
                                                   control_counter=counter,**options)
                    passed = held["passed"] if args.sample_free else held["registered_kitchen_passed"]
                    case.update(held_starts=held,passed=passed==held["total"]==args.held_starts)
                    for start in held.get("cases",[]):
                        if (start.get("failure_code") or "").startswith("camera_backdrop_"):
                            case.update(failure_code=start["failure_code"],reason="Unseen start: "+start["reason"])
                            break
                    if (args.skill_library is not None and not (args.grayscale or args.warm_read_only or args.sample_free)
                            and source in ("search","rediscovery")
                            and held["registered_kitchen_passed"]==held["total"]==3):
                        try:
                            semantic_lift.save_skill(args.skill_library,skill,control_counter=counter,
                                                     require_registered_kitchen=True)
                        except semantic_lift.UnregisteredBackdrop as exc:
                            case.update(passed=False,failure_code=exc.failure_code,reason="Save replay: "+str(exc),
                                        save_replay_camera_backdrop=exc.backdrop)
                else:
                    case["passed"] = False
                    if case["success"]:
                        case["failure_code"],case["reason"] = semantic_lift.backdrop_failure(case["camera_backdrop"])
            except UnsupportedRequest as exc:
                case = dict(seed=seed,passed=args.reject and counter.steps==0,failure_code="unsupported",reason=str(exc))
            except semantic_scene.PropRevisionError as exc:
                case = dict(seed=seed,passed=False,failure_code="prop_revision_mismatch",reason=str(exc))
            except (ValueError,semantic_model.ModelUnavailable) as exc:
                case = dict(seed=seed,passed=False,failure_code="configuration",reason=str(exc))
            case.setdefault("camera_backdrop",None)
            case.setdefault("registered_kitchen_success",False)
            if audit is not None:
                case.update(camera_audit=audit,initial_image_sha256=audit[0]["initial_image_sha256"] if audit else None,
                            actuator_writes=sum(entry["actuator_writes"] for entry in audit))
            cases.append(dict(case,task=task,commanded_control_steps=counter.steps,no_motion=counter.steps==0))
    report = dict(layout=args.layout,categories=props,grayscale=args.grayscale,
                  expect_absent=args.absent,expect_rejection=args.reject,sample_free=args.sample_free,
                  camera_backdrop=[case["camera_backdrop"] for case in cases],
                  registered_kitchen_success=all(case["passed"] and case["registered_kitchen_success"] for case in cases),
                  passed=sum(case["passed"] for case in cases),total=len(cases),cases=cases,
                  commanded_control_steps=sum(case["commanded_control_steps"] for case in cases))
    if args.warm_read_only:
        report.update(warm_read_only=True,intervention=args.intervention,
                      actuator_writes=sum(case["actuator_writes"] for case in cases))
    output = json.dumps(report,indent=2,allow_nan=False)
    if args.json:
        args.json.write_text(output+"\n")
    print(output)
    return int(report["passed"]!=report["total"])


if __name__=="__main__":
    raise SystemExit(main())
