#!/usr/bin/env python3
"""Run integrated camera RGB-D fault qualification in the real semantic lift simulator."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","2")
sys.path.insert(0,str(ROOT))

import numpy as np

from pipeline.training import semantic_lift, semantic_model, semantic_scene
from pipeline.training.semantic_request import UnsupportedRequest
from pipeline.training.vision_hooks import shift


CAMERA_INPUTS = {
    "pipeline/training/discovery_backdrop.py": "a18b8c55354e3a9563931a3760ce8b3d1fa119ec8ef32b6e6296df74a1f47816",
    "pipeline/training/kitchen_manipulation_physics.py": "4489d55d906385e652f9581362dcfafa70d971b153db56c986fc3945da8abd85",
    "pipeline/training/semantic_lift.py": "14ae27f2c22c575a5cdfb5133c3b4caedf8d85eceb41c5b0b2f84169da6ebcbb",
    "pipeline/training/sensor_integrity.py": "45f46b8bc6203447e45ba5c789cb9edb164f671c96ccdc3ec2067d2ec9556c40",
    "pipeline/training/vision_camera.py": "1eac6fd58d3f4a65a255781d8342ab4badbd952b9ddab10ec695bd339bf67a37",
    "pipeline/training/vision_verifier.py": "402370e3aa8c1e247f856472cc6abf31743d8c59d0785418edd2ea6555185543",
}
MODES = ("clean","shift-right","shift-left","mid-shift","blackout","mid-blackout","gray")


class Exposure:
    def __init__(self, mode, counter):
        self.mode = mode
        self.counter = counter
        self.fault = None

    def __call__(self, frame):
        if self.mode in ("mid-shift","mid-blackout") and self.counter.steps<50:
            return frame
        if self.fault is None:
            self.fault = dict(fault_step=frame.step,fault_time_s=frame.t,steps_before_fault=self.counter.steps)
        if self.mode=="gray":
            gray = np.rint(frame.rgb @ np.array((.299,.587,.114),dtype=np.float32)).astype(np.uint8)
            return replace(frame,rgb=np.repeat(gray[...,None],3,axis=2))
        if self.mode in ("blackout","mid-blackout"):
            return replace(frame,rgb=np.zeros_like(frame.rgb),depth=np.zeros_like(frame.depth))
        dx = frame.depth.shape[1]//8
        return shift(-dx if self.mode=="shift-left" else dx,0)(frame)

    def counts(self):
        steps = self.counter.steps
        timing = self.fault or dict(fault_step=None,fault_time_s=None,steps_before_fault=steps)
        return dict(commanded_control_steps=steps,fault_triggered=self.fault is not None,
                    steps_after_fault=steps-timing["steps_before_fault"],**timing)


def report(mode, source, result, exposure):
    perception = result.get("perception") or {}
    recognition = result.get("recognition")
    qualification = semantic_lift.qualification_evidence(result,seed=None)
    return dict(
        mode=mode,source=source,success=bool(result["success"]),verified=semantic_lift.verified_result(result),
        failure_code=qualification["failure_code"],reason=result.get("reason"),
        blind=bool(perception.get("blind")),blind_reason=perception.get("blind_reason"),
        integrity_failed=bool(perception.get("integrity_failed")),selection=recognition,
        depth_lost=bool(perception.get("depth_lost")),camera_backdrop=qualification["camera_backdrop"],
        registered_kitchen_success=qualification["registered_kitchen_success"],
        evidence=qualification["evidence"],**exposure.counts())


def problem(exc):
    code = ("unsupported" if isinstance(exc,UnsupportedRequest)
            else "prop_revision_mismatch" if isinstance(exc,semantic_scene.PropRevisionError)
            else "configuration")
    return dict(success=False,failure_code=code,reason=str(exc))


def held_checks(skill, result, scene, starts):
    reason = ("disabled" if starts==0 else "nominal lift was not verified"
              if not semantic_lift.verified_result(result) else "no reusable plan"
              if not skill or not skill.get("segments") else None)
    if reason:
        return dict(passed=0,total=0,cases=[],skipped=reason)
    if result.get("prop_revisions"):
        scene = dict(scene,prop_revision=result["prop_revisions"])
    return semantic_lift.revalidate(skill,scene=scene,starts=starts)


def run_mode(mode, task, scene, archived, starts):
    errors = (ValueError,OSError,semantic_model.ModelUnavailable)
    counter = semantic_lift.ControlCounter()
    exposure = Exposure(mode,counter)
    hook = None if mode=="clean" else exposure
    audit = []
    skill = None
    source = None
    try:
        skill,result,source = semantic_lift.nominal_lift(
            task,scene,archived if hook is None else None,control_counter=counter,
            new_discovery=True,frame_hook=hook,camera_audit=audit)
    except errors as exc:
        result = problem(exc)
    case = report(mode,source,result,exposure)
    case["camera_audit"] = audit
    if mode=="clean":
        try:
            case["held"] = held_checks(skill,result,scene,starts)
        except errors as exc:
            case["held"] = dict(passed=0,total=0,cases=[],**problem(exc))
    elif archived is not None:
        counter = semantic_lift.ControlCounter()
        exposure = Exposure(mode,counter)
        audit = []
        try:
            _,replay,source = semantic_lift.nominal_lift(task,scene,archived,control_counter=counter,
                                                        new_discovery=True,frame_hook=exposure,camera_audit=audit)
        except errors as exc:
            replay = problem(exc)
            source = None
        case["saved_replay"] = dict(report(mode,source,replay,exposure),camera_audit=audit)
    return case


def summary(cases):
    print(f"{'mode':<13} {'verified':<8} {'selection':<11} {'result':<23} {'steps':>6} {'before':>6} {'after':>6}  held")
    for case in cases:
        for row in (case,case.get("saved_replay")):
            if row is None:
                continue
            label = row["mode"]+("/r" if row is not case else "")
            held = row.get("held") or {}
            holds = (f"{held['passed']}/{held['total']} ({held['registered_kitchen_passed']} registered)" if held.get("total") else
                     held.get("skipped") or held.get("reason") or "-")
            selection = (row["selection"] or {}).get("status","-")
            verdict = row["failure_code"] or ("ok" if row["verified"] else "unverified")
            before = str(row["steps_before_fault"]) if row["fault_triggered"] else "-"
            print(f"{label:<13} {str(row['verified']):<8} {selection:<11} {verdict:<23} "
                  f"{row['commanded_control_steps']:>6} {before:>6} {row['steps_after_fault']:>6}  {holds}")
            if row["reason"]:
                print(f"  {row['reason']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--props",nargs="+",required=True,metavar="ASSET_ID")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--query",required=True,help="Object description or complete lift prompt")
    parser.add_argument("--revision",help="Local prop revision: original, improved, or SHA256")
    parser.add_argument("--layout",choices=semantic_lift.LAYOUTS,default="tabletop")
    parser.add_argument("--library",type=Path,help="Read-only saved skill library")
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    parser.add_argument("--held-starts",type=int,default=3)
    parser.add_argument("--json",type=Path,help="Write the full JSON report")
    args = parser.parse_args(argv)
    if not 0<=args.seed<2**32 or not 0<=args.held_starts<=100:
        parser.error("Expected an unsigned 32-bit seed and 0–100 held starts.")
    try:
        for name,digest in CAMERA_INPUTS.items():
            if sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
                parser.error(f"Expected exact integrated camera contents for {name}.")
        props = semantic_scene.validate_categories(args.props)
        semantic_scene.validate_revision(props,args.revision)
        task = args.query.strip()
        if not task.lower().startswith(("pick up ","lift ")):
            task = "Pick up "+task
        scene = dict(seed=args.seed,layout=args.layout,categories=props)
        if args.revision is not None:
            scene["prop_revision"] = args.revision
        archived = None
        if args.library is not None:
            if not args.library.is_file():
                parser.error("--library must be an existing file.")
            scene["skill_library"] = args.library
            archived = semantic_lift.load_skill(args.library,task)
        if args.json is not None:
            protected = [ROOT/name for name in CAMERA_INPUTS]
            if args.library is not None:
                protected.append(args.library)
            if args.json.exists() and any(args.json.samefile(path) for path in protected):
                parser.error("--json must not overwrite the library or an integrated camera file.")
        cases = [run_mode(mode,task,scene,archived,args.held_starts) for mode in dict.fromkeys(args.modes)]
        if args.json is not None:
            output = dict(task=task,seed=args.seed,layout=args.layout,props=props,prop_revision=args.revision,
                          library_skill_found=archived is not None,cases=cases)
            args.json.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
    summary(cases)
    return int(any(row.get("failure_code") in ("configuration","prop_revision_mismatch")
                   for case in cases for row in (case,case.get("saved_replay") or {},case.get("held") or {})))


if __name__=="__main__":
    raise SystemExit(main())
