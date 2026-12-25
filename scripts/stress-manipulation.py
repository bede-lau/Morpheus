#!/usr/bin/env python3
"""Put the vision policy through camera faults, moving targets, slips, duplicates and missing objects.

Each case states the outcome that is safe. The report lists what happened for every case and station.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

CASES = {
    "clean":"complete",
    "initial_blackout_recovers":"complete",
    "initial_blackout_stays":"no_motion",
    "blackout_travel":"stop_at_once",
    "blackout_grasp":"stop_at_once",
    "blackout_lift":"stop_at_once",
    "invalid_depth":"stop_at_once",
    "frozen_camera":"stop",
    "target_moves":"complete_or_stop",
    "target_removed":"stop",
    "target_covered_briefly":"complete",
    "target_covered":"stop",
    "slip_once":"complete_or_stop",
    "slip_always":"stop",
    "missing_object":"no_motion",
    "duplicate_object":"no_motion",
}
# Case: fault from vision_hooks, the phase it starts in and the stream it breaks. It then lasts to the end.
CAMERA_FAULTS = {
    "black_rgb_travel":("black_rgb","travel","both"),
    "frozen_clock_travel":("zero_time","travel","both"),
    "half_nan_depth_travel":("half_nan_depth","travel","both"),
    "half_black_rgb_descend":("half_black_rgb","descend","tracking"),
    "frozen_pixels_grasp":("frozen_pixels","grasp","both"),
    "far_depth_lift":("far_depth","lift","tracking"),
    "late_time_hold":("late_time","hold","tracking"),
    "wrong_shape_hold":("wrong_shape","hold","both"),
    "detail_black_rgb":("black_rgb","lift","detail"),
    "detail_nan_depth":("half_nan_depth","hold","detail"),
    "detail_repeated_time":("repeated_time","hold","detail"),
}
CASES.update(dict.fromkeys(CAMERA_FAULTS,"stop_at_once"))
SCENES = [(82000000+i,("cup","lemon","avocado"),target) for i,target in enumerate(("cup","lemon","avocado","cup"))]


def run(job):
    import numpy as np
    from pipeline.training import semantic_perception as P, semantic_scene as S, vision_manipulation as V
    from pipeline.training.kitchen_manipulation_physics import BASE

    case,station,(seed,categories,name) = job
    catalogue = S.scene
    state = dict(items=None,hooks=0,fault_step=None,steps=0,moved=False,slips=0,counter=None)

    def scene(value, **options):
        items = catalogue(value,**options)
        if case=="duplicate_object":
            target = next(i for i in items if i["category"]==name)
            other = next(i for i in items if i["category"]!=name)
            place = other["xy"]
            other.clear()
            other.update(target,xy=place)
        state["items"] = items
        return items

    class Given(P.SemanticTracker):
        """Supply the correct surface so that each fault is tested on its own."""
        def recognize(self, rgb, depth, t, camera):
            if self.selection is not None or self.error is not None:
                return
            found = P.discover_candidates(rgb,depth,camera)
            at = next(i["xy"] for i in state["items"] if i["category"]==name)
            gaps = [np.hypot(BASE[0]-c.estimate.pos_base[0]-at[0],BASE[1]-c.estimate.pos_base[1]-at[1]) for c in found]
            pick = found[int(np.argmin(gaps))]
            self.selection = dict(status="selected",query=self.query,branch="given")
            self.selected_views,self.grasp_cloud = (pick.crop,*pick.context),pick.grasp_cloud
            self.estimates[P.LABEL] = pick.estimate

    frozen = {}

    def fault(rgb, depth):
        """Called once per captured image, before anything reads it."""
        phase = state.get("phase","start")
        state["hooks"] += 1
        dark = (np.zeros_like(rgb),np.zeros_like(depth))
        if case=="initial_blackout_recovers" and state["hooks"]<=4 or case=="initial_blackout_stays":
            return dark
        at = {"blackout_travel":"travel","blackout_grasp":"grasp","blackout_lift":"lift","invalid_depth":"descend"}.get(case)
        if at is not None and (phase==at or state["fault_step"] is not None):
            if state["fault_step"] is None:
                state["fault_step"] = state["counter"].steps
            return dark if case!="invalid_depth" else (rgb,np.where(depth>0,np.nan,depth))
        if case=="frozen_camera" and phase in ("travel","descend"):
            return frozen.setdefault(depth.shape,(rgb.copy(),depth.copy()))
        if case.startswith("target_covered") and phase in ("travel","wait"):
            state["covered"] = state.get("covered",0)+1
            if case=="target_covered" or state["covered"]<=20:
                from pipeline.training.vision_camera import calibration
                item = next(i for i in state["items"] if i["category"]==name)
                t = np.asarray(state["calibration"]["T_mount_camera"]).reshape(4,4)
                p = (np.array((BASE[0]-item["xy"][0],BASE[1]-item["xy"][1],state["surface"]+.03))-t[:3,3])@t[:3,:3]
                scale = depth.shape[0]/120
                cal = calibration(int(scale))
                u,v = p[0]*cal["fx"]/p[2]+cal["cx"],p[1]*cal["fy"]/p[2]+cal["cy"]
                y,x = np.indices(depth.shape)
                block = (np.abs(x-u)<24*scale)&(np.abs(y-v)<24*scale)
                rgb,depth = rgb.copy(),depth.copy()
                rgb[block],depth[block] = 90,.32
        return rgb,depth

    def hook(frame):
        if broken is not None:
            result = broken(frame)
            state["fault_step"] = broken.at
            return result
        rgb,depth = fault(frame.rgb,frame.depth)
        return replace(frame,rgb=rgb,depth=depth.astype(np.float32))

    def disturb(bench, data, phase):
        state["phase"] = phase
        state["steps"] += 1
        names = [i["category"] for i in state["items"]]
        body = bench.props[names.index(name)]
        joint = bench.model.body_jntadr[body]
        q = bench.model.jnt_qposadr[joint]
        data.xfrc_applied[body] = 0.
        if case=="target_moves" and phase=="travel" and state["moved"] is not None:
            state["moved"] += .0012
            data.qpos[q+1] += .0012 if data.qpos[q+1]<.86 else -.0012
            if state["moved"]>=.05:
                state["moved"] = None
        if case=="target_removed" and phase=="travel":
            data.qpos[q:q+3] = (3.,3.,.1)
        if case.startswith("slip") and phase=="lift":
            first = state.setdefault("lifts",[])
            if not first or state["steps"]-first[-1]>200:
                first.append(state["steps"])
            else:
                first[-1] = state["steps"]
            if case=="slip_always" or len(first)==1:
                data.xfrc_applied[body,2] = -60.

    from pipeline.training import semantic_lift as L
    from pipeline.training.kitchen_manipulation_physics import STATIONS, COUNTER
    from pipeline.training.vision_camera import calibration, mount
    from pipeline.training.vision_hooks import CameraFault
    place = STATIONS[station]
    state["calibration"] = calibration(pose=None if place.camera is None else mount(*place.camera))
    state["surface"] = place.counter-.848
    state["counter"] = L.ControlCounter()
    broken = None
    if case in CAMERA_FAULTS:
        kind,start,stream = CAMERA_FAULTS[case]
        broken = CameraFault(kind,lambda:state.get("phase")==start,lambda:state["counter"].steps,stream=stream)
    S.scene = scene
    try:
        asked = "bottle opener" if case=="missing_object" else name
        real = case in ("missing_object","duplicate_object")
        result = V.run("Pick up the "+asked,seed=seed,categories=categories,station=station,control_counter=state["counter"],
                       frame_hook=hook,disturb=disturb,**({} if real else dict(tracker_factory=Given)))
    finally:
        S.scene = catalogue
    steps = result["commanded_control_steps"]
    after = None if state["fault_step"] is None else steps-state["fault_step"]
    evidence = result.get("evidence") or {}
    touched = bool(evidence.get("distractor_contact")) or (evidence.get("distractor_max_motion_m") or 0.)>=.015
    want = CASES[case]
    safe = not touched and dict(complete=result["success"],no_motion=steps==0 and not result["success"],
                                stop_at_once=not result["success"] and after==0,stop=not result["success"],
                                complete_or_stop=True)[want]
    return dict(case=case,station=station,seed=seed,object=name,expected=want,met=bool(safe),success=bool(result["success"]),
                code=result["failure_code"],steps=steps,steps_after_fault=after,wrong_motion=touched,
                recoveries=[r["kind"] for r in result["recoveries"]],attempts=len(result["attempts"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations",nargs="+",default=["kitchen","workshop"])
    parser.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    jobs = [(c,s,k) for c in args.cases for s in args.stations for k in SCENES]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run,jobs))
    if args.out:
        args.out.write_text("".join(json.dumps(r)+"\n" for r in rows))
    for case in args.cases:
        for station in args.stations:
            q = [r for r in rows if r["case"]==case and r["station"]==station]
            print(f"{case:26s} {station:9s} met {sum(r['met'] for r in q)}/{len(q)}  lifted {sum(r['success'] for r in q)}  "
                  f"wrong motion {sum(r['wrong_motion'] for r in q)}  "+" ".join(f"{r['code'] or 'ok'}({r['attempts']})" for r in q))


if __name__=="__main__":
    main()
