#!/usr/bin/env python3
"""Trace the stationary lock probe without motion. Projection overlap does not imply acceptance."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","2")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from pipeline.training import semantic_lift, semantic_model, semantic_perception as perception, semantic_scene
from pipeline.training.semantic_request import UnsupportedRequest


class ProbeFinished(Exception):
    pass


def estimate_fields(estimate):
    return dict(position_m=estimate.pos_base,extent_m=estimate.extent,state=estimate.state)


def candidate_fields(candidate,camera):
    xyz,support = candidate.grasp_cloud
    transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    x,y,z = ((xyz-transform[:3,3])@transform[:3,:3]).T
    pixels = np.rint(np.column_stack((
        camera["fx"]*x/z+camera["cx"],camera["fy"]*y/z+camera["cy"]))).astype(int)
    return dict(centroid_px=pixels.mean(axis=0).tolist(),
                bbox_xyxy_px=[*pixels.min(axis=0).tolist(),*pixels.max(axis=0).tolist()],
                depth_m=dict(min=float(z.min()),median=float(np.median(z)),max=float(z.max())),
                pixel_count=len(xyz),support_height_m=float(support),
                median_above_support_m=float(np.median(xyz[:,2]-support)),
                shallow=bool(candidate.shallow),estimate=estimate_fields(candidate.estimate))


def projection_summary(surface,depth,camera,candidates,fringe,result):
    report = dict(success=result is not None,reason="unknown" if result is None else None,
                  estimate=estimate_fields(result) if result is not None else None,
                  detections=[])
    if result is None:
        return report
    indices,expected,_ = surface
    tolerance = getattr(perception,"SUPPORT_BIN",None)
    corresponding = None
    if tolerance is not None:
        live = depth.ravel()
        supported = np.isfinite(live[indices]) & (live[indices]>0)
        supported &= np.abs(live[indices]-expected)<=tolerance
        corresponding = set(indices[supported])
        report["depth_matched_core_cells"] = len(corresponding)
        report["projected_core_cells"] = len(indices)
        transform = np.asarray(camera["T_mount_camera"]).reshape(4,4)
    for i,candidate in enumerate(candidates):
        relation = "unknown"
        if corresponding is not None and candidate.grasp_cloud is not None:
            xyz,_ = candidate.grasp_cloud
            x,y,z = ((xyz-transform[:3,3])@transform[:3,:3]).T
            valid = np.isfinite(x)&np.isfinite(y)&np.isfinite(z)&(z>0)
            x,y,z = x[valid],y[valid],z[valid]
            cols = np.rint(camera["cx"]+camera["fx"]*x/z)
            rows = np.rint(camera["cy"]+camera["fy"]*y/z)
            inside = (cols>=0)&(cols<depth.shape[1])&(rows>=0)&(rows<depth.shape[0])
            cells = rows[inside].astype(int)*depth.shape[1]+cols[inside].astype(int)
            relation = "unrelated"
            for cell,observed in zip(cells,z[inside]):
                current = live[cell]
                if not np.isfinite(current) or current<=0 or abs(observed-current)>tolerance:
                    continue
                samples = (fringe or {}).get(cell)
                if cell in corresponding or (samples is not None and
                                             np.any(np.abs(samples-current)<=tolerance)):
                    relation = "overlapping_support"
                    break
        report["detections"].append(dict(candidate_index=i,relation=relation))
    return report


class LockTrace:
    def __init__(self):
        self.arrays = {}
        self.frames = []
        self.selected_index = -1
        self.selected = None
        self.blind_reason = None
        self.selection_error = False

    def exposure(self,name,frame,camera):
        if name+"_rgb" in self.arrays:
            return
        self.arrays.update({
            name+"_rgb":frame.rgb.copy(),name+"_depth_m":frame.depth.astype(np.float32,copy=True),
            name+"_intrinsics":np.array([camera[k] for k in ("fx","fy","cx","cy")]),
            name+"_T_mount_camera":np.asarray(camera["T_mount_camera"]).reshape(4,4),
        })

    def track(self,tracker,rgb,depth,time,update):
        candidates,plane,shallow_gate,fragments = [],{},{},[]
        discover = perception.discover_candidates
        proposals = perception._depth_proposals
        supports = perception._supports_shallow_lock
        match = perception.match_depth_fragments
        project_match = getattr(perception,"_match_projected_surface",None)
        projection_calls = []
        prior = tracker.estimates[perception.LABEL]

        def observe_discover(*args):
            found = discover(*args)
            candidates.extend(found)
            return found

        def observe_proposals(valid,points,support,above,scale,eye,height):
            plane.update(height_m=float(height),valid_pixels=int(valid.sum()),
                         support_pixels=int(np.count_nonzero(
                             valid & (np.abs(points[...,2]-support)<perception.SUPPORT_CLEARANCE))))
            return proposals(valid,points,support,above,scale,eye,height)

        def observe_supports(selection):
            passed = supports(selection)
            shallow_gate["passed"] = bool(passed)
            return passed

        def observe_fragments(parts,*args):
            result = match(parts,*args)
            fragments.extend((parts,result))
            return result

        def observe_projection(surface,depth,camera,prior,current,**kwargs):
            result = project_match(surface,depth,camera,prior,current,**kwargs)
            projection_calls.append(projection_summary(surface,depth,camera,current,
                                                        kwargs.get("fringe"),result))
            return result

        with (patch.object(perception,"discover_candidates",observe_discover),
              patch.object(perception,"_depth_proposals",observe_proposals),
              patch.object(perception,"_supports_shallow_lock",observe_supports),
              patch.object(perception,"match_depth_fragments",observe_fragments),
              patch.object(perception,"_match_projected_surface",observe_projection)
              if project_match is not None else nullcontext()):
            estimates = update(tracker,rgb,depth,time)
        estimate, = estimates
        positions = [c.estimate.pos_base for c in candidates]
        distances = [None if prior.pos_base is None else float(np.linalg.norm(
            np.subtract(point,prior.pos_base))) for point in positions]
        ranked = sorted(d for c,d in zip(candidates,distances)
                        if d is not None and not getattr(c,"thin_surface",False))
        gap = ranked[1]-ranked[0] if len(ranked)>1 else None
        rows = []
        for i,candidate in enumerate(candidates):
            row = candidate_fields(candidate,tracker.camera)
            neighbours = [float(np.linalg.norm(np.subtract(positions[i],other)))
                          for j,other in enumerate(positions) if i!=j]
            distance = distances[i]
            if projection_calls:
                accepted,reason = False,"unknown"
            elif candidate.estimate is estimate:
                accepted,reason = True,"shallow_lock" if candidate.shallow else "nearest_separated"
            elif fragments and any(c is candidate for c in fragments[0]):
                accepted = fragments[1] is estimate
                reason = "fragment_match" if accepted else "fragment_match_failed"
            elif getattr(candidate,"thin_surface",False):
                accepted,reason = False,"unknown"
            elif distance is None or distance>=.047:
                accepted,reason = False,"outside_lock_radius" if distance is not None else "no_prior_estimate"
            elif shallow_gate.get("passed") is False:
                accepted,reason = False,"shallow_confidence_gate"
            else:
                accepted,reason = False,"unknown"
            rows.append(dict(row,distance_to_prior_m=distance,nearest_neighbour_m=min(neighbours,default=None),
                             accepted=accepted,reason=reason))
        self.frames.append(dict(frame=len(self.frames),time_s=float(time),estimate=estimate_fields(estimate),
                                projection_calls=projection_calls,
                                nearest_distance_gap_m=gap,support_plane=plane or None,
                                missed_frames=tracker.missing[perception.LABEL],candidates=rows))
        return estimates

    def write(self,prefix):
        prefix.parent.mkdir(parents=True,exist_ok=True)
        selected = self.selected or {}
        for key in ("position_m","extent_m"):
            self.arrays["selected_"+key] = np.asarray(
                selected[key] if selected.get(key) is not None else [np.nan]*3,dtype=np.float64)
        self.arrays["selected_index"] = np.int64(self.selected_index)
        np.savez_compressed(str(prefix)+".npz",**self.arrays)
        locked = bool(self.frames and self.frames[-1]["estimate"]["state"]=="tracked"
                      and not self.blind_reason and not self.selection_error)
        reason = ("live_target_lock" if locked else self.blind_reason or
                  ("recognition_rejected" if self.selection_error else "no_live_target_lock"))
        report = dict(status="locked" if locked else "blind",reason=reason,
                      frame_count=len(self.frames),selected_index=self.selected_index,
                      selected_estimate=self.selected,frames=self.frames)
        Path(str(prefix)+".json").write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")
        return report


def inspect(task, **scene):
    trace = LockTrace()
    base_camera = semantic_lift.CameraRun
    base_tracker = semantic_lift.SemanticTracker

    class Tracker(base_tracker):
        def recognize(self,rgb,depth,time,camera):
            candidates = []
            discover = perception.discover_candidates

            def observe(*args):
                found = discover(*args)
                candidates.extend(found)
                return found

            with patch.object(perception,"discover_candidates",observe):
                super().recognize(rgb,depth,time,camera)
            if self.selection is not None:
                estimate = self.estimates[perception.LABEL]
                trace.selected_index = next(i for i,c in enumerate(candidates) if c.estimate is estimate)
                trace.selected = estimate_fields(estimate)

        def update(self,rgb,depth,time):
            return trace.track(self,rgb,depth,time,base_tracker.update)

    class Camera(base_camera):
        def _policy_pixels(self,frame):
            high = frame.rgb.shape[1]!=self.calibration["width"]
            calibration = self.recognition_sensor.calibration if high else self.calibration
            trace.exposure("recognition" if high else "control",frame,calibration)
            return super()._policy_pixels(frame)

        def capture(self,*args):
            try:
                return super().capture(*args)
            finally:
                trace.blind_reason = self.blind
                trace.selection_error = self.tracker.error is not None

    def stop_after_probe(progress):
        # Discover reports the empty-plan probe before constructing any motion plans.
        raise ProbeFinished

    with (patch.object(semantic_lift,"CameraRun",Camera),
          patch.object(semantic_lift,"SemanticTracker",Tracker)):
        try:
            result = semantic_lift.discover(task,record=False,progress=stop_after_probe,**scene)
            trace.selection_error |= result.get("reason") is not None
        except ProbeFinished:
            pass
    return trace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--props",nargs="+",required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--query",required=True)
    parser.add_argument("--prop-revision",metavar="original|improved|SHA256")
    parser.add_argument("--out",type=Path,required=True,help="Output prefix (.npz and .json are appended)")
    args = parser.parse_args(argv)
    try:
        props = semantic_scene.validate_categories(args.props)
        if args.prop_revision is not None:
            semantic_scene.validate_revision(props,args.prop_revision)
        task = args.query if semantic_lift.parse(args.query) is not None else "Pick up the "+args.query
        trace = inspect(task,seed=args.seed,categories=props,prop_revision=args.prop_revision)
    except (ValueError,semantic_model.ModelUnavailable,UnsupportedRequest) as exc:
        parser.error(str(exc))
    report = trace.write(args.out)
    print(f"{report['status']}: {report['reason']} ({report['frame_count']} control frames)")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
