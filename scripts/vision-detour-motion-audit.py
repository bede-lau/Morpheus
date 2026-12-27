"""Compare detour evidence at successive exact MuJoCo joint poses in the kitchen."""

import argparse
from copy import copy
import json
from pathlib import Path
import runpy
import sys
import time

import mujoco as mj
import numpy as np
from playwright.sync_api import sync_playwright
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.detour_clearance import directional_cells
from pipeline.training.detour_sensor import CameraMount, SurveyAnchor, assess_bound_increment, collision_interior, collision_projections, mask_robot_depth, mounted_views
from pipeline.training.detour_vision import CELL, assess_increment, choose_survey_views, support_tiles, survey_view_support, swept_cells
from pipeline.training.vision import MAX_AGE, SIDE_OFFSETS, camera, layout


def body_camera_views(world, plane, expanded=False):
    """Synthetic lens hypotheses attached to the same links in each sampled pose."""
    root = "pelvis" if world.robot=="g1" else "base"
    mounts = []
    for side,sign in (("left",1.),("right",-1.)):
        if world.robot=="g1":
            front,rear,high = (.17,sign*.19,.24),(-.19,sign*.195,.24),(0.,sign*.23,.36)
            low_body,low = side+"_ankle_roll_link",(.045,sign*.055,.06)
        else:
            front,rear,high = (.25,sign*.125,.095),(-.24,sign*.135,.09),(0.,sign*.16,.14)
            low_body,low = ("FL_calf" if sign>0 else "FR_calf"),(0.,sign*.045,.02)
        mounts.extend((CameraMount(f"{side}-front",root,front,sign*55,48,110),
                       CameraMount(f"{side}-rear",root,rear,sign*125,55,110),
                       CameraMount(f"{side}-down",root,high,sign*90,80,110),
                       CameraMount(f"{side}-low",low_body,low,sign*90,16,110)))
        if expanded:
            if world.robot=="g1":
                fore,aft,top = (.235,sign*.25,.31),(-.23,sign*.245,.31),(0.,sign*.27,.46)
                lower = (.04,sign*.085,.07)
            else:
                fore,aft,top = (.34,sign*.19,.14),(-.34,sign*.19,.14),(0.,sign*.205,.20)
                lower = (.035,sign*.085,.045)
            for name,body,offset,tilt,angles in (
                    ("fore",root,fore,54,(45,135,-155)),
                    ("aft",root,aft,58,(135,28,-20)),
                    ("upper",root,top,78,(90,-90)),
                    ("lower",low_body,lower,24,(42,115))):
                mounts.extend(CameraMount(f"{side}-{name}-{i}",body,offset,sign*angle,tilt,125)
                              for i,angle in enumerate(angles))
    return [dict(name="forward",pose=camera(world.room,world.d)),
            dict(name="rear",pose=camera(world.room,world.d,rear=True)),
            *mounted_views(world,plane,mounts)]


def combine_views(mounted, legacy):
    """Keep unique optical poses when comparing mounted and prior survey views."""
    candidates = list(mounted)
    for item in legacy:
        pose = item["pose"]
        for index,offset in enumerate((0.,*SIDE_OFFSETS)):
            eye = np.asarray(pose["eye"])+offset*np.asarray(pose["right"])
            candidates.append(dict(name=f'prior-{item["name"]}-{index}',pose=dict(pose,eye=eye.tolist())))
    unique = {}
    for view in candidates:
        pose = view["pose"]
        signature = tuple(np.round([*pose["eye"],*pose["look"],*pose["right"],pose["fov"]],9))
        unique.setdefault(signature,view)
    return list(unique.values())


def sampled_increment(probe, world, target, plan, plane, args):
    prediction = copy(world)
    prediction.d = copy(world.d)
    prediction.command = world.command.copy()
    measurement = probe["Measurement"](prediction, capture_bounds=True)
    mj.mj_kinematics(prediction.m,prediction.d)
    measurement.sample()
    qpos = [prediction.d.qpos.copy()]
    observer = (lambda data: qpos.append(data.qpos.copy())) if args.directional_sweep else None
    for _ in range(25):
        probe["command"](prediction, 0., target, substep_observer=observer)
        # mj_step integrates qpos after computing its geometry transforms.
        mj.mj_kinematics(prediction.m,prediction.d)
        measurement.sample()
    bounds = probe["registered_sweep"](world.room,np.asarray(measurement.bounds),plane)
    horizons = (1,5,10,25) if args.compare_increments else (25,)
    samples = {ticks: (swept_cells(bounds[:ticks+1],plane,plan["padding"]+plan["required"]),
                       support_tiles(bounds[:ticks+1],plane,plan["padding"])) for ticks in horizons}
    initial = swept_cells(bounds[:1],plane) if args.compare_increments else None
    return samples, initial, qpos, measurement.robot_geoms


def directional_preview(world, geometry, qpos, samples, plan):
    """Check 50 Hz collision bounds against every 500 Hz integrated state."""
    started = time.perf_counter()
    if len(qpos) != 251:
        raise ValueError("Expected all native states in a half-second preview.")
    data = copy(world.d)
    positions, rotations = [], []
    for pose in qpos:
        data.qpos[:] = pose
        mj.mj_kinematics(world.m,data)
        positions.append(data.geom_xpos[geometry])
        rotations.append(data.geom_xmat[geometry].reshape(-1,3,3))
    dense = collision_projections(world.m,geometry,np.asarray(positions),np.asarray(rotations))
    endpoints = dense[::10]
    maxima = np.maximum(endpoints[:-1],endpoints[1:])
    deviation = max(float((dense[t*10:t*10+11]-bound).max()) for t,bound in enumerate(maxima))
    if deviation > plan["padding"]:
        raise ValueError(f"Native substeps exceed the calibrated sampling allowance by {deviation-plan['padding']:.5f} m.")
    tighter = {}
    origin_x,origin_y = world.room.origin
    for ticks,(cells,tiles) in samples.items():
        x,y,z = ((cells+.5)*CELL).T
        centers = np.column_stack((y-origin_y,origin_x-x,z))
        keep = directional_cells(centers,CELL,endpoints[:ticks+1],plan["padding"]+plan["required"])
        tighter[ticks] = (cells[keep],tiles)
    return tighter, dict(denseStates=len(qpos), maximumDeviationM=deviation,
                         elapsedMs=round(1000*(time.perf_counter()-started),1))


def summary(result):
    return dict(state=result.state, volume=result.volume.counts(), floor=result.floor.counts())


def occupied_extent(cells, mask):
    blocked = cells[mask]
    return None if not len(blocked) else [
        (blocked.min(axis=0)*CELL).round(3).tolist(),
        ((blocked.max(axis=0)+1)*CELL).round(3).tolist(),
    ]


def preview_report(world, samples, initial, plane, views):
    """Measure blind spots in previewed motions with the gate's masks intact."""
    static_outer = set(map(tuple,initial))
    interior = set(map(tuple,samples[25][0][collision_interior(world,samples[25][0])]))
    assert interior <= static_outer, "A collider interior fell outside its sampled outer bounds."
    report = {}
    for ticks, (cells,tiles) in samples.items():
        result = assess_increment(cells,tiles,plane,views,age=0.)
        if result.state == "stale":
            raise ValueError("Preview comparison exceeded the camera processing budget.")
        body = np.array([tuple(cell) in interior for cell in cells],dtype=bool)
        outside = np.array([tuple(cell) not in static_outer for cell in cells],dtype=bool)
        unseen = ~(result.volume.free | result.volume.occupied)
        parts = dict(insideCollisionShape=int((unseen & body).sum()),
                     outsideInitialCollisionBounds=int((unseen & outside).sum()),
                     insideBoundsOutsideKnownInterior=int((unseen & ~(body | outside)).sum()))
        assert sum(parts.values()) == result.volume.counts()["unseen"]
        report[ticks] = dict(summary(result),totalCollisionInterior=int(body.sum()),
                             totalOutsideInitialBounds=int(outside.sum()),unseen=parts)
    return report


def native_fixture_preview(probe, world, target, location):
    room = probe["ProbeRoom"](world.robot,obstacle=probe["Obstacle"](*location,probe["BOTTLE_RADIUS"]))
    shadow = probe["World"](world.robot,"bowl",room=room)
    shadow.actor = world.actor
    shadow.previous = world.previous.copy()
    shadow.command = world.command.copy()
    shadow.target = world.target.copy()
    shadow.impulse, shadow.force = world.impulse, world.force
    shadow.touched, shadow.hit_table = world.touched, world.hit_table
    shadow.m.geom("floor").friction[:] = world.m.geom("floor").friction
    for field in ("qpos","qvel","qacc_warmstart","ctrl"):
        getattr(shadow.d,field)[:] = getattr(world.d,field)
    shadow.d.time = world.d.time
    mj.mj_forward(shadow.m,shadow.d)
    error = None
    try:
        for _ in range(25):
            probe["command"](shadow,0.,target)
    except ValueError as exc:
        error = str(exc)
    names = [shadow.m.geom(int(index)).name for first, second in shadow.d.contact.geom
             for index in (first,second) if index in shadow.room_geoms]
    return dict(contacts=sorted(set(names)),error=error,seconds=round(float(shadow.d.time-world.d.time),3))


def run(browser, args, robot, side, probe, pixels, plan, view_names, anchor, fixed=None):
    kitchen = layout()
    plane = kitchen["plane"]
    case = next(c for c in plan["scenes"] if c["robot"] == robot and c["selected"]
                and (c["layout"],side) in (("left","right"),("right","left")))
    selected = case["selected"]
    world = probe["World"](robot,"bowl",room=probe["ProbeRoom"](robot))
    probe["reset"](world,args.seed,anchor["robotXY"])
    target = world.room.native(probe["waypoints"](selected["offset"],selected["entry"])[0])
    identity = dict(run=f"{robot}-{side}-{args.seed}",room_revision=kitchen["revision"],scene_version=0)
    prior = None
    output = []
    chosen = None if fixed is None else set(fixed)
    calibration = None
    for phase in ("held", "advanced"):
        stamp = SurveyAnchor.capture(world,**identity)
        pose = camera(world.room,world.d)
        base_xy = world.room.xy(world.d.qpos)
        samples, initial, qpos, geometry = sampled_increment(probe,world,target,plan,plane,args)
        volume, floor = samples[25]
        tighter, geometry_check = directional_preview(world,geometry,qpos,samples,plan) if args.directional_sweep else ({},None)
        mounted = body_camera_views(world,plane,expanded=bool(args.choose_mounts)) if args.body_mounts else None
        if args.hybrid_mounts:
            previous = pixels["orientations"](dict(pose=pose,robotXY=base_xy),robot,plane,True)
            mounted = combine_views(mounted,[view for view in previous if view["name"] in view_names])
        if args.choose_mounts and chosen is None:
            scout = pixels["survey"](browser,robot,dict(pose=pose,robotXY=base_xy),args.url,
                                     scenes=("clear",),mounted=mounted)
            if scout["mapRevision"] != stamp.room_revision:
                raise ValueError("Mount calibration needs the registered room.")
            frames = scout["staticSurvey"]["clear"]
            raw = [view for frame in frames for view in pixels["decode"](frame)]
            corrected,mask_counts = mask_robot_depth(world,raw,plane)
            calibration_volume = tighter[25][0] if args.directional_sweep else volume
            support = survey_view_support(calibration_volume,floor,plane,corrected)
            weights = np.r_[np.ones(len(calibration_volume),int),np.full(len(floor),8)]
            eyes = np.asarray([v[0]["eye"] for v in corrected])
            indices,supported = choose_survey_views(eyes,support,weights,args.choose_mounts)
            _,possible = choose_survey_views(eyes,support,weights,len(mounted))
            single = support.any(axis=0)
            if len(indices)<2:
                raise ValueError("The proposed mounts supply no separated view pair.")
            chosen = {mounted[index]["name"] for index in indices}
            def counts(mask):
                return dict(volumeCells=int(mask[:len(calibration_volume)].sum()),
                            floorTiles=int(mask[len(calibration_volume):].sum()))
            calibration = dict(candidates=len(mounted),selected=sorted(chosen),masked=mask_counts,
                               rankedVolumeCells=len(calibration_volume),
                               chosenCoverage=counts(supported),allPaired=counts(possible),
                               singleOnly=counts(single & ~possible),unseen=counts(~single))
            print(robot,side,"mount calibration",calibration["chosenCoverage"],calibration["allPaired"],
                  calibration["selected"],flush=True)
        if chosen is not None:
            mounted = [view for view in mounted if view["name"] in chosen]
            if len(mounted)!=len(chosen):
                raise ValueError("The selected lenses must exist at the measured pose.")
        directions = [view["name"] for view in mounted] if mounted is not None else view_names
        many = pixels["survey"](browser,robot,dict(pose=pose,robotXY=base_xy),args.url,True,
                                scenes=("clear","near-"+side),
                                view_names=None if mounted is not None else view_names,mounted=mounted)
        if args.survey_output is not None:
            args.survey_output.mkdir(parents=True,exist_ok=True)
            (args.survey_output/f"{robot}-{side}-{phase}.sensors").write_text(json.dumps(many))
        if many["mapRevision"] != stamp.room_revision:
            raise ValueError("Camera and native sweep were registered in different rooms.")
        row = dict(phase=phase, position=base_xy, simulatedSeconds=stamp.seconds, cases={})
        if geometry_check is not None:
            row["directionalSweep"] = geometry_check
        if mounted is not None:
            row["lenses"] = mounted
        for index, (scene, frames) in enumerate(many["staticSurvey"].items()):
            state = {**identity,"scene_version": index}
            captured = SurveyAnchor.capture(world,**state)
            raw = [view for frame in frames for view in pixels["decode"](frame)]
            age = frames[-1]["capturedMs"]*.001
            reference = assess_increment(volume,floor,plane,raw,age=age)
            started = time.perf_counter()
            adjusted, masked = assess_bound_increment(world,volume,floor,plane,raw,captured=captured,age=age,**state)
            elapsed = round((time.perf_counter()-started+age)*1000,1)
            assert SurveyAnchor.capture(world,**state) == captured
            if index:
                assert adjusted.state != "clear", "Nearby intrusion cleared the native sweep."
            if scene == "clear":
                stale, hits = assess_bound_increment(world,volume,floor,plane,raw,captured=captured,age=MAX_AGE+.01,**state)
                assert stale.state == "stale" and not hits
                changed, hits = assess_bound_increment(world,volume,floor,plane,raw,captured=captured,age=age,
                                                       **{**state,"scene_version": 1})
                assert changed.state == "unverified" and not hits
                if prior is not None:
                    old, hits = assess_bound_increment(world,volume,floor,plane,prior[1],captured=prior[0],age=.01,**state)
                    assert old.state == "unverified" and not old.volume.free.any() and not old.floor.free.any() and not hits
                    row["oldPose"] = old.state
                prior = (captured,raw)
            row["cases"][scene] = dict(original=summary(reference),bodyMasked=summary(adjusted),
                                      occludedPixels=sum(masked),perEye=masked,msIncludingCapture=elapsed,
                                      occupiedVolume=occupied_extent(volume,adjusted.volume.occupied),
                                      occupiedFloor=occupied_extent(floor,adjusted.floor.occupied))
            if index:
                row["cases"][scene]["nativeFixturePreview"] = native_fixture_preview(probe,world,target,pixels["SCENES"][scene])
            if args.compare_increments or (args.compare_mesh and scene == "clear"):
                started = time.perf_counter()
                exact, exact_counts = mask_robot_depth(world,raw,plane,exact=args.compare_mesh)
                mesh_ms = round(1000*(time.perf_counter()-started),1)
                usable = [(pose,depth) for pose,depth in exact if ((depth >= 100) & (depth <= 5000)).any()]
                if args.compare_mesh and scene == "clear":
                    envelope, _ = mask_robot_depth(world,raw,plane)
                    exposed = sum(np.count_nonzero((other == 0) & (fast != 0)) for (_,other),(_,fast)
                                  in zip(exact,envelope,strict=True))
                    assert exposed == 0, "The enclosing body missed a visible geometric intersection."
                    static = assess_increment(volume,floor,plane,usable,age=0.)
                    row["cases"][scene]["meshComparison"] = dict(meshMs=mesh_ms, meshOccludedPixels=sum(exact_counts),
                                                                revealedPixels=int(exposed), staticAssessment=summary(static))
                # The offline comparison excludes ray timing for every horizon.
                if args.compare_increments:
                    row["cases"][scene]["preview"] = preview_report(world,samples,initial,plane,usable)
                if args.directional_sweep:
                    row["cases"][scene]["directionalPreview"] = preview_report(world,tighter,initial,plane,usable)
        output.append(row)
        print(robot,side,phase,[(scene,t["original"]["state"],t["bodyMasked"]["state"],t["occludedPixels"])
                                for scene,t in row['cases'].items()],flush=True)
        if phase == "held":
            # Move only this independent calibration trial to obtain a real
            # second joint pose. This is not an authorization from either survey.
            for _ in range(10):
                probe["command"](world,0.,target)
    return dict(robot=robot,side=side,directions=directions,calibration=calibration,poses=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--robots", nargs="+", choices=("g1","go2"), default=["g1","go2"])
    parser.add_argument("--sides", nargs="+", choices=("left","right"), default=["left","right"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-mesh", action="store_true")
    parser.add_argument("--compare-increments",action="store_true",help="Separate already-occupied and unseen space in shorter previews")
    parser.add_argument("--directional-sweep",action="store_true",help="Check tighter sweep bounds against dense native states")
    parser.add_argument("--body-mounts",action="store_true",help="Use single lenses on alternative native body mounts")
    parser.add_argument("--choose-mounts",type=int,choices=range(2,15),
                        help="Calibrate on the held pose then retest that fixed subset")
    parser.add_argument("--hybrid-mounts",action="store_true",
                        help="Include earlier simulated viewpoints in the mount ranking")
    parser.add_argument("--fixed-mounts-from",type=Path,help="Use the same selected lenses from an earlier audit")
    parser.add_argument("--survey-output",type=Path,help="Save the registered camera packets for later analysis")
    parser.add_argument("--source", type=Path, default=Path(".morpheus/training/browser/vision/detour-camera-survey-final"))
    parser.add_argument("--calibration", type=Path, default=Path(".morpheus/training/detour"))
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/detour/motion-coverage.json"))
    args = parser.parse_args()
    if args.directional_sweep:
        args.compare_increments = True
    if args.choose_mounts and not args.body_mounts:
        parser.error("--choose-mounts requires --body-mounts")
    if args.hybrid_mounts and not args.choose_mounts:
        parser.error("--hybrid-mounts requires --choose-mounts")
    if args.fixed_mounts_from and not args.choose_mounts:
        parser.error("--fixed-mounts-from requires --choose-mounts")
    torch.set_num_threads(1)
    here = Path(__file__).parent
    probe = runpy.run_path(str(here/"vision-detour-probe.py"))
    pixels = runpy.run_path(str(here/"vision-detour-survey-browser.py"))
    pixels.update(runpy.run_path(str(here/"vision-detour-camera-audit.py")))
    plan = json.loads((args.calibration/"preflight.json").read_text())
    if plan["mapRevision"] != layout()["revision"]:
        raise ValueError("The detour plan needs the current kitchen revision.")
    names = {(r["robot"],r["side"]):r["selected"] for r in json.loads((args.calibration/"ray-mount-repeat.json").read_text())}
    fixed = {}
    if args.fixed_mounts_from:
        prior = json.loads(args.fixed_mounts_from.read_text())
        if prior["roomRevision"]!=plan["mapRevision"]:
            raise ValueError("The fixed lenses need the current registered room.")
        fixed = {(case["robot"],case["side"]):case["directions"] for case in prior["reports"]}
    reports = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        for robot in args.robots:
            anchor = json.loads((args.source/(robot+".sensors")).read_text())["clear"][0]
            for side in args.sides:
                chosen = fixed[(robot,side)] if fixed else None
                reports.append(run(browser,args,robot,side,probe,pixels,plan,names[robot,side],anchor,chosen))
        browser.close()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(dict(roomRevision=plan["mapRevision"], reports=reports),indent=2))
