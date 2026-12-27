"""Measure whether a displaced camera can see past a real rendered prop."""

import argparse
import base64
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from playwright.sync_api import sync_playwright
from vision_fixtures import choose_menu_option

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import (LOOKALIKE_PROBE_OFFSETS, SIDE_OFFSETS, Detector, Observation, SideView, broad_or_joined,
                                      camera_rays, decode_depth, foreground, has_consistent_silhouettes, in_corridor,
                                      locate_box, registered_side_parts)
from pipeline.training.vision_match import EXAMPLE_LABEL, Example


OFFSETS = (0., -.08, .08, -.16, .16, -.24, .24)
TARGET_Y = 1.8
BLOCKER_Y = (.60, 1.05, 1.30)
BLOCKER_X = (1.79, 1.86, 1.93, 2.02, 2.11, 2.18, 2.25, 2.32, 2.39)


def range_image(encoded):
    return decode_depth(base64.b64decode(encoded))


def biased_range(encoded, mm):
    depth = range_image(encoded).astype(np.int32)
    valid = (depth>=100)&(depth<=5000)
    depth[valid] = np.clip(depth[valid]+mm,100,5000)
    return base64.b64encode(depth.astype("<u2").tobytes()).decode()


def floor_patch(encoded, pose, plane, site, *, restored_sites=(), lateral=.11):
    depth = range_image(encoded).copy()
    i,j = np.nonzero((depth>=100)&(depth<=5000))
    eye,rays = camera_rays(pose,i,j)
    points = eye+rays*depth[i,j,None]*.001
    height = points[:,2]-points[:,:2]@plane[:2]-plane[2]
    near = (np.abs(points[:,:2]-site)<[lateral,.11]).all(axis=1)
    cut = near&(np.abs(height)<.035)
    for restored in restored_sites:
        # Preserve original sensor rays around the 8 cm witness disk, with
        # margin for pixel centres and the slightly sloped scanned floor.
        cut &= np.linalg.norm(points[:,:2]-restored,axis=1)>.16
    return depth,i[cut],j[cut],int(np.count_nonzero(near&(height>.05)))


def fault_supplemental_patch(encoded, pose, plane, site, fault):
    depth = range_image(encoded).copy()
    i,j = np.indices(depth.shape)
    eye,rays = camera_rays(pose,i.ravel(),j.ravel())
    distance = np.zeros(len(rays))
    slope = rays[:,2]-rays[:,:2]@plane[:2]
    np.divide(plane[2]+eye[:2]@plane[:2]-eye[2],slope,out=distance,where=slope<-.001)
    points = eye[:2]+rays[:,:2]*distance[:,None]
    # Address each projected ground ray, including those where this angle
    # measured a nearer surface. Cover boundary pixels across the two eyes.
    patch = ((np.abs(points-site)<.17).all(axis=1)&(distance>.1)&(distance<4.4)).reshape(depth.shape)
    biased = np.rint(1000*(distance.reshape(depth.shape)[patch]+.6)).astype("<u2")
    depth[patch] = biased if fault=="conflict" else 0
    return depth,int(patch.sum())


def foreground_occlusion(observations, views, depth, pose, last_target):
    """Detect a distinct nearer surface along rays from the observed target."""
    nearby = [o for o in observations if np.linalg.norm(o.xy-last_target)<=.12]
    if len(nearby)!=1:
        return [0,0]
    target = nearby[0]
    eye,look,right = (np.asarray(pose[key]) for key in ("eye","look","right"))
    rows,cols = target.pixels
    origin,rays = camera_rays(pose,rows,cols)
    points = origin + rays*depth[rows,cols,None]*.001
    size = depth.shape[0]
    counts = []
    for view in views:
        relative = points-(eye+view.offset*right)
        axial = relative@look
        scale = size/(2*math.tan(math.radians(pose["fov"]/2))*np.maximum(axial,.1))
        rr = np.floor(size/2-(relative@np.cross(right,look))*scale).astype(int)
        cc = np.floor(size/2+(relative@right)*scale).astype(int)
        valid = (axial>.1)&(rr>=0)&(rr<size)&(cc>=0)&(cc<size)
        rr,cc,axial = rr[valid],cc[valid],axial[valid]
        distinct = np.zeros_like(depth,dtype=bool)
        for part in view.parts:
            if np.linalg.norm(np.median(part.xy,axis=0)-last_target)>.24:
                distinct[part.rows,part.cols] = True
        ranges = view.depth[rr,cc]
        nearer = distinct[rr,cc] & (ranges>=100) & (ranges<=5000) & (ranges<1000*axial-60.)
        counts.append(int(nearer.sum()))
    return counts


def target_registered(observations, center_parts, sides, depths, pose, last_target):
    """Check the proposed target while leaving unrelated surfaces for route checks."""
    if any(np.array_equal(a,b) for i,a in enumerate(depths) for b in depths[:i]):
        return False
    selected = [(obs,part) for obs,part in zip(observations,center_parts)
                if np.linalg.norm(obs.xy-last_target)<=.12]
    if len(selected)!=1 or broad_or_joined(selected[0][1]):
        return False
    target, _ = selected[0]
    matched = []
    for view in sides:
        nearby = [part for part in view.parts if np.linalg.norm(np.median(part.xy,axis=0)-target.xy)<=.12]
        if len(nearby)!=1 or broad_or_joined(nearby[0]):
            return False
        matched.append(nearby[0])
    return has_consistent_silhouettes(target,matched,depths,pose)


def sample_geometry(packet, pose, plane, clear, start, stop):
    depths = [range_image(packet["depthMm"]), *map(range_image,packet["sideDepthMm"])]
    empty = [range_image(clear["depthMm"]), *map(range_image,clear["sideDepthMm"])]
    right = np.asarray(pose["right"])
    clouds, covered = [], []
    for offset, depth, clean in zip((0., *SIDE_OFFSETS), depths, empty, strict=True):
        view = dict(pose, eye=np.asarray(pose["eye"])+offset*right)
        clouds.append(foreground(view,plane,depth).components())
        target = foreground(view,plane,clean)
        pixels = (target.rows,target.cols)
        hidden = (depth[pixels]>=100) & (clean[pixels].astype(int)-depth[pixels]>60)
        assert len(hidden)>=12, "The clear reference must contain the target"
        covered.append(float(hidden.mean()))

    observations = []
    for part in clouds[0]:
        box = part.bounds()
        if box is None or (xy := locate_box(box,part)) is None:
            break
        observations.append(Observation(xy,box,.42,np.array([1.]),"surface",
                                        surface=part.xy,pixels=(part.rows,part.cols)))
    sides = tuple(SideView(delta,depth,parts) for delta,depth,parts in
                  zip(SIDE_OFFSETS,depths[1:],clouds[1:],strict=True))
    pairs = registered_side_parts(observations,sides) if len(observations)==len(clouds[0]) else None
    registered = pairs is not None and all(
        has_consistent_silhouettes(obs,parts,depths,pose)
        for obs,parts in zip(observations,pairs,strict=True))
    # The fixture knows which surface is the nearer prop. The live worker
    # must recover that distinction from pixels and maintain its route vetoes.
    obstacle = any(in_corridor(part.xy[part.xy[:,1]<1.50],start,stop)
                   for components in clouds for part in components)
    reference = foreground(pose,plane,empty[0]).components()
    assert len(reference)==1
    last_target = locate_box(reference[0].bounds(),reference[0])
    occluders = foreground_occlusion(observations,sides,depths[0],pose,last_target)
    localized = target_registered(observations,clouds[0],sides,depths,pose,last_target)
    return dict(covered=covered, components=[len(parts) for parts in clouds],
                registered=registered,targetRegistered=localized,
                routeObstruction=obstacle,foregroundOcclusion=occluders)


def recoverable_views(views, proof="registered"):
    baseline, *alternates = views
    if max(baseline["covered"])<.005 or baseline["registered"]:
        return []
    return [index for index,view in enumerate(alternates,1)
            if view[proof] and max(view["covered"])<.005]


def infer(detector, packet, pose, example):
    return detector.infer(base64.b64decode(packet["jpeg"]),range_image(packet["depthMm"]),pose,example)


def recognized(detector, packet, pose, example):
    observations = infer(detector,packet,pose,example)
    return [dict(xy=obs.xy.tolist(),similarity=obs.similarity) for obs in observations
            if obs.label==EXAMPLE_LABEL and obs.eligible]


def inconsistent_depth(packet, pose, plane):
    """Shift the test target's measured rays in one side camera by 8 cm."""
    left,right = packet["sideDepthMm"]
    depth = range_image(right).copy()
    eye = np.asarray(pose["eye"])+SIDE_OFFSETS[1]*np.asarray(pose["right"])
    parts = foreground(dict(pose,eye=eye),plane,depth).components()
    target = next(part for part in parts if np.median(part.xy[:,1])>1.5)
    depth[target.rows,target.cols] += 80
    right = base64.b64encode(depth.tobytes()).decode()
    return dict(packet,sideDepthMm=[left,right]),len(target.rows)


def scan(browser, url, frame, asset, detector, positions=None, lift=0.):
    page = browser.new_page(viewport={"width":520,"height":520})
    stub = url+"/__morpheus_occlusion_survey"
    page.route(stub,lambda route:route.fulfill(content_type="text/html",body="<!doctype html><div id='camera'></div>"))
    if positions is None:
        positions = [(x,y) for y in BLOCKER_Y for x in BLOCKER_X]
    pose = frame["pose"]
    mounts = [(offset,0.) for offset in OFFSETS]
    if lift:
        mounts.extend((offset,lift) for offset in (0.,-.16,.16))
    poses = [dict(pose,eye=(np.asarray(pose["eye"])+offset*np.asarray(pose["right"])+[0.,0.,height]).tolist())
             for offset,height in mounts]
    try:
        page.goto(stub)
        kitchen = page.request.get(url+"/api/training/vision/room").json()
        page.evaluate("""async ({map, asset, poses, offsets, targetY}) => {
          const {createView} = await import('/src/vision-scene.ts');
          const host = document.querySelector('#camera');
          let error;
          const camera = createView(host, map, message => { error = message; });
          await camera.prop(asset);
          await camera.prop('WaterBottle', undefined, 1);
          camera.place(targetY, false);
          for (let i=0; i<600 && !host.querySelector('canvas[data-kitchen="ready"]'); i++) {
            if (error) throw Error(error);
            await new Promise(resolve => requestAnimationFrame(resolve));
          }
          window.morpheusSurvey = async ([x,y,replacement]) => {
            camera.place(y, x===null, 1, x ?? 2.02);
            if (replacement) await camera.prop(replacement, undefined, 2);
            camera.place(targetY, Boolean(replacement), 0);
            camera.place(targetY, !replacement, 2);
            return poses.map(pose => {
              camera.pose(pose);
              const packet = camera.capture(offsets);
              if (!packet) throw Error(error ?? 'Depth survey interrupted');
              return packet;
            });
          };
        }""",dict(map=kitchen,asset=asset,poses=poses,offsets=SIDE_OFFSETS,targetY=TARGET_Y))
        empty = page.evaluate("position => window.morpheusSurvey(position)",[None,1.])
        start, stop = frame["robotXY"][1], TARGET_Y-frame["standoff"]
        clear_controls = [sample_geometry(packet,view,kitchen["plane"],packet,start,stop)
                          for packet,view in zip(empty,poses,strict=True)]
        assert not any(any(view["foregroundOcclusion"]) for view in clear_controls)
        if detector is not None:
            samples = infer(detector,empty[0],poses[0],Example())
            assert len(samples)==1 and samples[0].appearance is not None and samples[0].appearance.usable
            example = Example(samples[0].appearance)
        rows = []
        for x,y in positions:
            packets = page.evaluate("position => window.morpheusSurvey(position)",[x,y])
            measurements = [sample_geometry(packet,view,kitchen["plane"],clean,start,stop)
                            for packet,view,clean in zip(packets,poses,empty,strict=True)]
            row = dict(x=x,y=y,views=measurements)
            choices = recoverable_views(measurements) or recoverable_views(measurements,"targetRegistered")
            if detector is not None and choices:
                # Select the nearest successful camera position by depth before
                # consulting appearance. The recognition label cannot rank views.
                index = choices[0]
                substitute = "ToyCar" if asset=="Avocado" else "Avocado"
                lookalike_packets = page.evaluate("position => window.morpheusSurvey(position)",[x,y,asset])
                replaced_packets = page.evaluate("position => window.morpheusSurvey(position)",[x,y,substitute])
                row["recognition"] = dict(offset=mounts[index][0],height=mounts[index][1],
                    strictRegistration=measurements[index]["registered"],
                    before=recognized(detector,packets[0],poses[0],example),
                    shifted=recognized(detector,packets[index],poses[index],example),
                    duplicate=recognized(detector,lookalike_packets[index],poses[index],example),
                    substitute=recognized(detector,replaced_packets[index],poses[index],example))
                if measurements[index]["targetRegistered"]:
                    changed,count = inconsistent_depth(packets[index],poses[index],kitchen["plane"])
                    shifted = sample_geometry(changed,poses[index],kitchen["plane"],empty[index],start,stop)
                    copied = dict(packets[index],sideDepthMm=[packets[index]["sideDepthMm"][0]]*2)
                    repeated = sample_geometry(copied,poses[index],kitchen["plane"],empty[index],start,stop)
                    row["invalidDepth"] = dict(shiftedPixels=count, shiftedAccepted=shifted["targetRegistered"],
                                               duplicatedAccepted=repeated["targetRegistered"])
            rows.append(row)
        return dict(mapRevision=kitchen["revision"],robotXY=frame["robotXY"],target=asset,
                    mounts=mounts,stop=stop,rows=rows)
    finally:
        page.close()


def summarize(rows,mounts):
    counts = Counter()
    for case in rows:
        baseline = case["views"][0]
        if max(baseline["covered"])<.005 or baseline["registered"]:
            continue
        counts["baselineOccluded"] += 1
        strict = recoverable_views(case["views"])
        target_only = recoverable_views(case["views"],"targetRegistered")
        if target_only and not strict:
            counts["targetOnlyRecovered"] += 1
        if strict:
            counts["alternateClearSilhouette"] += 1
            lateral = [index for index in strict if not mounts[index][1]]
            if not lateral:
                counts["onlyElevatedRecovered"] += 1
            if baseline["routeObstruction"]:
                counts["routeVetoRetained"] += 1
            left,right = baseline["foregroundOcclusion"]
            if max(left,right)>=6 and abs(left-right)>=3:
                counts["nearerSurfaceNominatedDirection"] += 1
                desired = 1 if left>right else -1
                if any(mounts[index][0]*desired>0 for index in lateral):
                    counts["nominatedDirectionRecovered"] += 1
    return counts


def verify_held_review(browser, url, robot, blocker, detector, *, inspect=False, fault=False,
                       footprint=False, expire_footprint=False, supplement=False, failure_trace=None,
                       missing_side=0, held_after=.15, hide_target=False, return_obstacle=False,
                       required_dropout=None, recover_first=None, witnessed_lookalike=False,
                       restore_witness_patch=False, shift_witness_patch=False, biased_lid=None):
    """Keep the actual controller held and measure other views at its last pose."""
    page = browser.new_page(viewport={"width":1000,"height":820})
    replies = []
    stage = False
    expire_inspection = False
    move_after_confirmation = False
    replay_inspection = False
    front_packet = preview_jpeg = replayed_pose = None
    missing_floor = False
    supplemental_fault = "copy"
    fault_required_eyes = False
    fault_target = False
    return_armed = returned = False
    empty_probe_armed = False
    empty_probe_packet = None
    bias_mm = 0
    biased_captures = {}
    restored_sites = ()
    fix_sensor_hole = False
    sensor_hole = None
    witness_approval = None
    expire_front = False
    blanked = {}
    cameras = {}
    floor_plane = None

    def record(response):
        nonlocal front_packet,preview_jpeg
        if response.url.endswith(("/vision/frame","/vision/inspect","/vision/resolve")) and response.ok:
            row = response.json()
            cameras[row["ticket"]] = row
            replies.append(row)
            if response.url.endswith("/vision/frame"):
                packet = response.request.post_data_json
                if packet["ticket"] in blanked:
                    row.update(blanked.pop(packet["ticket"]))
                if row.get("alternateReview"):
                    preview_jpeg = packet["jpeg"]
                elif row["state"]!="inspecting" and not row.get("inspectionPending"):
                    front_packet = packet

    def slider(name,value):
        page.locator(name).evaluate("""(el,v)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""", value)

    def place_third(asset, x, y):
        choose_menu_option(page,"#third-prop",asset)
        page.locator("#third-position").wait_for()
        slider("#third-position",y)
        slider("#third-crossing",x-2.02)

    def send_frame(route, packet):
        response=route.fetch(post_data=json.dumps(packet))
        current=response.json() if response.ok else {}
        if "ticket" in current:
            cameras[current["ticket"]]=current
        return response,current

    def relay_camera_reply(route):
        response,_ = send_frame(route,route.request.post_data_json)
        return route.fulfill(response=response)

    def inject(route):
        nonlocal stage,expire_inspection,move_after_confirmation,replay_inspection,replayed_pose,expire_front
        nonlocal return_armed,returned,empty_probe_armed,empty_probe_packet,sensor_hole
        if stage:
            stage=False
            slider("#move",TARGET_Y)
            place_third("WaterBottle",*blocker)
            if hide_target:
                page.get_by_role("button",name="Hide object",exact=True).click()
            time.sleep(1.15)
        if expire_inspection and replies and replies[-1]["state"]=="inspecting":
            expire_inspection=False
            time.sleep(1.15)
        if replay_inspection and replies and replies[-1]["state"]=="inspecting":
            replay_inspection=False
            replayed_pose=replies[-1]["pose"]
            packet=route.request.post_data_json
            repeated={key:front_packet[key] for key in packet if key!="ticket"}
            repeated["ticket"]=packet["ticket"]
            if hide_target:
                page.get_by_role("button",name="Show object",exact=True).click()
            response,_ = send_frame(route,repeated)
            return route.fulfill(response=response)
        if move_after_confirmation and replies and replies[-1].get("inspectionPending"):
            move_after_confirmation=False
            slider("#move",1.55)
        if missing_floor:
            if expire_front:
                expire_front=False
                time.sleep(1.15)
            packet = route.request.post_data_json
            if empty_probe_packet is not None:
                repeated=dict(empty_probe_packet,ticket=packet["ticket"])
                empty_probe_packet=None
                empty_probe_armed=False
                blanked[packet["ticket"]]=dict(replayedEmptyProbe=True)
                response,_ = send_frame(route,repeated)
                return route.fulfill(response=response)
            camera = cameras[packet["ticket"]]
            pose = camera["pose"]
            if bias_mm:
                measured = [packet["depthMm"],*packet["sideDepthMm"]]
                packet["depthMm"] = biased_range(packet["depthMm"],bias_mm)
                packet["sideDepthMm"] = [biased_range(value,bias_mm) for value in packet["sideDepthMm"]]
                blanked[packet["ticket"]] = dict(sharedDepthBiasMm=bias_mm,witnessCaptureEye=pose["eye"])
                response,row = send_frame(route,packet)
                if "seq" in row and len(biased_captures)<32:
                    biased_captures[str(row["seq"])] = np.stack([range_image(value) for value in measured])
                return route.fulfill(response=response)
            def shifted(offset):
                return dict(pose,eye=np.asarray(pose["eye"])+offset*np.asarray(pose["right"]))

            depths = packet["sideDepthMm"]
            extra = len(packet["sideDepthMm"])==3
            fault = supplemental_fault if extra else None
            evidence = dict(supplementalCaptured=extra,supplementalFault=fault)
            if camera.get("lookalikeGap"):
                evidence["witnessCaptureEye"] = pose["eye"]
            blanked[packet["ticket"]] = evidence
            if fault_target:
                depth = range_image(packet["depthMm"]).copy()
                surface = foreground(pose,floor_plane,depth)
                target = (np.abs(surface.xy-[2.02,TARGET_Y])<[.23,.23]).all(axis=1)
                depth[surface.rows[target],surface.cols[target]] = 0
                packet["depthMm"] = base64.b64encode(depth.tobytes()).decode()
                evidence["missingTargetRays"] = int(np.count_nonzero(target))
            if fault_required_eyes:
                if required_dropout=="center":
                    depth,i,j,_ = floor_patch(packet["depthMm"],pose,floor_plane,blocker)
                    depth[i,j] = 0
                    packet["depthMm"] = base64.b64encode(depth.tobytes()).decode()
                    evidence["missingRequiredRays"] = [len(i)]
                else:
                    counts = []
                    for index,offset in enumerate(SIDE_OFFSETS):
                        depth,i,j,_ = floor_patch(depths[index],shifted(offset),floor_plane,blocker)
                        depth[i,j] = 0
                        depths[index] = base64.b64encode(depth.tobytes()).decode()
                        counts.append(len(i))
                    evidence["missingRequiredRays"] = counts
                if extra:
                    _,i,_,_ = floor_patch(depths[2],shifted(camera["sideOffsets"][2]),floor_plane,blocker)
                    evidence["supplementalPatchReturns"] = len(i)
                response,_ = send_frame(route,packet)
                return route.fulfill(response=response)
            depth,i,j,occupied = floor_patch(depths[missing_side],shifted(SIDE_OFFSETS[missing_side]),
                                             floor_plane,blocker,restored_sites=restored_sites,
                                             lateral=.24 if fix_sensor_hole else .11)
            if fix_sensor_hole:
                if sensor_hole is None:
                    sensor_hole = (i,j)
                i,j = sensor_hole
                evidence["fixedWitnessHole"] = len(i)
            depth[i,j] = 0
            depths[missing_side] = base64.b64encode(depth.tobytes()).decode()
            evidence.update(missingInspectedFloor=len(i),missingFloorSide=missing_side)
            if returned:
                evidence["returnedObstacleRays"]=occupied
            if fault=="copy":
                packet["sideDepthMm"][2] = packet["sideDepthMm"][1-missing_side]
            elif fault=="jitter":
                source=range_image(packet["sideDepthMm"][1-missing_side]).astype(np.int32)
                noise=np.random.default_rng(replies[-1]["seq"]).integers(-8,9,size=source.shape)
                noisy=np.where((source>=108)&(source<=4992),source+noise,source).astype("<u2")
                packet["sideDepthMm"][2] = base64.b64encode(noisy.tobytes()).decode()
            elif fault in ("conflict","gap"):
                extra_pose=shifted(camera["sideOffsets"][2])
                faulty,count=fault_supplemental_patch(depths[2],extra_pose,floor_plane,blocker,fault)
                evidence["faultedSupplementalRays"]=count
                packet["sideDepthMm"][2]=base64.b64encode(faulty.tobytes()).decode()
            # Record the issued pose before the browser receives its ticket.
            # Playwright response events can arrive after the next capture.
            response,current=send_frame(route,packet)
            if (empty_probe_armed and current.get("lookalikeProbe") and not current.get("detections")
                    and current.get("lookalikeEmptyViews",1)==1):
                empty_probe_packet=packet
            if return_armed and current.get("state")=="searching" and not current.get("inspectionPending"):
                # Wait for the prop to enter the rendered scene before
                # releasing the clearance reply to the camera loop.
                return_armed=False
                place_third("WaterBottle",*blocker)
                page.evaluate("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
                returned=True
                evidence["returningObstacle"]=True
            return route.fulfill(response=response)
        return relay_camera_reply(route)

    def wait(condition, label):
        deadline = time.monotonic()+45
        while time.monotonic()<deadline:
            page.wait_for_timeout(50)
            if replies and condition(replies[-1]):
                return replies[-1]
        raise AssertionError((robot,blocker,label,replies[-1:]))

    def wait_for_record(condition, label):
        wait(lambda _:any(condition(row) for row in replies),label)
        return next(row for row in replies if condition(row))

    def approve_current(label, *, floor_restored=False):
        reviewed=wait(lambda r:(r["state"]=="review" and (not floor_restored or not r.get("missingRequiredRays")))
                      or r["seconds"]>stale["seconds"],label)
        assert reviewed["state"]=="review" and reviewed["seconds"]==stale["seconds"], reviewed
        page.get_by_role("button",name="Review object").click()
        with page.expect_response(lambda response: response.url.endswith("/vision/resolve") and response.ok) as approved:
            page.get_by_role("button",name="Confirm original").click()
        return approved.value.json()["seq"]

    def recover_witnessed_target():
        nonlocal fault_target,fault_required_eyes,expire_front,empty_probe_armed,restored_sites,fix_sensor_hole
        nonlocal bias_mm
        # Show the original at its last measured position with an identical
        # prop far enough away for the worker to witness both separately.
        slider("#move",1.60)
        place_third("Avocado",2.32,1.25)
        fault_target=False
        def placed_lookalike(row):
            examples=[d for d in row["detections"] if d["label"]==EXAMPLE_LABEL]
            return (row["state"]=="ambiguous" and len(examples)==2 and
                    any(np.linalg.norm(np.asarray(d["xy"])-[2.32,1.25])<.13 for d in examples))

        clash=wait(placed_lookalike,
                   "observe the original and the separate lookalike while floor depth is missing")
        assert min(clash["missingRequiredRays"])>=12 and clash["seconds"]==stale["seconds"], clash
        page.get_by_role("button",name="Hide object",exact=True).click()
        lone=wait(lambda r:r["seq"]>clash["seq"] and r.get("lookalikeOnly") and len(r["detections"])==1,
                  "recognize the witnessed lookalike after hiding the original")
        expire_front=True
        slider("#third-position",1.60)
        slider("#third-crossing",0.)
        expired=wait_for_record(lambda r:r["seq"]>lone["seq"] and r["state"]=="stale" and r.get("lookalikeGap"),
                                "expire a frame as the lookalike moves onto the original location")
        moved=wait(lambda r:r["seq"]>expired["seq"] and len(r["detections"])==1
                   and abs(r["detections"][0]["xy"][0]-2.02)<.12 and abs(r["detections"][0]["xy"][1]-1.55)<.12,
                   "see the moved lookalike at the old target location")
        assert moved.get("lookalikeGap"), moved
        fault_required_eyes=False
        held=wait(lambda r:r["seq"]>=moved["seq"]+4 and not r.get("missingRequiredRays"),
                  "hold the lookalike after required floor depth returns")
        assert held.get("lookalikeGap") and held["seconds"]==stale["seconds"], held
        assert all(r["state"]!="review" for r in replies if lone["seq"]<=r["seq"]<=held["seq"]), held
        if shift_witness_patch:
            fix_sensor_hole=True
            held=wait(lambda r:r.get("fixedWitnessHole",0)>=12 and r.get("lookalikeGap"),
                      "fix the right-camera dropout to the same sensor pixels for every angle")
        if biased_lid:
            choose_menu_option(page,"#distractor","local-second")
            page.get_by_role("button",name="Move into the path",exact=True).click()
            slider("#second-position",1.25)
            slider("#crossing",.30)
            bias_mm=50 if robot=="g1" else 120
        empty_probe_armed=not (restore_witness_patch or biased_lid)
        page.get_by_role("button",name="Remove third object").click()
        if biased_lid:
            first=wait(lambda r:r.get("sharedDepthBiasMm") and not r["detections"],"bias every range view while the lid remains")
            last=wait(lambda r:r["seq"]>=first["seq"]+6,"hold across shared range bias")
            biased=[r for r in replies if first["seq"]<=r["seq"]<=last["seq"] and r.get("sharedDepthBiasMm")]
            assert len(biased)>=7 and all(r["lookalikeGap"] and not r["lookalikeEmptyViews"] and not r["detections"]
                                         and r["seconds"]==stale["seconds"] for r in biased), biased
            bias_mm=0
            restored_sites=tuple(np.asarray(d["xy"]) for d in clash["detections"])
            empty_probe_armed=True
            choose_menu_option(page,"#distractor","")
        if restore_witness_patch:
            empty=wait(lambda r:r["seq"]>held["seq"] and not r["detections"],"remove both props while the right eye has a hole")
            still=wait(lambda r:r["seq"]>=empty["seq"]+len(LOOKALIKE_PROBE_OFFSETS)+1,
                       "keep the gap through the entire search while part of the empty site cannot be measured")
            assert still.get("lookalikeGap") and not still.get("lookalikeEmptyViews") and not still["detections"], still
            assert still["seconds"]==stale["seconds"] and still.get("missingInspectedFloor",0)>=12, still
            empty_probe_armed=True
            restored_sites=tuple(np.asarray(d["xy"]) for d in clash["detections"])
        wait(lambda _:any(r.get("replayedEmptyProbe") for r in replies),"send a copied empty view at the offset pose")
        replay=next(r for r in replies if r.get("replayedEmptyProbe"))
        assert replay["state"]=="replayed" and replay.get("lookalikeGap"), replay
        cleared=wait(lambda r:r["seq"]>replay["seq"] and not r["detections"] and not r.get("lookalikeGap"),
                     "measure both vacated object sites before reapproval")
        assert any(r.get("lookalikeProbe") for r in replies if replay["seq"]<r["seq"]<cleared["seq"]), cleared
        if shift_witness_patch:
            assert cleared.get("fixedWitnessHole")==held["fixedWitnessHole"], cleared
        slider("#move",1.90)
        page.get_by_role("button",name="Show object",exact=True).click()

    try:
        page.on("response",record)
        page.route("**/vision/frame",inject)
        page.route("**/vision/inspect",relay_camera_reply)
        page.route("**/vision/resolve",relay_camera_reply)
        page.goto(url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        if footprint:
            floor_plane=np.asarray(page.request.get(url+"/api/training/vision/room").json()["plane"])
        choose_menu_option(page,"#vision-robot",robot)
        page.locator(".vision-third summary").click()
        if biased_lid:
            page.get_by_label("Import a second GLB",exact=True).set_input_files(biased_lid)
            page.locator("#placement").wait_for()
            choose_menu_option(page,"#distractor","")
        slider("#move",1.6)
        page.get_by_role("button",name="Choose in camera",exact=True).click()
        page.get_by_role("button",name="Follow object 1",exact=True).click()
        active = wait(lambda r:r["state"]=="tracking" and r["seconds"]>=held_after,"initial target lock")
        stage=True
        stale = wait_for_record(lambda r:r["state"]=="stale" and r["seq"]>active["seq"],"expiry during occluder placement")
        held = wait(lambda r:r["seq"]>=stale["seq"]+6,"hold through new observations")
        assert not page.get_by_role("button",name="Review object").count(), held
        if inspect:
            button = page.get_by_role("button",name="Check another angle",exact=True)
            if fault:
                expire_inspection=True
                button.click()
                failed = wait(lambda r:"expired" in r.get("inspectionNotice",""),"rejection of an expired inspection")
                assert failed["pose"]==held["pose"] and not failed.get("alternateReview")
                assert not page.get_by_role("button",name="Confirm original").count()
            else:
                replay_inspection=True
            button.click()
            alternate = wait(lambda r:r.get("alternateReview"),"alternate target preview")
            assert alternate["pose"]!=held["pose"] and abs(alternate["detection"]["xy"][1]-TARGET_Y)<.12
            if not fault:
                assert replayed_pose is not None and alternate["pose"]!=replayed_pose
            page.locator(".vision-preview").wait_for()
            assert page.locator(".vision-preview").get_attribute("src")=="data:image/jpeg;base64,"+preview_jpeg
            assert page.request.post(url+"/api/training/vision/resolve",data={"ticket":held["ticket"]}).status==400
            move_after_confirmation=fault
            page.get_by_role("button",name="Confirm original").click()
            canonical = wait(lambda r:r.get("inspectionPending"),"return to the canonical camera")
            assert canonical["pose"]==held["pose"]
            if fault:
                invalid = wait(lambda r:"changed" in r.get("inspectionNotice",""),"reject a moved confirmed candidate")
                assert not invalid.get("inspectionPending") and invalid["replans"]==stale["replans"]
                slider("#move",TARGET_Y)
            else:
                checked = wait(lambda r:r["seq"]>=canonical["seq"]+5 and r.get("inspectionPending"),
                               "confirmed alternate still cannot advance through obstruction")
                assert checked["robotXY"]==stale["robotXY"] and checked["seconds"]==stale["seconds"]
            survey = None
        else:
            survey = scan(browser,url,held,"Avocado",detector,[blocker])
            assert recoverable_views(survey["rows"][0]["views"]), survey["rows"]
            assert survey["rows"][0]["recognition"]["shifted"]
        missing_floor = footprint
        if biased_lid:
            # Preposition the third slot while it is still a bottle. An
            # avocado briefly rendered at the original blocker site would
            # create a real second identity hold at the masked route patch.
            slider("#third-position",1.25)
            slider("#third-crossing",.30)
        page.get_by_role("button",name="Remove third object").click()
        if footprint:
            blank = wait(lambda r:r.get("missingInspectedFloor",0)>=12,"alternate obstacle site missing from a front depth eye")
            end = wait(lambda r:r["seq"]>blank["seq"]+7 or r["seconds"]>stale["seconds"],"hold with incomplete floor evidence")
            evidence = [r for r in replies if blank["seq"]<=r["seq"]<=end["seq"]]
            assert all(r["robotXY"]==stale["robotXY"] and r["seconds"]==stale["seconds"]
                       and r["goalY"]==stale["goalY"] for r in evidence), end
            assert any(r.get("inspectionObstacle") for r in evidence), evidence[-1]
            if supplement:
                assert sum(r.get("supplementalFault")=="copy" for r in evidence)>=3, evidence[-1]
                test_faults=() if required_dropout else ("jitter","conflict","gap")
                for test_fault in test_faults:
                    supplemental_fault=test_fault
                    first=wait(lambda r:r.get("supplementalFault")==test_fault,"faulted supplemental range")
                    last=wait(lambda r:r["seq"]>=first["seq"]+3 or r["seconds"]>stale["seconds"],
                              "hold with faulted supplemental depth")
                    assert last["seconds"]==stale["seconds"] and last.get("inspectionObstacle"), last
                    if test_fault!="jitter":
                        assert first.get("faultedSupplementalRays",0)>=12, first
                return_armed=return_obstacle
                fault_required_eyes=required_dropout is not None
                fault_target=recover_first is not None
                supplemental_fault=None
                if fault_required_eyes:
                    before_dropout=replies[-1]["seq"]
                    first=wait(lambda r:r.get("missingRequiredRays") or r["seconds"]>stale["seconds"],
                               "lose required floor depth while the supplemental view is live")
                    last=wait(lambda r:r["seq"]>=first["seq"]+6 or r["seconds"]>stale["seconds"],
                              "hold despite independent fourth view")
                    assert last["seconds"]==stale["seconds"], last
                    samples=[r for r in replies if before_dropout<r["seq"]<=last["seq"] and r.get("missingRequiredRays")]
                    assert any(r.get("supplementalPatchReturns",0)>=12 for r in samples), last
                    if recover_first is None:
                        assert sum(r.get("inspectionObstacle") and r["sideOffsets"]==list(SIDE_OFFSETS)
                                   and min(r["missingRequiredRays"])>=12 for r in samples)>=4, last
                        fault_required_eyes=False
                    else:
                        assert sum(r.get("missingTargetRays",0)>=12 and min(r["missingRequiredRays"])>=12
                                   and r["sideOffsets"]==list(SIDE_OFFSETS) for r in samples)>=4, last
                        assert not last.get("inspectionPending"), last
                        if witnessed_lookalike:
                            recover_witnessed_target()
                        elif recover_first=="target":
                            fault_target=False
                            approval=approve_current("review the returned target while required floor depth is missing")
                            def after_approval(row):
                                return row["seq"]>approval and (row.get("inspectionObstacle") or row["seconds"]>stale["seconds"])

                            wait(lambda _:any(after_approval(row) for row in replies),"withhold motion even after the target is approved")
                            floor_veto=next(row for row in replies if after_approval(row))
                            assert floor_veto["seconds"]==stale["seconds"] and min(floor_veto["missingRequiredRays"])>=12, floor_veto
                            fault_required_eyes=False
                        else:
                            fault_required_eyes=False
                            floor_only=wait(lambda r:r.get("missingTargetRays",0)>=12 and not r.get("missingRequiredRays"),
                                            "restore the floor while target depth remains missing")
                            target_veto=wait(lambda r:r["seq"]>=floor_only["seq"]+4 or r["seconds"]>stale["seconds"],
                                             "withhold motion while the target has no depth")
                            assert (target_veto["seconds"]==stale["seconds"] and target_veto.get("missingTargetRays",0)>=12
                                    and target_veto["sideOffsets"]==list(SIDE_OFFSETS)), target_veto
                            fault_target=False
                        approval=approve_current("review the original after both sources of evidence return",floor_restored=True)
                        if witnessed_lookalike:
                            witness_approval=approval
            if expire_footprint:
                expire_front=True
                expired=wait(lambda r:r["seq"]>end["seq"] and r["state"]=="stale","expire pending alternate approval")
                assert not expired.get("inspectionPending")
                wait(lambda r:r["seq"]>expired["seq"] and r["state"]=="review","review again after expiry")
                page.get_by_role("button",name="Review object").click()
                page.get_by_role("button",name="Confirm original").click()
                veto=wait(lambda r:r["seq"]>expired["seq"] and r.get("inspectionObstacle"),
                          "ordinary confirmation cannot clear the remembered floor")
                assert not veto.get("inspectionPending") and veto["seconds"]==stale["seconds"]
            missing_floor=supplement
        if not inspect or fault or expire_footprint:
            reviewed = wait(lambda r:r["state"]=="review","review after removing the obstruction")
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()
        if return_obstacle:
            visible=wait(lambda r:r.get("returnedObstacleRays",0)>=12 or r["seconds"]>stale["seconds"],
                         "bottle returns after clearance and before motion")
            assert visible.get("returnedObstacleRays",0)>=12 and visible["seconds"]==stale["seconds"], visible
            blocked=wait(lambda r:r["seq"]>=visible["seq"]+3 or r["seconds"]>stale["seconds"],
                         "hold after the bottle returns")
            assert blocked["seconds"]==stale["seconds"] and blocked.get("returnedObstacleRays",0)>=12, blocked
            returned=False
            page.get_by_role("button",name="Remove third object").click()
            ready=wait(lambda r:r["seq"]>blocked["seq"] and (r["state"]=="review" or r["seconds"]>stale["seconds"]),
                       "renewed clearance after removing the returned bottle")
            if ready["state"]=="review":
                held_review=wait(lambda r:r["seq"]>=ready["seq"]+6 and r["state"]=="review",
                                 "keep the review open before the operator approves")
                reviews=[r for r in replies if ready["seq"]<=r["seq"]<=held_review["seq"] and r["state"]=="review"]
                assert len(reviews)>=7 and all(r["sideOffsets"]==list(SIDE_OFFSETS) for r in reviews), held_review
                page.get_by_role("button",name="Review object").click()
                page.get_by_role("button",name="Confirm original").click()
        if witness_approval is not None:
            def confirmation_result(row):
                return row["seq"]>witness_approval and (row["state"]=="stale" or row["seconds"]>stale["seconds"])

            wait(lambda _:any(confirmation_result(row) for row in replies),"confirm the recovered original")
            result=next(row for row in replies if confirmation_result(row))
            if result["state"]=="stale":
                assert result["seconds"]==stale["seconds"], result
                approve_current("repeat identity review after the expired confirmation",floor_restored=True)
        def advanced(row):
            return row["seq"]>stale["seq"] and row["seconds"]>stale["seconds"]

        # Polling can see several replies at once. Inspect the first control
        # step, which owns the supplemental observation used for clearance.
        resumed = wait_for_record(advanced,"fresh front evidence authorizes motion")
        assert resumed["state"]=="tracking", resumed
        if supplement:
            assert (resumed.get("missingInspectedFloor",0)>=12 and resumed.get("supplementalCaptured")
                    and resumed.get("supplementalFault") is None), resumed
            assert len(resumed["sideOffsets"])==2, resumed
            missing_floor=False
        paused = [r for r in replies if stale["seq"]<=r["seq"]<resumed["seq"]]
        assert all(all(r[k]==stale[k] for k in ("robotXY","seconds","goalY","replans")) for r in paused)
        end = wait(lambda r:r["state"]=="passed","reach the verified stop")
        final_y=1.90 if witnessed_lookalike else TARGET_Y
        assert end["replans"]==1 and abs(end["robotXY"][1]+end["standoff"]-final_y)<.12
        return dict(survey=survey,replies=replies,held=len(paused))
    except Exception:
        if failure_trace is not None:
            failure_trace.write_text(json.dumps(replies,indent=2))
        raise
    finally:
        if failure_trace is not None and biased_captures:
            np.savez_compressed(failure_trace.with_name(failure_trace.stem.replace("-failure","-biased")+".npz"),
                                **biased_captures)
        page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--source",type=Path,default=Path(".morpheus/training/browser/vision/jumped-witness-default"))
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/occlusion-survey"))
    parser.add_argument("--robots",nargs="+",choices=("g1","go2"),default=["g1","go2"])
    parser.add_argument("--assets",nargs="+",choices=("Avocado","ToyCar"),default=["Avocado","ToyCar"])
    parser.add_argument("--step",type=int,help="Use the first tracking frame at this task step for a held-out robot pose")
    parser.add_argument("--recognize",action="store_true",help="Measure local image recognition and substitution controls at recovered views")
    parser.add_argument("--live-go2",action="store_true",help="Verify held motion and renewed review with a real Go2 task")
    parser.add_argument("--live-inspection",action="store_true",help="Verify alternate review and its front-frame movement gate")
    parser.add_argument("--live-footprint",action="store_true",help="Expire one front camera's floor evidence at a surveyed obstacle")
    parser.add_argument("--live-supplement",action="store_true",help="Reject copied depth, then clear a missing floor patch with a fresh fourth view")
    parser.add_argument("--missing-side",choices=("left","right"),default="left",help="Ordinary camera to fault in a live footprint check")
    parser.add_argument("--held-after",type=float,default=.15,help="Simulated seconds of tracking before adding the obstacle")
    parser.add_argument("--live-blocker",nargs=2,metavar=("X","Y"),type=float,help="Override the position of the live bottle")
    parser.add_argument("--live-robot",choices=("g1","go2"),default="go2")
    parser.add_argument("--hide-target",action="store_true",help="Hide the target until the alternate review starts")
    parser.add_argument("--return-obstruction",action="store_true",help="Return the bottle after the first agreeing view")
    parser.add_argument("--required-dropout",choices=("center","both-sides"),help="Withhold a mandatory set of floor readings while the fourth camera is clear")
    parser.add_argument("--recover-first",choices=("floor","target"),help="Also drop the target's center depth and restore the two regions in this order")
    parser.add_argument("--witnessed-lookalike",action="store_true",help="Present an identical moving prop during target-first recovery")
    parser.add_argument("--restore-witness-patch",action="store_true",help="Restore right-side depth at the vacated sites after an overlapping loss")
    parser.add_argument("--shift-witness-patch",action="store_true",help="Keep a fixed sensor-pixel hole while shifting the cameras")
    parser.add_argument("--biased-lid",type=Path,help="Place a 5 cm lid on a witnessed site and bias all depth views")
    parser.add_argument("--expire-footprint",action="store_true",help="Expire the alternate approval while the occupied floor is unverified")
    parser.add_argument("--lift",type=float,choices=(.12,.24),default=0.,help="Also test elevated virtual camera mounts")
    args = parser.parse_args()
    if args.expire_footprint and not args.live_footprint:
        parser.error("--expire-footprint requires --live-footprint")
    if args.live_supplement and args.expire_footprint:
        parser.error("--live-supplement requires a pending alternate review")
    if args.hide_target and not (args.live_supplement or args.live_footprint):
        parser.error("--hide-target requires a live footprint check")
    if args.return_obstruction and not args.live_supplement:
        parser.error("--return-obstruction requires --live-supplement")
    if args.required_dropout and (not args.live_supplement or args.return_obstruction):
        parser.error("--required-dropout requires --live-supplement without --return-obstruction")
    if args.recover_first and not args.required_dropout:
        parser.error("--recover-first requires --required-dropout")
    if args.witnessed_lookalike and args.recover_first!="target":
        parser.error("--witnessed-lookalike requires --recover-first target")
    if args.restore_witness_patch and not args.witnessed_lookalike:
        parser.error("--restore-witness-patch requires --witnessed-lookalike")
    if args.shift_witness_patch and (not args.witnessed_lookalike or args.restore_witness_patch):
        parser.error("--shift-witness-patch requires --witnessed-lookalike without --restore-witness-patch")
    if args.biased_lid and (not args.witnessed_lookalike or args.restore_witness_patch or args.shift_witness_patch):
        parser.error("--biased-lid requires --witnessed-lookalike only")
    args.out.mkdir(parents=True,exist_ok=True)
    detector = Detector() if args.recognize or args.live_go2 else None
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        footprint = args.live_footprint or args.live_supplement
        if args.live_go2 or args.live_inspection or footprint:
            blockers = (tuple(args.live_blocker),) if args.live_blocker else ((1.86,.60),) if footprint else ((1.86,.60),(1.86,1.30))
            robot=args.live_robot
            for blocker in blockers:
                result = verify_held_review(browser,args.url,robot,blocker,detector,
                                            inspect=args.live_inspection or footprint,
                                            fault=args.live_inspection and blocker[1]>1.,footprint=footprint,
                                            expire_footprint=args.expire_footprint,supplement=args.live_supplement,
                                            missing_side=int(args.missing_side=="right"),held_after=args.held_after,
                                            hide_target=args.hide_target,return_obstacle=args.return_obstruction,
                                            required_dropout=args.required_dropout,recover_first=args.recover_first,
                                            witnessed_lookalike=args.witnessed_lookalike,restore_witness_patch=args.restore_witness_patch,
                                            shift_witness_patch=args.shift_witness_patch,biased_lid=args.biased_lid,
                                            failure_trace=args.out/f"live-{robot}-{blocker[1]:.2f}-failure.json")
                (args.out/f"live-{robot}-{blocker[1]:.2f}.json").write_text(json.dumps(result,indent=2))
                print(robot,blocker,"held replies",result["held"],flush=True)
            sys.exit(0)
        for robot in args.robots:
            frames = json.loads((args.source/(robot+".json")).read_text())
            frame = next(row for row in frames if
                         (row["state"]=="ambiguous" if args.step is None else
                          row["state"]=="tracking" and row.get("step")==args.step))
            for asset in args.assets:
                result = scan(browser,args.url,frame,asset,detector,lift=args.lift)
                result["summary"] = summarize(result["rows"],result["mounts"])
                (args.out/f"{robot}-{asset}.json").write_text(json.dumps(result,indent=2))
                print(robot,asset,dict(result["summary"]),flush=True)
        browser.close()
