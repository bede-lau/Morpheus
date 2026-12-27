"""Render new camera projections at a recorded stationary floor hold."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from playwright.sync_api import sync_playwright
from trimesh.creation import box

from vision_fixtures import shade_floor

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import Detector, SIDE_OFFSETS, decode_color, decode_depth, floor_view, foreground, inspect_views, layout, registered_target
from pipeline.training.vision_floor import FloorImage, FloorWatch, scanned_aisle_floor, scanned_floor_color


def shadow_hold(source, robot, watch):
    trace=json.loads((source/f"{robot}.json").read_text())
    first=next(i for i,r in enumerate(trace) if r["mode"]=="shadow")
    end=trace[-1]
    start,stop=end["robotXY"][1],end["goalY"]
    assert end["state"]=="unverified" and end["floorChanged"]

    def view(key, row):
        packet=json.loads((source/f"{robot}-{key}.sensors").read_text())
        pose=packet["pose"]
        images=frames(packet,pose)
        obs=[SimpleNamespace(box=obj["box"]) for obj in row["detections"]]
        center=watch.sample(pose,images[0][1],images[0][2],obs)
        side=watch.sample(*images[1]) if len(images)>1 else None
        return pose,center,side

    _,earlier,_=view("before",trace[first-1])
    watch.accept(earlier)
    first_rgb=next(r for r in trace[first:] if r["side"])
    _,opening,_=view("start",first_rgb)
    watch.changed(opening,first_rgb["robotXY"][1],first_rgb["goalY"])
    pose,center,side=view("last",end)
    watch.changed(center,start,stop)
    patch=(watch.required|watch.protected)&watch.route_rows(start,stop)[:,None]
    common=earlier.visible&center.visible&side.visible
    outside=common&~patch
    restored=common.copy()
    for image in (center,side):
        gain=np.median((image.rgb[outside].sum(1)+12)/(earlier.rgb[outside].sum(1)+12))
        restored&=np.abs(image.rgb-earlier.rgb*gain).mean(2)<=12*min(gain,1.)
    patch&=~restored
    assert np.any(patch)
    target=next(obj["xy"] for obj in end["detections"] if obj["label"]=="avocado")
    return pose,start,stop,target,patch,int((patch&common).sum())


def shifted(pose, offset):
    return dict(pose,eye=(np.array(pose["eye"])+offset*np.array(pose["right"])).tolist())


def frames(packet, pose):
    center=np.asarray(decode_color(base64.b64decode(packet["jpeg"])))
    result=[(pose,center,decode_depth(base64.b64decode(packet["depthMm"])))]
    if "sideJpeg" in packet:
        side=np.asarray(decode_color(base64.b64decode(packet["sideJpeg"])))
        result.append((shifted(pose,SIDE_OFFSETS[1]),side,decode_depth(base64.b64decode(packet["sideDepthMm"][1]))))
    return result


def reframe(pose, delta, fov):
    horizontal=np.asarray(pose["look"]).copy()
    pitch=np.arctan2(-horizontal[2],np.linalg.norm(horizontal[:2]))+np.deg2rad(delta)
    horizontal[2]=0.
    horizontal/=np.linalg.norm(horizontal)
    look=horizontal*np.cos(pitch)-[0.,0.,np.sin(pitch)]
    return dict(pose,look=look.tolist(),fov=fov)


def report_view(watch, pose, packet, patch, target, detector, prompts):
    images=frames(packet,pose)
    points=watch.scan_points[patch]
    readings=[watch.floor_readings(points,eye,depth)[2:] for eye,_,depth in images]
    agrees=[clear for clear,_ in readings]
    disagreement=np.logical_or.reduce([measured&~clear for clear,measured in readings])
    left,right=packet["sideDepthMm"]
    depth=images[0][2]
    _,sides=inspect_views(pose,watch.plane,depth,
                          [decode_depth(base64.b64decode(x)) for x in (left,right)],acquiring=False)
    observations=detector.infer_color(decode_color(base64.b64decode(packet["jpeg"])),depth,pose,prompts)
    candidates=[obs for obs in observations if obs.label=="avocado" and np.linalg.norm(obs.xy-target)<.12]
    parts=foreground(pose,watch.plane,depth).components()
    target_registered=len(candidates)==1 and bool(registered_target(candidates[0],parts,sides,depth,pose))
    return dict(observedFloor=int(np.count_nonzero(np.logical_and.reduce(agrees))),
                disagreeing=int(disagreement.sum()),targetRegistered=bool(target_registered),
                detections=dict(Counter(obs.label for obs in observations)))


def held_patch_shadow(watch, references, views, patch, start, stop):
    """Audit whether every archived dispute is restored or optically explained."""
    result=[]
    for reference in references:
        common=reference.visible&views[0].visible&views[1].visible
        outside=common&~patch
        if np.count_nonzero(outside)<200:
            continue
        verified=common.copy()
        for image in views:
            gain=np.median((image.rgb[outside].sum(1)+12)/(reference.rgb[outside].sum(1)+12))
            verified&=np.abs(image.rgb-reference.rgb*gain).mean(2)<=12*min(gain,1.)
        missing=int(np.count_nonzero(patch&~common))
        pending=patch&~verified
        watch.reference=reference
        watch.required=pending
        watch.protected=None
        result.append(dict(missing=missing,restored=int((patch&verified).sum()),
                           verifiedShadow=not missing and watch.shadow(*views,start,stop,surveyed=True)))
    return result


def survey(browser,url,source,robot,detector,prompts):
    watch=FloorWatch(layout()["plane"],scan_surface=scanned_aisle_floor())
    parked,start,stop,target,patch,original=shadow_hold(source,robot,watch)
    color_map=scanned_floor_color(robot)
    page=browser.new_page(viewport={"width":520,"height":520})
    stub=url+"/__morpheus_floor_coverage"
    page.route(stub,lambda route:route.fulfill(content_type="text/html",body="<!doctype html><div id='camera'></div>"))
    try:
        page.goto(stub)
        reply=page.request.get(url+"/api/training/vision/room")
        assert reply.ok
        room=reply.json()
        assert all(room[k]==layout()[k] for k in ("revision","matrix","plane","scan"))
        lid=base64.b64encode(box(extents=(.36,.05,.22)).export(file_type="glb")).decode()
        page.evaluate("""async ({map,lid}) => {
          const {createView}=await import('/src/vision-scene.ts');
          const host=document.querySelector('#camera');
          let error;
          const camera=createView(host,map,message=>{error=message});
          camera.place(1.8,false);
          await camera.prop('Avocado');
          const data=Uint8Array.from(atob(lid),c=>c.charCodeAt(0));
          await camera.prop('local-second',new File([data],'lid.glb'),1);
          const settle=async pose=>{
            camera.pose(pose);
            let previous,repeats=0;
            for(let i=0;i<90;i++){
              await new Promise(resolve=>requestAnimationFrame(resolve));
              if(error)throw Error(error);
              if(i<7)continue;
              const frame=camera.capture([]);
              if(!frame)continue;
              repeats=frame.jpeg===previous?repeats+1:0;
              if(repeats===2)return frame;
              previous=frame.jpeg;
            }
            throw Error('The camera projection did not settle');
          };
          window.coverageFrame=async ({pose,offsets,occupied})=>{
            camera.place(.60,!occupied,1,2.06);
            const center=await settle(pose), sides=[];
            for(const offset of offsets){
              const eye=pose.eye.map((coordinate,i)=>coordinate+offset*pose.right[i]);
              sides.push(await settle({...pose,eye}));
            }
            return {...center,sideDepthMm:sides.map(v=>v.depthMm),sideJpeg:sides[1].jpeg};
          };
        }""",dict(map=room,lid=lid))
        outcomes=[]
        reference=watch.reference
        for delta,fov in ((0,70),(0,90),(8,90),(16,80),(16,90),(24,90),(0,110),(None,100)):
            pose=floor_view(parked,robot) if delta is None else reframe(parked,delta,fov)
            capture=lambda occupied: page.evaluate("args=>window.coverageFrame(args)",
                                                    dict(pose=pose,offsets=SIDE_OFFSETS,occupied=occupied))
            clean,blocked=capture(False),capture(True)
            valid=report_view(watch,pose,clean,patch,target,detector,prompts)
            obstruction=report_view(watch,pose,blocked,patch,target,detector,prompts)
            clear_samples=[watch.sample(*frame,surveyed=True) for frame in frames(clean,pose)]
            matched=FloorImage((clear_samples[0].rgb+clear_samples[1].rgb)*.5,
                               clear_samples[0].visible&clear_samples[1].visible)
            optics={}
            for name, packet in (("shadow",clean),("lidWithFloorDepth",blocked)):
                views, surveyed = [], []
                # Keep the occupied color image when replacing depth with a
                # matched clear render from the same fixed point.
                for offset, color, depth in zip((0.,SIDE_OFFSETS[1]),("jpeg","sideJpeg"),
                                                (clean["depthMm"],clean["sideDepthMm"][1]),strict=True):
                    image=shade_floor(packet[color],pose,watch.plane,offset,"shadow",gain=.47,tint=.59)
                    args=(shifted(pose,offset),np.asarray(decode_color(base64.b64decode(image))),
                          decode_depth(base64.b64decode(depth)))
                    views.append(watch.sample(*args))
                    surveyed.append(watch.sample(*args,surveyed=True))
                watch.reference=reference
                watch.required=patch
                watch.protected=None
                temporal=watch.shadow(*views,start,stop)
                references=color_map.nearest(pose["eye"]) if color_map else ()
                mapped=watch.surveyed_color(references,*surveyed,start,stop) if references else "absent"
                watch.reference=matched
                pose_matched=watch.shadow(*surveyed,start,stop,surveyed=True)
                whole_patch=held_patch_shadow(watch,(*references,matched),surveyed,patch,start,stop)
                optics[name]=dict(temporal=temporal,mapped=mapped,poseMatched=pose_matched,heldPatch=whole_patch)
            outcomes.append(dict(pitchDelta=delta,fov=pose["fov"],floorView=delta is None,
                                 clear=valid,withLid=obstruction,**optics))
        return dict(robot=robot,pose=parked,heldCells=int(patch.sum()),capturedBefore=original,views=outcomes)
    finally:
        page.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--captures",type=Path,default=Path(".morpheus/training/browser/vision/colored-moving-texture"))
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/stationary-floor-coverage"))
    parser.add_argument("--robots",nargs="+",choices=("g1","go2"),default=["g1","go2"])
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    detector=Detector()
    prompts=detector.prompts("avocado")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            result=survey(browser,args.url,args.captures,robot,detector,prompts)
            (args.out/f"{robot}.json").write_text(json.dumps(result,indent=2))
            print(json.dumps(result),flush=True)
        browser.close()


if __name__=="__main__":
    main()
