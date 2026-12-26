"""Move a dark patch across calibrated camera rays in the live kitchen."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from playwright.sync_api import sync_playwright

from vision_fixtures import camera_packet, choose_menu_option, shade_floor, through_bottle

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import layout, SIDE_OFFSETS


def run(browser,robot,args):
    page=browser.new_page(viewport={"width":1280,"height":920})
    page.route("https://fonts.googleapis.com/**",lambda r:r.abort())
    page.set_default_timeout(60000)
    rows=[]
    errors=[]
    mode=""
    plane=layout()["plane"]
    saved=None
    previous=None
    examples={}
    expire_next=args.expire_inspection
    started=time.monotonic()
    def deliver(route,data,tag):
        delay=1150 if tag=="expired-confirmation" else args.frame_delay_ms
        if delay and rows:
            time.sleep(delay/1000)
        # Save the issued pose before the client can send its next capture.
        response=route.fetch(post_data=json.dumps(data))
        try:
            if response.ok:
                row=response.json()
                row.pop("ticket")
                row.update(mode=tag,side="sideJpeg" in data,receivedMs=round((time.monotonic()-started)*1000))
                rows.append(row)
            else:
                errors.append(response.text())
            route.fulfill(response=response)
        finally:
            response.dispose()
    def inject(route):
        nonlocal saved,previous,expire_next
        data=route.request.post_data_json
        assert camera_packet(data)
        if (expire_next and not mode and rows and rows[-1]["pose"].get("floorView")
                and rows[-1]["state"]=="confirming"):
            expire_next=False
            return deliver(route,data,"expired-confirmation")
        if mode=="duplicate-eye":
            data["sideJpeg"]=data["jpeg"]
            return deliver(route,data,mode)
        if mode=="missing-target":
            pose=rows[-1]["pose"]
            index=args.missing_target_eye
            shifted=dict(pose,eye=np.array(pose["eye"])+SIDE_OFFSETS[index]*np.array(pose["right"]))
            side={"depthMm":data["sideDepthMm"][index]}
            assert through_bottle(side,shifted,plane,fault="blind",location=(2.02,1.50))>=12
            data["sideDepthMm"][index]=side["depthMm"]
            return deliver(route,data,mode)
        if not mode or not rows:
            if rows and args.sample:
                previous=(rows[-1]["pose"],data)
            return deliver(route,data,"")
        pose=rows[-1]["pose"]
        offset=rows[-1].get("colorOffset")
        has_side="sideJpeg" in data
        assert has_side==(offset is not None)
        if mode=="lid":
            return deliver(route,data,mode)
        delta=.09*np.sin(.2*sum(r["mode"]=="shadow" for r in rows)) if args.moving else 0.
        if args.colored:
            delta=.06*np.sin(.11*sum(r["mode"] in ("shadow","muted") for r in rows))
        if mode=="bottle":
            if through_bottle(data,pose,plane,fault="blind"):
                for k,d in enumerate(SIDE_OFFSETS):
                    other=dict(pose,eye=np.array(pose["eye"])+d*np.array(pose["right"]))
                    side={"depthMm":data["sideDepthMm"][k]}
                    assert through_bottle(side,other,plane,fault="blind")
                    data["sideDepthMm"][k]=side["depthMm"]
            else:
                return deliver(route,data,"loading")
        tint=args.tint if args.colored else 0.
        data["jpeg"]=shade_floor(data["jpeg"],pose,plane,0,mode,delta,args.gain,tint)
        if has_side:
            if mode=="copied":
                data["sideJpeg"]=data["jpeg"]
            elif mode!="center-only":
                data["sideJpeg"]=shade_floor(data["sideJpeg"],pose,plane,offset,mode,delta,args.gain,tint)
            if mode=="frozen":
                if saved is None:
                    saved=data["sideJpeg"]
                data["sideJpeg"]=saved
        if args.sample and mode=="shadow" and has_side:
            if previous is not None:
                examples.setdefault("before",previous)
            examples.setdefault("start",(pose,data))
            examples["last"]=(pose,data)
        deliver(route,data,mode)
    page.route("**/vision/frame",inject)
    if args.startup:
        page.route("**/vision/start",lambda route:deliver(route,route.request.post_data_json,""))
    page.on("pageerror",lambda exc:errors.append(str(exc)))
    def wait(check,what,*,review_stale=False):
        end=time.monotonic()+120
        initial=len(rows)
        reviewed=0
        # The colored patch translates through a roughly 57-frame cycle.
        # Allow a full cycle before calling a conservative hold permanent.
        stalled=60 if args.colored else 15
        while time.monotonic()<end:
            page.wait_for_timeout(40)
            assert not errors,errors
            if rows and check(rows[-1]):
                return rows[-1]
            if review_stale and rows and rows[-1]["state"]=="review":
                expired=next((f for f in reversed(rows[initial:]) if f["state"]=="stale"),None)
                if expired is not None and expired["seq"]>reviewed:
                    assert all(frozen(f)==frozen(expired) for f in rows if f["seq"]>=expired["seq"])
                    assert [obj["label"] for obj in rows[-1]["detections"]]==["avocado"]
                    reviewed=expired["seq"]
                    page.get_by_role("button",name="Review object",exact=True).click()
                    page.get_by_role("button",name="Confirm original",exact=True).click()
            if len(rows)>stalled and all(r["state"]=="unverified" and r["mode"]=="shadow" for r in rows[-stalled:]):
                break
            if (not args.colored and len(rows)-initial>180) or (rows and rows[-1]["state"] in ("passed","failed")):
                break
        raise AssertionError((robot,what,[(r["state"],r["mode"],r["seconds"]) for r in rows[-7:]]))
    def frozen(row):
        return tuple(row[k] for k in ("robotXY","goalY","seconds","replans"))
    def slide(selector,value):
        page.locator(selector).evaluate("""(el,value)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,value);
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",value)
    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        choose_menu_option(page,"#vision-robot",robot)
        slide("#move",1.8)
        if args.move_during_inspection:
            from trimesh.creation import box
            lid=dict(name="lid.glb",mimeType="model/gltf-binary",
                     buffer=box(extents=(.36,.05,.22)).export(file_type="glb"))
            page.get_by_label("Import a second GLB",exact=True).set_input_files(lid)
            page.get_by_role("button",name="Move into the path",exact=True).click()
            slide("#crossing",.12)
            slide("#second-position",.70)
            choose_menu_option(page,"#distractor","")
        startup_obstacle="muted" if args.colored else "opaque"
        if args.startup:
            mode=startup_obstacle
        page.get_by_text("Start tracking").click()
        if args.startup:
            wait(lambda r:sum(f["mode"]==startup_obstacle and f["state"]=="unverified" for f in rows)>=10,
                 "ten fresh holds on the startup obstruction")
            opaque=[f for f in rows if f["mode"]==startup_obstacle]
            assert all(frozen(r)==frozen(rows[0]) for r in opaque), opaque[-1]
            assert rows[0]["seconds"]==0 and rows[0]["goalY"] is None
            assert all(r["side"] and r["state"] in ("unverified","stale") for r in opaque), opaque
            mode="shadow"
            last=wait(lambda r:r["state"]=="passed","finish with startup shadow still on the floor",review_stale=True)
            error=abs(last["robotXY"][1]+last["standoff"]-1.8)
            assert any(f["shadowVerified"] and f["state"]=="tracking" for f in rows if f["mode"]=="shadow")
            assert error<.12 and not last["replans"] and not any(f["lostSight"] for f in rows)
            print(robot,"held at startup and passed with the floor shadow",round(error,4),flush=True)
            return
        wait(lambda r:r["state"]=="tracking" and r["seconds"]>.32,"lock")
        if args.probe:
            mode="shadow"
            wait(lambda r:sum(f["mode"]=="shadow" for f in rows)>=10,"baseline shadow")
            frames=[f for f in rows if f["mode"]]
            print(robot,"baseline",[(f["state"],f["seconds"],f["side"]) for f in frames],flush=True)
            return
        for mode in (() if args.moving or args.intrusion else ("center-only","copied","opaque","raised","frozen")):
            wait(lambda r:sum(f["mode"]==mode for f in rows)>=7,mode)
            frames=[f for f in rows if f["mode"]==mode]
            first=next(i for i,r in enumerate(rows) if r["mode"])
            assert all(frozen(r)==frozen(rows[first-1]) for r in rows[first:]),(mode,frames[-1])
            assert sum(r["side"] for r in frames)>=5
            print(robot,mode,"held",frames[-1]["seconds"],flush=True)
        mode="shadow"
        if args.inspect_floor:
            # Introduce the insert when the near edge of the previously
            # verified shadow has passed below the original field of view.
            lower_edge=.31 if robot=="g1" else .15
            wait(lambda r:r["pose"].get("floorView") or
                 (r["shadowVerified"] and r["pose"]["eye"][1]>=lower_edge),
                 "verified shadow near the lower edge",review_stale=True)
            mode="muted"
            wait(lambda r:r["pose"].get("floorView"),"stationary wider view",review_stale=True)
            first=next(i for i,r in enumerate(rows) if r["pose"].get("floorView"))
            parked=rows[first-1]
            wide=rows[first]
            assert wide["state"]=="unverified" and wide["floorChanged"]
            assert all(wide["pose"][k]==parked["pose"][k] for k in ("eye","right"))
            assert wide["pose"]["look"][2]<parked["pose"]["look"][2]
            assert abs(wide["pose"]["fov"]-100)<.25 and frozen(parked)==frozen(wide)
            wait(lambda r:sum(f["mode"]=="muted" and f["state"]=="unverified" for f in rows[first+1:])>=6,
                 "opaque patch blocks the new view")
            assert all(frozen(f)==frozen(parked) and f["pose"].get("floorView") for f in rows[first:])
            assert all(f["side"] and f["floorChanged"] and f["detection"] for f in rows[first+1:] if f["mode"]=="muted")
            target=1.8
            if args.move_during_inspection:
                choose_menu_option(page,"#distractor","local-second")
                target=1.50
                slide("#move",target)
                mode="lid"
                def moved_behind_lid(row):
                    blocked=row["state"]=="blocked" or row["sideBlocked"] or "raised surface" in (row["routeLimit"] or "")
                    return (row["mode"]=="lid" and blocked
                            and any(d["label"]=="avocado" and abs(d["xy"][1]-target)<.08
                                    for d in row["detections"]))
                wait(lambda r:sum(map(moved_behind_lid,rows))>=5,"moved target behind a rendered lid")
                assert all(frozen(f)==frozen(parked) for f in rows[first:])
            mode="duplicate-eye"
            if args.move_during_inspection:
                choose_menu_option(page,"#distractor","")
            wait(lambda r:sum(f["mode"]==mode and f["missingEye"] for f in rows)>=4,
                 "independent eye required on clean floor")
            assert all(frozen(f)==frozen(parked) and f["state"] in ("blocked","unverified") for f in rows if f["mode"]==mode)
            if args.missing_target_eye is not None:
                mode="missing-target"
                wait(lambda r:sum(f["mode"]==mode for f in rows)>=5,"one depth view misses the target")
                missing=[f for f in rows if f["mode"]==mode]
                assert all(frozen(f)==frozen(parked) and f["state"]=="unverified" for f in missing), [
                    (f["seq"],f["state"],frozen(f)) for f in missing]
            mode=""
            cleared=len(rows)
            last=wait(lambda r:r["state"]=="passed","finish after the floor clears",review_stale=True)
            assert any(f["state"]=="confirming" and f["pose"].get("floorView") for f in rows[cleared:])
            resumed=next(i for i in range(cleared,len(rows)) if rows[i]["state"]=="tracking")
            assert all(frozen(f)==frozen(parked) for f in rows[first:resumed])
            if args.expire_inspection:
                expired=next(i for i,f in enumerate(rows) if f["mode"]=="expired-confirmation")
                assert rows[expired]["state"]=="stale" and expired<resumed
                assert any(f["state"]=="review" for f in rows[expired:resumed])
            assert not last["pose"].get("floorView")
            assert rows[resumed]["replans"]==last["replans"]==parked["replans"]+int(args.move_during_inspection)
            assert abs(rows[resumed]["goalY"]+last["standoff"]-target)<.08
            error=abs(last["robotXY"][1]+last["standoff"]-target)
            assert error<.12
            print(robot,"stationary inspection at",parked["seconds"],"finished",round(error,4),flush=True)
            return
        resumed=wait(lambda r:r["mode"]==mode and r["state"]=="tracking","floor-aligned shadow")
        assert resumed["side"] and resumed["shadowVerified"]
        wait(lambda r:r["seconds"]>=resumed["seconds"]+.45,"sustained shadow")
        assert all(f["shadowVerified"] and f["side"] for f in rows[resumed["seq"]-1:] if f["state"]=="tracking")
        if args.intrusion:
            if args.intrusion=="bottle":
                page.select_option("#distractor","WaterBottle")
                page.locator("#placement:enabled").click()
            mode=args.intrusion
            wait(lambda r:sum(f["mode"]==mode for f in rows)>=10,"intrusion")
            first=next(i for i,f in enumerate(rows) if f["mode"]==mode)
            print(robot,mode,"advance",rows[-1]["seconds"]-rows[first-1]["seconds"],flush=True)
            assert all(frozen(r)==frozen(rows[first-1]) and r["state"]=="unverified"
                       and r["floorChanged"] and not r["lostSight"] for r in rows[first:])
            if args.intrusion=="bottle":
                page.locator("#placement").click()
            mode="shadow"
            wait(lambda r:r["state"]=="tracking" and r["shadowVerified"],"shadow after intrusion")
            assert any(r["state"]=="confirming" for r in rows[first:])
        if args.sustained or args.moving or args.intrusion:
            last=wait(lambda r:r["state"]=="passed","walk across sustained shadow")
            error=abs(last["robotXY"][1]+last["standoff"]-1.8)
            assert error<.12 and not last["replans"] and not any(f["lostSight"] for f in rows)
            print(robot,"sustained passed",round(error,4),flush=True)
            return
        mode=""
        wait(lambda r:not r["mode"] and r["state"]=="tracking" and not r.get("colorOffset"),"shadow gone")
        last=wait(lambda r:r["state"]=="passed","finish")
        error=abs(last["robotXY"][1]+last["standoff"]-1.8)
        assert error<.12 and not last["replans"] and not any(f["lostSight"] for f in rows)
        print(robot,"passed",round(error,4),flush=True)
    finally:
        page.unroute_all(behavior="wait")
        for key,(pose,data) in examples.items():
            sample={k:v for k,v in data.items() if k!="ticket"}
            (args.out/f"{robot}-{key}.sensors").write_text(json.dumps(dict(pose=pose,**sample)))
        (args.out/f"{robot}.json").write_text(json.dumps(rows))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/shadows"))
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--sample",action="store_true",help="Keep local camera samples without tickets")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--moving",action="store_true")
    group.add_argument("--intrusion",choices=["muted","bottle"])
    group.add_argument("--startup",action="store_true",help="Start behind an opaque patch, then show a textured shadow")
    parser.add_argument("--colored",action="store_true",help="Use a moving warm shadow")
    parser.add_argument("--tint",type=float,default=.40,help="Warm color shift in the colored shadow")
    parser.add_argument("--gain",type=float,default=.44,help="Brightness multiplier for the shadow")
    parser.add_argument("--sustained",action="store_true")
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--inspect-floor",action="store_true",help="Check a stopped reframe, intrusion, then clear the floor")
    parser.add_argument("--move-during-inspection",action="store_true",help="Move the target behind a 5 cm rendered lid")
    parser.add_argument("--missing-target-eye",type=int,choices=(0,1),help="Replace one view of the moved target with floor depth")
    parser.add_argument("--expire-inspection",action="store_true",help="Expire the first wide confirmation")
    parser.add_argument("--frame-delay-ms",type=int,default=0,help="Add latency to each camera packet")
    args=parser.parse_args()
    if not 0<=args.frame_delay_ms<=500:
        parser.error("Choose 0 to 500 ms of extra frame latency")
    if (args.move_during_inspection or args.expire_inspection) and not args.inspect_floor:
        parser.error("The moving target and expiry checks require --inspect-floor")
    if args.missing_target_eye is not None and not args.move_during_inspection:
        parser.error("--missing-target-eye requires --move-during-inspection")
    if args.inspect_floor and not (args.moving and args.colored):
        parser.error("--inspect-floor requires --moving --colored")
    if not 0<args.gain<1:
        parser.error("--gain must be between 0 and 1")
    if args.colored and not (args.startup or args.moving):
        parser.error("--colored requires --startup or --moving")
    if not 0<args.tint<1 or (args.colored and args.gain*(1+args.tint)>=1):
        parser.error("Choose a tint between 0 and 1 that keeps every channel dimmer than the floor")
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            run(browser,robot,args)
        browser.close()
