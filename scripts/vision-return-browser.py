"""Verify an explicit return with live rear-facing RGB-D packets."""
import argparse
import base64
import json
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

from vision_fixtures import camera_packet

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import SIDE_OFFSETS, camera_rays, decode_depth, layout


TASKS = {
    "home":"Approach the avocado, wait one second, return to the start, then wait one second.",
    "cup":"Go to the cup, wait one second, approach the avocado, wait one second, return to the cup, then wait one second.",
    "recorded":("Stop 1.45 m short of the avocado, wait one second, approach the avocado, wait one second, "
                "then return to the first recorded stop near the avocado, then wait one second."),
}

ASSISTED_CUP = ("Make your way to the cup on the counter. Stay put for one second. "
                "Now move closer to the avocado until you're the usual distance away "
                "and pause there for one second. Back up to the stop that you just used beside the cup. "
                "Stay there for one second before finishing.")


def run(browser, robot, args):
    page = browser.new_page(viewport={"width":args.width,"height":900})
    rows, errors = [], []
    samples = set()
    fault, old_front, reviewed = None, None, None
    intercept = args.challenge or args.range_drift
    resume_probe, clean_confirmation, copied_probe = False, None, False
    drift_ranges = {}
    plane=layout()["plane"]
    def remove_obstacle_range(encoded, pose):
        depth=decode_depth(base64.b64decode(encoded)).copy()
        i,j=np.nonzero((depth>=100)&(depth<=5000))
        eye,rays=camera_rays(pose,i,j)
        points=eye+rays*depth[i,j,None]*.001
        heights=points[:,2]-points[:,:2]@plane[:2]-plane[2]
        region=(abs(points[:,0]-2.02)<.20)&(abs(points[:,1]-.55)<.20)
        assert np.count_nonzero(region&(heights>.055))>=8
        floor=(plane[2]+eye[:2]@plane[:2]-eye[2])/(rays[region,2]-rays[region,:2]@plane[:2])
        mm=np.rint(floor*1000)
        assert np.all((mm>=100)&(mm<=5000))
        depth[i[region],j[region]]=mm.astype("<u2")
        return base64.b64encode(depth.tobytes()).decode()
    page.on("pageerror", lambda error: errors.append(str(error)))

    def record(response,request,kind=None,before=None):
        nonlocal old_front
        if not response.url.endswith(("/vision/start","/vision/frame")):
            return
        if not response.ok:
            errors.append((response.status,response.text()))
            return
        data = response.json()
        data.pop("ticket")
        if response.url.endswith("/vision/start") and reviewed is not None:
            assert request==dict(robot=robot,task=reviewed)
        if response.url.endswith("/vision/frame"):
            assert camera_packet(request)
            if rows and rows[-1].get("cameraDirection")=="forward":
                old_front=dict(request)
            if args.sample and rows[-1].get("cameraDirection")=="rear":
                key=(data["state"],data.get("routeLimit"))
                if key not in samples:
                    samples.add(key)
                    packet={k:v for k,v in request.items() if k!="ticket"}
                    payload=dict(packet=packet,pose=rows[-1]["pose"],row=data)
                    (args.out/f"{robot}-{len(samples)}.sensors").write_text(json.dumps(payload))
        data["fault"]=kind
        if before is not None:
            data["before"] = frozen(before)
            data["capturePose"] = before["pose"]
        rows.append(data)

    def capture(response):
        if response.url.endswith("/vision/start") or (not intercept and response.url.endswith("/vision/frame")):
            record(response,response.request.post_data_json)

    def inject(route):
        nonlocal fault, clean_confirmation, copied_probe
        packet=route.request.post_data_json
        assert camera_packet(packet)
        before=rows[-1] if rows else None
        kind=fault if before and before.get("cameraDirection")=="rear" else None
        if kind=="late":
            fault=None
            time.sleep(1.16)
        elif kind=="front-replay":
            fault=None
            for k in ("jpeg","depthMm","sideDepthMm"):
                packet[k]=old_front[k]
        elif kind=="false-floor":
            pose=rows[-1]["pose"]
            packet["depthMm"]=remove_obstacle_range(packet["depthMm"],pose)
            packet["sideDepthMm"]=[remove_obstacle_range(image,
                dict(pose,eye=np.asarray(pose["eye"])+offset*np.asarray(pose["right"])))
                for offset,image in zip(SIDE_OFFSETS,packet["sideDepthMm"],strict=True)]
        elif kind=="range-drift":
            views=[decode_depth(base64.b64decode(raw)) for raw in (packet["depthMm"],*packet["sideDepthMm"])]
            if len(drift_ranges)<12:
                drift_ranges[str(before["seq"])] = np.stack(views)
            shifted=[]
            for channel,depth in zip(("center","left","right"),views,strict=True):
                valid=(depth>=100)&(depth<=5000)
                bias=args.range_drift if args.drift_eye in ("all",channel) else 0
                biased=np.where(valid,np.minimum(depth.astype(np.int32)+bias,5000),depth)
                shifted.append(base64.b64encode(biased.astype("<u2").tobytes()).decode())
            packet["depthMm"],packet["sideDepthMm"] = shifted[0],shifted[1:]
        if resume_probe and clean_confirmation and not copied_probe and before["state"]=="confirming":
            previous, fov=clean_confirmation
            assert packet.keys()==previous.keys() and before["pose"]["fov"]!=fov
            packet=dict(previous,ticket=packet["ticket"])
            kind="copied-confirmation"
            copied_probe=True
        response=route.fetch(post_data=json.dumps(packet))
        try:
            record(response,packet,kind,before if kind in ("range-drift","copied-confirmation") else None)
            if resume_probe and not copied_probe and response.ok and rows[-1]["state"]=="confirming":
                clean_confirmation=packet,before["pose"]["fov"]
            route.fulfill(response=response)
        finally:
            response.dispose()

    page.on("response",capture)
    if intercept:
        page.route("**/vision/frame",inject)

    def wait(condition, name, timeout=60):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            page.wait_for_timeout(60)
            assert not errors,errors
            if rows and condition(rows[-1]):
                return rows[-1]
            if rows and rows[-1]["state"] in ("passed","failed","fault"):
                break
        raise AssertionError((robot,name,[(r["state"],r.get("step"),r["seconds"],
                                          r.get("rearCoverage"),r.get("routeLimit")) for r in rows[-8:]]))

    def move(selector, value):
        page.locator(selector).evaluate("""(el,value)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(value));
          el.dispatchEvent(new Event("input",{bubbles:true}));
        }""",value)

    def frozen(row):
        return [row[k] for k in ("seconds","robotXY","goalY","completed","replans")]

    try:
        page.goto(args.url+"/?view=train&room=kitchen",wait_until="domcontentloaded")
        page.locator("#robot").select_option(robot)
        task=ASSISTED_CUP if args.assisted else TASKS[args.checkpoint]
        if args.revisit:
            task=task.rstrip(".")+", then approach the avocado, then return home."
        page.locator("#task").fill(task)
        page.get_by_text("Use the robot’s camera instead",exact=True).click()
        if args.assisted:
            with page.expect_response(lambda r:r.url.endswith("/vision/interpret"),timeout=125000) as pending:
                page.get_by_role("button",name="Interpret with OpenAI").click()
            reply=pending.value
            translated=reply.json()
            assert reply.status==200 and translated["modelCalls"]==2, translated
            assert len(translated["instructions"])==6 and translated["instructions"][4]=="return to the cup"
            reviewed=translated["runTask"]
            print(robot,"reviewed a six-step checkpoint plan",flush=True)
        else:
            page.get_by_role("button",name="Check camera-guided task").click()
        page.get_by_role("region",name="Camera task preview").get_by_role("listitem").last.wait_for()
        page.get_by_role("button",name="Open first-person view").click()
        page.locator("canvas[data-kitchen=ready]").wait_for()
        if args.assisted:
            assert page.locator("#camera-task").input_value()==ASSISTED_CUP
            assert page.get_by_role("region",name="Reviewed instructions").get_by_role("listitem").count()==6
        move("#move",1.65 if args.checkpoint=="recorded" else 1.90)
        if args.challenge:
            page.locator("#distractor").select_option("WaterBottle")
            page.locator("#placement:enabled").click()
            move("#crossing",0. if args.mid_course else .40)
            move("#second-position",.55)
            if args.mid_course:
                # Retain the prepared transform, but keep the aisle clear
                # until a live rear step has been authorized.
                page.locator("#distractor").select_option("")
        page.get_by_role("button",name="Run kitchen task").click()
        if args.checkpoint=="recorded":
            verified=wait(lambda row:row.get("step")==2,"record first visual checkpoint",timeout=90)
            earlier=verified["completed"][0]["goalXY"]
            move("#move",1.90)
            wait(lambda row:row.get("step")==3 and row["state"]=="tracking"
                 and row["goalY"]>earlier[1]+.24,"approach the relocated target")
        first=wait(lambda row:row.get("cameraDirection")=="rear","turn on rear view",timeout=90)
        print(robot,"rear view at",first["robotXY"],"after",first["seconds"],flush=True)
        page.get_by_text("Rustic kitchen · Rear camera",exact=True).wait_for()
        page.screenshot(path=str(args.out/(robot+"-rear.png")),full_page=True)
        if args.range_drift:
            if args.mid_course:
                wait(lambda row:row["state"]=="tracking" and row.get("rearCoverage") is not None
                     and row["cameraDirection"]=="rear" and row["robotXY"][1]<first["robotXY"][1]-.015,
                     "begin reverse before injecting depth drift")
            fault="range-drift"
            wait(lambda _:sum(row["fault"]=="range-drift" for row in rows)>=8,"eight biased rear packets")
            drifted=[row for row in rows if row["fault"]=="range-drift"]
            moved=sum(frozen(row)!=row["before"] for row in drifted)
            print(robot,"rear drift",args.drift_eye,args.range_drift,"mm",len(drifted),"frames",moved,"changed the checkpoint",flush=True)
            if not args.observe_drift:
                assert moved==0
                assert any("below the kitchen floor" in (row["routeLimit"] or "") for row in drifted)
                resume_probe=True
            fault=None
        if args.challenge:
            if args.mid_course:
                wait(lambda row:row["state"]=="tracking" and row.get("rearCoverage") is not None
                     and row["seconds"]>=first["seconds"]+.16
                     and row["robotXY"][1]<first["robotXY"][1]-.015,"begin reverse before obstacle appears")
                page.locator("#distractor").select_option("WaterBottle")
            else:
                move("#crossing",0.)
            blocked=wait(lambda row:row["state"]=="blocked","rear obstacle")
            if args.mid_course:
                assert blocked["seconds"]>first["seconds"] and blocked["robotXY"][1]<first["robotXY"][1]
            fault="late"
            wait(lambda _:any(row["fault"]=="late" for row in rows),"late rear packet")
            late=next(row for row in rows if row["fault"]=="late")
            assert late["state"]=="stale" and frozen(blocked)==frozen(late)
            fault="front-replay"
            wait(lambda _:any(row["fault"]=="front-replay" for row in rows),"front frame replay")
            replay=next(row for row in rows if row["fault"]=="front-replay")
            assert replay["state"]=="replayed" and frozen(blocked)==frozen(replay)
            wait(lambda row:row["state"]=="blocked" and not row["fault"],"live rear obstruction")
            fault="false-floor"
            hidden=wait(lambda row:sum(r["fault"]=="false-floor" for r in rows)>=8,"false floor challenge")
            assert all(frozen(r)==frozen(blocked) and r["state"] in ("unverified","replayed","blocked","stale")
                       for r in rows if r["seq"]>=blocked["seq"])
            assert any(r["fault"]=="false-floor" and r["state"]=="unverified"
                       and r["routeLimit"]=="The rear cameras disagree about the floor." for r in rows)
            print(robot,"rear blocked through",hidden["seq"],flush=True)
            fault=None
            wait(lambda row:row["state"]=="blocked" and not row["fault"],"restore real range")
            page.locator("#distractor").select_option("")
        confirmed=wait(lambda row:row["state"]=="tracking" and row["cameraDirection"]=="rear"
                       and row["rearCoverage"] is not None and row["seconds"]>first["seconds"],"verified return")
        assert confirmed["rearCoverage"]>=.83
        if args.revisit:
            review=wait(lambda row:row["step"]==5 and row["state"]=="review","recheck the original after return")
            assert len(review["completed"])==4
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("img",name="Last tracked view").wait_for()
            page.get_by_role("button",name="Confirm original").click()
        end=wait(lambda row:row["state"]=="passed","home and wait")
        if resume_probe:
            replay=next(row for row in rows if row["fault"]=="copied-confirmation")
            assert replay["state"]=="replayed" and frozen(replay)==replay["before"]
        completed=end["completed"]
        if args.checkpoint=="home":
            assert len(completed)==(6 if args.revisit else 4) and completed[2]["action"]=="home"
            assert abs(end["robotXY"][1]+.91)<.145
            assert [r["cameraTarget"] for r in completed]==(
                ["avocado","avocado",None,None,"avocado",None] if args.revisit else ["avocado","avocado",None,None])
        else:
            assert len(completed)==6 and completed[4]["action"]=="return1"
            assert completed[4]["cameraTarget"] is None and completed[5]["cameraTarget"] is None
            assert completed[4]["goalXY"]==completed[5]["goalXY"]==completed[0]["goalXY"]
            assert abs(end["robotXY"][1]-completed[0]["goalXY"][1])<.145
            name="cup" if args.checkpoint=="cup" else "recorded stop near the avocado"
            assert any(r.get("returnTarget")==name for r in rows if r.get("cameraDirection")=="rear")
            assert any(r["cause"]=="return to verified checkpoint" for r in end["routeChanges"])
        assert completed[-1]["hold"]==(0.5 if args.revisit else 1.) and not any(r["contact"] for r in completed)
        print(robot,"returned to",completed[-1]["goalXY"],"stopped at",end["robotXY"],"after",end["seconds"],flush=True)
    finally:
        page.remove_listener("response",capture)
        if intercept:
            page.unroute_all(behavior="wait")
        (args.out/(robot+".json")).write_text(json.dumps(rows))
        if drift_ranges:
            np.savez_compressed(args.out/(robot+"-rear-drift.npz"),**drift_ranges)
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--width",type=int,default=1280)
    parser.add_argument("--sample",action="store_true")
    parser.add_argument("--challenge",action="store_true")
    parser.add_argument("--mid-course",action="store_true")
    parser.add_argument("--range-drift",type=int,choices=range(1,151),metavar="MM")
    parser.add_argument("--drift-eye",choices=("all","center","left","right"),default="all")
    parser.add_argument("--observe-drift",action="store_true")
    parser.add_argument("--revisit",action="store_true")
    parser.add_argument("--assisted",action="store_true")
    parser.add_argument("--checkpoint",choices=tuple(TASKS),default="home")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/return"))
    args=parser.parse_args()
    if args.mid_course and not (args.challenge or args.range_drift):
        parser.error("--mid-course requires --challenge or --range-drift")
    if args.observe_drift and not args.range_drift:
        parser.error("--observe-drift requires --range-drift")
    if args.challenge and args.range_drift:
        parser.error("Run --challenge and --range-drift separately")
    if args.assisted and (args.checkpoint!="cup" or args.revisit):
        parser.error("--assisted uses the six-step --checkpoint cup example")
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            run(browser,robot,args)
        browser.close()
