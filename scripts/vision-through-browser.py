"""Inject false floor and local outages into real rendered kitchen range maps."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

import numpy as np
from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet, through_bottle

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import SIDE_OFFSETS, decode_depth, layout


def run(browser,args,robot,case):
    page=browser.new_page(viewport={"width":1280,"height":900})
    page.set_default_timeout(60000)
    page.route("https://fonts.googleapis.com/**",lambda r:r.abort())
    errors=[]
    page.on("pageerror",lambda exc:errors.append(str(exc)))
    name=f"{robot}-{case}"
    rows=[]
    changed={}
    plane=layout()["plane"]
    active=False
    witness={"left":0,"right":1}.get(case)
    failures={}
    witness_pixels=[]
    extend_start=case in ("startup-extension","startup-margin","repeat-extension","two-blind")
    fail_after_return=case in ("visible-blind-return","visible-blind-spaced")
    synchronized=extend_start or fail_after_return or case.startswith("staggered") or case in ("three-overlap","neighbor-swap")
    startup=extend_start or case in ("startup","startup-blind")
    start_pose=None
    startup_image=None
    challenge=0
    def start(route):
        nonlocal start_pose
        response=route.fetch()
        start_pose=response.json()["pose"]
        route.fulfill(response=response)
    if startup:
        page.route("**/vision/start",start)
    blind=synchronized or case in ("startup-blind","blind","blind-late","blind-extension")
    def sample(data,pose,key):
        if args.sample and (extend_start or case.startswith("staggered")):
            record={k:v for k,v in data.items() if k!="ticket"}
            (args.out/f"{robot}-{key}.sensors").write_text(json.dumps(dict(pose=pose,**record)))
    def deliver(route,data):
        if not synchronized:
            return route.continue_(post_data=json.dumps(data))
        # Deliver only after recording the pose, or a fast client can
        # issue the final probe before its preceding response is logged.
        response=route.fetch(post_data=json.dumps(data))
        try:
            record(response,data["ticket"])
            route.fulfill(response=response)
        finally:
            response.dispose()
    def inject(route):
        nonlocal startup_image,challenge
        data=route.request.post_data_json
        assert camera_packet(data)
        if args.sample and case.startswith("staggered") and rows:
            sample(data,rows[-1]["pose"],str(len(rows)+1))
        if extend_start and not rows:
            startup_image=data["sideJpeg"]
        if active and case=="swapped":
            data["sideDepthMm"].reverse()
            changed[data["ticket"]]=1
            return deliver(route,data)
        if active and (rows or start_pose):
            issued_pose=rows[-1]["pose"] if rows else start_pose
            count=through_bottle(data,issued_pose,plane,fault="blind" if blind else "floor")
            if (not count and args.probe_gap and witness is not None and witness_pixels
                    and len(rows)>=2 and rows[-1]["state"]==rows[-2]["state"]=="confirming"
                    and rows[-1]["pose"]["fov"]!=rows[-2]["pose"]["fov"]):
                # Lose the measured patch only on the final zoom challenge.
                raw=data["sideDepthMm"][witness]
                depth=decode_depth(base64.b64decode(raw)).copy()
                depth[witness_pixels.pop()]=0
                data["sideDepthMm"][witness]=base64.b64encode(depth.tobytes()).decode()
                failures[data["ticket"]]="probe-gap"
                return deliver(route,data)
            if count:
                if blind:
                    pose=issued_pose
                    for k,delta in enumerate(SIDE_OFFSETS):
                        shifted=dict(pose,eye=np.asarray(pose["eye"])+delta*np.asarray(pose["right"]))
                        side={"depthMm":data["sideDepthMm"][k]}
                        assert through_bottle(side,shifted,plane,fault="blind")>=12
                        data["sideDepthMm"][k]=side["depthMm"]
                    failures[data["ticket"]]="blind"
                if witness is not None:
                    # The first three packets leave one real view of the bottle.
                    # Then that sensor loses just the rays on the bottle.
                    n=len(failures)
                    mode="seen" if n<3 else ("hole" if n<7 else "saturated" if n<11 else "floor")
                    for k,delta in enumerate(SIDE_OFFSETS):
                        if k==witness and mode=="seen":
                            continue
                        pose=rows[-1]["pose"]
                        shifted=dict(pose,eye=np.asarray(pose["eye"])+delta*np.asarray(pose["right"]))
                        side={"depthMm":data["sideDepthMm"][k]}
                        assert through_bottle(side,shifted,plane,fault=mode if k==witness else "floor")>=12
                        if k==witness and mode=="hole" and not witness_pixels:
                            original=decode_depth(base64.b64decode(data["sideDepthMm"][k]))
                            masked=decode_depth(base64.b64decode(side["depthMm"]))
                            witness_pixels.append(original!=masked)
                        data["sideDepthMm"][k]=side["depthMm"]
                    failures[data["ticket"]]=mode
                if extend_start:
                    if len(rows)<2:
                        sample(data,issued_pose,"start"+str(len(rows)))
                    elif "sideJpeg" in data:
                        sample(data,issued_pose,"hold")
                    elif rows[-1]["state"]=="tracking":
                        sample(data,issued_pose,"near")
                changed[data["ticket"]]=count
                return deliver(route,data)
            if rows and rows[-1]["fault"]:
                sample(data,issued_pose,"clear")
            if (extend_start and args.replay_eye and challenge<2 and len(rows)>=2
                    and rows[-1]["state"]==rows[-2]["state"]=="confirming"
                    and rows[-1]["pose"]["fov"]!=rows[-2]["pose"]["fov"]):
                assert "sideJpeg" in data and startup_image
                data["sideJpeg"]=startup_image if not challenge else data["jpeg"]
                failures[data["ticket"]]=("old-eye","duplicate-eye")[challenge]
                challenge+=1
                return deliver(route,data)
        if synchronized:
            return deliver(route,data)
        route.continue_()
    def record(response,ticket):
        if not response.ok:
            errors.append(response.text())
            return
        row=response.json()
        row.pop("ticket")
        row["altered"]=changed.get(ticket,0)
        row["fault"]=failures.get(ticket)
        rows.append(row)
    def capture(response):
        if response.url.endswith("/vision/frame"):
            record(response,response.request.post_data_json["ticket"])
    page.route("**/vision/frame",inject)
    if not synchronized:
        page.on("response",capture)
    def wait(check,what):
        until=time.monotonic()+45
        while time.monotonic()<until:
            page.wait_for_timeout(50)
            assert not errors,errors
            if rows and check(rows[-1]):
                return rows[-1]
            if rows and rows[-1]["state"] in ("passed","failed","fault"):
                break
        raise AssertionError((name,what,[(r["state"],r["altered"],r["seconds"]) for r in rows[-8:]]))
    def move(y,selector="#move"):
        page.locator(selector).evaluate("""(el,y)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(y));
          el.dispatchEvent(new Event("input",{bubbles:true}));
        }""",y)
    def frozen(r):
        return [r[k] for k in ("seconds","robotXY","goalY","replans")]
    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.locator("#vision-robot").select_option(robot)
        page.locator("#prop").select_option("Avocado")
        page.locator("#query").fill("avocado")
        if args.local:
            page.get_by_label("Import a second GLB").set_input_files(args.local)
            # A full-width imported prop can overlap the aisle even in the
            # side slot. Stage its position with the slot empty before start.
            page.locator("#placement:enabled").click()
            page.select_option("#distractor","")
            page.locator("#distractor:enabled").wait_for()
        # Leave space for the near side of the bottle and the 40 cm stop margin.
        short_target=(.95 if case=="visible-blind-spaced" else .90) if robot=="g1" else 1.
        move(short_target if extend_start or case in ("extension","blind-extension","clear-extension") else 1.8)
        if startup:
            active=blind
            page.select_option("#distractor","WaterBottle")
            page.locator("#placement:enabled").click()
        page.get_by_text("Start tracking").click()
        if extend_start:
            wait(lambda r:r["state"]=="tracking" and r["seconds"]>=.65,"short route")
            assert all(r["fault"]=="blind" and not r["replans"] for r in rows)
            # Stop margin reaches the base before the upper surface's
            # projection enters the nominal route.
            destination=(1.16 if robot=="g1" else 1.26) if case=="startup-margin" else 1.8
            move(destination)
            def extended(r):
                return any(d["label"]=="avocado" and d["xy"][1]>destination-.11 for d in r["detections"])
            wait(lambda r:sum(map(extended,rows))>=10,"extend past unseen obstacle")
            first=next(i for i,r in enumerate(rows) if extended(r))
            prior=rows[first-1]
            print(name,"advance",round(rows[-1]["seconds"]-prior["seconds"],3),
                  "replans",rows[-1]["replans"],"states",sorted({f["state"] for f in rows[first:]}),flush=True)
            if args.probe:
                if args.sample:
                    page.select_option("#distractor","")
                    wait(lambda r:not r["fault"],"sample cleared aisle")
                return
            assert all(r["fault"]=="blind" and frozen(r)==frozen(prior) for r in rows[first:])
            assert all(r["state"]=="unverified" for r in rows[first+2:])
            page.get_by_role("status").filter(has_text="Checking the longer route").wait_for(timeout=3000)
            if case=="repeat-extension":
                for cycle in range(2):
                    move(short_target)
                    wait(lambda r:r["state"]=="tracking" and r["seconds"]>prior["seconds"]+.15,
                         "resume the original short walk")
                    assert not rows[-1]["replans"] and rows[-1]["goalY"]==prior["goalY"]
                    start=len(rows)
                    move(destination)
                    wait(lambda r:sum(map(extended,rows[start:]))>=8,"hold again on longer route")
                    first=next(i for i in range(start,len(rows)) if extended(rows[i]))
                    prior=rows[first-1]
                    print(name,"cycle",cycle+1,"advance",rows[-1]["seconds"]-prior["seconds"],
                          "replans",rows[-1]["replans"],flush=True)
                    assert all(r["fault"]=="blind" and frozen(r)==frozen(prior) for r in rows[first:])
                    assert all(r["state"]=="unverified" for r in rows[first+2:])
            if case=="two-blind":
                page.get_by_text("Third object",exact=True).click()
                page.select_option("#third-prop","WaterBottle")
                wait(lambda r:r["state"]=="blocked","other bottle visible")
                start=len(rows)
                wait(lambda r:len(rows)>=start+5,"hold both bottles")
                assert all(frozen(r)==frozen(prior) for r in rows[first:])
                page.get_by_role("button",name="Remove third object").click()
                start=len(rows)
                wait(lambda r:len(rows)>=start+10,"hold after visible bottle leaves")
                print(name,"visible removed",rows[-1]["state"],"advance",rows[-1]["seconds"]-prior["seconds"],flush=True)
                assert all(r["fault"]=="blind" and frozen(r)==frozen(prior) for r in rows[first:])
            page.select_option("#distractor","")
            last=wait(lambda r:r["state"]=="passed","clear longer route")
            assert all(frozen(r)==frozen(prior) for r in rows[first:] if r["fault"])
            assert any(r["state"]=="confirming" and not r["fault"] for r in rows[first:])
            if args.replay_eye:
                faults=[r for r in rows if r["fault"] in ("old-eye","duplicate-eye")]
                assert len(faults)==2 and all(r["missingEye"] and r["state"]=="unverified" for r in faults)
                assert sum(r["state"]=="confirming" for r in rows[faults[-1]["seq"]:])>=2
            assert last["replans"]==1 and abs(last["robotXY"][1]+last["standoff"]-destination)<.12
            print(name,"held, replanned once and passed",flush=True)
            return
        if startup:
            wait(lambda r:len(rows)>=8,"startup with an obstacle")
            if blind:
                assert all(r["fault"]=="blind" for r in rows)
                print(name,"advance",rows[-1]["seconds"],"states",sorted({f["state"] for f in rows}),flush=True)
                if args.probe:
                    page.remove_listener("response",capture)
                    return
            if blind:
                assert all(r["initialMismatch"] for r in rows),rows[-1]
                page.get_by_text("Checking the aisle before moving",exact=True).wait_for(timeout=2500)
            assert all(frozen(r)==[0,rows[0]["robotXY"],None,0] for r in rows),frozen(rows[-1])
            assert all(r["state"]==("unverified" if blind else "blocked") for r in rows[2:]),[r["state"] for r in rows]
            page.locator("#placement").click()
            last=wait(lambda r:r["state"]=="passed","clear startup obstacle")
            assert any(r["state"]=="confirming" for r in rows[8:])
            assert not last["replans"] and abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
            print(name,"held then passed",flush=True)
            return
        wait(lambda r:r["state"]=="tracking" and r["seconds"]>.24,"acquisition")
        if case=="neighbor-swap":
            page.get_by_text("Third object",exact=True).click()
            page.select_option("#third-prop","WaterBottle")
            move(-.16,"#third-crossing")
            move(1.50,"#third-position")
            def at_pair(r,y):
                return (len(r["detections"])==2 and
                        any(d["label"]=="avocado" and abs(d["xy"][1]-(y-.045))<.05
                            for d in r["detections"]))
            wait(lambda r:r["state"]=="tracking" and at_pair(r,1.8),"neighbor in view")
            def swap(y,other):
                # Both changes occur in the same UI task so the next camera
                # sees only the new arrangement. No identity metadata sent.
                page.evaluate("""([a,b])=>{
                  for(const [selector,value] of [['#move',a],['#third-position',b]]){
                    const el=document.querySelector(selector);
                    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(value));
                    el.dispatchEvent(new Event('input',{bubbles:true}));
                  }
                }""",[y,other])
            start=len(rows)
            swap(1.50,1.80)
            wait(lambda r:sum(at_pair(f,1.50) for f in rows[start:])>=10,"swap at constant count")
            first=next(i for i in range(start,len(rows)) if at_pair(rows[i],1.50))
            stable=rows[first-1]
            observed=rows[first:]
            print(name,"states",sorted({r["state"] for r in observed}),
                  "advance",round(observed[-1]["seconds"]-stable["seconds"],3),flush=True)
            if args.probe:
                return
            assert all(r["state"]=="separate" and at_pair(r,1.50) and frozen(r)==frozen(stable)
                       for r in observed)
            page.get_by_role("status").filter(has_text="Objects may have swapped places").wait_for(timeout=2500)
            assert all(r["positionExchange"] for r in observed)
            page.screenshot(path=str(args.out/(name+"-hold.png")),full_page=True)
            swap(1.80,1.50)
            wait(lambda r:r["state"]=="separate" and at_pair(r,1.80),"original restored")
            page.get_by_role("button",name="Remove third object").click()
            wait(lambda r:r["state"]=="review" and r["positionExchange"],"isolated target")
            assert all(frozen(r)==frozen(stable) for r in rows[first:])
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()
            last=wait(lambda r:r["state"]=="passed","approved original")
            assert not last["positionExchange"] and not last["replans"]
            assert abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
            print(name,"passed",flush=True)
            return
        if case=="three-overlap":
            page.select_option("#distractor","WaterBottle")
            wait(lambda r:len(r["detections"])==2,"side decoy")
            page.get_by_text("Third object",exact=True).click()
            page.select_option("#third-prop","WaterBottle")
            move(-.32,"#third-crossing")
            move(1.8,"#third-position")
            joined=None
            for x in (-.32,-.27,-.19,-.08,0):
                move(x,"#third-crossing")
                start=len(rows)
                wait(lambda r:len(rows)>=start+6,"overlap")
                if x==-.27:
                    assert all(len(r["detections"])==3 and r["state"]=="tracking" for r in rows[-3:])
                if x>=-.19 and not args.probe:
                    if joined is None:
                        joined=next(i for i in range(start,len(rows)) if len(rows[i]["detections"])==2)
                    assert all(frozen(r)==frozen(rows[joined-1]) and r["state"]=="separate"
                               for r in rows[joined:])
            page.screenshot(path=str(args.out/(name+"-joined.png")),full_page=True)
            if not args.probe:
                move(-.40,"#third-crossing")
                resumed=wait(lambda r:r["state"]=="tracking" and len(r["detections"])==3,"three apart")
                assert resumed["seconds"]>rows[joined]["seconds"]
                assert any(r["state"]=="confirming" for r in rows[joined:])
                last=wait(lambda r:r["state"]=="passed","finish after separation")
                assert not last["replans"] and abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
                print(name,"passed",flush=True)
            return
        if case.startswith("staggered"):
            page.select_option("#distractor","WaterBottle")
            page.locator("#placement:enabled").click()
            held=wait(lambda r:r["state"]=="blocked","first bottle")
            start=len(rows)
            page.get_by_text("Third object",exact=True).click()
            page.select_option("#third-prop","WaterBottle")
            wait(lambda r:len(r["detections"])==3 and r["state"]=="blocked","initial third position")
            move(.9,"#third-position")
            move(-.19,"#third-crossing")
            def both(r):
                return (r["state"]=="blocked" and len(r["detections"])==3 and
                        any(d["xy"][0]<1.86 and d["xy"][1]>.84 for d in r["detections"]))
            wait(lambda r:sum(map(both,rows[start:]))>=5,"staggered obstacles")
            active=case=="staggered-blind"
            move(1.25 if robot=="g1" else 1.4)
            short=len(rows)
            wait(lambda r:len(rows)>=short+12,"shorter route with near obstruction")
            assert all(frozen(r)==frozen(held) for r in rows[start:])
            if active:
                assert all(r["fault"]=="blind" for r in rows[-8:])
            remove_far=page.get_by_role("button",name="Remove third object")
            far_first=case=="staggered-far"
            if far_first:
                remove_far.click()
            else:
                page.select_option("#distractor","")
            single=len(rows)
            wait(lambda r:len(rows)>=single+12,"one remaining")
            print(name,"single",rows[-1]["state"],rows[-1]["seconds"]-held["seconds"],flush=True)
            page.screenshot(path=str(args.out/(name+"-single.png")),full_page=True)
            if args.probe:
                return
            if far_first:
                assert all(frozen(r)==frozen(held) for r in rows[single:])
                page.select_option("#distractor","")
            def walking(r):
                return r["state"]=="tracking" and r["replans"]==1
            wait(walking,"shortened walk")
            # Several steps may already have arrived while taking the screenshot.
            first_walk=next(i for i in range(single,len(rows)) if walking(rows[i]))
            assert rows[first_walk]["seconds"]>held["seconds"]
            assert all(frozen(r)==frozen(held) for r in rows[start:first_walk])
            assert sum(r["state"]=="confirming" for r in rows[single:first_walk])>=2
            longer=len(rows)
            move(1.8)
            if not far_first:
                def extended(r):
                    return any(d["label"]=="avocado" and d["xy"][1]>1.5 for d in r["detections"])
                wait(lambda r:sum(map(extended,rows[longer:]))>=10,"hold again behind far bottle")
                first=next(i for i in range(longer,len(rows)) if extended(rows[i]))
                assert all(frozen(r)==frozen(rows[first-1]) for r in rows[first:])
                assert all(r["state"]=="blocked" for r in rows[first:])
                remove_far.click()
            last=wait(lambda r:r["state"]=="passed","clear longer walk")
            assert last["replans"]==2 and abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
            print(name,"passed",flush=True)
            return
        if fail_after_return or case in ("visible-return","two-visible"):
            page.select_option("#distractor","WaterBottle")
            page.locator("#placement:enabled").click()
            held=wait(lambda r:r["state"]=="blocked","first bottle enters the aisle")
            start=len(rows)
            if case!="two-visible":
                move(short_target)
                wait(lambda r:len(rows)>=start+10,"closer destination")
                print(name,"short route",rows[-1]["state"],rows[-1]["seconds"]-held["seconds"],flush=True)
                if args.probe and not synchronized:
                    page.remove_listener("response",capture)
                    return
                assert rows[-1]["state"]=="tracking" and rows[-1]["replans"]==1
                assert rows[-1]["seconds"]>held["seconds"]
                if fail_after_return:
                    active=True
                    first_loss=wait(lambda r:r["fault"]=="blind" and r["state"] in ("tracking","review"),
                                    "ranges fail beyond short stop")
                    if first_loss["state"]=="review":
                        assert case!="visible-blind-spaced"
                        start=len(rows)
                        wait(lambda r:len(rows)>=start+5,"hold during review")
                        assert all(frozen(r)==frozen(first_loss) for r in rows[start:])
                        page.get_by_role("button",name="Review object").click()
                        page.get_by_role("button",name="Confirm original").click()
                        wait(lambda r:r["state"]=="tracking" and r["fault"]=="blind","confirmed original")
                        print(name,"identity reviewed",flush=True)
                start=len(rows)
                move(1.8)
                def extended(r):
                    return any(d["label"]=="avocado" and d["xy"][1]>1.5 for d in r["detections"])
                wait(lambda r:sum(map(extended,rows[start:]))>=10,"hold again after re-extension")
                first=next(i for i in range(start,len(rows)) if extended(rows[i]))
                prior=rows[first-1]
                assert prior["replans"]==1 and all(frozen(r)==frozen(prior) for r in rows[first:])
                if active:
                    assert all(r["fault"]=="blind" for r in rows[first:])
                    assert all(r["state"]=="unverified" for r in rows[first+2:])
                else:
                    assert all(r["state"]=="blocked" for r in rows[first:])
                page.select_option("#distractor","")
            else:
                page.get_by_text("Third object",exact=True).click()
                page.select_option("#third-prop","WaterBottle")
                def both(r):
                    return (r["state"]=="blocked" and len(r["detections"])==3 and
                            sum(d["label"]=="water bottle" for d in r["detections"])==2)
                wait(lambda r:sum(map(both,rows[start:]))>=5,"two separate bottles")
                page.screenshot(path=str(args.out/(name+"-both.png")),full_page=True)
                move(.9,"#third-position")
                move(-.19,"#third-crossing")
                wait(lambda r:both(r) and any(d["xy"][0]<1.86 and d["xy"][1]>.84
                     for d in r["detections"]),"third bottle moved independently")
                page.select_option("#distractor","")
                start_single=len(rows)
                wait(lambda r:len(rows)>=start_single+10,"one remaining bottle")
                assert all(frozen(r)==frozen(held) for r in rows[start:])
                assert all(r["state"]=="blocked" and len(r["detections"])==2 for r in rows[-5:])
                page.set_viewport_size({"width":390,"height":844})
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                page.locator("#third-position").scroll_into_view_if_needed()
                page.screenshot(path=str(args.out/(name+"-mobile.png")))
                page.get_by_role("button",name="Remove third object").click()
            last=wait(lambda r:r["state"]=="passed","after last bottle leaves")
            if active:
                assert all(frozen(r)==frozen(prior) for r in rows[first:] if r["fault"])
            assert last["replans"]==(0 if case=="two-visible" else 2)
            assert abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
            print(name,"passed",flush=True)
            return
        if case=="clear-extension":
            wait(lambda r:r["seconds"]>=1.4,"walk without an obstacle")
            move(1.8)
            wait(lambda r:r["replans"]==1 or r["floorChanged"],"change target without an obstacle")
            assert not any(r["floorChanged"] for r in rows),rows[-1]
            last=wait(lambda r:r["state"]=="passed","clear longer route")
            assert last["replans"]==1 and abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
            assert not any(r["state"]=="unverified" for r in rows)
            print(name,"clear route passed",flush=True)
            return
        if case=="swapped":
            active=True
            wait(lambda r:sum(bool(f["altered"]) for f in rows)>=6,"swapped side views")
            index=next(i for i,r in enumerate(rows) if r["altered"])
            active=False
            wait(lambda r:r["state"]=="review","restore registered views")
            assert all(frozen(r)==frozen(rows[index-1]) and r["state"]=="unverified"
                       and not r["sideBlocked"] for r in rows[index:] if r["altered"])
            assert frozen(rows[-1])==frozen(rows[index-1])
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()
            last=wait(lambda r:r["state"]=="passed","finish after registration recovers")
            assert not last["replans"] and abs(last["robotXY"][1]+last["standoff"]-1.8)<.12
            print(name,"swapped maps rejected, reviewed and passed",flush=True)
            return
        if not args.local:
            page.select_option("#distractor","WaterBottle")
        if blind:
            if case=="blind-late":
                wait(lambda r:r["robotXY"][1]>-.55,"robot walking down aisle")
            for ev in (-.75,.5,0.):
                move(ev,"#exposure")
                start=len(rows)
                wait(lambda r:len(rows)>=start+3,"exposure without an obstacle")
                assert all(r["state"]=="tracking" for r in rows[start:]),rows[-1]
        active=case!="remembered"
        if args.local:
            page.select_option("#distractor","local-second")
        else:
            page.locator("#placement:enabled").click()
        if blind:
            if case=="blind-extension":
                near=wait(lambda r:r["fault"]=="blind" and r["state"]=="tracking","beyond short stop")
                wait(lambda r:r["seconds"]>=near["seconds"]+.25,"short route stays open")
                move(1.8)
            def on_route(f):
                return f["fault"]=="blind" and (case!="blind-extension" or
                    any(d["label"]=="avocado" and d["xy"][1]>1.5 for d in f["detections"]))
            count=4 if args.probe else 10
            wait(lambda r:sum(on_route(f) for f in rows)>=count,"color-only obstacle")
            first=next(i for i,f in enumerate(rows) if on_route(f))
            prior=rows[first-1]
            print(name,"initial advance",round(rows[-1]["seconds"]-prior["seconds"],3),
                  "states",sorted({f["state"] for f in rows[first:]}),flush=True)
            if args.probe:
                page.remove_listener("response",capture)
                page.wait_for_timeout(100)
                return
            page.get_by_role("status").filter(has_text="Unexpected change in the aisle").wait_for(timeout=2500)
            page.screenshot(path=str(args.out/(name+"-held.png")))
            for ev in (-.75,.5,0.):
                move(ev,"#exposure")
                start=len(rows)
                wait(lambda r:len(rows)>=start+4,"lighting while obstacle remains")
            assert all(frozen(r)==frozen(prior) and r["state"]=="unverified" and r["floorChanged"]
                       and not r["sideBlocked"] and not r["lostSight"] and not r["checkingObstacle"]
                       and [d["label"] for d in r["detections"]]==["avocado"] for r in rows[first:])
            if args.local:
                page.select_option("#distractor","")
            else:
                page.locator("#placement").click()
            wait(lambda r:r["state"]=="tracking" and r["seconds"]>prior["seconds"],"clear aisle")
            assert all(frozen(r)==frozen(prior) for r in rows[first:] if r["fault"])
            assert any(r["state"]=="confirming" and not r["fault"] for r in rows[first:])
            page.select_option("#distractor","")
            last=wait(lambda r:r["state"]=="passed","finish after color-only stop")
            error=abs(last["robotXY"][1]+last["standoff"]-1.8)
            assert error<.12 and last["replans"]==int(case=="blind-extension") and not last["floorChanged"]
            print(name,"passed, error",round(error,3),flush=True)
            return
        if witness is not None:
            wait(lambda r:sum(f["fault"]=="floor" for f in rows)>=8,"loss of last reliable camera")
            first=next(i for i,r in enumerate(rows) if r["fault"])
            prior=rows[first-1]
            bad=rows[first:]
            print(name,[(mode,round(max(f["seconds"] for f in bad if f["fault"]==mode)-prior["seconds"],3))
                        for mode in ("seen","hole","saturated","floor")],flush=True)
            if args.probe:
                page.remove_listener("response",capture)
                page.wait_for_timeout(100)
                return
            assert all(frozen(f)==frozen(prior) and f["state"]=="unverified"
                       and not f["lostSight"] and [o["label"] for o in f["detections"]]==["avocado"]
                       for f in bad),bad[-1]
            assert all(f["checkingObstacle"]==(f["fault"]!="seen") for f in bad)
            page.get_by_role("status").filter(has_text="Rechecking the obstacle").wait_for(timeout=3000)
            page.screenshot(path=str(args.out/(name+"-held.png")))
            if args.exposure:
                for ev in (-.75,.5,0.):
                    move(ev,"#exposure")
                    start=len(rows)
                    wait(lambda r:len(rows)>=start+5,"exposure change with false depth")
                    assert all(frozen(f)==frozen(prior) and f["checkingObstacle"] for f in rows[start:])
            page.locator("#placement").click()
            resumed=wait(lambda r:r["state"]=="tracking" and r["seconds"]>prior["seconds"],"real clearance")
            if args.probe_gap:
                probes=[f for f in rows[first:] if f["fault"]=="probe-gap"]
                print(name,"probe gap",[(r["state"],r["seconds"]-prior["seconds"]) for r in probes],flush=True)
                assert len(probes)==1 and probes[0]["state"]=="unverified"
                assert sum(f["state"]=="confirming" for f in rows[probes[0]["seq"]:])>=2
            assert all(frozen(f)==frozen(prior) for f in rows[first:] if f["fault"])
            assert any(f["state"]=="confirming" for f in rows[first:] if not f["fault"])
            assert not resumed["replans"] and not resumed["sideBlocked"]
            active=False
            page.select_option("#distractor","")
            last=wait(lambda r:r["state"]=="passed","stop after last camera recovery")
            error=abs(last["robotXY"][1]+last["standoff"]-1.8)
            assert error<.12 and last["replans"]==0,last
            print(name,"passed, error",round(error,3),flush=True)
            return
        if case=="remembered":
            wait(lambda r:r["state"]=="blocked","initial obstruction")
            active=True
        if case=="extension":
            near=wait(lambda r:r["altered"] and r["state"]=="tracking","beyond stop")
            wait(lambda r:r["altered"] and r["seconds"]>near["seconds"]+.1,"short path still open")
            move(1.8)
        def affected(r):
            return r["altered"] and (case!="extension" or
                any(d["label"]=="avocado" and d["xy"][1]>1.5 for d in r["detections"]))
        wait(lambda r:any(affected(f) for f in rows) and len(rows)-next(i for i,f in enumerate(rows) if affected(f))>=8,"eight through-returns")
        first=next(i for i,r in enumerate(rows) if affected(r))
        prior=rows[first-1]
        bad=rows[first:]
        print(name,"pixels",bad[0]["altered"],"advance",round(bad[-1]["seconds"]-prior["seconds"],3),
              "states",sorted(set(r["state"] for r in bad)),flush=True)
        if not args.probe:
            page.get_by_role("status").filter(has_text="Side camera sees an obstacle").wait_for(timeout=3000)
        page.screenshot(path=str(args.out/(name+"-hold.png")))
        if args.probe:
            page.remove_listener("response",capture)
            page.wait_for_timeout(120)
            return
        assert all(frozen(r)==frozen(prior) and r["state"]=="unverified" and r["sideBlocked"] and not r["lostSight"]
                   and [d["label"] for d in r["detections"]]==["avocado"] for r in bad),bad[-1]
        active=False
        restored=wait(lambda r:not r["altered"] and r["state"]=="blocked","real obstruction restored")
        assert all(frozen(r)==frozen(prior) for r in rows[first:])
        page.locator("#placement").click()
        resumed=wait(lambda r:r["state"]=="tracking" and r["seconds"]>restored["seconds"],"clearance")
        assert not resumed["sideBlocked"] and resumed["replans"]==int(case=="extension")
        assert any(r["state"]=="confirming" for r in rows[restored["seq"]:])
        page.select_option("#distractor","")
        last=wait(lambda r:r["state"]=="passed","finish")
        error=abs(last["robotXY"][1]+last["standoff"]-1.8)
        assert error<.12 and last["replans"]==resumed["replans"],last
        print(name,"passed, error",round(error,3),flush=True)
    finally:
        if synchronized:
            page.unroute_all(behavior="wait")
        elif not args.probe:
            page.remove_listener("response",capture)
        (args.out/(name+".json")).write_text(json.dumps(rows))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/through"))
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--cases",nargs="+",choices=["neighbor-swap","staggered","staggered-blind","staggered-far","three-overlap","visible-blind-spaced","visible-blind-return","two-visible","visible-return","repeat-extension","two-blind","startup-margin","startup-extension","startup","startup-blind","new","remembered","extension","swapped","left","right","blind","blind-late","blind-extension","clear-extension"],default=["new","remembered","extension"])
    parser.add_argument("--local",type=Path,help="Use a held-out GLB as a color-only obstacle")
    parser.add_argument("--exposure",action="store_true",help="Change exposure while all ranges look clear")
    parser.add_argument("--probe-gap",action="store_true",help="Lose obstacle pixels again on the final zoom check")
    parser.add_argument("--replay-eye",action="store_true",help="Replay and duplicate the right image on two final clearance probes")
    parser.add_argument("--sample",action="store_true",help="Store local ticket-free calibration frames")
    parser.add_argument("--probe",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            for case in args.cases:
                run(browser,args,robot,case)
        browser.close()
