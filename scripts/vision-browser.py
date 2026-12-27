"""Local camera test against the actual splat, model, and MuJoCo worker."""
import argparse
import base64
import json
from pathlib import Path
from statistics import median
import time
import numpy as np
from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet

parser=argparse.ArgumentParser()
parser.add_argument("--url",default="http://127.0.0.1:5197")
parser.add_argument("--robots",nargs="+",default=["g1","go2"])
parser.add_argument("--local",type=Path,help="Run with a held-out self-contained GLB")
parser.add_argument("--prop", choices=["Avocado","Lantern","ToyCar"],default="Avocado")
parser.add_argument("--query",default="avocado")
parser.add_argument("--start-y",type=float,default=1.)
parser.add_argument("--end-y",type=float,default=1.8)
parser.add_argument("--clutter",action="store_true",help="Check two simultaneous items, identity conflict and path obstruction")
parser.add_argument("--clearance-replay",action="store_true",help="Freeze both sensors on the first apparently clear frame")
parser.add_argument("--pending-review",action="store_true",help="Restore the original while a copy frame is pending")
parser.add_argument("--probe-clearance",action="store_true",help="Measure the replay without enforcing recovery")
parser.add_argument("--partial-depth",action="store_true",help="Remove range readings only at the blocking bottle")
parser.add_argument("--faults",action="store_true",help="Inject missing depth and late frames during tracking")
parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision"))
args=parser.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
for y in (args.start_y,args.end_y):
    if not .55<=y<=1.95 or abs(y*20-round(y*20))>1e-6:
        parser.error("Choose aisle positions from .55 to 1.95 in .05 m increments.")
if (args.partial_depth or args.clearance_replay or args.pending_review) and not args.clutter:
    parser.error("This interference test requires --clutter.")
if args.clutter and (args.prop!="Avocado" or args.local or args.query!="avocado" or args.end_y<1.7):
    parser.error("Use the avocado and a distant final position for the clutter test.")
if abs(args.end_y-args.start_y)<.4:
    parser.error("Test a displacement of at least 40 cm.")

with sync_playwright() as pw:
    browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
    page=browser.new_page(viewport={"width":1340,"height":960})
    page.set_default_timeout(120000)
    page.route("https://fonts.googleapis.com/**",lambda route:route.abort())
    starts=[]
    page.on("request",lambda r:starts.append(r.url) if r.url.endswith("/vision/start") else None)
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    rows=[]

    fault=[]
    injected=[]
    region=None
    modes={}
    replay={}
    pending=[]
    before_click=set()
    def restore():
        set_second("")
        page.get_by_text("Show object").click()
        page.get_by_role("button",name="Review object").click(timeout=4000)
    def interfere(route):
        if pending:
            pending.clear()
            before_click.add(route.request.post_data_json["ticket"])
            restore()
            return route.continue_()
        if not fault:
            return route.continue_()
        mode=fault.pop(0)
        data=route.request.post_data_json
        injected.append(data["ticket"])
        modes[data["ticket"]]=mode
        if mode in ("patch","saturated","floor-hole"):
            depth=np.frombuffer(base64.b64decode(data["depthMm"]),dtype="<u2").reshape(192,192).copy()
            x,y,w,h=region
            # Alter only the sensor stream. Leave the actual prop and RGB intact.
            depth[y:y+h,x:x+w]=65535 if mode=="saturated" else 0
            data["depthMm"]=base64.b64encode(depth.tobytes()).decode()
        elif mode=="no-depth":
            data["depthMm"]=base64.b64encode(bytes(192*192*2)).decode()
        elif mode=="late":
            time.sleep(1.15)
        elif mode=="replay":
            data.update(replay)
        route.continue_(post_data=json.dumps(data))

    if args.faults or args.partial_depth or args.clearance_replay or args.pending_review:
        page.route("**/vision/frame",interfere)

    def capture(r):
        if r.url.endswith("/vision/frame"):
            if not camera_packet(r.request.post_data_json):
                errors.append("Unexpected metadata in frame request")
                return
            if not r.ok:
                errors.append(r.text())
                return
            body=r.json()
            if armed and not replay and body["state"]=="confirming":
                source=r.request.post_data_json
                replay.update({k:source[k] for k in ("jpeg","depthMm")})
                injected.clear()
                fault.extend(["replay"]*6)
            body.pop("ticket")
            frame_ticket=r.request.post_data_json["ticket"]
            if frame_ticket in before_click:
                body["beforeReviewClick"]=True
            if frame_ticket in injected:
                body["injected"]=injected.index(frame_ticket)+1
                body["fault"]=modes[frame_ticket]
            body["wall"]=round(time.monotonic()-start,3)
            rows.append(body)
    page.on("response",capture)

    def wait_for(predicate,description):
        initial=len(rows)
        end=time.monotonic()+45
        while time.monotonic()<end:
            page.wait_for_timeout(75)
            alert=page.locator('[role="alert"]')
            assert not alert.count(),alert.first.inner_text()
            assert not errors, errors
            if len(rows)-initial>=65 and all(r["state"]=="lost" for r in rows[-65:]):
                shot("unrecognized")
                raise AssertionError((description,"65 consecutive misses",rows[-1]))
            if rows:
                assert rows[-1]["state"] not in ("failed","fault"),rows[-1]
                if predicate(rows[-1]):
                    print(robot,description,rows[-1]["seq"],rows[-1]["seconds"],flush=True)
                    return rows[-1]
        shot("timeout")
        raise AssertionError((description,rows[-1:]))

    def move(y):
        page.locator("#move").evaluate("""(el,y)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(y));
          el.dispatchEvent(new Event("input",{bubbles:true}));
        }""",y)

    def set_second(name):
        page.locator("#distractor").select_option(name)
        page.locator("#distractor:enabled").wait_for()
    def labels(r):
        return sorted(d["label"] for d in r["detections"])
    def check_pause(first):
        last=wait_for(lambda r:r["seq"]>=first["seq"]+3,"motion paused")
        for frame in rows[first["seq"]-1:last["seq"]]:
            assert frame["robotXY"]==first["robotXY"] and frame["seconds"]==first["seconds"]
            assert frame["replans"]==first["replans"]
    def shot(name):
        page.screenshot(path=str(args.out/(robot+"-"+name+".png")))

    for robot in args.robots:
        armed=False
        replay.clear()
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.locator("#vision-robot").select_option(robot)
        if args.local:
            page.get_by_label("Import a local GLB").set_input_files(args.local)
            page.locator('#prop option[value=local]').wait_for(state="attached")
        else:
            page.locator("#prop").select_option(args.prop)
            page.locator("#prop:enabled").wait_for()
        page.locator("#query").fill(args.query)
        move(args.start_y)
        starts.clear()
        rows.clear()
        start=time.monotonic()
        page.get_by_text("Start tracking").click()
        try:
            first=wait_for(lambda r:r["state"]=="tracking" and r["seconds"]>.45,"acquired")
            assert abs(first["estimate"][1]-args.start_y)<.12
            shot("acquired")
            if args.clutter:
                set_second("WaterBottle")
                both=wait_for(lambda r:r["state"]=="tracking" and labels(r)==["avocado","water bottle"],"two labels")
                assert both["detection"]["label"]=="avocado" and both["replans"]==0
                page.locator(".vision-box").nth(1).wait_for()
                shot("both")
                set_second("Avocado")
                conflict=wait_for(lambda r:r["state"]=="ambiguous" and labels(r)==["avocado","avocado"],"duplicates")
                check_pause(conflict)
                shot("duplicates")
                page.get_by_text("Hide object").click()
                wrong_copy=wait_for(lambda r:r["state"]=="review" and labels(r)==["avocado"],"duplicate alone")
                check_pause(wrong_copy)
                assert wrong_copy["seconds"]==conflict["seconds"]
                if args.pending_review:
                    pending.append(True)
                else:
                    restore()
                page.get_by_role("button",name="Confirm original").wait_for(timeout=8000)
                if args.pending_review:
                    pending_frame=next(r for r in rows if r.get("beforeReviewClick"))
                    selected=rows[-1]
                    print(robot,"pending copy, reviewed x",pending_frame["detection"]["xy"][0],
                          selected["detection"]["xy"][0])
                    assert pending_frame["detection"]["xy"][0]>2.3
                    assert selected["seq"]>pending_frame["seq"] and selected["state"]=="review"
                    assert abs(selected["detection"]["xy"][0]-first["estimate"][0])<.12
                    assert selected["seconds"]==conflict["seconds"]
                page.get_by_role("button",name="Confirm original").click()
                wait_for(lambda r:r["state"]=="tracking" and r["seconds"]>conflict["seconds"],"original reacquired")
            if args.faults:
                for mode,state in (("no-depth","lost"),("late","stale")):
                    baseline=len(rows)
                    injected.clear()
                    fault.extend([mode,mode])
                    def affected():
                        return [r for r in rows[baseline:] if "injected" in r]
                    wait_for(lambda r:len(affected())==2,mode)
                    paused,second=affected()
                    assert (paused["injected"],second["injected"])==(1,2)
                    assert second["seq"]==paused["seq"]+1
                    assert paused["state"]==state
                    assert second["state"]==state and second["seconds"]==paused["seconds"]
                    index=rows.index(paused)
                    assert index>0 and rows[index-1]["seconds"]==paused["seconds"]
                    assert rows[index-1]["robotXY"]==second["robotXY"]
                    held=wait_for(lambda r:r["state"]=="review" and r["interrupted"],"check restored image")
                    assert held["seconds"]==paused["seconds"] and held["robotXY"]==paused["robotXY"]
                    page.get_by_role("button",name="Review object").click()
                    page.get_by_role("button",name="Confirm original").click()
                    wait_for(lambda r:r["state"]=="tracking" and r["seconds"]>second["seconds"],"valid frames restored")
                assert not fault
            page.get_by_text("Hide object").click()
            lost=wait_for(lambda r:r["state"]=="lost","hidden")
            wait_for(lambda r:r["seq"]>=lost["seq"]+3,"frozen")
            assert rows[-1]["seconds"]==lost["seconds"]
            shot("hidden")
            page.locator("#prop").select_option("WaterBottle")
            page.locator("#prop:enabled").wait_for()
            page.get_by_text("Show object").click()
            wrong=wait_for(lambda r:r["detection"] and r["state"]=="lost","distractor")
            print(robot,"bottle classified as",wrong["detection"]["label"],flush=True)
            shot("distractor")
            assert wrong["detection"]["label"]!=args.query
            if wrong["detection"]["label"]!="water bottle":
                move(.65)
                wrong=wait_for(lambda r:r["detection"] and r["detection"]["label"]=="water bottle","bottle at second position")
                move(args.start_y)

            wait_for(lambda r:r["seq"]>=wrong["seq"]+2,"wrong class rejected")
            assert rows[-1]["seconds"]==lost["seconds"]
            page.locator("#prop").select_option("local" if args.local else args.prop)
            page.locator("#prop:enabled").wait_for()
            returned=wait_for(lambda r:r["state"]=="review" and r["lostSight"],"review after target loss")
            assert returned["robotXY"]==lost["robotXY"] and returned["seconds"]==lost["seconds"]
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()
            wait_for(lambda r:r["state"]=="tracking" and r["seconds"]>lost["seconds"]+.18,"recovered")
            move(args.end_y)
            moved=wait_for(lambda r:r["replans"]>0 and r["state"]=="tracking" and abs(r["goalY"]-first["goalY"]-(args.end_y-args.start_y))<.15,"replanned")
            assert abs(moved["estimate"][1]-args.end_y)<.12
            shot("moved")
            if args.clutter:
                if args.partial_depth:
                    # Strike a patch in the middle of the visible aisle before any
                    # obstacle has been seen. The distant target stays in view.
                    region=[93,100,6,7]
                    injected.clear()
                    fault.extend(["floor-hole"]*4)
                    wait_for(lambda r:sum(f.get("fault")=="floor-hole" for f in rows)==4,"unseen route gap")
                    gaps=[f for f in rows if f.get("fault")=="floor-hole"]
                    prior=rows[gaps[0]["seq"]-2]
                    assert all(f["state"]=="unverified" and f["seconds"]==prior["seconds"]
                               and f["robotXY"]==prior["robotXY"] and labels(f)==["avocado"] for f in gaps)
                    wait_for(lambda r:r["state"]=="tracking" and r["seconds"]>prior["seconds"],"floor depth restored")
                set_second("WaterBottle")
                page.locator("#placement").click()
                blocked=wait_for(lambda r:r["state"]=="blocked","path blocked")
                check_pause(blocked)
                shot("blocked")
                if args.partial_depth:
                    obstacle=next(o for o in blocked["detections"] if o["label"]=="water bottle")
                    region=[round(v*192) for v in obstacle["box"]]
                    injected.clear()
                    fault.extend(["patch"]*3+["saturated"]*3)
                    wait_for(lambda r:sum(f.get("fault") in ("patch","saturated") for f in rows)==6,"partial depth outage")
                    affected=[r for r in rows if r.get("fault") in ("patch","saturated")]
                    print(robot,"patch",region,[(r["state"],r["seconds"],labels(r)) for r in affected],flush=True)
                    assert all(r["seconds"]==blocked["seconds"] and r["robotXY"]==blocked["robotXY"]
                               and r["replans"]==blocked["replans"] for r in affected), "Moved into a masked obstacle"
                    assert all(r["state"]=="unverified" and labels(r)==["avocado"] for r in affected)
                    wait_for(lambda r:r["state"]=="blocked" and r["seq"]>affected[-1]["seq"],"blocker visible again")
                armed=args.clearance_replay
                page.locator("#placement").click()
                if armed:
                    wait_for(lambda r:sum(f.get("fault")=="replay" for f in rows)==6,"replayed clearance")
                    armed=False
                    challenge=[f for f in rows if f.get("fault")=="replay"]
                    print(robot,"clearance replay elapsed",round(challenge[-1]["seconds"]-blocked["seconds"],3),flush=True)
                    if args.probe_clearance:
                        continue
                    # The freeze can start on either registered clearance
                    # check. The final optical check must refuse the old view.
                    assert challenge[0]["state"] in ("confirming","replayed")
                    assert all(f["state"]=="replayed" for f in challenge[1:])
                    assert all(f["seconds"]==blocked["seconds"]
                               and f["robotXY"]==blocked["robotXY"] and f["replans"]==blocked["replans"]
                               for f in challenge)
                    set_second("")
                    wait_for(lambda r:r["state"]=="review","review original after replay")
                    page.get_by_role("button",name="Review object").click()
                    page.get_by_role("button",name="Confirm original").click()
                resumed=wait_for(lambda r:r["state"]=="tracking" and r["seconds"]>blocked["seconds"],"path cleared")
                assert resumed["replans"]==moved["replans"]
                transitions=rows[blocked["seq"]-1:resumed["seq"]]
                first_step=next(i for i,r in enumerate(transitions) if r["seconds"]>blocked["seconds"])
                assert first_step>0 and transitions[first_step-1]["state"] in ("confirming","tracking")
                assert any(r["state"]=="confirming" for r in transitions[:first_step])
                set_second("")
            last=wait_for(lambda r:r["state"]=="passed","stopped")
            error=abs(last["robotXY"][1]-(args.end_y-last["standoff"]))
            print(robot,"absolute stopping error (cm)",round(error*100,2),flush=True)
            assert error<.12, (error,last)
            assert abs(last["estimate"][1]-args.end_y)<.12
            page.locator('[data-state="passed"]').wait_for()
            shot("passed")
            assert len(starts)==1
            page.get_by_text("Start tracking").click()
            page.locator('[data-state="tracking"]').wait_for()
            page.get_by_text("Stop run").click()
            page.get_by_text("Start tracking").wait_for()
            page.wait_for_timeout(450)
            assert len(starts)==2, "Stop run must not resubmit the form"
            assert not page.locator('[role="alert"]').count()
            remaining=len(rows)
            page.wait_for_timeout(300)
            assert len(rows)==remaining, "Stopped camera continued to stream"
            assert all(b["seq"]==a["seq"]+1 for a,b in zip(rows[:last["seq"]-1],rows[1:last["seq"]]))
            del rows[last["seq"]:]
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            page.set_viewport_size({"width":1340,"height":960})
            gaps=[b["wall"]-a["wall"] for a,b in zip(rows,rows[1:]) if a["state"]==b["state"]=="tracking"]
            print(robot,"median tracking fps",round(1/median(gaps),2),"replans",last["replans"],flush=True)
        finally:
            (args.out/(robot+".json")).write_text(json.dumps(rows,indent=2))
    browser.close()
