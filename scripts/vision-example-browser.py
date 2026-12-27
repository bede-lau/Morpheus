"""Drive the live kitchen without telling the vision worker the target name."""
import argparse
import base64
import sys
import numpy as np
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import SIDE_OFFSETS,decode_depth,foreground,layout


from vision_fixtures import recolor, camera_packet


def test(browser,robot,args):
    page=browser.new_page(viewport={"width":1340,"height":960})
    page.set_default_timeout(30000)
    rows=[]
    depths={}
    errors=[]
    starts=[]
    choices=[]
    delay_next=False
    jump_next=False
    obscure_empty=False
    try_empty_replay=False
    previous_empty_packet=None
    fault_stage=None
    fault_frames=0
    approval_faulted=False
    corrupted={}
    pose=None
    vacant_y,vacant_x = (1.95,-.15) if robot=="go2" else (1.8,0.)
    page.on("pageerror",lambda exc:errors.append(str(exc)))
    page.route("https://fonts.googleapis.com/**",lambda route:route.abort())
    def inject(route):
        nonlocal delay_next,fault_frames,jump_next,try_empty_replay,previous_empty_packet
        if jump_next:
            jump_next=False
            move("#second-position",vacant_y-.40)
            time.sleep(1.15)
            return route.continue_()
        if delay_next:
            delay_next=False
            time.sleep(1.15)
        if obscure_empty:
            packet=route.request.post_data_json
            packet["sideDepthMm"][1]=packet["sideDepthMm"][0]
            return route.continue_(post_data=json.dumps(packet))
        if try_empty_replay:
            packet=route.request.post_data_json
            if rows and rows[-1].get("lookalikeProbe") and previous_empty_packet is not None:
                try_empty_replay=False
                assert packet.keys()==previous_empty_packet.keys()
                replay=dict(previous_empty_packet,ticket=packet["ticket"])
                return route.continue_(post_data=json.dumps(replay))
            previous_empty_packet=packet
        if fault_stage is not None:
            fault_frames+=1
            if fault_stage=="offer" or fault_frames==int(fault_stage):
                packet=route.request.post_data_json
                index=args.review_fault_side
                depth=decode_depth(base64.b64decode(packet["sideDepthMm"][index])).copy()
                shifted=dict(pose,eye=np.asarray(pose["eye"])+SIDE_OFFSETS[index]*np.asarray(pose["right"]))
                parts=foreground(shifted,layout()["plane"],depth).components()
                if len(parts)==1 and np.median(parts[0].xy[:,1])>1.65:
                    part=parts[0]
                    depth[part.rows,part.cols]+=80
                    corrupted[packet["ticket"]]=len(part.rows)
                    packet["sideDepthMm"][index]=base64.b64encode(depth.tobytes()).decode()
                    return route.continue_(post_data=json.dumps(packet))
        route.continue_()
    page.route("**/vision/frame",inject)
    def response(r):
        nonlocal pose,fault_stage,approval_faulted
        if r.request.method!="POST" or "/vision/" not in r.url:
            return
        route=r.url.split("/")[-1]
        request=r.request.post_data_json
        if not r.ok:
            errors.append(r.text())
            return
        if route=="start":
            starts.append(request)
        elif route=="choose":
            if set(request)!={"ticket","index"}:
                errors.append("Unexpected selection metadata")
            choices.append(request["index"])
        elif route=="resolve" and args.review_fault in ("1","2") and not approval_faulted:
            if any(row.get("lookalikeOnly") for row in rows):
                fault_stage=args.review_fault
                approval_faulted=True
        elif route=="frame":
            if not camera_packet(request):
                errors.append("Unexpected frame metadata")
            row=r.json()
            row.pop("ticket")
            pose=row["pose"]
            if request["ticket"] in corrupted:
                row["shiftedSidePixels"]=corrupted.pop(request["ticket"])
            row["wall"]=round(time.monotonic()-start,3)
            rows.append(row)
            depths[row["seq"]]=decode_depth(base64.b64decode(request["depthMm"]))
            depths.pop(row["seq"]-60,None)
    page.on("response",response)

    def wait(predicate,description):
        end=time.monotonic()+32
        while time.monotonic()<end:
            page.wait_for_timeout(45)
            assert not errors,errors
            if rows and predicate(rows[-1]):
                row=rows[-1]
                print(robot,description,row["state"],row["seconds"],flush=True)
                return row
            if rows and rows[-1]["state"] in ("passed","failed","fault"):
                break
        raise AssertionError((description,rows[-1:]))

    def change(selector,name):
        page.locator(selector).select_option(name)
        page.locator(selector+":enabled").wait_for()

    def move(selector,position):
        page.locator(selector).evaluate("""(el,y)=>{
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(y));
            el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",position)

    def adjust(yaw,exposure,light):
        for name,value in zip(("yaw","exposure","light"),(yaw,exposure,light)):
            page.locator("#"+name).evaluate("""(el,v)=>{
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(v));
                el.dispatchEvent(new Event("input",{bubbles:true}));
            }""",value)

    def still(row):
        last=wait(lambda r:r["seq"]>=row["seq"]+4,"hold")
        assert all(r["seconds"]==row["seconds"] and r["robotXY"]==row["robotXY"]
                   and r["goalY"]==row["goalY"] and r["replans"]==row["replans"] for r in rows
                   if row["seq"]<=r["seq"]<=last["seq"])

    def shot(name):
        page.screenshot(path=str(args.out/f"{robot}-{name}.png"),full_page=True)

    def multiple_twins():
        nonlocal delay_next

        def first_twin(detection):
            return detection["xy"][1]>1.65

        page.locator("#placement").click()
        move("#second-position",vacant_y)
        move("#crossing",vacant_x)
        change("#distractor","local")
        first=wait(lambda r:r["state"]=="ambiguous" and len(r["detections"])==2 and
                   all(d["label"]=="Selected object" for d in r["detections"]),"witness the first twin")
        assert any(map(first_twin,first["detections"]))
        still(first)
        change("#distractor","local-second")
        page.locator(".vision-third summary").click()
        change("#third-prop","Avocado")
        move("#third-crossing",.39)
        move("#third-position",1.05)
        wait(lambda r:r["state"]=="ambiguous" and len(r["detections"])==3 and
             any(first_twin(d) and d["label"]=="Other object" for d in r["detections"]) and
             sum(d["label"]=="Selected object" for d in r["detections"])==2,
             "witness a second twin while the first position remains occupied")
        page.get_by_text("Hide object").click()
        page.get_by_role("button",name="Remove third object").click()
        wait(lambda r:len(r["detections"])==1 and first_twin(r["detection"]) and
             r["detection"]["label"]=="Other object","first position still occupied")
        change("#distractor","local")
        lone=wait(lambda r:len(r["detections"])==1 and first_twin(r["detection"]) and
                  r["detection"]["label"]=="Selected object","first twin alone")
        print(robot,"first twin withheld",lone["lookalikeOnly"],flush=True)
        assert lone["lookalikeOnly"] and lone["state"]=="separate"
        still(lone)
        delay_next=True
        stale=wait(lambda r:r["state"]=="stale","expire a frame while the first twin remains")
        held=wait(lambda r:r["seq"]>stale["seq"] and r["state"]=="separate" and r["lookalikeOnly"],
                  "still withhold review after the gap")
        assert not any(r["state"]=="review" for r in rows if lone["seq"]<=r["seq"]<=held["seq"])
        assert not page.get_by_role("button",name="Review object").count()
        change("#distractor","")
        empty=wait(lambda r:not r["detections"] and not r.get("lookalikeGap"),
                   "the cameras verify the vacant first position")
        still(empty)
        move("#move",vacant_y)
        move("#first-crossing",vacant_x)
        page.get_by_text("Show object").click()
        recovered=wait(lambda r:r["state"]=="review","review the original at the cleared first position")
        assert all(all(r[key]==first[key] for key in ("robotXY","seconds","goalY","replans"))
                   for r in rows if first["seq"]<=r["seq"]<=recovered["seq"])
        page.get_by_role("button",name="Review object").click()
        page.get_by_role("button",name="Confirm original").click()
        last=wait(lambda r:r["state"]=="passed","verified stop at the recovered original")
        assert last["replans"]==1 and abs(last["robotXY"][1]+last["standoff"]-vacant_y)<.12
        assert starts==[{"robot":robot,"mode":"example"}] and choices==[0]
        shot("passed")

    start=time.monotonic()
    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        change("#vision-robot",robot)
        page.get_by_label("Import a local GLB").set_input_files(args.duck)
        page.locator('#prop option[value=local]').wait_for(state="attached")
        page.locator("#query").fill("")
        page.get_by_label("Import a second GLB").set_input_files(
            {"name":"variant.glb","mimeType":"model/gltf-binary","buffer":recolor(args.duck)})
        page.locator('#distractor option[value=local-second]').wait_for(state="attached")
        page.get_by_text("Choose in camera").click()
        page.locator(".vision-choice").nth(1).wait_for()
        assert page.locator("#move").is_disabled()
        assert page.locator(".vision-preview").evaluate("im=>im.complete && im.naturalWidth===512")
        paused=len(rows)
        page.wait_for_timeout(1100)
        assert len(rows)==paused and all(r["seconds"]==0 and r["goalY"] is None for r in rows)
        assert len(rows[-1]["choices"])==2
        shot("choose")
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        shot("mobile")
        pick=page.get_by_role("button",name="Follow object 1")
        if robot=="g1":
            page.set_viewport_size({"width":1340,"height":960})
            pick.click()
        else:
            pick.press("Enter")
            page.set_viewport_size({"width":1340,"height":960})
        first=wait(lambda r:r["state"]=="tracking" and r["seconds"]>.28,"selected")
        assert rows[paused]["state"]=="confirming" and rows[paused]["seconds"]==0
        assert abs(first["estimate"][1]-1.)<.12
        assert sorted(o["label"] for o in first["detections"])==["Other object","Selected object"]
        shot("matched")
        if args.two_lookalikes:
            multiple_twins()
            return
        page.get_by_text("Hide object").click()
        wrong=wait(lambda r:r["state"]=="lost" and len(r["detections"])==1,"recolored copy alone")
        assert wrong["detection"]["label"]=="Other object"
        still(wrong)
        if args.stress:
            page.locator(".vision-light summary").click()
            adjust(90,-1,-1)
            wait(lambda r:r["wall"]-wrong["wall"]>=4,"long loss with dim lookalike")
            gap=[r for r in rows if r["seq"]>=wrong["seq"]]
            assert len(gap)>=20 and all(r["state"]=="lost" and r["robotXY"]==wrong["robotXY"]
                        and r["seconds"]==wrong["seconds"] and r["replans"]==0 for r in gap)
            print(robot,"hidden frames",len(gap),flush=True)
        shot("lookalike")
        page.get_by_text("Show object").click()
        both=wait(lambda r:r["state"]=="separate" and r["lostSight"],"isolate after loss")
        assert both["seconds"]==wrong["seconds"]
        change("#distractor","")
        wait(lambda r:r["state"]=="review" and r["lostSight"],"review after loss")
        page.get_by_role("button",name="Review object").click()
        page.get_by_role("button",name="Confirm original").click()
        wait(lambda r:r["state"]=="tracking" and r["seconds"]>wrong["seconds"],"recovered")
        if args.stress:
            dim=wait(lambda r:r["state"]=="tracking" and r["seconds"]>wrong["seconds"]+.12,"turned and dim")
            assert dim["replans"]==0 and abs(dim["estimate"][1]-1.)<.12
            shot("dim")
            adjust(180,1,0)
            bright=wait(lambda r:r["state"]=="tracking" and r["seconds"]>dim["seconds"]+.24,"reversed and bright")
            assert bright["replans"]==0 and abs(bright["estimate"][1]-1.)<.12
            shot("bright")
            page.get_by_text("Reset rotation and lighting").click()
            assert all(page.locator("#"+name).input_value()=="0" for name in ("yaw","light","exposure"))
            wait(lambda r:r["state"]=="tracking" and r["seconds"]>bright["seconds"]+.1,"lighting reset")
        change("#distractor","local")
        clash=wait(lambda r:r["state"]=="ambiguous","identical twin")
        if args.decoy_in_aisle:
            page.locator("#placement").click()
            move("#second-position",vacant_y)
            move("#crossing",vacant_x)
            clash=wait(lambda r:r["state"]=="ambiguous" and any(o["xy"][1]>1.68 for o in r["detections"]),
                       "separate identity ambiguity farther into the aisle")
        still(clash)
        page.get_by_text("Hide object").click()
        lone=wait(lambda r:r["state"]=="separate" and r.get("lookalikeOnly") and len(r["detections"])==1,
                  "withhold review while the twin stays at its last position")
        still(lone)
        assert lone["seconds"]==clash["seconds"]
        page.get_by_role("status").filter(has_text="Lookalike still in view").wait_for()
        assert not page.get_by_role("button",name="Review object").count()
        shot("known-twin")
        if args.jump_lookalike:
            jump_next=True
        else:
            delay_next=True
        stale=wait(lambda r:r["state"]=="stale","delayed observation during the hold")
        if args.jump_lookalike:
            held=wait(lambda r:r["seq"]>stale["seq"] and len(r["detections"])==1 and
                      r["detection"]["xy"][1]<lone["detection"]["xy"][1]-.28,
                      "the lone twin appeared 40 cm away after the gap")
            assert held["state"]=="separate" and held.get("lookalikeGap"), held
            still(held)
            page.get_by_role("status").filter(has_text="Clear the camera view").wait_for()
            assert not page.get_by_role("button",name="Review object").count()
            obscure_empty=True
        else:
            held=wait(lambda r:r["state"]=="separate" and r.get("lookalikeOnly"),"lone twin still withheld after gap")
        assert all(r["state"]!="review" and r["goalY"]==clash["goalY"] and r["seconds"]==clash["seconds"]
                   for r in rows if lone["seq"]<=r["seq"]<=held["seq"])
        if args.move_lookalike:
            before_y=held["detection"]["xy"][1]
            for step in range(1,9):
                y=round(vacant_y-.05*step,2)
                previous=held["seq"]
                move("#second-position",y)
                held=wait(lambda r:r["seq"]>previous and len(r["detections"])==1 and
                          r["detection"]["xy"][1]<before_y-.027,
                          f"lone twin moved to {y:.2f} m")
                assert held["state"]=="separate" and held["lookalikeOnly"], held
                before_y=held["detection"]["xy"][1]
            still(held)
            delay_next=True
            stale=wait(lambda r:r["seq"]>held["seq"] and r["state"]=="stale","delay a frame at the new position")
            held=wait(lambda r:r["seq"]>stale["seq"] and r["state"]=="separate" and r["lookalikeOnly"],
                      "the moved twin stays withheld after the gap")
            assert not any(r["state"]=="review" for r in rows if lone["seq"]<=r["seq"]<=held["seq"])
        change("#distractor","")
        if args.jump_lookalike:
            # A duplicated side image cannot independently witness an empty floor.
            invalid=wait(lambda r:r["seq"]>held["seq"]+3 and not r["detections"],"the right depth view cannot verify clearance")
            assert invalid.get("lookalikeGap")
            assert not page.get_by_role("button",name="Review object").count()
            obscure_empty=False
            try_empty_replay=True
            rejected=wait(lambda r:r["state"]=="replayed" and r["seq"]>invalid["seq"],
                          "a replay at the offset camera position cannot clear the gap")
            probe=next(r for r in rows if r["seq"]==rejected["seq"]-1)
            assert probe.get("lookalikeProbe") and rejected.get("lookalikeGap")
            assert np.isclose(np.linalg.norm(np.asarray(probe["pose"]["eye"])-held["pose"]["eye"]),.08)
        if args.decoy_in_aisle or held.get("lookalikeGap"):
            empty=wait(lambda r:r["seq"]>held["seq"] and not r["detections"] and not r.get("lookalikeGap"),
                       "observe the former twin position empty")
            if args.jump_lookalike:
                assert empty["seq"]>rejected["seq"] and empty["pose"]==held["pose"]
                assert any(r.get("lookalikeProbe") for r in rows if rejected["seq"]<r["seq"]<empty["seq"])
            still(empty)
        if args.decoy_in_aisle:
            move("#move",vacant_y)
            move("#first-crossing",vacant_x)
        if args.review_fault=="offer":
            fault_stage="offer"
        page.get_by_text("Show object").click()
        if fault_stage=="offer":
            wait(lambda r:sum("shiftedSidePixels" in frame for frame in rows)>=4,"contradictory depth during return")
            attempted=[r for r in rows if "shiftedSidePixels" in r]
            assert all(r["state"]=="unverified" and r["interrupted"] for r in attempted), attempted
            assert not page.get_by_role("button",name="Review object").count()
            fault_stage=None
        if args.decoy_in_aisle:
            reviewed=wait(lambda r:r["state"]=="review","review the original at the cleared twin position")
            assert np.linalg.norm(np.asarray(reviewed["detection"]["xy"])-lone["detection"]["xy"])<=.12
            if args.move_lookalike or args.jump_lookalike:
                assert all(all(r[k]==clash[k] for k in ("robotXY","seconds","goalY","replans"))
                           for r in rows if clash["seq"]<=r["seq"]<=reviewed["seq"])
        page.get_by_role("button",name="Review object").click()
        page.get_by_role("button",name="Confirm original").click()
        if args.review_fault in ("1","2"):
            fault=wait(lambda r:"shiftedSidePixels" in r,"contradictory depth during confirmation")
            assert fault["state"]=="unverified", fault
            earlier=next(r for r in rows if r["seq"]==fault["seq"]-1)
            assert earlier["state"]==("confirming" if args.review_fault=="2" else "review"), earlier
            fault_stage=None
            fresh=wait(lambda r:r["seq"]>=fault["seq"]+4,"no movement without renewed review")
            assert fresh["state"]=="review", fresh
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()
        if args.review_fault:
            assert all(all(r[key]==clash[key] for key in ("robotXY","seconds","goalY","replans"))
                       for r in rows if clash["seq"]<=r["seq"])
        wait(lambda r:r["state"]=="tracking" and r["seconds"]>clash["seconds"],"original back")
        if not args.decoy_in_aisle:
            move("#move",1.8)
        moved=wait(lambda r:r["replans"]==1 and r["state"]=="tracking","replanned")
        assert abs(moved["estimate"][1]-(vacant_y if args.decoy_in_aisle else 1.8))<.12
        if args.decoy_in_aisle:
            last=wait(lambda r:r["state"]=="passed","verified stop at the recovered original")
            assert last["replans"]==1 and abs(last["robotXY"][1]+last["standoff"]-vacant_y)<.12
            assert starts==[{"robot":robot,"mode":"example"}] and choices==[0]
            shot("passed")
            return
        # A nearer copy with a different color crosses the walk. Compare
        # registered depth at the frozen pose before and after clearing it.
        change("#distractor","local-second")
        page.locator("#placement").click()
        stop=wait(lambda r:r["state"] in ("blocked","lost","unverified"),"interruption")
        still(stop)
        assert stop["replans"]==1
        page.locator("#crossing").evaluate("""el=>{
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,"0.04");
            el.dispatchEvent(new Event("input",{bubbles:true}));
        }""")
        after=rows[-1]["seq"]
        wait(lambda r:r["seq"]>=after+5,"moved across aisle")
        if args.stress:
            wait(lambda r:r["wall"]-stop["wall"]>=3.5,"sustained obstruction")
        assert all(r["seconds"]==stop["seconds"] and r["robotXY"]==stop["robotXY"]
                   for r in rows if r["seq"]>=stop["seq"])
        shot("interruption")
        frozen=rows[-1]
        covered=depths[frozen["seq"]]
        change("#distractor","")
        cleared=wait(lambda r:r["state"] in ("tracking","review"),"the target returns after clearing the path")
        if cleared["state"]=="review":
            assert len(cleared["detections"])==1 and abs(cleared["detection"]["xy"][1]-1.8)<.12
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()
        restored=wait(lambda r:r["state"]=="tracking" and r["seconds"]>frozen["seconds"],"path clear")
        confirm=next(r for r in rows if r["seq"]>frozen["seq"] and r["state"]=="confirming")
        assert confirm["pose"]==frozen["pose"] and confirm["robotXY"]==frozen["robotXY"]
        clear=depths[confirm["seq"]]
        cloud=foreground(frozen["pose"],layout()["plane"],clear)
        target=cloud.xy[:,1]>1.4
        pixels=cloud.rows[target],cloud.cols[target]
        assert len(pixels[0])>=12
        hidden=int(((covered[pixels]>0)&(clear[pixels].astype(int)-covered[pixels]>100)).sum())
        frozen["occlusionCheck"]=dict(covered=hidden,visibleWithoutBlocker=len(pixels[0]))
        print(robot,"target pixels covered",hidden,"of",len(pixels[0]),flush=True)
        if robot=="go2":
            assert hidden>=.15*len(pixels[0]), "Expected substantial occlusion from the low camera"
        assert restored["replans"]==1
        last=wait(lambda r:r["state"]=="passed","stopped")
        error=abs(last["robotXY"][1]+last["standoff"]-1.8)
        assert error<.12 and last["replans"]==1
        assert starts==[{"robot":robot,"mode":"example"}] and choices==[0]
        print(robot,"stop error cm",round(error*100,2),"lookalike scores",wrong["detection"]["similarity"])
        page.locator('[data-state="passed"]').wait_for()
        shot("passed")
    except Exception:
        shot("failure")
        raise
    finally:
        (args.out/(robot+".json")).write_text(json.dumps(rows,indent=2))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--stress",action="store_true",help="Prolong occlusion, change light and rotate during loss")
    parser.add_argument("--decoy-in-aisle",action="store_true",help="Restore the original to a verified vacant twin position")
    parser.add_argument("--move-lookalike",action="store_true",help="Move the visible lookalike after hiding the original")
    parser.add_argument("--jump-lookalike",action="store_true",help="Move the visible lookalike during an expired frame")
    parser.add_argument("--two-lookalikes",action="store_true",help="Remember two lookalikes of a locally imported Avocado.glb")
    parser.add_argument("--review-fault",choices=("offer","1","2"),help="Shift one depth map during review or a confirmation frame")
    parser.add_argument("--review-fault-side",type=int,choices=(0,1),default=0)
    parser.add_argument("--duck",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/examples"))
    args=parser.parse_args()
    if args.review_fault and not args.decoy_in_aisle:
        parser.error("--review-fault requires --decoy-in-aisle")
    if (args.move_lookalike or args.jump_lookalike) and not args.decoy_in_aisle:
        parser.error("Lookalike movement requires --decoy-in-aisle")
    if args.move_lookalike and args.jump_lookalike:
        parser.error("Choose continuous or interrupted lookalike motion")
    if args.two_lookalikes and (args.stress or args.decoy_in_aisle):
        parser.error("--two-lookalikes is a separate scene from --stress and --decoy-in-aisle")
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            test(browser,robot,args)
        browser.close()
