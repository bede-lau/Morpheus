"""Challenge a live camera track with a second object crossing the first."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import decode_depth, foreground, layout


def trial(browser, robot, mode, args):
    page=browser.new_page(viewport={"width":390 if mode=="fast" else 1280,"height":920})
    page.set_default_timeout(30000)
    page.route("https://fonts.googleapis.com/**",lambda r:r.abort())
    name=robot+"-"+mode
    rows=[]
    errors=[]
    stage="start"
    plane=layout()["plane"]
    page.on("pageerror",lambda e:errors.append(str(e)))

    def capture(response):
        if "/vision/" not in response.url or response.request.method!="POST":
            return
        if not response.ok:
            errors.append(response.text())
            return
        if not response.url.endswith("/frame"):
            return
        payload=response.request.post_data_json
        if not camera_packet(payload):
            errors.append("Unexpected camera metadata")
        row=response.json()
        row.pop("ticket")
        row["stage"]=stage
        depth=decode_depth(base64.b64decode(payload["depthMm"]))
        # The rendered frame uses the previous returned camera pose.
        pose=rows[-1]["pose"] if rows else row["pose"]
        parts=foreground(pose,plane,depth).components()
        row["surfaces"]=[len(part.xy) for part in parts]
        rows.append(row)
    page.on("response",capture)

    def wait(label,condition=lambda r:True,frames=3):
        nonlocal stage
        stage=label
        start=len(rows)
        deadline=time.monotonic()+22
        while time.monotonic()<deadline:
            page.wait_for_timeout(35)
            assert not errors,errors
            if len(rows)>=start+frames and condition(rows[-1]):
                row=rows[-1]
                print(name,label,row["state"],row["seconds"],row["surfaces"],
                      [o["label"] for o in row["detections"]],flush=True)
                return row
            if rows and rows[-1]["state"] in ("passed","failed","fault"):
                if condition(rows[-1]):
                    return rows[-1]
                break
        raise AssertionError((label,rows[-1:]))

    def slider(selector,value):
        page.locator("#"+selector).evaluate("""(el,v)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",value)

    def shot(tag):
        page.screenshot(path=str(args.out/f"{name}-{tag}.png"),full_page=True)

    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.select_option("#vision-robot",robot)
        if mode=="text":
            page.get_by_text("Start tracking",exact=True).click()
        else:
            page.get_by_text("Choose in camera",exact=True).click()
            page.get_by_role("button",name="Follow object 1").click()
        wait("lock",lambda r:r["state"]=="tracking" and r["seconds"]>.14)
        page.select_option("#distractor","WaterBottle" if mode=="different" else "Avocado")
        page.locator("#placement:enabled").wait_for()
        twin=wait("side",lambda r:len(r["detections"])==2)
        page.locator("#placement").click()
        slider("crossing",.40)
        slider("second-position",1.)
        wait("aligned")
        if mode=="fast":
            # No intermediate approach visible to the worker. Either the
            # position or visibility update may appear first in a frame.
            page.get_by_text("Hide object",exact=True).click()
            slider("crossing",0)
        for x in (() if mode=="fast" else (.34,.28,.22,.16,.10,.04,0)):
            slider("crossing",x)
            wait(str(x))
        shot("merged")
        if mode!="fast":
            page.get_by_text("Hide object",exact=True).click()
        impostor=wait("swapped",frames=6)
        shot("swapped")
        print(name,"elapsed during challenge",round(impostor["seconds"]-twin["seconds"],3))
        if args.probe:
            return
        def frozen(since):
            assert all(r["robotXY"]==since["robotXY"] and r["seconds"]==since["seconds"]
                       and r["goalY"]==since["goalY"] and r["replans"]==since["replans"]
                       for r in rows if r["seq"]>=since["seq"])
        def review():
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").wait_for()
            assert page.locator("#move").is_disabled()
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            assert page.locator(".vision-preview").evaluate("img=>img.complete && img.naturalWidth===512")
            n=len(rows)
            page.wait_for_timeout(1100)
            assert len(rows)==n
        if mode=="different":
            joined=next(r for r in rows if r["stage"] in ("0.16","0.1","0.04","0")
                        and len(r["surfaces"])==1)
            frozen(joined)
            assert impostor["state"]=="lost" and impostor["lostSight"]
            page.get_by_text("Show object",exact=True).click()
            wait("both",lambda r:r["state"] in ("review","separate"))
            slider("crossing",-.40)
            wait("apart",lambda r:r["state"]=="separate" and len(r["detections"])==2)
            page.select_option("#distractor","")
            wait("original",lambda r:r["state"]=="review" and r["lostSight"])
            frozen(joined)
            review()
            page.get_by_role("button",name="Confirm original").click()
            paused=joined
        else:
            assert impostor["state"]=="review"
            frozen(twin)
            review()
            shot("reject")
            page.get_by_role("button",name="Keep looking").click()
            wait("rejected",lambda r:r["state"]=="review")
            page.get_by_text("Show object",exact=True).click()
            slider("crossing",-.40)
            wait("separated",lambda r:r["state"]=="ambiguous" and len(r["detections"])==2)
            page.select_option("#distractor","")
            wait("single",lambda r:r["state"]=="review")
            frozen(twin)
            review()
            page.get_by_role("button",name="Confirm original").click()
            paused=twin
        resumed=wait("resumed",lambda r:r["state"]=="tracking" and r["seconds"]>paused["seconds"])
        first=next(r for r in rows if r["seq"]>paused["seq"] and r["state"]=="confirming")
        assert first["robotXY"]==paused["robotXY"] and first["seconds"]==paused["seconds"]
        assert resumed["replans"]==0 and abs(resumed["estimate"][1]-1)<.12
        slider("move",1.8)
        wait("moved",lambda r:r["replans"]==1 and r["state"]=="tracking")
        done=wait("done",lambda r:r["state"]=="passed")
        error=abs(done["robotXY"][1]+done["standoff"]-1.8)
        assert done["replans"]==1 and error<.12 and not errors
        print(name,"stop error cm",round(error*100,2),flush=True)
        shot("passed")
    except Exception:
        shot("failure")
        raise
    finally:
        page.remove_listener("response",capture)
        (args.out/f"{name}.json").write_text(json.dumps(rows,indent=2))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--modes",nargs="+",choices=["example","text","different","fast"],default=["example","text","different","fast"])
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/crossing"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            for mode in args.modes:
                trial(browser,robot,mode,args)
        browser.close()
