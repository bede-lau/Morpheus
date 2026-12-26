"""Start in clutter and drop actual GPU reads in the live kitchen camera."""
import argparse
import base64
import json
from pathlib import Path
import sys
import time

from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import decode_depth, foreground, layout, SIDE_OFFSETS
import numpy as np


def trial(browser,robot,scenario,args):
    page=browser.new_page(viewport={"width":1280,"height":900})
    page.route("https://fonts.googleapis.com/**",lambda r:r.abort())
    # Return without writing any bytes, as happens on a failed GPU read.
    page.add_init_script("""(()=>{
      const gl=WebGL2RenderingContext.prototype, read=gl.readPixels;
      gl.readPixels=function(x,y,w,h,format,type,dst,...rest){
        if(w===192 && h===192 && dst instanceof Uint8Array && window.dropDepth>0){
          window.dropDepth--; return;
        }
        return read.call(this,x,y,w,h,format,type,dst,...rest);
      };
    })()""")
    rows=[]
    errors=[]
    name=f"{robot}-{scenario}"
    plane=layout()["plane"]
    page.on("pageerror",lambda exc:errors.append(str(exc)))
    page.on("console",lambda msg:errors.append(msg.text) if "INVALID" in msg.text and "readPixels" in msg.text else None)

    def capture(response):
        if response.request.method!="POST" or "/vision/" not in response.url:
            return
        if not response.ok:
            errors.append(response.text())
            return
        row=response.json()
        row.pop("ticket")
        row["route"]=response.url.split("/")[-1]
        if row["route"]=="frame":
            data=response.request.post_data_json
            prior=rows[-1]
            if not camera_packet(data) or bool(prior["sideOffsets"])!=("sideDepthMm" in data):
                errors.append("Unexpected camera channels")
            depth=decode_depth(base64.b64decode(data["depthMm"]))
            row["blank"]=not depth.any()
            if row["state"]=="occluded":
                pose=prior["pose"]
                counts=[len(foreground(pose,plane,depth).components())]
                for offset,raw in zip(SIDE_OFFSETS,data["sideDepthMm"],strict=True):
                    side=dict(pose,eye=np.array(pose["eye"])+offset*np.array(pose["right"]))
                    counts.append(len(foreground(side,plane,decode_depth(base64.b64decode(raw))).components()))
                row["componentCounts"]=counts
        rows.append(row)
    page.on("response",capture)

    def wait(state,condition=lambda row:True):
        end=time.monotonic()+30
        while time.monotonic()<end:
            page.wait_for_timeout(40)
            assert not errors,errors
            if rows and rows[-1]["state"]==state and condition(rows[-1]):
                return rows[-1]
            if rows and rows[-1]["state"] in ("passed","fault","failed"):
                break
        raise AssertionError((state,rows[-1:]))

    def slider(selector,v):
        page.locator("#"+selector).evaluate("""(el,v)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",v)

    def shot(stage):
        page.screenshot(path=str(args.out/f"{name}-{stage}.png"),full_page=True)

    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.select_option("#vision-robot",robot)
        page.select_option("#distractor","WaterBottle" if scenario=="hidden" else "Avocado")
        page.locator("#placement:enabled").click()
        slider("crossing",0 if scenario=="hidden" else .22)
        slider("second-position",1.35 if scenario=="hidden" else 1.)
        page.get_by_text("Choose in camera" if scenario=="example" else "Start tracking",exact=True).click()
        held=wait("occluded",lambda r:len(rows)>5)
        assert held["componentCounts"][0]==1
        if scenario=="hidden":
            assert max(held["componentCounts"][1:])>1
        print(name,"occluded",held["componentCounts"],flush=True)
        assert all(r["seconds"]==0 and r["goalY"] is None and not r.get("choices") for r in rows)
        shot("paused")
        page.select_option("#distractor","")
        if scenario=="example":
            page.get_by_role("button",name="Follow object 1").click()
        wait("tracking",lambda r:r["seconds"]>.2)
        page.evaluate("window.dropDepth=7")
        wait("review",lambda r:r["interrupted"] and any(f.get("blank") for f in rows))
        blank=[i for i,r in enumerate(rows) if r.get("blank")]
        assert len(blank)==3,blank
        before=rows[blank[0]-1]
        assert all(rows[i]["robotXY"]==before["robotXY"] and rows[i]["seconds"]==before["seconds"]
                   and rows[i]["state"] in ("unverified","lost") for i in blank)
        assert rows[blank[-1]+1]["state"]=="review"
        page.get_by_role("button",name="Review object").click()
        page.get_by_role("button",name="Confirm original").click()
        wait("tracking")
        after=next(i for i,r in enumerate(rows) if r["route"]=="resolve")+1
        assert rows[after]["state"]=="confirming" and rows[after]["seconds"]==before["seconds"]
        slider("move",1.8)
        last=wait("passed")
        err=abs(last["robotXY"][1]+last["standoff"]-1.8)
        assert last["replans"]==1 and err<.12 and not errors
        print(name,"blank frames",len(blank),"stop error cm",round(100*err,2),flush=True)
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
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/first-live"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot,scenario in (("go2","hidden"),("g1","example"),("go2","example"),("g1","text"),("go2","text")):
            trial(browser,robot,scenario,args)
        browser.close()
