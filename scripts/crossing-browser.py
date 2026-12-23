"""Kitchen RGB-D integration and independent evaluator. No requests to model services."""
import argparse
import json
import math
from pathlib import Path
from time import monotonic

from playwright.sync_api import sync_playwright


def run(browser,robot,challenge,args):
    name = robot+("-interventions" if challenge else "-delayed" if args.delayed else "-automatic")
    size = {"width":390,"height":844} if args.mobile else {"width":1390,"height":930}
    video = {"record_video_dir":str(args.out),"record_video_size":size} if args.video else {}
    page = browser.new_page(viewport=size, **video)
    page.set_default_timeout(20000)
    errors,rows = [],[]
    page.on("pageerror",lambda exc: errors.append(str(exc)))
    page.route("https://**/*",lambda route:route.abort())
    def response(r):
        if not r.url.endswith("/crossing/frame"):
            return
        if not r.ok:
            errors.append(r.text())
            return
        payload=r.json()
        state=payload["state"]
        decision=payload["decision"]
        row=dict(**decision,sim=state["time"],travel=state["travel"],clearance=state["clearance"],
                 contact=state["contact"],cart=state["box"][0],status=payload["status"],
                 gap=math.dist(state["pose"]["eye"][:2],state["beacon"][:2]),wall=monotonic()-start)
        if not rows or row["mode"]!=rows[-1]["mode"]:
            print(name,round(row["sim"],2),row["reason"],row["goal"],row["obstacle"],flush=True)
        rows.append(row)
    page.on("response",response)
    def snap(tag):
        page.screenshot(path=str(args.out/f"{name}-{tag}.png"),full_page=True)
    def click(button):
        page.locator("#crossing-"+button).click()
    def until(condition,timeout=8):
        deadline=monotonic()+timeout
        while not rows or not condition(rows[-1]):
            assert monotonic()<deadline and not errors and (not rows or rows[-1]["status"]=="running"),(rows[-1:],errors)
            page.wait_for_timeout(40)
    try:
        page.goto(f"{args.url}/?view=crossing&robot={robot}",wait_until="domcontentloaded")
        page.locator('#crossing-status[data-status=idle]').wait_for()
        start=monotonic()
        click("start")
        until(lambda r:r["speed"]>0)
        if challenge:
            # Interrupt active walking as well as standing behind the cart.
            until(lambda r:r["sim"]>=.78)
            assert rows[-1]["speed"]>0
            click("cover")
            until(lambda r:"unavailable" in r["reason"])
            stopped=len(rows)-1
            until(lambda r:len(rows)>=stopped+5)
            assert all(r["mode"]=="stopped" for r in rows[stopped:])
            click("cover")
            until(lambda r:r["speed"]>0)
        if args.delayed:
            click("clear")
            until(lambda r:r["sim"]>=2.28)
            assert rows[-1]["speed"]>0 and all(r["cart"]==2.60 for r in rows)
            click("cross")
        until(lambda r:r["mode"]=="yielding")
        if challenge:
            click("block")
        until(lambda r:r["cart"]<2.07)
        snap("yield")
        if challenge:
            page.wait_for_timeout(1200)
            assert rows[-1]["mode"]=="yielding"
            click("pause")
            page.wait_for_timeout(200)
            count=len(rows)
            page.wait_for_timeout(450)
            assert len(rows)==count
            click("pause")
            until(lambda r:len(rows)>count+1 and r["mode"]=="yielding")
            assert "expired" in rows[count]["reason"]
            click("cover")
            until(lambda r:"unavailable" in r["reason"])
            click("clear")
            until(lambda r:r["cart"]>2.59)
            assert rows[-1]["speed"]==0
            snap("covered")
            click("cover")
        until(lambda r:r["speed"]>0)
        until(lambda r:r["status"]!="running",32)
        page.locator('#crossing-status[data-status=passed]').wait_for(timeout=3000)
        snap("passed")
        assert not errors and rows[-1]["status"]=="passed"
        assert all(r["speed"]==r["turn"]==r.get("lateral",0)==0 for r in rows if r["mode"]!="walking")
        assert all(not r["contact"] for r in rows)
        assert all(r["speed"]==0 for r in rows if r["cart"]<=2.31 and r["travel"]<.9)
        assert .48<=rows[-1]["gap"]<=.92 and rows[-1]["travel"]>1.85
        summary=dict(name=name,frames=len(rows),fps=round((len(rows)-1)/(rows[-1]["wall"]-rows[0]["wall"]),2),
                     wall=round(rows[-1]["wall"],2),sim=rows[-1]["sim"],minClearance=round(min(r["clearance"] for r in rows),3),
                     travel=round(rows[-1]["travel"],3),gap=round(rows[-1]["gap"],3),
                     yielding=sum(r["mode"]=="yielding" for r in rows))
        print(summary,flush=True)
        (args.out/(name+".json")).write_text(json.dumps(dict(summary=summary,frames=rows),indent=2))
    except Exception:
        snap("failure")
        (args.out/(name+"-failed.json")).write_text(json.dumps(rows,indent=2))
        print(page.locator("body").inner_text()[-550:],errors,flush=True)
        raise
    finally:
        page.close()
        if page.video:
            page.video.path().replace(args.out/(name+".webm"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/crossing"))
    parser.add_argument("--robots",nargs="+",choices=["g1","go2"],default=["g1","go2"])
    parser.add_argument("--mobile",action="store_true")
    parser.add_argument("--video",action="store_true",help="Save a WebM recording beside each trace.")
    scenario=parser.add_mutually_exclusive_group()
    scenario.add_argument("--interventions",action="store_true")
    scenario.add_argument("--delayed",action="store_true",help="Cancel then manually trigger a later crossing.")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu"])
        for robot in args.robots:
            run(browser,robot,args.interventions,args)
        browser.close()
