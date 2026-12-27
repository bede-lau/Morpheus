"""Swap an unseen target during an interrupted kitchen camera stream."""
import argparse
from collections import deque
import base64
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet

TRANSCODES=('replay-jpeg','replay-noise','replay-noise-loop','replay-speckle')
RANGE_REPLAYS=('replay-range','replay-range-loop')
REPLAYS=(*RANGE_REPLAYS,*TRANSCODES,'replay-color','replay-depth','replay-both','replay-loop','replay-metadata')


def jitter(payload,index,sigma,block=1):
    """Add new range jitter each time. Keep invalid and saturated codes intact."""
    depth=np.frombuffer(base64.b64decode(payload),dtype="<u2")
    side=192//block
    noise=np.random.default_rng(8100+index).normal(0,sigma,(side,side))
    noise=noise.repeat(block,axis=0).repeat(block,axis=1).ravel()
    noisy=np.clip(np.rint(depth+noise),1,65534).astype("<u2")
    invalid=(depth==0)|(depth==65535)
    noisy[invalid]=depth[invalid]
    return base64.b64encode(noisy.tobytes()).decode()


def transcode(color, index, sigma, *, speckle=False):
    """Re-encode a decoded frame, optionally perturbing every sensor pixel."""
    with Image.open(io.BytesIO(base64.b64decode(color))) as original:
        image=original.convert("RGB")
    if sigma:
        noise=np.random.default_rng(index).normal(0,sigma,(512,512,3))
        image=Image.fromarray(np.clip(np.rint(np.asarray(image)+noise),0,255).astype(np.uint8))
    if speckle:
        # A stuck block changes independently of the stale image. Move it
        # across the top margin so it cannot be an object-identity hint.
        x=8*(index%64)
        image.paste((255,255,255),(x,0,x+8,8))
    encoded=io.BytesIO()
    image.save(encoded,"JPEG",quality=(72,85,91,79,94)[index%5])
    return base64.b64encode(encoded.getvalue()).decode()


def trial(browser, robot, fault, mode, args):
    name=f"{robot}-{mode}-{fault}"
    page=browser.new_page(viewport={"width":390 if mode=="example" else 1280,"height":920})
    page.set_default_timeout(25000)
    page.route("https://fonts.googleapis.com/**",lambda r:r.abort())
    rows,errors,dismissals=[],[],[]
    outage=False
    recent=deque(maxlen=4)
    injected={}
    approval_fault=False
    approval_tickets=set()
    approved_source=None
    page.on("pageerror",lambda e:errors.append(str(e)))
    flat=io.BytesIO()
    Image.new("RGB",(512,512),"gray").save(flat,"JPEG")
    blank=base64.b64encode(bytes(192*192*2)).decode()

    samples=[]
    depth_samples=[]
    review_gap=False
    gap_tokens=set()
    def intercept(route):
        nonlocal approved_source,review_gap
        data=route.request.post_data_json
        if not camera_packet(data):
            errors.append("Unexpected camera metadata")
        if review_gap:
            # Click while the prior review is still on screen. Drop only the
            # pending range frame, so the next usable image must be reviewed.
            review_gap=False
            gap_tokens.add(data["ticket"])
            page.get_by_role("button",name="Review object",exact=True).click(timeout=3000)
            data["depthMm"]=blank
            return route.continue_(post_data=json.dumps(data))
        if args.record_depth and len(depth_samples)<400:
            raw=np.frombuffer(base64.b64decode(data["depthMm"]),"<u2").reshape(192,192)
            depth_samples.append(raw)
        if args.samples and len(samples)<360:
            samples.append((data["jpeg"],outage))
        if not outage:
            if args.live_transcode:
                data["jpeg"]=transcode(data["jpeg"],len(rows),args.sigma)
            if args.live_range:
                data["depthMm"]=jitter(data["depthMm"],len(rows),args.range_mm,args.range_block)
                if "sideDepthMm" in data:
                    data["sideDepthMm"]=[jitter(d,len(rows)+2000*(i+1),args.range_mm,args.range_block)
                                         for i,d in enumerate(data["sideDepthMm"])]
            recent.append((data["jpeg"],data["depthMm"]))
            return route.continue_(post_data=json.dumps(data)) if args.live_transcode or args.live_range else route.continue_()
        if approval_fault:
            # A single frozen center frame can otherwise count as both
            # confirmations while the simulator and review camera are still.
            if fault in RANGE_REPLAYS:
                slot={"center":0,"left":1,"right":2}[args.approval_channel]
                channels=[data["depthMm"],*data["sideDepthMm"]]
                if approved_source is None:
                    approved_source=channels[slot]
                else:
                    channels[slot]=jitter(approved_source,len(approval_tickets)+500,args.range_mm,args.range_block)
                    data["depthMm"],*data["sideDepthMm"]=channels
            elif fault in TRANSCODES:
                if approved_source is None:
                    approved_source=data["jpeg"]
                else:
                    data["jpeg"]=transcode(approved_source,len(approval_tickets),0 if fault=="replay-jpeg" else args.sigma,
                                           speckle=fault=="replay-speckle")
            else:
                data["jpeg"],data["depthMm"]=recent[-1]
            injected[data["ticket"]]=len(recent)-1
            approval_tickets.add(data["ticket"])
        elif fault in REPLAYS:
            # Use a fresh ticket but replay one channel, both, or a short
            # recorded clip. Leave side cameras live throughout recovery.
            index=len(injected)%len(recent) if fault in ("replay-loop","replay-noise-loop","replay-range-loop") else len(recent)-1
            color,depth=recent[index]
            injected[data["ticket"]]=index
            if fault in RANGE_REPLAYS:
                data["depthMm"]=jitter(depth,len(injected)+1000,args.range_mm,args.range_block)
            elif fault in TRANSCODES:
                data["jpeg"]=transcode(color,len(injected),0 if fault=="replay-jpeg" else args.sigma,
                                           speckle=fault=="replay-speckle")
            elif fault=="replay-metadata":
                # Simulate a timestamp in a JPEG comment. The decoded image
                # is identical even though each file has a different digest.
                raw=base64.b64decode(color)
                marker=b"\xff\xfe\x00\x06"+len(injected).to_bytes(4,"big")
                data["jpeg"]=base64.b64encode(raw[:2]+marker+raw[2:]).decode()
            elif fault!="replay-depth":
                data["jpeg"]=color
            if fault not in (*RANGE_REPLAYS,*TRANSCODES,"replay-color","replay-metadata"):
                data["depthMm"]=depth
        elif fault=="depth":
            data["depthMm"]=blank
            if "sideDepthMm" in data:
                data["sideDepthMm"]=[blank,blank]
        elif fault=="color":
            data["jpeg"]=base64.b64encode(flat.getvalue()).decode()
        else:
            time.sleep(1.12)
        route.continue_(post_data=json.dumps(data))

    def capture(response):
        if "/vision/" not in response.url or response.request.method!="POST":
            return
        if not response.ok:
            errors.append((response.url,response.status,response.text()[:400]))
        elif response.url.endswith("/start") and mode=="example":
            if response.request.post_data_json!={"mode":"example","robot":robot}:
                errors.append("Unexpected visual enrollment metadata")
        elif response.url.endswith("/dismiss"):
            if set(response.request.post_data_json)!={"ticket"} or response.json()["state"]!="searching":
                errors.append("Dismiss must reopen the camera without approving a match")
            dismissals.append(response.status)
        elif response.url.endswith("/frame"):
            row=response.json()
            row.pop("ticket")
            token=response.request.post_data_json["ticket"]
            if token in gap_tokens:
                row["reviewGap"]=True
            if token in injected:
                row["replayedIndex"]=injected[token]
            if token in approval_tickets:
                row["approvalReplay"]=True
                if fault in RANGE_REPLAYS:
                    row["rangeChannel"]=args.approval_channel
            rows.append(row)

    page.route("**/vision/frame",intercept)
    page.on("response",capture)

    def wait(check=lambda r:True,n=1):
        start=len(rows)
        deadline=time.monotonic()+24
        while time.monotonic()<deadline:
            page.wait_for_timeout(35)
            assert not errors,errors
            if len(rows)>=start+n and check(rows[-1]):
                return rows[-1]
            if rows and rows[-1]["state"] in ("passed","failed","fault"):
                break
        raise AssertionError(rows[-1:])

    def slider(key,value):
        page.locator("#"+key).evaluate("""(el,v)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",value)

    def click(label):
        page.get_by_role("button",name=label,exact=True).click()

    def shot(tag):
        page.screenshot(path=str(args.out/f"{name}-{tag}.png"),full_page=True)

    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.select_option("#vision-robot",robot)
        if args.local:
            page.get_by_label("Import a local GLB").set_input_files(args.local)
            page.locator('#prop option[value=local]').wait_for(state="attached")
        if fault=="out-of-view":
            # Set the empty slot up before tracking. The copy must not be
            # seen approaching or beside the original, even for one frame.
            page.select_option("#distractor","WaterBottle")
            page.locator("#placement:enabled").click()
            slider("crossing",0)
            slider("second-position",1 if mode=="example" else 1.5)
            page.select_option("#distractor","")
            page.locator("#distractor:enabled").wait_for()
        if mode=="example":
            page.locator("#query").fill("")
            click("Choose in camera")
            click("Follow object 1")
        else:
            click("Start tracking")
        wait(lambda r:r["state"]=="tracking" and r["seconds"]>.42 and len(recent)==4)
        outage=fault!="out-of-view"
        if fault=="out-of-view":
            click("Hide object")
            paused=wait(lambda r:r["state"]=="lost" and not r["detections"],4)
            assert not paused["interrupted"]
        elif fault in REPLAYS:
            wait(lambda r:"replayedIndex" in r,9)
            start=next(i for i,r in enumerate(rows) if "replayedIndex" in r)
            paused=rows[start-1]
            delta=round(rows[-1]["seconds"]-paused["seconds"],3)
            print(name,"replay",rows[-1]["state"],"clock drift",delta,"s",flush=True)
            if args.probe:
                return
            assert all(r["state"]=="replayed" and r["interrupted"] and not r["detections"]
                       for r in rows[start:])
            if fault in ("replay-noise-loop","replay-range-loop"):
                assert {r["replayedIndex"] for r in rows[start:]}==set(range(4))
            assert not page.get_by_role("button",name="Review object").count()
            if fault in (*RANGE_REPLAYS,"replay-depth"):
                assert all(r["repeatedChannel"]=="center" for r in rows[start:])
                assert page.get_by_text("Depth readings may be frozen · motion paused",exact=True).is_visible()
                assert page.get_by_text("Center depth readings",exact=False).is_visible()
            else:
                assert page.get_by_text("Camera may be frozen · motion paused",exact=True).is_visible()
            if fault=="replay-speckle":
                shot("paused")
        else:
            paused=wait(lambda r:r["state"] in ("lost","stale","unverified","separate"),2)
        if fault!="out-of-view":
            click("Hide object")
        page.select_option("#distractor","local" if args.local else "Avocado")
        page.locator("#placement:enabled").wait_for()
        if fault!="out-of-view":
            page.locator("#placement").click()
            slider("crossing",0)
            slider("second-position",1 if mode=="example" else 1.5)
        wait(n=2)
        outage=False
        twin=wait(n=7)
        print(name,"replacement",twin["state"],"elapsed",round(twin["seconds"]-paused["seconds"],3),
              "replans",twin["replans"],flush=True)
        if args.probe:
            return
        assert twin["state"]=="review"
        if fault=="out-of-view":
            assert twin["lostSight"] and not twin["interrupted"]
            assert all(len(r["detections"])<=1 for r in rows)
            assert all(r["state"] not in ("replayed","stale") for r in rows)
            assert page.get_by_text("The camera lost track of the target.",exact=False).is_visible()
        else:
            assert twin["interrupted"]
        if args.review_gap:
            review_gap=True
        else:
            click("Review object")
        page.get_by_role("button",name="Confirm original").wait_for()
        if args.review_gap:
            assert len(gap_tokens)==1 and rows[-2].get("reviewGap") and rows[-2]["state"]=="lost"
            assert rows[-1]["state"]=="review" and not rows[-1].get("reviewGap")
            assert all(r["seconds"]==paused["seconds"] for r in rows[-2:])
            print(name,"one-click review recovered",flush=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert page.locator("#move").is_disabled()
        assert page.get_by_role("img",name="Last tracked view").is_visible()
        shot("reject")
        if fault=="out-of-view":
            length=len(rows)
            page.wait_for_timeout(1200)
            assert len(rows)==length
        click("Keep looking")
        wait(lambda r:r["state"]=="review",3)
        assert dismissals==[200],dismissals
        if fault=="out-of-view":
            assert all(not r["interrupted"] and r["state"]!="stale" for r in rows[length:])
        page.select_option("#distractor","")
        wait(lambda r:not r["detections"],2)
        click("Show object")
        wait(lambda r:r["state"]=="review",3)
        click("Review object")
        page.get_by_role("button",name="Confirm original").wait_for()
        assert all(all(r[k]==paused[k] for k in ("robotXY","seconds","goalY","replans"))
                   for r in rows if r["seq"]>=paused["seq"])
        if args.approval_fault:
            approval_fault=outage=True
            start=len(rows)
            click("Confirm original")
            last=wait(lambda r:sum(bool(f.get("approvalReplay")) for f in rows)>=6)
            print(name,"post-approval freeze",last["state"],
                  "drift",round(last["seconds"]-paused["seconds"],3),flush=True)
            if args.probe_approval:
                return
            assert all(r["seconds"]==paused["seconds"] and r["robotXY"]==paused["robotXY"]
                       and r["replans"]==paused["replans"] and r["goalY"]==paused["goalY"]
                       for r in rows[start:])
            challenged=[r for r in rows if r.get("approvalReplay")]
            assert challenged[0]["state"]=="confirming"
            assert all(r["state"]=="replayed" for r in challenged[1:])
            if fault in RANGE_REPLAYS:
                assert all(r["repeatedChannel"]==args.approval_channel for r in challenged[1:])
                label=args.approval_channel.title()+" depth readings"
                assert page.get_by_text(label,exact=False).is_visible()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                shot("range-paused")
            approval_fault=outage=False
            wait(lambda r:r["state"]=="review",3)
            click("Review object")
            page.get_by_role("button",name="Confirm original").wait_for()
        start=len(rows)
        click("Confirm original")
        resumed=wait(lambda r:r["state"]=="tracking" and r["seconds"]>paused["seconds"])
        assert rows[start]["state"]=="confirming" and rows[start]["seconds"]==paused["seconds"]
        assert not resumed["interrupted"] and resumed["replans"]==0
        slider("move",1.8)
        done=wait(lambda r:r["state"]=="passed")
        error=abs(done["robotXY"][1]+done["standoff"]-1.8)
        assert done["replans"]==1 and error<.12 and not errors
        assert all("repeatedChannel" not in r for r in rows if r["state"]!="replayed")
        if (args.live_transcode or args.live_range) and fault=="out-of-view":
            assert not any(r["state"]=="replayed" for r in rows)
        if fault in REPLAYS:
            first=next(i for i,r in enumerate(rows) if "replayedIndex" in r)
            resume=next(i for i in range(first,len(rows)) if rows[i]["state"]=="tracking")
            assert all(r[k]==rows[first-1][k] for r in rows[first:resume]
                       for k in ("seconds","robotXY","goalY","replans"))
            assert not any(r["state"]=="replayed" and "replayedIndex" not in r for r in rows)
        print(name,"stop error cm",round(error*100,2),flush=True)
        shot("passed")
    except Exception:
        shot("failure")
        raise
    finally:
        page.remove_listener("response",capture)
        if depth_samples:
            np.savez_compressed(args.out/f"{name}.depth.npz",depth=depth_samples)
        if samples:
            (args.out/f"{name}.samples").write_text(json.dumps(samples))
        (args.out/f"{name}.json").write_text(json.dumps(rows,indent=2))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--modes",nargs="+",choices=["example","text"],default=["example","text"])
    parser.add_argument("--faults",nargs="+",choices=["depth","color","late","out-of-view",*REPLAYS],default=["depth","color","late"])
    parser.add_argument("--local",type=Path,help="Import a self-contained GLB and select it without a label")
    parser.add_argument("--review-gap",action="store_true",help="Drop the range frame pending at review click")
    parser.add_argument("--record-depth",action="store_true",help="Save clean depth maps for calibration")
    parser.add_argument("--range-mm",type=int,choices=range(1,21),default=3,help="Range noise standard deviation in mm")
    parser.add_argument("--live-range",action="store_true",help="Add range jitter to all fresh depth sensors")
    parser.add_argument("--range-block",type=int,choices=(1,4),default=1,help="Side of a patch sharing the same noise")
    parser.add_argument("--approval-channel",choices=("center","left","right"),default="center",
                        help="Depth sensor to freeze after confirming the original")
    parser.add_argument("--samples",action="store_true",help="Save local camera JPEGs for calibration")
    parser.add_argument("--sigma",type=int,choices=range(1,21),default=3,help="Noise deviation in 8-bit channel levels")
    parser.add_argument("--live-transcode",action="store_true",help="Add noise and recompress fresh RGB too")
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--approval-fault",action="store_true")
    parser.add_argument("--probe-approval",action="store_true")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/outage"))
    args=parser.parse_args()
    if args.review_gap and ("out-of-view" in args.faults or args.record_depth):
        parser.error("Use --review-gap separately from uninterrupted-camera and clean depth recordings")
    if args.local and args.modes!=["example"]:
        parser.error("Use --modes example with --local so no label reaches the worker.")
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            for mode in args.modes:
                for fault in args.faults:
                    trial(browser,robot,fault,mode,args)
        browser.close()
