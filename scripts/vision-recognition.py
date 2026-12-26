"""Repeat the recognition-only matrix without giving the detector asset names or slider values."""
import argparse
import base64
import json
from pathlib import Path
import sys

import numpy as np
import torch
from playwright.sync_api import sync_playwright
from vision_fixtures import recolor, camera_packet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import CameraRun, Detector, decode_depth
from pipeline.training.vision_match import Example, EXAMPLE_LABEL


# Object yaw in degrees, camera EV, and log2 illumination on the props.
SHIFTS={"reference":(0,0,0),"dim":(0,-2,0),"bright":(0,1,0),
        "shade":(0,0,-2),"strong-light":(0,0,1),"quarter-turn":(90,0,0),
        "reverse":(180,0,0),"combined":(-90,-1,-1)}
HOLDOUT={"reference":(0,0,0),"oblique":(45,-.75,-.5),"backlit":(-135,.5,-1.5),
         "oblique-bright":(-65,.75,.5),"dark":(155,-1.5,-.75)}


def sweep():
    # Twelve new poses spaced around a full turn. Keep enrollment images
    # and the previous hand-selected angles out of this comparison.
    rng=np.random.default_rng(142)
    return {"reference":(0,0,0),**{
        str(angle):(angle,int(rng.integers(-8,5))*.25,int(rng.integers(-8,5))*.25)
        for angle in range(-170,180,30)}}


def frames(page, local, distances,conditions=None,variants=False):
    """Freeze the initial MuJoCo pose to compare every query on identical pixels."""
    props={"Avocado":"avocado","Lantern":"lamp post","ToyCar":"toy car","WaterBottle":"water bottle"}
    if local:
        props["local"]="rubber duck"
    tints={"green":(.015,1.,.015),"orange":(1.,.25,.04),"warm":(1.,.60,.20)}
    if variants:
        if local is None:
            raise ValueError("The lookalike study requires a duck GLB")
        props={"local":"rubber duck",**{k:k+" duck" for k in tints}}
    page.route("https://fonts.googleapis.com/**",lambda r:r.abort())
    page.route("**/vision/start",lambda route:route.fulfill(json=initial))
    page.route("**/vision/frame",lambda route:route.fulfill(json=initial))
    for robot in ("g1","go2"):
        initial=dict(ticket="offline",**CameraRun(robot,"test").result())
        for asset,expected in props.items():
            page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
            page.locator("canvas[data-kitchen=ready]").wait_for()
            if asset=="local" or asset in tints:
                upload=local if asset=="local" else dict(name="variant.glb",mimeType="model/gltf-binary",
                                                        buffer=recolor(local,tints[asset]))
                page.get_by_label("Import a local GLB").set_input_files(upload)
                page.locator("#prop option[value=local]").wait_for(state="attached")
            else:
                page.locator("#prop").select_option(asset)
                page.locator("#prop:enabled").wait_for()
            page.get_by_text("Start tracking").click()
            if conditions:
                page.locator(".vision-light summary").click()
            baseline=None
            for y in (conditions or distances):
                if conditions:
                    for key,value in zip(("yaw","exposure","light"),conditions[y]):
                        page.locator("#"+key).evaluate("""(el,v)=>{
                            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(v));
                            el.dispatchEvent(new Event("input",{bubbles:true}));
                        }""",value)
                page.locator("#move").evaluate("""(el,y)=>{
                  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(el,String(y));
                  el.dispatchEvent(new Event("input",{bubbles:true}));
                }""",1. if conditions else y)
                page.wait_for_timeout(350)
                with page.expect_request("**/vision/frame") as event:
                    page.wait_for_timeout(75)
                data=event.value.post_data_json
                assert camera_packet(data)
                if conditions:
                    if y=="reference":
                        baseline=data
                    else:
                        assert data["jpeg"]!=baseline["jpeg"],(robot,asset,y,"unchanged color")
                        if conditions[y][0]==0:
                            assert data["depthMm"]==baseline["depthMm"],(robot,asset,y,"lighting moved depth")
                        elif asset=="local":
                            assert data["depthMm"]!=baseline["depthMm"],(robot,asset,y,"rotation missing in depth")
                yield (robot,expected,y,base64.b64decode(data["jpeg"]),
                       decode_depth(base64.b64decode(data["depthMm"])),initial["pose"])
            page.get_by_text("Stop run").click()


def evaluate_examples(samples,reference_view=1.,angle_samples=()):
    detector=Detector()
    frames=[]
    extra={}
    for robot,name,y,jpeg,depth,pose in angle_samples:
        if y=="reverse":
            options=[o for o in detector.infer(jpeg,depth,pose,Example()) if o.appearance is not None]
            if len(options)!=1:
                raise ValueError("Expected one object for the second example.")
            extra[robot,name]=options[0]
    for robot,name,y,jpeg,depth,pose in samples:
        obs=detector.infer(jpeg,depth,pose,Example())
        visible=[o for o in obs if o.appearance is not None]
        if y==reference_view and len(visible)!=1:
            raise ValueError((robot,name,y,len(visible)))
        frames.append((robot,name,y,visible))
    results=[]
    for robot,query,start,reference in frames:
        if start!=reference_view:
            continue
        example=Example(reference[0].appearance)
        if angle_samples:
            reverse=extra[robot,query]
            if np.linalg.norm(reverse.xy-reference[0].xy)>.12:
                raise ValueError("Second example changed location.")
            example=example.with_angle(reverse.appearance)
        for camera,expected,position,appearance in frames:
            if camera!=robot or position==start:
                continue
            matches=[example.identify(o.appearance) for o in appearance]
            found=sum(label==EXAMPLE_LABEL for label,_ in matches)==1
            scores=max((s for _,s in matches),default=(None,None,None))
            results.append(dict(robot=robot,query=query,expected=expected,position=position,
                                similarity=scores[0],color=scores[1],chroma=scores[2],regions=len(matches),
                                views=1+int(bool(angle_samples)),usableReference=reference[0].appearance.usable,usableView=any(a.appearance.usable for a in appearance),found=found,
                                correct=found==(query==expected)))
    if not results:
        raise ValueError("Include 1 m for enrollment and another test distance.")
    return results


def evaluate(samples):
    detector=Detector()
    names=("toy car","rubber duck","lamp post","avocado","water bottle","toy truck",
           "banana","shoe","wallet","chair","red apple","toy boat","lamp","baseball",
           "tennis racket","scissors","teapot","coffee mug")
    prompts={name:detector.prompts(name) for name in names}
    results=[]
    for robot,expected,y,jpeg,depth,pose in samples:
        for name,tokens in prompts.items():
            obs=detector.infer(jpeg,depth,pose,tokens)
            matches=[o for o in obs if o.eligible and o.label==name]
            found=len(matches)==1
            error=round(float(abs(matches[0].xy[1]-y)),4) if found else None
            results.append(dict(robot=robot,expected=expected,position=y,query=name,found=found,
                                error=error,correct=found==(name==expected)))
    return results


def read_views(path,conditions,variants):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive["metadata"]))
        if meta["conditions"]!=conditions or meta.get("variants",False)!=variants:
            raise ValueError("Use the same condition set as the saved run.")
        return [(robot,name,view,archive[f"jpeg{i}"].tobytes(),archive["depth"][i],pose)
                for i,(robot,name,view,pose) in enumerate(meta["views"])]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    archive=parser.add_mutually_exclusive_group()
    archive.add_argument("--save-views",type=Path,help="Keep the synthetic sensor pairs for repeatable comparisons")
    archive.add_argument("--replay-views",type=Path,help="Rescore previously saved sensor pairs")
    parser.add_argument("--conditions",choices=("shifts","holdout","sweep"),help="Compare exposure, physical lighting and yaw changes against the same unmodified example")
    parser.add_argument("--variants",action="store_true",help="Test four material colors on identical 3D geometry")
    parser.add_argument("--examples",action="store_true",help="Select an image at 1 m and compare against other views without text")
    parser.add_argument("--duck",type=Path,help="Optional held-out rubber duck GLB")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/recognition.json"))
    parser.add_argument("--distances",type=float,nargs="+",default=[.55,1.,1.8])
    parser.add_argument("--second-views",type=Path,help="Use the reverse view from the shifts archive as a second example")
    args=parser.parse_args()
    torch.set_num_threads(1)
    conditions={"shifts":SHIFTS,"holdout":HOLDOUT,"sweep":sweep()}.get(args.conditions)
    if args.second_views and args.conditions not in ("holdout","sweep"):
        parser.error("Only held-out angles may be scored against a reverse example.")
    if args.replay_views:
        samples=read_views(args.replay_views,args.conditions,args.variants)
    else:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
            samples=list(frames(browser.new_page(),args.duck,args.distances,conditions,args.variants))
            browser.close()
        if args.save_views:
            args.save_views.parent.mkdir(parents=True,exist_ok=True)
            meta=dict(conditions=args.conditions,variants=args.variants,views=[(r,n,v,p) for r,n,v,_,_,p in samples])
            np.savez_compressed(args.save_views,metadata=json.dumps(meta),
                                depth=np.stack([s[4] for s in samples]),
                                **{f"jpeg{i}":np.frombuffer(s[3],np.uint8) for i,s in enumerate(samples)})
    print(len(samples),"rendered views",flush=True)
    if conditions:
        results=evaluate_examples(samples,"reference",read_views(args.second_views,"shifts",args.variants) if args.second_views else ())
    else:
        results=evaluate_examples(samples) if args.examples else evaluate(samples)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(results,indent=2))
    mistakes=[r for r in results if not r["correct"]]
    for row in mistakes[:12]:
        print(row)
    print(len(results),"queries,",len(mistakes),"errors,",sum(r["found"] for r in mistakes),"false matches")
    if mistakes:
        raise SystemExit(1)
