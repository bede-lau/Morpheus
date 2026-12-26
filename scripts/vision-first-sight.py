"""Compare depth grouping at the first pose and two virtual lateral viewpoints."""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline.training.vision import CameraRun, decode_depth, foreground, layout, inspect_depth


def positions():
    for name in ("Avocado","WaterBottle","ToyCar","Lantern"):
        for yaw in (0,45,90,135,180):
            yield dict(first=name,yaw=yaw,second="",x=0,y=0)
    for name in ("Avocado","WaterBottle"):
        for x in (.08,.12,.16,.18,.20,.22,.24,.26,.30,.36):
            for dy in (0,.10,.20):
                yield dict(first="Avocado",yaw=0,second=name,x=x,y=dy)
        for x in (0,.07):
            for dy in (.25,.30,.35,.40,.45):
                yield dict(first="Avocado",yaw=0,second=name,x=x,y=dy)


def unseen_positions():
    """Different distances, turns, and left-side occluders. Keep test cases fixed."""
    for dist in (.75,1.55):
        for name in ("Avocado","WaterBottle","ToyCar","Lantern"):
            for yaw in (-110,-35,25,70,155):
                yield dict(first=name,yaw=yaw,second="",x=0,y=0,distance=dist)
        for name in ("Avocado","WaterBottle"):
            for yaw in (-35,25):
                for x,dy in ((-.13,0),(-.17,.05),(-.19,0),(-.21,.1),(-.23,0),
                             (-.25,.15),(-.27,0),(-.33,.05),(-.04,.3),(0,.4)):
                    yield dict(first="Avocado",yaw=yaw,second=name,x=x,y=dy,distance=dist)


def collect(args):
    import torch
    torch.set_num_threads(1)
    meta=[]
    depths=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        page=browser.new_page()
        failures=[]
        page.on("console",lambda msg:failures.append(msg.text) if "readPixels" in msg.text
                and "INVALID" in msg.text else None)
        page.route("**/sensor-test",lambda r:r.fulfill(content_type="text/html",body="<main></main>"))
        page.goto(args.url+"/sensor-test")
        page.evaluate("""async()=>{
          const {createView,api}=await import('/src/vision-scene.ts');
          const map=await (await fetch(api+'/room')).json();
          window.sensor=createView(document.querySelector('main'),map,msg=>{throw Error(msg)});
          await sensor.prop('Avocado');
        }""")
        page.wait_for_function("()=>!!sensor.capture()")
        for robot in ("g1","go2"):
            base=CameraRun(robot,"avocado").pose
            for config in (unseen_positions() if args.unseen else positions()):
                frames=page.evaluate("""async({base,c})=>{
                  await sensor.prop(c.first);
                  await sensor.prop(c.second,undefined,1);
                  sensor.conditions(c.yaw,0,0);
                  sensor.place(c.distance??1,false);
                  sensor.place((c.distance??1)+c.y,false,1,2.02+c.x);
                  return [0,-.15,.15].map(offset=>{
                    const pose={...base,eye:base.eye.map((x,i)=>x+offset*base.right[i])};
                    sensor.pose(pose);
                    return {pose,offset,depth:sensor.capture().depthMm};
                  });
                }""",dict(base=base,c=config))
                for frame in frames:
                    depth=decode_depth(base64.b64decode(frame.pop("depth")))
                    assert not failures,failures[:2]
                    assert depth.any() and (not depths or not np.array_equal(depth,depths[-1])),(robot,config,frame)
                    depths.append(depth)
                    meta.append(dict(robot=robot,**config,**frame))
            print(robot,len(depths),"depth views",flush=True)
        page.evaluate("sensor.dispose()")
        browser.close()
    args.archive.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.archive,meta=json.dumps(meta),depth=np.stack(depths))


def analyze(path):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive["meta"]))
        depths=archive["depth"]
    plane=layout()["plane"]
    rows=[]
    for data,depth in zip(meta,depths,strict=True):
        parts=foreground(data["pose"],plane,depth).components()
        rows.append(dict(**data,parts=len(parts),pixels=[len(p.xy) for p in parts]))
    for i in range(0,len(rows),3):
        rows[i]["inspection"]=inspect_depth(meta[i]["pose"],plane,depths[i],depths[i+1:i+3])
    for robot in ("g1","go2"):
        for target in ("","Avocado","WaterBottle"):
            groups=[rows[i:i+3] for i in range(0,len(rows),3)
                    if rows[i]["robot"]==robot and rows[i]["second"]==target]
            counts=[sum(g[j]["parts"]>1 for g in groups) for j in range(3)]
            print(robot,target or "single",len(groups),"center/left/right",counts,
                  "any",sum(any(r["parts"]>1 for r in g) for g in groups),
                  "separated or paused",sum(g[0]["parts"]>1 or g[0]["inspection"] is not None for g in groups))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:5197")
    p.add_argument("--archive",type=Path,default=Path(".morpheus/training/browser/vision/first-sight.npz"))
    p.add_argument("--replay",action="store_true")
    p.add_argument("--unseen",action="store_true",help="Test alternate positions at two distances")
    p.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/first-sight.json"))
    args=p.parse_args()
    if args.unseen and args.archive==p.get_default("archive"):
        args.archive=args.archive.with_name("first-unseen.npz")
    if not args.replay:
        collect(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(analyze(args.archive),indent=2))
