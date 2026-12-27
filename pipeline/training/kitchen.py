"""The registered galley. +X in walking policy coordinates points up the aisle."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from .plan import WAITS, verify_request

ROOT = Path(__file__).resolve().parents[2]
VISITS = ("bowl", "sink", "plate", "cup")
EXAMPLES = {
    "g1": "Walk to the bowl, wait one second, then go to the sink.",
    "go2": "Visit the cup, then the bowl, pause for one second, go to the plate and come back to the start.",
    "stretch": "Push the bowl 6 cm, wait one second, then push it another 6 cm.",
}


@lru_cache(maxsize=1)
def layout():
    room = ROOT / "output/kitchen"
    source = json.loads((room/"scene.json").read_text())["source"]
    objects = json.loads((ROOT/"output/simready/scene.json").read_text())
    detections = json.loads((ROOT/"public/discovery/report.json").read_text())["objects"]
    samples = ROOT/"public/samples"
    if hashlib.sha256((samples/source["fileName"]).read_bytes()).hexdigest()!=objects["source"]["sha256"]:
        raise ValueError("Kitchen scan changed. Register the objects and room mesh again.")
    if not np.allclose(source["transform"]["matrix"], objects["source"]["transform"]["matrix"]):
        raise ValueError("The kitchen map and objects have different coordinate systems.")
    # Only publish the counter objects with a usable approach from this aisle.
    items = {}
    for label in ("bowl","plate"):
        candidates = [o for o in detections if o["label"]==label and o["confidence"]>=.75
                      and .9<o["position"][0]<1.4 and .3<o["position"][1]<2.1]
        item = max(candidates,key=lambda o:o["confidence"])
        items[label] = dict(position=item["position"], source="Scan detection", confidence=item["confidence"],
                            view=item["view"],pixel=item["pixel"])
    cup = next(o for o in objects["replacements"] if o["assetId"]=="kitchenware_cup_a01")
    items["cup"] = dict(position=cup["position"],source="Saved object match")
    sink = json.loads((room/"landmark-review.json").read_text())["sink"]["near"]
    items["sink"] = dict(position=[*sink,.67],source="Reviewed location")
    with np.load(room/"mesh-grid.npz",allow_pickle=False) as grid:
        sha = hashlib.sha256((samples/"rustic-kitchen-collider.glb").read_bytes()).hexdigest()
        if not str(grid["key"]).startswith(sha+":"):
            raise ValueError("Refresh the kitchen collision grid before training.")
        rows = []
        for y,mask in zip(grid["ys"],grid["interior"]):
            if not -1.56 < y < 2.76:
                continue
            xs = grid["xs"]
            mid = int(np.argmin(abs(xs-2.02)))
            if not mask[mid]:
                raise ValueError("The kitchen aisle is blocked.")
            left=right=mid
            while left>0 and mask[left-1]: left-=1
            while right+1<len(xs) and mask[right+1]: right+=1
            rows.append([round(float(y),4),round(float(xs[left]-.025),4),round(float(xs[right]+.025),4)])
        plane = grid["plane"].tolist()
    if len(rows)<85 or any(lo+.45>2.02 or hi-.45<2.02 for y,lo,hi in rows if -1.45<y<2.4):
        raise ValueError("No continuous robot-width path through the kitchen.")
    return dict(matrix=source["transform"]["matrix"],items=items,rows=rows,plane=plane,scan=source["fileName"],
                revision=sha,scaleConfirmed=source["scaleConfirmed"])


class Kitchen:
    def __init__(self,robot):
        self.robot=robot
        self.arm=robot=="stretch"
        data=layout()
        self.items=data["items"]
        self.rows=data["rows"]
        bowl=self.items["bowl"]["position"]
        self.origin=[bowl[0]+.56,bowl[1]-.021] if self.arm else [2.02,-.91]
        self.sign=-1 if self.arm else 1
        self.table=bowl[2]-.03
        self.targets={name:obj["position"][1]-self.origin[1] for name,obj in self.items.items()}
        self.targets["home"]=0.

    def info(self):
        return dict(origin=self.origin,yaw=self.sign*math.pi/2,table=self.table,
                    targets=self.targets,**layout())

    def xy(self,point):
        return [self.origin[0]-self.sign*float(point[1]),self.origin[1]+self.sign*float(point[0])]

    def add_geometry(self,world):
        def box(name,x0,x1,y0,y1,z):
            u=self.sign*((y0+y1)/2-self.origin[1])
            v=-self.sign*((x0+x1)/2-self.origin[0])
            ET.SubElement(world,"geom",name="kitchen_"+name,type="box",
                pos=f"{u} {v} {z/2}",size=f"{(y1-y0)/2} {(x1-x0)/2} {z/2}",friction=".8")
        # Consecutive cross-sections are merged conservatively. The arm's
        # support patch is a single level surface to avoid seams under the bowl.
        for i in range(0,len(self.rows),4):
            group=self.rows[i:i+4]
            y0,y1=group[0][0]-.025,group[-1][0]+.025
            if not self.arm or y1<=self.origin[1]-.4 or y0>=self.origin[1]+.4:
                box("west"+str(i),.7,max(v[1] for v in group),y0,y1,.67)
            box("east"+str(i),min(v[2] for v in group),3.4,y0,y1,1.05)
        box("south",.7,3.4,-1.85,self.rows[0][0]-.025,.9)
        box("north",.7,3.4,self.rows[-1][0]+.025,3.3,.85)

    def validate(self,request,steps):
        if self.arm:
            verify_request(request,"stretch","bowl",steps)
            if re.search(r"\b(plate|cup|sink|mug)\b",request,re.I):
                raise ValueError("Stretch can slide the bowl at its counter only.")
            return
        if not isinstance(steps,(list,tuple)) or not 1<=len(steps)<=12:
            raise ValueError("Use 1 to 12 kitchen steps.")
        previous="home"
        for i,step in enumerate(steps):
            if i and step in WAITS:
                continue
            if step not in self.targets or step==previous:
                raise ValueError("Choose distinct reachable kitchen stops.")
            previous=step
        if re.search(r"\b(push|pick|lift|carry|wipe|wash|pour|open|grab|mug|fridge|stove)\b",request,re.I):
            raise ValueError("Choose a mapped kitchen destination and a navigation task.")
        names=re.findall(r"\b(bowl|plate|sink|cup)s?\b",request.lower())
        if set(names)!=set(steps).intersection(VISITS):
            raise ValueError("Name each mapped target explicitly. No destinations were guessed.")
        if len(names)==len(set(names)) and list(dict.fromkeys(x for x in steps if x in VISITS))!=names:
            raise ValueError("The proposed route changes the requested order.")
