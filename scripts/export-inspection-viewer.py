"""Export an offline RGB-D preview. Run with Morpheus on PYTHONPATH.

Optional trusted benchmark JSON or JSONL must include room_id,
reference_digest, stamp, points_sha256 (SHA-256 of points.tobytes()) and
reconstruction. Unbound, conflicting or failed grades remain historical.
"""

import argparse
import base64
import hashlib
import json
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

from pipeline.training.inspection_cloud import InspectionCloud


def grade(path, cloud, ids):
    if not path:
        return None
    text = path.read_text(encoding="utf-8")
    try:
        reports = [json.loads(text)]
    except json.JSONDecodeError:
        reports = [json.loads(line) for line in text.splitlines() if line.strip()]
    digest = hashlib.sha256(cloud.points.tobytes()).hexdigest()
    matches = [
        r
        for r in reports
        if isinstance(r, dict)
        and r.get("room_id") == cloud.room_id
        and r.get("reference_digest") == cloud.reference_digest
        and type(r.get("stamp")) in (int, float)
        and r["stamp"] == cloud.stamp
        and r.get("points_sha256") == digest
    ]
    if len(matches) != 1:
        return None
    report = matches[0]
    g = report.get("reconstruction")
    if not isinstance(g, dict):
        return None
    withheld = g.get("unverified_ids")
    if not (
        g.get("passed") is True
        and g.get("wrong_ids") == []
        and g.get("mixed_or_invalid") == []
        and g.get("witness_conflicts") == 0
        and g.get("points") == len(cloud.points)
        and isinstance(withheld, list)
        and all(type(i) is int for i in withheld)
        and len(set(withheld)) == len(withheld)
        and set(withheld) <= ids
        and type(g.get("verified")) is int
        and g["verified"] > 0
        and g["verified"] == len(ids) - len(withheld)
    ):
        return None
    return report


def export(cloud, benchmark):
    p = cloud.points
    if not len(p):
        raise ValueError("No recorded points")
    ids = set(map(int, np.unique(p["preview_id"])))
    report = grade(benchmark, cloud, ids)
    if benchmark and not report:
        print(
            "No matching verified grade. Showing historical samples only.",
            file=sys.stderr,
        )
    withheld = set(report["reconstruction"]["unverified_ids"]) if report else set()
    rig = report.get("profile", "") if report else ""
    if not isinstance(rig, str) or not re.fullmatch(r"[a-zA-Z0-9 -]{1,30}", rig):
        rig = "Inspection"
    intro = "Archived RGB-D samples. Identity verification is unavailable for this inspection."
    if report:
        instances = report.get("instances")
        intro = (
            (
                f"{instances} simulated instances. "
                if type(instances) is int and instances > 0
                else ""
            )
            + f"The benchmark verified {len(ids) - len(withheld)} IDs across camera views."
        )
    xyz = p["xyz"].astype(float) * 1000
    origin = (xyz.min(0) + xyz.max(0)) / 2
    spans = np.ptp(xyz, axis=0)
    step = max(0.1, float(max(spans)) / 65532)
    rows = []
    data = []
    order = np.argsort(p["preview_id"], kind="stable")
    keys, offsets = np.unique(p["preview_id"][order], return_index=True)
    groups = dict(zip(map(int, keys), np.split(order, offsets[1:]), strict=True))
    for i in sorted(ids, key=lambda i: (i in withheld, i)):
        indices = groups[i]
        a = p[indices]
        x = xyz[indices]
        lo = x.min(0)
        hi = x.max(0)
        rows.append(
            {
                "id": i,
                "ok": i not in withheld,
                "n": len(a),
                "c": ((lo + hi) / 2).round(6).tolist(),
                "s": (hi - lo).round(6).tolist(),
                "v": len(set(a["view"])),
            }
        )
        coords = np.rint((x - origin) / step).astype("<i2").view("u1")
        data.append(np.column_stack((coords, a["rgb"])).tobytes())
    visible = [r for r in rows if r["ok"]]
    min_n = np.median([r["n"] for r in visible])
    selected = min(
        (r for r in visible if r["n"] >= min_n),
        key=lambda r: np.linalg.norm(np.array(r["c"]) - origin),
    )
    values = {
        "ROWS": json.dumps(rows, separators=(",", ":")),
        "RIG": rig,
        "TITLE": "Shelf inspection"
        if report and report.get("fixture") == "shelf"
        else "Surface inspection",
        "INTRO": intro,
        "VIEWS": f"{len(np.unique(p['view'])):02}",
        "STYLE": "" if withheld else "display:none",
        "UNVERIFIED": len(withheld),
        "MODE": json.dumps(bool(report)),
        "DEFAULT": selected["id"],
        "W": max(100, 1.16 * spans[0]),
        "H": max(100, 1.16 * spans[1], 1.16 * spans[2]),
        "ORIGIN": json.dumps(origin.tolist()),
        "STEP": step,
        "DATA": base64.b64encode(b"".join(data)).decode(),
    }
    return re.sub(r"__([A-Z]+)__", lambda m: str(values[m[1]]), TEMPLATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--room-id")
    parser.add_argument("--digest")
    parser.add_argument("--stamp", type=json.loads)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.list:
        with closing(
            sqlite3.connect(args.archive.absolute().as_uri() + "?mode=ro", uri=True)
        ) as db:
            for row in db.execute(
                "SELECT room,digest,stamp,n FROM inspection_cloud_v1 ORDER BY room,stamp,digest"
            ):
                print(
                    json.dumps(
                        dict(
                            zip(
                                ("room_id", "reference_digest", "stamp", "points"),
                                row,
                                strict=True,
                            )
                        )
                    )
                )
        return
    if not (
        args.room_id
        and args.digest
        and type(args.stamp) in (int, float)
        and args.output
    ):
        parser.error("Supply --list or --room-id, --digest, --stamp, --output")
    cloud = InspectionCloud.load(
        args.archive,
        room_id=args.room_id,
        reference_digest=args.digest,
        stamp=args.stamp,
    )
    page = export(cloud, args.benchmark)
    with args.output.open("x", encoding="utf-8") as out:
        out.write(page)


TEMPLATE = r"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'"><title>Morpheus · __RIG__ shelf inspection</title><style>
*{box-sizing:border-box}body{margin:0;background:#0e1719;color:#eaf2ee;font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}header,.line,.ctrl,footer,.row{display:flex;align-items:center;justify-content:space-between;gap:10px}header{border-bottom:1px solid #364344;padding:16px 24px}strong{font-size:22px;letter-spacing:-1px}small,.eyebrow,th{font:600 10px/1.5 ui-monospace,monospace;text-transform:uppercase;letter-spacing:1.3px;color:#9db1b1}.mint{color:#97efce}main{display:grid;grid-template-columns:1fr 320px;min-height:calc(100svh - 66px)}section{position:relative;overflow:hidden;background:radial-gradient(ellipse at center,#1a2a30,transparent 77%),radial-gradient(#344244 0.65px,transparent 0.8px);background-size:auto,20px 20px}canvas{display:block;position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:grab}canvas:active{cursor:grabbing}.ctrl,footer{position:absolute;left:20px;right:20px;pointer-events:none}.ctrl{top:18px}.ctrl>*{pointer-events:auto}footer{bottom:17px;color:#bacbc8;font-size:12px;text-shadow:0 1px 3px black}aside{background:#142023;border-left:1px solid #364344;padding:26px 22px}h1{font:400 36px/1.05 Georgia,serif;letter-spacing:-1.2px;margin:7px 0 10px}p{color:#b1c3c3;font-size:13px;margin:8px 0 16px}.stats{display:flex;gap:32px;margin:20px 0 12px}.stats b{display:block;font:500 25px/1.3 ui-monospace,monospace;letter-spacing:-1px}label{display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px}input{accent-color:#98eacb;width:17px;height:17px;margin:0}hr{border:0;border-top:1px solid #374648;margin:21px 0}button,select{background:#19282c;border:1px solid #46585c;border-radius:9px;color:inherit;padding:9px 13px;font:500 14px/1.25 inherit;cursor:pointer;min-height:38px}button:hover,select:hover{border-color:#a2ffda}button:focus-visible,select:focus-visible,canvas:focus-visible{outline:2px solid #acecd9}select{flex:1;min-width:0;font-size:15px}#focus{background:#b3f3db;color:#123832;font-weight:600}.row{margin:8px 0 13px}.line{font-size:12px}table{width:100%;border-collapse:collapse;margin:17px auto;font:14px ui-monospace,monospace;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px 0;border-bottom:1px solid #34464a}td:first-child,th:first-child{text-align:left;color:#96b1ac}#badge{font-size:12px}#scale{border-bottom:2px solid #adcdca;text-align:center;min-width:1px;white-space:nowrap}#note{margin-bottom:0;color:#98aaaa;font-size:12px}#marker{position:absolute;border:2px solid #abffdf;border-radius:50%;box-shadow:0 0 0 1px #0d2127;pointer-events:none;transform:translate(-50%,-50%)}@media(max-width:800px){main{display:block}header{padding:12px 16px}section{height:55svh;min-height:330px}aside{border-left:0;border-top:1px solid #364344;padding:17px 20px}.stats{margin:10px 0}hr{margin:15px 0}h1{font-size:30px}.ctrl,footer{left:12px;right:12px}footer{font-size:11px;bottom:10px}.ctrl{top:10px}header small{font-size:9px}#foot{max-width:70%}}
</style>
<header><strong><span class=mint>◈</span> morpheus</strong><small>__RIG__ &nbsp; / &nbsp; Simulated RGB-D</small></header>
<main><section><canvas id=scene tabindex=0 aria-label="Shelf point cloud. Drag to orbit, pinch or scroll to zoom, select a visible sample to inspect its ID. Use arrow keys to rotate."></canvas><div id=marker></div><div class=ctrl><div><button id=minus aria-label="Zoom out">−</button> <button id=plus aria-label="Zoom in">+</button></div><button id=reset>↺ &nbsp;Reset view</button></div><footer><span id=foot>Drag to orbit · Scroll or pinch to zoom · Tap a sample</span><span id=scale></span></footer></section>
<aside><div class="eyebrow mint">Historical preview &nbsp; / &nbsp; __VIEWS__ views</div><h1>__TITLE__</h1><p>__INTRO__</p><div class=stats><div><small>IDs shown</small><b id=count></b></div><div><small>RGB samples</small><b id=total></b></div></div>
<label style="__STYLE__"><input id=include type=checkbox> Include __UNVERIFIED__ unverified preview IDs</label><hr>
<div class=line><small>Preview ID</small><span id=badge></span></div><div class=row><select id=pick aria-label="Preview ID"></select><button id=focus>Focus</button></div>
<div class=line id=details></div><table><thead><tr><th>Axis</th><th>Span · mm</th><th>Centre · mm</th></tr></thead><tbody id=measure></tbody></table>
<p id=note>World-axis extents and centres use only the visible samples. Missing surfaces remain empty. These historical IDs establish neither current visibility nor full physical dimensions.</p></aside></main>
<script>
"use strict";
const $=id=>document.getElementById(id),cv=$("scene"),ctx=cv.getContext('2d'),rows=__ROWS__,raw=atob('__DATA__'),n=raw.length/9,xyz=new Float32Array(n*3),rgb=new Uint32Array(n),ids=new Uint32Array(n),byId=new Map();
let p=0;for(const r of rows){byId.set(r.id,r);for(let i=0;i<r.n;i++,p++){let k=p*9;for(let a=0;a<3;a++,k+=2)xyz[3*p+a]=((raw.charCodeAt(k)|(raw.charCodeAt(k+1)<<8))<<16>>16)*__STEP__+__ORIGIN__[a];rgb[p]=(255<<24)|(raw.charCodeAt(k+2)<<16)|(raw.charCodeAt(k+1)<<8)|raw.charCodeAt(k);ids[p]=r.id}}
let sel=__DEFAULT__,center=__ORIGIN__,tilt=1.12,yaw=-.085,zoom=1,limit=0,W,H,D,buf,zmap,idmap,img,scheduled=false,focused=false;
function refresh(){let list=rows.filter(r=>r.ok||$('include').checked);limit=list.reduce((s,r)=>s+r.n,0);$('count').textContent=list.length;$('total').textContent=limit.toLocaleString('en-US');$('pick').replaceChildren(...list.sort((a,b)=>a.id-b.id).map(r=>new Option('#'+String(r.id).padStart(3,'0')+(r.ok?'':' · unverified'),r.id)));choose(list.some(r=>r.id===sel)?sel:__DEFAULT__)}
function choose(id){sel=id;const r=byId.get(sel);$('pick').value=id;$('badge').textContent=__MODE__?(r.ok?'Verified':'Unverified'):'Historical';$('badge').style.color=__MODE__?(r.ok?'#99f2cd':'#ffc892'):'#bacbc8';$('details').textContent=r.n.toLocaleString('en-US')+' samples · '+r.v+' source views';$('measure').innerHTML=r.s.map((s,i)=>'<tr><td>'+'XYZ'[i]+'</td><td>'+s.toFixed(1)+'</td><td>'+r.c[i].toFixed(1)+'</td></tr>').join('');if(focused)center=r.c;queue()}
function queue(){if(!scheduled){scheduled=true;requestAnimationFrame(draw)}}
function draw(){scheduled=false;const c=Math.cos(yaw),s=Math.sin(yaw),a=Math.cos(tilt),b=Math.sin(tilt),scale=Math.min(W/__W__,Math.max(H-100*D,H*.72)/__H__)*zoom,[ox,oy,oz]=center;buf.fill(0);zmap.fill(-Infinity);idmap.fill(0);let left=W,right=-1,top=H,bottom=-1,sz=Math.min(8,Math.max(1,Math.round(D*.65+scale*1.65))),start=-Math.floor(sz/2),end=start+sz;
for(let i=0;i<limit;i++){let x=xyz[3*i]-ox,y=xyz[3*i+1]-oy,z=xyz[3*i+2]-oz,f=s*x+c*y,u=Math.round(W*.5+scale*(c*x-s*y)),v=Math.round(H*.5-scale*(f*b+z*a)),d=z*b-f*a;if(u<0||v<0||u>=W||v>=H)continue;let id=ids[i];if(id===sel){left=Math.min(left,u);right=Math.max(right,u);top=Math.min(top,v);bottom=Math.max(bottom,v)}
for(let j=Math.max(0,v+start);j<Math.min(H,v+end);j++)for(let l=Math.max(0,u+start);l<Math.min(W,u+end);l++){let at=j*W+l;if(d>zmap[at]){buf[at]=rgb[i];zmap[at]=d;idmap[at]=id}}}
ctx.putImageData(img,0,0);let m=$('marker'),size=(Math.hypot(right-left,bottom-top)/D+11);m.hidden=right<0||size>Math.min(W,H)*.78/D;Object.assign(m.style,{left:(left+right)/2/D+'px',top:(top+bottom)/2/D+'px',width:size+'px',height:size+'px'});let mm=[1,2,5,10,20,50,100,200,500,1000].filter(t=>t*scale/D<=Math.min(98,W/D*.24)).pop()||1;$('scale').style.width=mm*scale/D+'px';$('scale').textContent=mm+' mm'}
function resize(){D=Math.min(2,devicePixelRatio,Math.sqrt(4200000/(cv.clientWidth*cv.clientHeight)));W=cv.width=Math.round(cv.clientWidth*D);H=cv.height=Math.round(cv.clientHeight*D);img=ctx.createImageData(W,H);buf=new Uint32Array(img.data.buffer);idmap=new Uint32Array(W*H);zmap=new Float32Array(W*H);queue()}
function change(f){zoom=Math.max(.5,Math.min(50,zoom*f));queue()}
function reset(){center=__ORIGIN__;tilt=1.12;yaw=-.085;zoom=1;focused=false;queue()}
function orbit(dx,dy){yaw+=dx*.006;tilt=Math.min(1.57,Math.max(-1.57,tilt+dy*.006));queue()}
$('focus').onclick=()=>{focused=true;center=byId.get(sel).c;zoom=14;queue()};$('reset').onclick=reset;$('plus').onclick=()=>change(1.4);$('minus').onclick=()=>change(1/1.4);$('include').onchange=refresh;$('pick').onchange=e=>choose(+e.target.value);
cv.onwheel=e=>{e.preventDefault();change(Math.exp(-e.deltaY*.002))};
cv.onkeydown=e=>{const k=e.key;if(!['ArrowRight','ArrowLeft','ArrowUp','ArrowDown','+','=','-','Home'].includes(k))return;e.preventDefault();if(k==='Home')reset();else if(k.length===1)change(k==='-'?.8:1.25);else orbit((k==='ArrowRight')*15-(k==='ArrowLeft')*15,(k==='ArrowUp')*15-(k==='ArrowDown')*15)};
let touches=new Map(),dragged=false,origin;function gap(){let [a,b]=touches.values();return Math.hypot(a[0]-b[0],a[1]-b[1])}
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);origin=[e.clientX,e.clientY];touches.set(e.pointerId,origin);dragged=touches.size>1};
cv.onpointermove=e=>{let old=touches.get(e.pointerId);if(!old)return;let dist=touches.size===2?gap():0;touches.set(e.pointerId,[e.clientX,e.clientY]);if(Math.hypot(e.clientX-origin[0],e.clientY-origin[1])>4)dragged=true;if(dist>0)change(gap()/dist);else if(dragged)orbit(e.clientX-old[0],e.clientY-old[1])};
cv.onpointercancel=e=>touches.delete(e.pointerId);cv.onpointerup=e=>{touches.delete(e.pointerId);if(dragged)return;let r=cv.getBoundingClientRect(),x=Math.round((e.clientX-r.left)*D),y=Math.round((e.clientY-r.top)*D),best=100*D*D,id=0;for(let j=Math.max(0,y-20);j<Math.min(H,y+21);j++)for(let i=Math.max(0,x-20);i<Math.min(W,x+21);i++){let d=(i-x)**2+(j-y)**2;if(idmap[j*W+i]&&d<best){best=d;id=idmap[j*W+i]}}if(id)choose(id)};
resize();refresh();new ResizeObserver(resize).observe(cv);
</script></html>"""

if __name__ == "__main__":
    main()
