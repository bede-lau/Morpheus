"""Browser verification of anonymous tracks, crossing response and real motion."""
import argparse
import json
import math
import numpy as np
from pathlib import Path
from time import monotonic

from playwright.sync_api import sync_playwright


def matched(row, previous):
    # Compare measurements with exposed scene only in the evaluator. Camera
    # data for each decision predates the returned simulation state by 60 ms.
    pairs = {}
    for index,actor in enumerate(previous["actors"]):
        x,y = actor["center"][:2]
        choices = []
        for t in row.get("tracks",[]):
            if t["missed"] or t["hits"]<3:
                continue
            dx = previous["beacon"][0]-x-t["x"]
            dy = previous["beacon"][1]-y-t["y"]
            choices.append((math.hypot(dx,dy),t["id"],t["kind"]))
        if choices and min(choices)[0]<.195:
            _,ident,kind = min(choices)
            pairs[index] = (ident,kind)
    return pairs if len({v[0] for v in pairs.values()})==2 else {}


def evaluate(name,rows,side):
    assert rows[-1]["status"]=="passed" and rows[-1]["mode"]=="arrived"
    assert all(not r["contact"] and not r["fault"] for r in rows)
    assert all(r["speed"]==r["turn"]==r.get("lateral",0)==0 for r in rows
               if r["mode"] in ("yielding","tracking","stopped"))
    both = [(i,matched(r,rows[i-1])) for i,r in enumerate(rows) if i]
    both = [(i,p) for i,p in both if p]
    assert len(both)>=12, "Too few simultaneous accurate detections"
    # Require stable distinct identities through the pedestrian crossing.
    by_id = [set(),set()]
    for _,pairs in both:
        for j in range(2):
            by_id[j].add(pairs[j][0])
    assert by_id[0].isdisjoint(by_id[1]),by_id
    verify_ids(name,rows,[tuple(p[j][0] for j in range(2)) for _,p in both])
    assert all(r["semantic"]=="siglip2" for r in rows)
    # Only the evaluator knows actor categories. Count all matched front
    # proposals after confirmation time, including uncertain classifications.
    people = missed = objects = false_people = 0
    for j,actor in enumerate(rows[0]["actors"]):
        predictions = []
        for i,p in both:
            t = next(t for t in rows[i]["tracks"] if t["id"]==p[j][0])
            if t.get("box") and t["hits"]>=3:
                predictions.append(t["kind"]=="person")
        assert len(predictions)>=12, (j,len(predictions))
        if actor["kind"]=="person":
            people += len(predictions)
            missed += predictions.count(False)
            assert any(predictions[:12]), (name,j,"no early detection")
        else:
            objects += len(predictions)
            false_people += predictions.count(True)
    assert not false_people, (name,false_people,objects)
    assert any(abs(rows[i]["actors"][1]["vx"])>.1 for i,_ in both)
    assert any(r["mode"]=="yielding" for r in rows)
    assert any(r["mode"]=="rejoining" for r in rows)
    offsets=[]
    for j in (0,1):
        i = next(i for i,r in enumerate(rows) if r["pose"]["eye"][1]>=r["actors"][j]["center"][1])
        r=rows[i]
        offset=(1 if side=="right" else -1)*(r["beacon"][0]-r["pose"]["eye"][0])
        assert offset>.15,(j,offset)
        assert r["speed"]>0
        if j==0:
            assert abs(r["actors"][0]["vx"])>.01 or abs(rows[i-1]["actors"][0]["vx"])>.01
        offsets.append(round(offset,3))
    residual=abs(rows[-1]["pose"]["eye"][0]-rows[-1]["beacon"][0])
    assert residual<.15
    return dict(name=name,frames=len(rows),fps=round((len(rows)-1)/(rows[-1]["wall"]-rows[0]["wall"]),2),
                wall=round(rows[-1]["wall"],2),sim=rows[-1]["sim"],paired=len(both),
                people=people,missed=missed,objects=objects,false_people=false_people,
                reacquired=sum(len(ids)-1 for ids in by_id),
                offsets=offsets,residual=round(residual,3),gap=round(rows[-1]["gap"],3),
                minBaseToActor=round(min(r["clearance"] for r in rows),3))


def verify_ids(name, rows, pairs):
    """No swaps. In a camera outage trial only, allow a fresh ID after expiry."""
    assert pairs and all(a!=b for a,b in pairs)
    for before,after in zip(pairs,pairs[1:]):
        for old,new in zip(before,after):
            if old==new:
                continue
            assert name.endswith("-challenge") and new>old, (name,old,new)
            previous = [(i,t) for i,r in enumerate(rows) for t in r["tracks"] if t["id"]==old]
            fresh = [(i,t) for i,r in enumerate(rows) for t in r["tracks"] if t["id"]==new]
            assert previous[-1][0]<fresh[0][0] and previous[-1][1]["missed"]==11
            assert fresh[0][1]["hits"]==1 and fresh[0][1]["kind"]=="unknown"
            if any(t["kind"]=="person" for _,t in previous):
                assert any(t["kind"]=="person" for _,t in fresh[:16])


def rescore(folder):
    """Score estimates against future states. No access to the live pilot."""
    errors, forecasts, runs = [],[],[]
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith("-failed.json"):
            print("Excluded failed attempt",path.name)
            continue
        data = json.loads(path.read_text())
        name,rows = data["summary"]["name"],data["frames"]
        side = name.split("-")[1]
        summary = evaluate(name,rows,side)
        runs.append(summary)
        identities = []
        for i,previous in enumerate(rows[:-10]):
            if previous["pose"]["eye"][1]>previous["actors"][0]["center"][1]:
                continue
            live = [t for t in rows[i+1]["tracks"] if t["hits"]>=3 and not t["missed"]]
            if len(live)!=2:
                continue
            live.sort(key=lambda t:-t["y"])
            identities.append(tuple(t["id"] for t in live))
            for j,t in enumerate(live):
                x,y = previous["actors"][j]["center"][:2]
                gx,gy = previous["beacon"][:2]
                errors.append(math.hypot(gx-x-t["x"],gy-y-t["y"]))
                future = rows[i+10]["actors"][j]["center"][0]
                forecasts.append(abs(gx-future-t["x"]-.60*t["vx"]))
        verify_ids(name,rows,identities)
        print(summary)
    assert runs and errors, "No successful runs to score"
    print(len(runs),"passes,",len(errors),"paired obstacle samples before first pass")
    print({key:sum(run[key] for run in runs) for key in ("people","missed","objects","false_people","reacquired")})
    print("Wall-clock decisions/s", min(r["fps"] for r in runs), max(r["fps"] for r in runs))
    for label,values in (("Position",errors),("Lateral forecast",forecasts)):
        print(label,"error in metres (median, p95, max)",np.percentile(values,[50,95,100]))


def run(browser,robot,side,scenario,args):
    name=f"{robot}-{side}-{scenario}"+("-challenge" if args.interventions else "-recross" if args.recross else "")
    size = {"width": 390, "height": 844} if args.mobile else {"width": 1390, "height": 930}
    video = {"record_video_dir": str(args.out), "record_video_size": size} if args.video else {}
    page = browser.new_page(viewport=size, **video)
    page.set_default_timeout(20000)
    rows, errors = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.route("https://**/*", lambda route: route.abort())
    last_motion = 0.

    def response(reply):
        nonlocal last_motion
        if not reply.url.endswith("/crossing/frame"):
            return
        if not reply.ok:
            errors.append(reply.text())
            return
        payload = reply.json()
        state = payload["state"]
        row = dict(**payload["decision"], sim=state["time"], pose=state["pose"],
                   actors=state["actors"], beacon=state["beacon"], travel=state["travel"],
                   contact=state["contact"], fault=state["fault"], clearance=state["clearance"],
                   status=payload["status"], wall=monotonic()-start,
                   gap=math.dist(state["pose"]["eye"][:2], state["beacon"][:2]))
        if not rows or row["mode"] != rows[-1]["mode"] or len(rows)%30==0:
            x, y = row["pose"]["eye"][:2]
            print(name, row["sim"], row["mode"], row["reason"], f"xy=({x:.3f},{y:.3f})",
                  [(t['id'],round(t['x'],2),round(t['y'],2),round(t['h'],1),t["missed"]) for t in row.get("tracks",[])],
                  "side", row.get("side"), flush=True)
        rows.append(row)
        if row["speed"] or row.get("lateral") or row["turn"]:
            last_motion = row["sim"]

    def snap(tag):
        page.screenshot(path=str(args.out/f"{name}-{tag}.png"), full_page=True)

    def click(button):
        page.locator("#crossing-"+button).click()

    def until(condition, timeout=20):
        deadline = monotonic()+timeout
        while not rows or not condition(rows[-1]):
            assert not errors and monotonic() < deadline, (errors, rows[-1:])
            if rows:
                assert rows[-1]["status"] == "running", rows[-1]
                if rows[-1]["sim"]-last_motion>=8:
                    raise AssertionError(("Stopped for 8 simulation seconds", rows[-1]))
            page.wait_for_timeout(35)

    page.on("response", response)
    try:
        page.goto(f"{args.url}/?view=crossing&crowd={side}&scenario={scenario}&robot={robot}", wait_until="domcontentloaded")
        page.locator("#crossing-status[data-status=idle]").wait_for()
        start = monotonic()
        click("start")
        until(lambda r:r["sim"]>=.84)
        page.locator('[data-semantic="siglip2"]').wait_for(timeout=2000)
        page.locator('[data-detection][data-kind="person"] .camera-outline').first.wait_for(timeout=2000)
        if scenario!="pair":
            page.locator('[data-detection][data-kind="unknown"] .camera-outline').first.wait_for(timeout=2000)
        snap("tracking")
        if args.interventions:
            click("block")
            until(lambda r:abs(r["actors"][1]["center"][0]-r["beacon"][0])<.002)
            start_hold=len(rows)
            until(lambda r:len(rows)>=start_hold+20)
            assert all(r["speed"]==0 for r in rows[start_hold+3:])
            snap("blocked")
            click("clear")
        until(lambda r:r["speed"]>0 and r["sim"]>3.1)
        if args.recross:
            until(lambda r:r["travel"]>.14 and r["speed"]>0)
            click("cross")
            until(lambda r:r["mode"]=="yielding" and r["speed"]==0)
            snap("recross")
            until(lambda r:r["speed"]>0)
        if args.interventions:
            click("reverse")
            click("cover")
            until(lambda r:r["mode"]=="stopped")
            held=len(rows)
            until(lambda r:len(rows)>=held+6)
            assert all(r["mode"]=="stopped" for r in rows[held:])
            click("cover")
        until(lambda r:r["pose"]["eye"][1]>=r["actors"][0]["center"][1]-.05)
        snap("pass")
        until(lambda r:r["status"]!="running",32)
        page.locator("#crossing-status[data-status=passed]").wait_for(timeout=3000)
        snap("passed")
        assert not errors, errors
        summary = evaluate(name, rows, side)
        print(summary, flush=True)
        (args.out/f"{name}.json").write_text(json.dumps(dict(summary=summary, frames=rows), indent=2))
    except Exception:
        (args.out/f"{name}-failed.json").write_text(json.dumps(rows, indent=2))
        snap("failure")
        print(page.locator("body").inner_text()[-550:], errors, flush=True)
        raise
    finally:
        page.close()
        if page.video:
            page.video.path().replace(args.out/f"{name}.webm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5197")
    parser.add_argument("--out", type=Path, default=Path(".morpheus/training/browser/semantic"))
    parser.add_argument("--robots", nargs="+", choices=["g1", "go2"], default=["g1", "go2"])
    parser.add_argument("--sides", nargs="+", choices=["right", "left"], default=["right", "left"])
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--rescore",action="store_true",help="Recheck saved traces without a browser.")
    parser.add_argument("--mobile", action="store_true")
    challenge=parser.add_mutually_exclusive_group()
    challenge.add_argument("--interventions",action="store_true")
    challenge.add_argument("--recross",action="store_true")
    parser.add_argument("--scenarios",nargs="+",default=["case"],choices=["case","basket","pair","tower","plant"])
    args = parser.parse_args()
    if args.rescore:
        rescore(args.out)
        raise SystemExit
    args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--use-angle=metal", "--enable-gpu"])
        for robot in args.robots:
            for side in args.sides:
                for scenario in args.scenarios:
                    run(browser,robot,side,scenario,args)
        browser.close()
