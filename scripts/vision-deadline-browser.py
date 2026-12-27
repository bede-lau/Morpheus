"""Exercise a camera ticket that expires inside the local clearance worker."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

from vision_fixtures import camera_packet

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def serve(port,fault):
    from pipeline.training import vision_api

    class SlowRun(vision_api.CameraRun):
        delayed = None
        armed = False

        def advance(self,*args,**kwargs):
            if not self.armed:
                if fault=="rear" and self.rear and self.rear_frames==1:
                    self.rear_watch.check = self.delay(self.rear_watch.check)
                elif fault!="rear" and self.tracker.approved is not None and self.tracker.pending is not None:
                    if fault=="policy":
                        self.trial.actor = self.delay(self.trial.actor)
                    else:
                        self.floor.sample = self.delay(self.floor.sample)
            return super().advance(*args,**kwargs)

        def delay(self,operation):
            self.armed = True
            def guarded(*args,**kwargs):
                result = operation(*args,**kwargs)
                if self.delayed is None:
                    self.delayed = self.seq
                    time.sleep(1.05)
                return result
            return guarded

        def result(self):
            result = super().result()
            result["slowFrame"] = self.delayed==self.seq
            return result

    vision_api.CameraRun = SlowRun
    vision_api.torch.set_num_threads(1)
    vision_api.web.run_app(vision_api.app(),host="127.0.0.1",port=port)


@contextmanager
def test_worker(log_path, fault):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    with log_path.open("w") as log:
        child = subprocess.Popen([sys.executable,__file__,"--serve",str(port),"--fault",fault],
                                 stdout=log,stderr=log)
        try:
            deadline = time.monotonic()+30
            while time.monotonic()<deadline and child.poll() is None:
                try:
                    with urlopen(base+"/api/training/vision/room",timeout=.5):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError(f"Test worker startup failed. See {log_path}.")
            yield base
        finally:
            child.terminate()
            child.wait(timeout=15)


def run(browser, worker, robot, args):
    page = browser.new_page(viewport={"width":390,"height":900})
    rows,errors = [],[]

    def proxy(route):
        _,path = route.request.url.split("/api/training/vision",1)
        headers = route.request.all_headers()
        headers.pop("host",None)
        if "origin" in headers:
            headers["origin"] = worker
        response = route.fetch(url=worker+"/api/training/vision"+path,headers=headers)
        try:
            route.fulfill(response=response)
        finally:
            response.dispose()

    def record(response):
        if "/api/training/vision/" in response.url and not response.ok:
            errors.append((response.status,response.text()))
            return
        if not response.url.endswith("/vision/frame"):
            return
        if not response.ok or not camera_packet(response.request.post_data_json):
            errors.append(response.status)
            return
        row = response.json()
        row.pop("ticket")
        rows.append(row)

    def wait(test,name,*,history=False):
        deadline = time.monotonic()+45
        while time.monotonic()<deadline:
            page.wait_for_timeout(50)
            assert not errors,errors
            for row in reversed(rows if history else rows[-1:]):
                if test(row):
                    return row
            if rows and rows[-1]["state"] in ("passed","fault","failed"):
                break
        raise AssertionError((name,[(r["state"],r["seconds"],r["replans"],r["reason"])
                                    for r in rows[-5:]]))

    def frozen(row):
        return tuple(row[key] for key in ("robotXY","seconds","goalY","replans"))

    def move(y):
        page.locator("#move").evaluate("""(el,y)=>{
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(y));
          el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",y)

    page.route("**/api/training/vision/**",proxy)
    page.on("response",record)
    page.on("pageerror",lambda error:errors.append(str(error)))
    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.locator("#vision-robot").select_option(robot)
        if args.fault=="rear":
            page.get_by_text("Multi-step task",exact=True).click()
            page.locator("#camera-task").fill("Approach the avocado, then return home.")
            move(1.85)
            page.get_by_role("button",name="Run kitchen task").click()
            delayed = wait(lambda r:r["slowFrame"],"rear clearance exceeded the ticket deadline",history=True)
            assert delayed["cameraDirection"]=="rear"
            before = next(r for r in reversed(rows) if r["seq"]<delayed["seq"])
            print(robot,"late rear",delayed["state"],round(delayed["seconds"]-before["seconds"],3),flush=True)
            if args.probe:
                return
            assert delayed["state"]=="stale" and frozen(delayed)==frozen(before)
            retry = wait(lambda r:r["seq"]>delayed["seq"] and r["state"]=="confirming",
                         "new rear views",history=True)
            assert frozen(retry)==frozen(delayed)
            end = wait(lambda r:r["state"]=="passed","return finished")
            assert len(end["completed"])==2
            print(robot,"passed after fresh rear views",end["seconds"],flush=True)
            return
        page.get_by_role("button",name="Start tracking",exact=True).click()
        wait(lambda r:r["state"]=="tracking" and r["seconds"]>.28,"initial walk")
        page.get_by_role("button",name="Hide object").click()
        lost = wait(lambda r:r["lostSight"],"loss")
        move(1.8)
        page.get_by_role("button",name="Show object").click()

        def approve():
            page.get_by_role("button",name="Review object").click()
            page.get_by_role("button",name="Confirm original").click()

        wait(lambda r:r["state"]=="review","first review")
        approve()
        delayed = wait(lambda r:r["slowFrame"],"worker outlived the camera ticket",history=True)
        print(robot,"late",args.fault,delayed["state"],round(delayed["seconds"]-lost["seconds"],3),
              delayed["replans"]-lost["replans"],flush=True)
        if args.probe:
            return
        assert delayed["state"]=="stale" and frozen(delayed)==frozen(lost)
        fresh = wait(lambda r:r["seq"]>delayed["seq"] and r["state"]=="review","renewed review")
        assert all(frozen(r)==frozen(lost) for r in rows if lost["seq"]<=r["seq"]<=fresh["seq"])
        approve()
        end = wait(lambda r:r["state"]=="passed","arrived after new approval")
        assert end["replans"]==lost["replans"]+1
        print(robot,"passed after fresh approval",end["seconds"],flush=True)
    finally:
        (args.out/f"{robot}.json").write_text(json.dumps(rows))
        page.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/worker-deadline"))
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--probe",action="store_true")
    parser.add_argument("--fault",choices=["floor","policy","rear"],default="floor")
    parser.add_argument("--serve",type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.serve is not None:
        serve(args.serve,args.fault)
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        with test_worker(args.out/"worker.log",args.fault) as worker, sync_playwright() as playwright:
            browser=playwright.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
            for robot in args.robots:
                run(browser,worker,robot,args)
            browser.close()
