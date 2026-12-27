"""Exercise the local scan workflow with public or generated test fixtures only."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import expect, sync_playwright


def exercise(browser, args, file):
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    page.set_default_timeout(30000)
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.route("https://**/*", lambda route: route.abort())
    page.goto(f"{args.url}/?view=train&robot={args.robot}", wait_until="domcontentloaded")
    prefix = args.out / (file.stem+"-"+args.robot)
    def save(label):
        page.screenshot(path=f"{prefix}-{label}.png")
    def click(label):
        page.get_by_role("button", name=label, exact=True).click()
    try:
        upload = page.locator("#scan-file")
        upload.set_input_files({"name":"corrupt.spz","mimeType":"application/octet-stream","buffer":b"bad scan"})
        page.locator(".scan-import [role=alert]").wait_for()
        upload.set_input_files(str(file))
        if args.up:
            page.locator("#scan-up").select_option(args.up)
        page.locator("#scan-confirm, .scan-import [role=alert]").first.wait_for()
        assert page.locator("#scan-confirm").count(), page.locator(".scan-import").inner_text()
        expect(page.locator("#scan-use")).to_be_disabled()
        if args.pin:
            x,y=args.pin
            page.locator("#scan-add").click()
            page.locator("#scan-stop-name").fill("island")
            plan=page.locator("#scan-preview")
            plan.scroll_into_view_if_needed()
            px,py=plan.evaluate("""(svg,[x,y])=>{
              const point=new DOMPoint(x,-y).matrixTransform(svg.getScreenCTM());
              return [point.x,point.y];
            }""",[x,y])
            page.mouse.click(px,py)
            expect(page.locator("#scan-confirm")).to_be_enabled()
        save("review")
        # Accept the fixture's unit convention for simulation, never a field measurement.
        page.locator("#scan-confirm").check()
        with page.expect_response("**/api/training/environment") as event:
            page.locator("#scan-use").click()
        response = event.value
        assert response.ok, response.text()
        raw = response.request.post_data_json["environment"]
        assert set(raw)=={"version","units","scaleConfirmed","stops","obstacles","unknown",
                          "bounds","name","headingDegrees","start"}
        info = response.json()
        Path(f"{prefix}-room.json").write_text(json.dumps(raw))
        print(file.name,raw["bounds"],"boxes",len(info["boxes"]),"path",info["path"],flush=True)
        if args.detour:
            assert len(info["path"])>2
        page.locator('canvas[data-scan=ready]').wait_for()
        page.wait_for_timeout(1200)
        save("splat")
        click("Physics")
        page.locator('canvas[data-scan=physics]').wait_for()
        save("physics")
        click("Original scan")
        page.locator('canvas[data-scan=ready]').wait_for()
        assert not errors, errors
        if args.preview:
            return
        if args.task:
            page.locator("#task").fill(args.task)
        click("Train and watch")
        page.get_by_text("Training in MuJoCo · Accelerated trial",exact=True).wait_for(timeout=60000)
        page.locator("h2").filter(has_text="Live simulation").or_(
            page.locator("h2").filter(has_text="Run failed")).wait_for(timeout=180000)
        assert page.locator("h2").first.inner_text()=="Live simulation",page.locator(".progress").inner_text()
        page.wait_for_timeout(1500)
        click("Pause")
        page.get_by_role("button",name="Resume",exact=True).wait_for()
        page.locator("#change").fill("slow down")
        click("Send change")
        page.get_by_text("Reduced speed.",exact=False).first.wait_for(state="attached")
        click("Nudge robot")
        click("Resume")
        save("live")
        page.locator("h2",has_text="Task completed").wait_for(timeout=145000)
        ident = parse_qs(urlsplit(page.url).query)["run"][0]
        report = page.request.get(f"{args.url}/api/training/{ident}").json()
        assert report["room"]=="custom" and report["calls"]==0
        assert report["physics"]["preflight"] and report["physics"]["native"]["updates"]>0
        assert len(report["results"])==4 and all(r["status"]=="passed" for r in report["results"])
        assert all(r["sweepClear"] and r["sweptTicks"]==round(r["seconds"]/.02) for r in report["results"])
        assert report["environment"]["revision"]==report["contract"]["mapRevision"]==info["revision"]
        assert report["frame"]["replans"] and set(report["frame"]["interventions"])=={"nudge","slower"}
        assert report["frame"]["error"]<=.145
        save("complete")
        page.reload(wait_until="domcontentloaded")
        page.locator("canvas[data-room]").wait_for()
        expect(page.locator(".steps .verified")).to_have_count(len(report["contract"]["steps"]))
        assert not errors, errors
        data={k:report[k] for k in ("id","robot","version","status","physics","contract","results","frame")}
        data.update(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),path=info["path"])
        Path(f"{prefix}-report.json").write_text(json.dumps(data,indent=2))
        print(ident,report["status"],report["physics"]["native"]["reason"],report["frame"]["error"],flush=True)
    except Exception:
        save("failure")
        print(page.url,page.locator(".train-controls").inner_text()[-950:],errors,flush=True)
        raise
    finally:
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/scans"))
    parser.add_argument("--robot",choices=["g1","go2"],default="g1")
    parser.add_argument("--up")
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--detour",action="store_true")
    parser.add_argument("--task")
    parser.add_argument("--pin",nargs=2,type=float,metavar=("X","Y"))
    parser.add_argument("files",type=Path,nargs="+")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu"])
        for file in args.files:
            exercise(browser,args,file)
        browser.close()
