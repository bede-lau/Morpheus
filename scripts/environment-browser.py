"""Local browser acceptance test. Requires Vite and the training worker, no API key."""
import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs,urlsplit

from playwright.sync_api import sync_playwright, expect


def run(browser, url, out, robot, fixture):
    page = browser.new_page(viewport={"width":1360,"height":860})
    errors = []
    page.on("pageerror",lambda err: errors.append(str(err)))
    page.route("https://fonts.googleapis.com/**",lambda route:route.abort())
    page.set_default_timeout(30000)
    page.goto(f"{url}/?view=train&robot={robot}",wait_until="domcontentloaded")
    upload = page.locator("#room-file")
    data = json.loads(fixture.read_text())
    blocked = dict(data,scaleConfirmed=False)
    upload.set_input_files({"name":"unmeasured.json","mimeType":"application/json",
                            "buffer":json.dumps(blocked).encode()})
    expect(page.get_by_role("alert")).to_contain_text("confirmed scale")
    upload.set_input_files(str(fixture))
    page.get_by_role("heading",name=data["name"],exact=True).wait_for()
    page.locator("canvas[data-room]").wait_for()
    first,second = data["stops"]
    task = f"Visit the {first}, wait 1 second, go to the {second}, pause for 1 second, visit the {first}, then return home."
    page.locator("#task").fill(task)
    def click(label):
        page.get_by_role("button",name=label,exact=True).click()
    try:
        click("Train and watch")
        page.locator("h2").filter(has_text="Live simulation").or_(
            page.locator("h2").filter(has_text="Run failed")).wait_for(timeout=160000)
        assert page.locator("h2").first.inner_text()=="Live simulation",page.locator(".progress").inner_text()
        page.wait_for_timeout(2000)
        click("Pause")
        page.get_by_role("button",name="Resume",exact=True).wait_for()
        page.locator("#change").fill("slow down")
        click("Send change")
        page.get_by_text("Reduced speed.",exact=False).first.wait_for(state="attached")
        click("Nudge robot")
        click("Resume")
        page.screenshot(path=str(out/f"{robot}-live.png"))
        page.locator("h2",has_text="Task completed").wait_for(timeout=110000)
        expect(page.locator(".steps .verified")).to_have_count(6)
        ident = parse_qs(urlsplit(page.url).query)["run"][0]
        report = page.request.get(f"{url}/api/training/{ident}").json()
        assert report["room"]=="custom" and report["calls"]==0
        assert report["physics"]["preflight"] and report["physics"]["native"]["updates"]>0
        assert len(report["results"])==4 and all(r["status"]=="passed" for r in report["results"])
        assert report["environment"]["revision"]==report["contract"]["mapRevision"]
        page.reload(wait_until="domcontentloaded")
        page.locator("canvas[data-room]").wait_for()
        expect(page.locator(".steps .verified")).to_have_count(6)
        assert not errors,errors
        (out/f"{robot}.json").write_text(json.dumps(dict(
            robot=robot,job=ident,room=data["name"],revision=report["contract"]["mapRevision"],
            status=report["status"],steps=report["contract"]["steps"],physics=report["physics"],
            conditions=[r["condition"] for r in report["results"]]),indent=2))
        print(robot,ident,report["status"],report["physics"]["native"]["reason"],flush=True)
    except Exception:
        print(page.url,page.locator(".train-controls").inner_text()[-1100:],errors,flush=True)
        page.screenshot(path=str(out/f"{robot}-failure.png"))
        raise
    finally:
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/imports"))
    parser.add_argument("--robots",nargs="+",choices=["g1","go2"],default=["g1","go2"])
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu"])
        for r in args.robots:
            run(browser,args.url,args.out,r,Path("public/rooms")/("studio.json" if r=="g1" else "gallery.json"))
        browser.close()
