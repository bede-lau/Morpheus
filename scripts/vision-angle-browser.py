"""Exercise two-view enrollment and reacquisition on the live kitchen worker."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
from vision_fixtures import camera_packet


def check(browser, robot, args):
    page=browser.new_page(viewport={"width":390 if robot=="go2" else 1300,"height":900})
    page.set_default_timeout(30000)
    page.route("https://fonts.googleapis.com/**",lambda route:route.abort())
    rows=[]
    errors=[]
    page.on("pageerror",lambda exc:errors.append(str(exc)))

    def record(response):
        if "/vision/" not in response.url or response.request.method!="POST":
            return
        route=response.url.split("/")[-1]
        expected={"start":{"mode","robot"},"frame":{"ticket","depthMm","jpeg"},
                  "choose":{"ticket","index"},"angle":{"ticket","action"},"resolve":{"ticket"}}
        valid=camera_packet(response.request.post_data_json) if route=="frame" else set(response.request.post_data_json)==expected[route]
        if not response.ok or not valid:
            errors.append((route,response.status))
            return
        row=response.json()
        row.pop("ticket")
        rows.append(dict(route=route,**row))
    page.on("response",record)

    def shot(tag):
        page.screenshot(path=str(args.out/f"{robot}-{tag}.png"),full_page=True)

    def set_value(selector,value):
        page.locator(selector).evaluate("""(el,v)=>{
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(v));
            el.dispatchEvent(new Event('input',{bubbles:true}));
        }""",value)

    def wait(state, condition=lambda r:True):
        for _ in range(500):
            page.wait_for_timeout(50)
            assert not errors,errors
            if rows and rows[-1]["state"]==state and condition(rows[-1]):
                row=rows[-1]
                print(robot,state,row["seconds"],row["replans"],flush=True)
                return row
            if rows and rows[-1]["state"] in ("passed","failed","fault"):
                break
        raise AssertionError((state,rows[-1:]))

    def click(name):
        page.get_by_role("button",name=name,exact=True).click()

    try:
        page.goto(args.url+"/?view=vision",wait_until="domcontentloaded")
        page.locator("canvas[data-kitchen=ready]").wait_for()
        page.select_option("#vision-robot",robot)
        click("Teach two angles")
        click("Follow object 1")
        wait("turning")
        assert page.locator("#move").is_disabled()
        assert page.get_by_role("button",name="Check this angle").is_disabled()
        assert page.get_by_role("img",name="First view of the selected object").is_visible()
        set_value("#angle",180)
        page.wait_for_timeout(1200)
        click("Check this angle")
        preview=wait("choosing",lambda r:r["views"]==1)
        assert len(preview["choices"])==1
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        shot("confirm")
        click("Try another angle")
        wait("turning")
        assert page.locator(".vision-choice").count()==0
        click("Check this angle")
        wait("choosing",lambda r:r["views"]==1)
        assert all(r["seconds"]==0 and r["goalY"] is None and r["estimate"] is None for r in rows)
        click("Confirm same object")
        wait("tracking",lambda r:r["seconds"]>.20)
        assert page.locator(".vision-reference").count()==0
        live=[r for r in rows if r["views"]==2 and r["route"]=="frame"]
        assert live[0]["state"]=="confirming" and live[0]["seconds"]==0
        click("Hide object")
        lost=wait("lost")
        page.locator(".vision-light summary").click()
        set_value("#yaw",-135)
        set_value("#exposure",.5)
        set_value("#light",-1.5)
        page.wait_for_timeout(500)
        assert rows[-1]["seq"]>lost["seq"] and rows[-1]["seconds"]==lost["seconds"]
        click("Show object")
        held=wait("review",lambda r:r["lostSight"])
        assert held["seconds"]==lost["seconds"]
        click("Review object")
        click("Confirm original")
        wait("tracking",lambda r:r["seconds"]>lost["seconds"]+.15)
        shot("back")
        page.select_option("#prop","WaterBottle")
        wrong=wait("lost",lambda r:len(r["detections"])==1)
        page.wait_for_timeout(400)
        assert rows[-1]["robotXY"]==wrong["robotXY"] and rows[-1]["seconds"]==wrong["seconds"]
        page.select_option("#prop","Avocado")
        held=wait("review",lambda r:r["lostSight"])
        assert held["seconds"]==wrong["seconds"]
        click("Review object")
        click("Confirm original")
        wait("tracking",lambda r:r["seconds"]>wrong["seconds"]+.12)
        set_value("#move",1.8)
        wait("tracking",lambda r:r["replans"]==1)
        arrived=wait("passed")
        err=abs(arrived["robotXY"][1]+arrived["standoff"]-1.8)
        assert err<.12 and arrived["replans"]==1 and not errors
        print(robot,"stop error cm",round(err*100,2))
        shot("passed")
    except Exception:
        shot("failure")
        raise
    finally:
        (args.out/f"{robot}.json").write_text(json.dumps(rows,indent=2))
        page.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:5197")
    parser.add_argument("--robots",nargs="+",default=["g1","go2"])
    parser.add_argument("--out",type=Path,default=Path(".morpheus/training/browser/vision/angle-live"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--use-angle=metal","--enable-gpu","--ignore-gpu-blocklist"])
        for robot in args.robots:
            check(browser,robot,args)
        browser.close()
